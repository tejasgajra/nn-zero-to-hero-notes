# Reproducing GPT-2 — from checkpoint to training run

[Lecture](https://youtu.be/l8pRSuU81PU) · [Notebook](play.ipynb) · [Original source](https://github.com/karpathy/build-nanogpt/blob/6104ab1b53920f6e2159749676073ff7d815c1fa/play.ipynb) · [Course index](../README.md)

A model that prints convincing text could still have a broken training loop. A fast training loop could still be predicting the wrong token. This follow-up separates those questions. First load known weights into our own implementation. Then train a fresh model on one batch. Only after both work do we spend time on performance and a large dataset.

**Where the code lives.** The included play.ipynb is Karpathy’s exploration notebook. It inspects weights, tries small experiments and plots results. The complete implementation lives in [train_gpt2.py](https://github.com/karpathy/build-nanogpt/blob/6104ab1b53920f6e2159749676073ff7d815c1fa/train_gpt2.py). Follow the [commit history](https://github.com/karpathy/build-nanogpt/commits/master/) to see it evolve. For local exploration install torch, transformers, tiktoken, numpy and matplotlib. Put [input.txt](https://raw.githubusercontent.com/karpathy/build-nanogpt/master/input.txt) beside the notebook. Its final plot expects a separately generated log.

### Choose a scale before starting

The training exercises in this article can run on a CPU without a corpus download. We’ll use a two-block model and a short byte stream so that it’s feasible to watch individual updates. Its vocabulary and width are deliberately different from the real checkpoint. The architecture, parameter layout, data shift, optimizer and accumulation logic are the things to study at that scale.

The switch in the first cell selects the source of our reference weights. With the switch off, instantiate a randomly initialized miniature GPT-2 using the same public library as the full model. This gives us a known implementation to compare against. With the switch on, the library downloads the real 124M checkpoint, and the sampling example uses the matching tokenizer. The later training exercise always starts from fresh small weights. The reference path uses torch, tiktoken and transformers. The examples were developed with Transformers 4.48.3.

## Read the checkpoint as an architecture diagram · [00:03:39](https://youtu.be/l8pRSuU81PU?t=219)

Inspect the Hugging Face state dictionary before writing any classes. Set full_checkpoint to True to inspect the actual smallest released GPT-2. Names tell you where tensors live. Shapes tell you how information moves.

```python
import torch
from transformers import GPT2Config, GPT2LMHeadModel

torch.manual_seed(1337)
full_checkpoint = False
tiny_config = GPT2Config(vocab_size=256,n_positions=64,
                         n_layer=2,n_head=4,n_embd=64,
                         resid_pdrop=0.,embd_pdrop=0.,attn_pdrop=0.)
reference = (GPT2LMHeadModel.from_pretrained("gpt2") if full_checkpoint
             else GPT2LMHeadModel(tiny_config)).eval()
sd = reference.state_dict()
for key in list(sd)[:18]:
    print(key, tuple(sd[key].shape))
print(sd["transformer.wte.weight"].data_ptr() == sd["lm_head.weight"].data_ptr())
```

In the released model the token table has 50,257 rows of width 768. The position table has 1,024 rows. Plot a few columns of the position table across time. Their smooth structure came from training. The model learned useful position signals instead of receiving a fixed sinusoidal table.

Twelve blocks each contain twelve attention heads. Each head gets 64 coordinates. The token table and final language-model projection share storage. Counting both as separate matrices would add roughly 38.6 million parameters to a 124-million-parameter model. Early GPT-2 descriptions use several size conventions, so inspect the actual tensors.

### How to read the parameter names

Start with transformer.wte.weight. Each row gives the initial representation of a token ID. The next table, wpe, supplies an independent vector for each absolute position. Position zero starts again at the beginning of a sampled context. The model has access to both what appeared and where it appeared.

Now follow the prefix transformer.h.0. Each parameter beneath it belongs to block zero. A matrix ending in c_attn simultaneously projects to Q, K and V. The larger dimension is three times the residual width. A matrix ending in c_proj writes a branch’s result back into the residual stream. Inside attention it follows the concatenation of heads. Inside the MLP it reduces the expanded feature vector. Two different layers can therefore have similar names and very different input widths.

The equality of the two memory addresses at the end of the first cell is stronger than equality of the tensor values. A copy of a matrix would initially have identical entries but separate storage. When the optimizer updates a shared parameter, both uses immediately see the same new numbers.

A rough count explains the model name. One attention block needs about $3C^2+C^2$ weights for the combined projection and output projection. The two MLP maps require $4C^2+4C^2$. Twelve blocks at C = 768 therefore account for about 84.9 million weights. Add the token table, the 1,024-row position table and the small biases and normalization parameters and you arrive near 124 million.

## Reconstruct the forward pass · [00:13:47](https://youtu.be/l8pRSuU81PU?t=827)

An input of shape (B,T) indexes the token table. Add the position vectors for zero through T−1. Keep a residual stream of width 768 for the entire stack. Each block first normalizes, attends and adds the result back. It then normalizes again, runs a two-layer MLP and adds that result. Finish with a final LayerNorm and a bias-free vocabulary projection.

Compared with the Shakespeare model, GPT-2 uses biases in its internal projections and a tanh approximation to GELU in the MLP. The MLP expands 768 to 3,072 then contracts. Attention uses one projection to produce 2,304 coordinates, split equally among queries, keys and values. The implementation below shows the core of that module.

```python
import torch
from torch import nn
from torch.nn import functional as F

class CausalAttention(nn.Module):
    def __init__(self, width=768, heads=12):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.c_attn = nn.Linear(width,3*width)
        self.c_proj = nn.Linear(width,width)

    def forward(self,x):
        B,T,C = x.shape
        H = self.heads
        q,k,v = [z.view(B,T,H,C//H).transpose(1,2)
                 for z in self.c_attn(x).split(C,dim=2)]
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        return self.c_proj(y.transpose(1,2).contiguous().view(B,T,C))
```

### Put the rest of the model around attention

The earlier Shakespeare model used a sequential container. Here we want to borrow weights, so the names in the reference dictionary are part of the implementation. ModuleDict lets us group embeddings, the block list and the final normalization under the same transformer prefix. ModuleList registers each block while leaving the execution order visible in forward.

```python
class Block(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        c = cfg.n_embd
        self.ln_1 = nn.LayerNorm(c,eps=cfg.layer_norm_epsilon)
        self.attn = CausalAttention(c,cfg.n_head)
        self.ln_2 = nn.LayerNorm(c,eps=cfg.layer_norm_epsilon)
        self.mlp = nn.ModuleDict({
            "c_fc": nn.Linear(c,4*c),
            "gelu": nn.GELU(approximate="tanh"),
            "c_proj": nn.Linear(4*c,c),
        })

    def forward(self,x):
        x = x + self.attn(self.ln_1(x))
        hidden = self.mlp.c_fc(self.ln_2(x))
        return x + self.mlp.c_proj(self.mlp.gelu(hidden))

class Decoder(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.cfg = cfg
        c = cfg.n_embd
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(cfg.vocab_size,c),
            "wpe": nn.Embedding(cfg.n_positions,c),
            "h": nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer)),
            "ln_f": nn.LayerNorm(c,eps=cfg.layer_norm_epsilon),
        })
        self.lm_head = nn.Linear(c,cfg.vocab_size,bias=False)
        self.lm_head.weight = self.transformer.wte.weight
        self.initialize()

    @torch.no_grad()
    def initialize(self):
        for name,p in self.named_parameters():
            if name.endswith("bias"):
                p.zero_()
            elif p.ndim == 1:
                p.fill_(1.)
            else:
                scale = .02
                if name.endswith("c_proj.weight"):
                    scale /= (2*self.cfg.n_layer)**.5
                p.normal_(0.,scale)

    def forward(self,ids,targets=None):
        B,T = ids.shape
        assert T <= self.cfg.n_positions
        pos = torch.arange(T,device=ids.device)
        layers = self.transformer
        x = layers.wte(ids) + layers.wpe(pos)
        for block in layers.h:
            x = block(x)
        scores = self.lm_head(layers.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(scores.reshape(B*T,-1),targets.reshape(B*T))
        return scores,loss
```

The attention routine in the preceding block is the optimized version the lecture reaches later. It performs the same causal score, scaling, mask, softmax and value mix as the hand-written version from the previous lesson. There is no dropout in this training implementation. The reference model is in evaluation mode, so any dropout modules in it are disabled too.

Pay attention to the second residual update. The output of attention is added before ln_2 reads the stream. Adding a parallel MLP computed from the original input would yield a valid shape and a different network. Another easy mismatch is using the exact GELU while loading a checkpoint trained with its tanh approximation.

To import pretrained parameters, match module names and filter out derived attention masks. The Hugging Face Conv1D convention stores some projection matrices in the opposite orientation from PyTorch Linear. Transpose attention’s c_attn and c_proj weights and the MLP’s c_fc and c_proj weights. A square matrix can have the correct shape even when its orientation is wrong. Copy under no-grad, then compare the two models on the same prefix.

```python
@torch.no_grad()
def import_reference(ref):
    model = Decoder(ref.config).eval()
    source = ref.state_dict()
    destination = model.state_dict()
    transpose = ("attn.c_attn.weight","attn.c_proj.weight",
                 "mlp.c_fc.weight","mlp.c_proj.weight")
    for name,tensor in destination.items():
        incoming = source[name]
        if name.endswith(transpose):
            incoming = incoming.T
        assert incoming.shape == tensor.shape, name
        tensor.copy_(incoming)
    return model

model = import_reference(reference)
prefix = torch.tensor([[7,12,15,42]])
with torch.no_grad():
    expected = reference(prefix).logits
    actual,_ = model(prefix)
    print("largest score difference",(actual-expected).abs().max().item())
```

Looping over our destination parameters avoids treating any extra reference mask buffers as learned quantities. A comparison of **logits** is more informative than comparing two generated paragraphs. Sampling introduces randomness. Two implementations can agree on the entire distribution and draw different tokens, after which all their future contexts differ. On CPU the miniature model should agree to floating-point precision. If it doesn’t, compare the embeddings and then the output of block zero before examining later layers.

## Generate from a known starting point · [00:33:31](https://youtu.be/l8pRSuU81PU?t=2011)

For the real checkpoint, encode a prefix with the GPT-2 tokenizer. For the random miniature, use bytes and expect mostly unreadable output. This cell samples from our own Decoder. Repeat the row to generate several independent continuations at once. Take only the last position’s probabilities, keep the largest 50 and sample within that shortlist. The sampled number indexes the shortlist, so gather the corresponding vocabulary ID before appending.

```python
import tiktoken
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
prompt = "Hello, I'm a language model,"
if full_checkpoint:
    enc = tiktoken.get_encoding("gpt2")
    start = enc.encode(prompt)
    decode = enc.decode
else:
    start = list(prompt.encode())
    decode = lambda row: bytes(row).decode(errors="replace")

x = torch.tensor([start],device=device).repeat(4,1)
with torch.no_grad():
    while x.size(1) < 32:
        logits,_ = model(x)
        weights,ids = logits[:,-1].softmax(-1).topk(50,dim=-1)
        chosen = ids.gather(1,torch.multinomial(weights,1))
        x = torch.cat([x,chosen],dim=1)
for row in x.tolist():
    print(repr(decode(row)))
```

The lecture also selects Apple’s MPS backend when available. CPU is enough for a small correctness experiment. For a long generation crop the input to the model’s positional limit.

## Start over and fit one batch · [00:45:50](https://youtu.be/l8pRSuU81PU?t=2750)

Instantiate fresh weights. Take B times T plus one consecutive tokens. All but the last form the inputs, and all but the first form the labels. Shift before reshaping so a row’s last token predicts the next token in the stream. Each new row starts a fresh attention context.

```python
def next_batch(tokens, start, B, T):
    buf = tokens[start:start+B*T+1]
    assert len(buf) == B*T+1
    return buf[:-1].view(B,T), buf[1:].view(B,T)
```

Flatten (B,T,V) to (B×T,V) for cross-entropy. Uniform predictions cost about ln(50257) ≈ 10.825. Overfit a fixed batch first. When the loss falls reliably, advance the cursor by B×T each step. Wrap or load another shard before the next window would run off the end. Repeating the tiny Shakespeare corpus is fine for debugging, but it will not teach a general web model.

### See the shift with two rows of four

```python
print(next_batch(torch.arange(9),0,2,4))
```

The two input rows are [0,1,2,3] and [4,5,6,7]. Their labels are [1,2,3,4] and [5,6,7,8]. The extra ninth number is needed to supervise the last position. If you roll each row by one with wraparound, the model is asked to predict the first token again at the end of each row. That artificial pattern can survive a surprising amount of training unnoticed.

Now train on exactly one fixed batch. The miniature uses bytes for convenience, so its uniform baseline is ln(256), about 5.545. A byte represents a different amount of text from a GPT-2 token. Raw losses from the two tokenizers are not directly comparable.

```python
text = ("The river bends beyond the trees.\n"
        "At dawn the boats return to shore.\n") * 100
tokens = torch.tensor(list(text.encode()),dtype=torch.long)
B,T = 4,32
xb,yb = next_batch(tokens,0,B,T)
trial = Decoder(tiny_config)
optimizer = torch.optim.AdamW(trial.parameters(),lr=.003)
for i in range(80):
    optimizer.zero_grad(set_to_none=True)
    _,loss = trial(xb,yb)
    loss.backward()
    optimizer.step()
    if i in (0,9,39,79):
        print("fixed batch",i,round(loss.item(),4))
```

The loss should fall substantially.

On a CPU run with the miniature configuration above, it went from 5.54 to 3.07 at step nine, 0.32 at step 39 and 0.018 at step 79.

If it starts near zero, check whether the targets are accidentally the input tokens. Tied embeddings make copying the current token especially easy. If it barely moves, check whether the optimizer holds the same parameters that appear in forward and whether the gradient is being cleared at the right time.

Success here is deliberately narrow. The model has learned one tiny batch. It hasn’t demonstrated generalization. Start over for the streaming experiment so the fixed batch doesn’t give the next model a head start.

## Share parameters and control residual growth · [01:06:14](https://youtu.be/l8pRSuU81PU?t=3974)

Tie the readout weight to the embedding parameter by assigning the same object. Both the input lookup and output prediction now update it. A one-time value copy would drift apart after optimization. Initialize ordinary linear and embedding weights with standard deviation 0.02, biases with zero, and LayerNorm scales with one.

Each block adds two residual contributions. If independent contributions had comparable variance, adding 24 of them would increase standard deviation by roughly √24. Scale the output projections of attention and the MLP by $1/\sqrt{2L}$ at initialization for L layers. The identity path then carries information without the residual additions immediately overwhelming it.

### Why the residual scaling applies to two particular matrices

Imagine starting with a random vector and adding an independent vector of the same scale 24 times. The variances add. Even if every addition has mean zero, the final spread increases substantially. In a pre-normalized transformer, LayerNorm controls the signal entering each branch. It doesn’t directly rescale the residual stream after the addition. A branch can keep writing large increments.

```python
torch.manual_seed(7)
increments = torch.randn(24,4096)
print(increments.sum(0).std().item())
print((increments/(24**.5)).sum(0).std().item())
```

The first spread is near 4.9 and the second near one. Real branches are correlated and the assumptions are approximate. The experiment explains why our initializer looks for the last projection of each branch. Scaling the matrices that write to the residual stream controls the increment without shrinking every projection inside a block.

There is a second implementation detail hidden in named_parameters. Shared parameters appear once by default. Our input table and output projection are initialized once and will enter one optimizer group. Iterating over raw module attributes and appending every weight blindly could put the shared tensor in the optimizer twice.

## Make a step faster without changing its target · [01:22:18](https://youtu.be/l8pRSuU81PU?t=4938)

Measure tokens per second after warmup. GPU work is asynchronous, so synchronize around timed intervals. Counting only the time Python takes to enqueue work can make an ineffective optimization look spectacular.

| Change | Why it helps |
|---|---|
| TF32 on supported NVIDIA hardware | Accelerates eligible float32 matrix multiplications using Tensor Cores with reduced input precision. |
| BF16 autocast | Uses smaller operands for suitable operations while keeping sensitive work in higher precision. FP16’s smaller exponent range often calls for loss scaling. |
| torch.compile | Captures computation, reduces Python dispatch and fuses operations that would otherwise write and reread intermediate tensors. Ignore the first compilation when estimating steady-state speed. |
| Scaled dot-product attention | Allows optimized backends such as FlashAttention to tile the computation and avoid materializing the entire attention matrix in device memory. |
| Round vocabulary to 50,304 | Gives matrix kernels a friendlier multiple of 128. The original tokenizer still has 50,257 valid GPT-2 vocabulary IDs including the end marker. |

The lecture’s example timings progress from around a second to around 90 milliseconds per step on its hardware. Those numbers depend on the device and batch. FlashAttention still computes dense causal attention. Its main savings come from data movement. When using a padded readout, restrict sampling to valid tokenizer IDs. Keep the original dimensions for direct checkpoint loading.

### Why these changes work on a GPU

A GPU can perform many arithmetic operations while waiting for data from its large off-chip memory. A naive chain of elementwise operations reads a tensor, writes an intermediate, then immediately reads the intermediate for the next operation. Fusing the chain lets a kernel keep values close to the arithmetic units and write the final result once. Large matrix multiplies have a different profile. Many output elements reuse the same inputs, so the machine can spend a greater fraction of its time doing arithmetic.

TF32 uses the exponent range of float32 with fewer significant bits for eligible products on supported GPUs. With automatic mixed precision the framework also chooses lower-precision types for eligible operations. FP16 has fewer exponent bits, so small gradients can underflow. Gradient scaling multiplies loss before backward and reverses the factor before clipping and stepping. BF16 keeps a wider exponent range at the expense of mantissa precision. It often avoids the need for explicit loss scaling.

FlashAttention addresses a particularly large intermediate. At B = 8, H = 12 and T = 1,024, one dense attention score tensor contains more than 100 million numbers. Materializing it in float32 alone takes about 384 MiB. The algorithm processes tiles while maintaining a running row maximum, normalization factor and weighted value sum. When a tile supplies a larger maximum, previous partial sums are rescaled into the new reference frame. This computes the same softmax-weighted mix without writing a full score matrix to slower memory.

### Time a real training step

```python
import time
def benchmark(step_fn,tokens_per_call,device,n=10):
    for _ in range(3):
        step_fn()
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n):
        step_fn()
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    return 1000*elapsed/n,n*tokens_per_call/elapsed
```

Use the same batch shape and the same hardware before and after each change. If one timing includes validation or the first graph compilation and the other measures only steady-state optimization, the comparison has no useful interpretation. For a throughput estimate count the tokens processed by **all** workers in one timed update. For a cost estimate include the wall time lost to evaluation, sampling and saving as well.

## Choose an optimizer and a token budget · [02:14:55](https://youtu.be/l8pRSuU81PU?t=8095)

The training recipe draws on the GPT-3 paper. Use AdamW with betas (0.9, 0.95), epsilon 1e−8 and weight decay 0.1 on matrix-like parameters. Group vectors such as biases and LayerNorm parameters separately without decay. Fused AdamW can combine optimizer work on supported devices. Clip the global gradient norm to 1 after accumulating the entire update.

The learning rate warms up linearly for 715 steps to 0.0006, then follows a cosine down to one tenth of that peak. Warmup limits early steps while optimizer statistics settle. Later decay helps refine the solution. The implementation keeps a fixed token batch instead of reproducing every detail of the paper’s batch-size ramp.

```python
import math

def rate(step, warmup=715, steps=19073, peak=6e-4):
    if step < warmup:
        return peak*(step+1)/warmup
    progress = min(1., (step-warmup)/(steps-warmup))
    return peak*(.1 + .9*(1+math.cos(math.pi*progress))/2)
```

At step zero the first update is intentionally small. During warmup the moment estimates are still settling. After warmup, progress is the fraction of the remaining training schedule already consumed. The cosine starts at one and ends at negative one, so averaging it with one produces a smooth decay from one to zero. The extra 0.1 keeps a nonzero floor.

Weight decay is handled independently of the adaptive gradient step in AdamW. In a simple view the old parameter is multiplied by $1-\eta\lambda$ and then receives the optimizer’s proposed change. The dimensionality rule below includes token and position embeddings along with the matrices in attention and the MLP. It excludes the one-dimensional normalization scales, shifts and linear biases.

```python
def adamw_for(net):
    trainable = [p for p in net.parameters() if p.requires_grad]
    groups = [
        dict(params=[p for p in trainable if p.ndim>=2],weight_decay=.1),
        dict(params=[p for p in trainable if p.ndim<2],weight_decay=0.)
    ]
    return torch.optim.AdamW(groups,lr=6e-4,betas=(.9,.95),eps=1e-8)
```

## Fit a large batch into smaller memories · [02:34:09](https://youtu.be/l8pRSuU81PU?t=9249)

An update should see 524,288 tokens. At B = 64 and T = 1,024 one device processes 65,536 tokens per forward pass. One device needs eight microsteps. Eight devices need one each. With smaller microbatches, recompute the accumulation count.

$$
\text{tokens per update}=B\times T\times\text{world size}\times\text{accumulation steps}.
$$

Clear gradients once. Divide each equal-sized microbatch’s mean loss by the accumulation count before backward. Add the detached scaled losses for reporting. Clip and step once at the end. Without the division the gradient would grow with the accumulation count.

DistributedDataParallel gives each process a model replica and a distinct local device. Rank r starts r×B×T tokens into the shard and advances by world size times B×T. Otherwise all GPUs could train on identical data. Delay synchronization until the final microstep. With DDP’s no_sync context, include both forward and backward. Average reported losses across ranks, let rank zero write shared checkpoints and close the process group at the end.

### Implement one optimizer update

Use two microsteps of four sequences of 32 bytes. Each forward pass sees 128 targets. The optimizer steps once for 256 targets. The loader’s cursor is expressed in tokens, whereas the learning-rate scheduler counts optimizer updates. Confusing the two would make the schedule decay twice as quickly here.

```python
class Stream:
    def __init__(self,data,B,T,rank=0,world=1):
        self.data,self.B,self.T = data,B,T
        self.rank,self.world = rank,world
        self.base = 0
        assert len(data) >= world*B*T+1
    def get(self):
        span = self.B*self.T
        if self.base + self.world*span + 1 > len(self.data):
            self.base = 0
        batch = next_batch(self.data,self.base+self.rank*span,self.B,self.T)
        self.base += self.world*span
        return batch

student = Decoder(tiny_config)
opt = adamw_for(student)
stream = Stream(tokens,B,T)
def update(step,microsteps=2):
    student.train()
    opt.zero_grad(set_to_none=True)
    cost = 0.
    for _ in range(microsteps):
        x,y = stream.get()
        _,loss = student(x,y)
        scaled = loss/microsteps
        scaled.backward()
        cost += scaled.detach().item()
    norm = nn.utils.clip_grad_norm_(student.parameters(),1.)
    lr = rate(step,warmup=5,steps=60,peak=.003)
    for group in opt.param_groups:
        group["lr"] = lr
    opt.step()
    return cost,norm.item(),lr

for step in range(60):
    metrics = update(step)
    if step in (0,4,20,40,59):
        print(step,metrics)
```

The reported norm is the value before clipping. If it is 5 and the threshold is 1, the gradients are all scaled by about one fifth. Their relative direction is preserved. Clipping each microbatch first could distort the direction because the batches might disagree. Accumulation before clipping better matches a single large batch.

### Map the same stream onto two processes

Suppose each process handles four tokens and there are two processes. On the first call rank zero reads input indices 0–3. Rank one reads 4–7. On the next call both move ahead by eight, giving 8–11 and 12–15. Both need the next token to form the final label. Their input windows stay disjoint even though that one boundary value is shared.

Distributed training maintains one optimizer per model replica. Each backward pass creates local gradients. An all-reduce combines the contributions so the workers end up with matching gradients and can take the same step independently. With two equal microbatches on each of four workers, dividing by two locally and averaging across four workers gives the mean over eight microbatches. Dividing again by four after DDP has averaged would shrink every update.

In a real launch, torchrun supplies the global rank, local rank and world size. Bind each worker to its local GPU, initialize the process group, wrap the model in DistributedDataParallel and use the global rank for selecting data. Keep all workers on the same number of synchronized updates. If one exits a shard early and skips a collective, the others can wait indefinitely.

### Where the distributed code goes

This is the corresponding update for an already initialized DDP model. It is a function definition so you can run past it on a CPU. In the multi-GPU script, construct the optimizer from the wrapped model’s parameters, give each process a rank-aware stream and call this once per scheduled update. Use the local CUDA device and enable BF16 only on supported devices.

```python
from contextlib import nullcontext
import torch.distributed as dist

def distributed_update(ddp, loader, optimizer, device, microsteps, lr,
                       use_bf16=False):
    ddp.train()
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((),device=device)
    for j in range(microsteps):
        x,y = loader.get()
        x,y = x.to(device),y.to(device)
        sync = nullcontext() if j == microsteps-1 else ddp.no_sync()
        with sync:
            with torch.autocast(device_type=torch.device(device).type,
                                dtype=torch.bfloat16,enabled=use_bf16):
                _,loss = ddp(x,y)
                loss = loss/microsteps
            total += loss.detach()
            loss.backward()
    dist.all_reduce(total,op=dist.ReduceOp.SUM)
    total /= dist.get_world_size()
    norm = nn.utils.clip_grad_norm_(ddp.parameters(),1.)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.step()
    return total.item(),norm.item()
```

There are two distinct communications here. The last backward pass triggers DDP’s gradient synchronization. The explicit all-reduce combines a **detached scalar** for reporting. Removing that reporting line would change the log seen by rank zero while leaving the synchronized parameter update intact.

For a miniature example of the arithmetic, assume two devices record mean losses of 2 and 4 on their first microstep and 6 and 8 on their second. The local averages are 4 and 6. The all-reduce sums those to 10 and the division gives 5, which is the average of all four equal-size batches. Unequal microbatch sizes would require weighting by the number of targets instead.

## Replace Shakespeare with web documents · [03:10:21](https://youtu.be/l8pRSuU81PU?t=11421)

GPT-2 used WebText, while GPT-3 mixed several sources. The reproduction uses a sample of FineWeb-Edu. [fineweb.py](https://github.com/karpathy/build-nanogpt/blob/master/fineweb.py) tokenizes documents, inserts end-of-text boundaries and writes manageable token shards. GPT-2 IDs fit in unsigned 16-bit storage. Convert to long integers for embedding lookup. Reserve the first shard for validation and use the others for training.

A run of 19,073 updates at 524,288 tokens is approximately ten billion training tokens. Before launching one, inspect the dataset size, disk requirements and device memory. The upstream scripts use datasets, requests and tqdm in addition to the notebook packages. The following commands run the full workflow from a build-nanogpt checkout.

```bash
python fineweb.py
torchrun --standalone --nproc_per_node=8 train_gpt2.py
```

That example assumes eight suitable GPUs and a large dataset download. For a small experiment use the earlier single-batch version in the repository history. The published training script runs its training loop at top level, so copying just the class definitions is safer for notebook exploration than importing the whole training file.

### What goes in a shard?

A shard is a manageable section of one long integer stream. Put an end-of-text token between independent documents so the model can learn the boundary. A document can straddle two shards. Fill the remaining space in the current shard, save it, then copy the unconsumed tail into the next shard. Dropping that tail would preferentially discard parts of longer documents.

A hundred million unsigned 16-bit IDs take roughly 200 MB before file-format overhead. Ten billion take roughly 20 GB for the IDs alone, plus the downloaded text, caches and checkpoints. A larger vocabulary may no longer fit into that storage type. Check the maximum ID before casting.

The simple loader resets to the beginning when the available stream is exhausted. For multiple epochs, ordering matters. If consecutive shards differ in topic or quality, loss can oscillate at the same point of every pass. Record shard order and decide whether to shuffle it between epochs. When resuming from a saved checkpoint, restoring the optimizer, schedule position, data cursor and random state matters as much as restoring the weights.

## Know what the run learned · [03:23:10](https://youtu.be/l8pRSuU81PU?t=12190)

Every 250 updates the reference loop averages 20 held-out batches. The validation loss asks how much probability the model puts on unseen text. Samples from a fixed prefix reveal fluency, repetition and formatting. A third measure asks whether the model can prefer a plausible ending.

[HellaSwag](https://github.com/karpathy/build-nanogpt/blob/master/hellaswag.py) supplies one context and four endings. Concatenate the context with each option, pad the four rows and build a mask covering only completion tokens. Shift logits and labels by one, shift the mask to match the labels and compute unreduced cross-entropy. Sum only masked positions and divide by the number of completion tokens. Choose the lowest average loss. A raw sum unfairly penalizes long endings.

### Score candidate endings without sampling

Consider four possible endings for the same prompt. If we score the entire concatenated string and then average by total length, the common prefix influences the score by a different fraction for each answer. If we sum only answer losses, the shortest answer tends to win. We want the mean surprise **per answer token**. Here is the complete scoring calculation on the miniature byte model.

```python
@torch.no_grad()
def ending_costs(net,prompt,choices):
    net.eval()
    prefix = list(prompt.encode())
    assert prefix and all(choices)
    rows = [prefix+list(choice.encode()) for choice in choices]
    length = max(map(len,rows))
    ids = torch.zeros(len(rows),length,dtype=torch.long)
    mask = torch.zeros_like(ids,dtype=torch.bool)
    for i,row in enumerate(rows):
        ids[i,:len(row)] = torch.tensor(row)
        mask[i,len(prefix):len(row)] = True
    logits,_ = net(ids)
    targets = ids[:,1:]
    costs = F.cross_entropy(logits[:,:-1].reshape(-1,logits.size(-1)),
                            targets.reshape(-1),reduction="none")
    costs = costs.reshape_as(targets)
    active = mask[:,1:]
    return (costs*active).sum(1)/active.sum(1)

choices = [" bends"," flies"," shouts"," turns blue"]
costs = ending_costs(student,"The river",choices)
print(costs,choices[costs.argmin().item()])
```

If the prefix contains nine tokens, its last position is index eight. The logit at eight predicts token nine, which is the first completion token. Shifting the mask with the **targets** retains this first prediction. Masking logits at their original indices would drop it. Right padding cannot affect earlier outputs under the causal mask, and the explicit scoring mask prevents padded positions contributing to the mean.

The example is deliberately drawn from our training text. It shows how to score an ending, and says nothing about commonsense performance. In HellaSwag the examples are held out. Each rank processes a disjoint subset of questions. Add up the numbers correct and attempted across workers before dividing. Averaging per-worker percentages is slightly different when workers receive unequal counts.

## Read the morning’s plots · [03:43:05](https://youtu.be/l8pRSuU81PU?t=13385)

Random choice gets 25%. The notebook marks roughly 29.4% for GPT-2 small and 33.7% for a similarly sized GPT-3 reference. It also marks 3.2924 as the GPT-2 validation-loss baseline on this evaluation. Those lines are reference points. The run’s own measurements come from the log. The lecture’s reproduction improves on the original small GPT-2 benchmark with a different corpus and training recipe. The repository also shows generations after 10B and 40B tokens. More fluent continuations can still contradict themselves or invent facts.

The notebook’s final cell expects log124M_40B/log.txt. Point it at your actual log file to plot train, val and hella records. Check whether the optional evaluation branches ran before interpreting a missing curve. The linked script skips some evaluation paths when compilation is enabled. A model trained to continue web documents still needs further training to behave like a chat assistant.

### What the longer run can and cannot establish

The first run used roughly ten billion training tokens. A later run revisited the data for roughly forty billion tokens of training, about 76,000 optimizer updates at the same global batch size. In the [results discussion](https://youtu.be/l8pRSuU81PU?t=13385), the longer run reaches about 33.24% on HellaSwag, near the small GPT-3 reference. The generated paragraphs also stay on topic longer. Those are observations about this particular model, data and evaluation.

Validation loss on FineWeb-Edu especially rewards a model familiar with FineWeb-Edu. A checkpoint trained on a different mixture can have a higher loss there even if it is more useful on other domains. A held-out multiple-choice benchmark adds another perspective, but still asks only one kind of question. Neither comparison isolates the contribution of cleaner data, token count, initialization or optimization. Reproducing the architecture, reproducing a training recipe and reproducing one published score are three different accomplishments.

The lecture ends by looking below PyTorch at a C and CUDA implementation. The algorithm remains recognizable. A low-level implementation gives more direct control over temporary buffers, kernel launches and communication. The reason to build the readable version first is that every speedup then has a reference computation to preserve.

## Further reading

- [GPT-2 report](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) and [GPT-3 paper](https://arxiv.org/abs/2005.14165) provide the architecture and training context.
- [FlashAttention](https://arxiv.org/abs/2205.14135) explains the role of memory traffic.
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) documents the training data.
- [build-nanogpt errata](https://github.com/karpathy/build-nanogpt#errata) covers fixes to autocast, token conversion and synchronization.
- [llm.c](https://github.com/karpathy/llm.c) implements related training work in C and CUDA.
