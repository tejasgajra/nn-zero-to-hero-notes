# Reproducing GPT-2 — from checkpoint to training run

[Lecture](https://youtu.be/l8pRSuU81PU) · [Notebook](play.ipynb) · [Original source](https://github.com/karpathy/build-nanogpt/blob/6104ab1b53920f6e2159749676073ff7d815c1fa/play.ipynb) · [Course index](../README.md)

A model that prints convincing text could still have a broken training loop. A fast training loop could still be predicting the wrong token. This follow-up separates those questions. First load known weights into our own implementation. Then train a fresh model on one batch. Only after both work do we spend time on performance and a large dataset.

**Where the code lives.** The included play.ipynb is Karpathy’s exploration notebook. It inspects weights, tries small experiments and plots results. The complete implementation lives in [train_gpt2.py](https://github.com/karpathy/build-nanogpt/blob/6104ab1b53920f6e2159749676073ff7d815c1fa/train_gpt2.py). Follow the [commit history](https://github.com/karpathy/build-nanogpt/commits/master/) to see it evolve. For local exploration install torch, transformers, tiktoken, numpy and matplotlib. Put [input.txt](https://raw.githubusercontent.com/karpathy/build-nanogpt/master/input.txt) beside the notebook. Its final plot expects a separately generated log.

## Read the checkpoint as an architecture diagram · [00:03:39](https://youtu.be/l8pRSuU81PU?t=219)

Load the smallest GPT-2 with Hugging Face and inspect its state dictionary before writing any classes. Names tell you where tensors live. Shapes tell you how information moves.

```python
from transformers import GPT2LMHeadModel
reference = GPT2LMHeadModel.from_pretrained("gpt2").eval()
sd = reference.state_dict()
for key in list(sd)[:18]:
    print(key, tuple(sd[key].shape))
print(sd["transformer.wte.weight"].data_ptr() == sd["lm_head.weight"].data_ptr())
```

The token table has 50,257 rows of width 768. The position table has 1,024 rows. Plot a few columns of the position table across time. Their smooth structure came from training. The model learned useful position signals instead of receiving a fixed sinusoidal table.

Twelve blocks each contain twelve attention heads. Each head gets 64 coordinates. The token table and final language-model projection share storage. Counting both as separate matrices would add roughly 38.6 million parameters to a 124-million-parameter model. Early GPT-2 descriptions use several size conventions, so inspect the actual tensors.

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

To import pretrained parameters, match module names and filter out derived attention masks. The Hugging Face Conv1D convention stores some projection matrices in the opposite orientation from PyTorch Linear. Transpose attention’s c_attn and c_proj weights and the MLP’s c_fc and c_proj weights. A square matrix can have the correct shape even when its orientation is wrong. Copy under no-grad, then compare the two models on the same prefix.

## Generate from a known starting point · [00:33:31](https://youtu.be/l8pRSuU81PU?t=2011)

Encode a prefix with the GPT-2 tokenizer. Repeat the row to generate several independent continuations at once. Take only the last position’s probabilities, keep the largest 50 and sample within that shortlist. The sampled number indexes the shortlist, so gather the corresponding vocabulary ID before appending.

```python
import tiktoken
enc = tiktoken.get_encoding("gpt2")
device = "cuda" if torch.cuda.is_available() else "cpu"
reference.to(device)
x = torch.tensor([enc.encode("Hello, I'm a language model,")],device=device).repeat(4,1)
with torch.no_grad():
    while x.size(1) < 32:
        scores = reference(x).logits[:,-1,:]
        weights,ids = scores.softmax(-1).topk(50,dim=-1)
        chosen = ids.gather(1,torch.multinomial(weights,1))
        x = torch.cat([x,chosen],dim=1)
for row in x.tolist():
    print(enc.decode(row))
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

## Share parameters and control residual growth · [01:06:14](https://youtu.be/l8pRSuU81PU?t=3974)

Tie the readout weight to the embedding parameter by assigning the same object. Both the input lookup and output prediction now update it. A one-time value copy would drift apart after optimization. Initialize ordinary linear and embedding weights with standard deviation 0.02, biases with zero, and LayerNorm scales with one.

Each block adds two residual contributions. If independent contributions had comparable variance, adding 24 of them would increase standard deviation by roughly √24. Scale the output projections of attention and the MLP by $1/\sqrt{2L}$ at initialization for L layers. The identity path then carries information without the residual additions immediately overwhelming it.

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

## Fit a large batch into smaller memories · [02:34:09](https://youtu.be/l8pRSuU81PU?t=9249)

An update should see 524,288 tokens. At B = 64 and T = 1,024 one device processes 65,536 tokens per forward pass. One device needs eight microsteps. Eight devices need one each. With smaller microbatches, recompute the accumulation count.

$$
\text{tokens per update}=B\times T\times\text{world size}\times\text{accumulation steps}.
$$

Clear gradients once. Divide each equal-sized microbatch’s mean loss by the accumulation count before backward. Add the detached scaled losses for reporting. Clip and step once at the end. Without the division the gradient would grow with the accumulation count.

DistributedDataParallel gives each process a model replica and a distinct local device. Rank r starts r×B×T tokens into the shard and advances by world size times B×T. Otherwise all GPUs could train on identical data. Delay synchronization until the final microstep. With DDP’s no_sync context, include both forward and backward. Average reported losses across ranks, let rank zero write shared checkpoints and close the process group at the end.

## Replace Shakespeare with web documents · [03:10:21](https://youtu.be/l8pRSuU81PU?t=11421)

GPT-2 used WebText, while GPT-3 mixed several sources. The reproduction uses a sample of FineWeb-Edu. [fineweb.py](https://github.com/karpathy/build-nanogpt/blob/master/fineweb.py) tokenizes documents, inserts end-of-text boundaries and writes manageable token shards. GPT-2 IDs fit in unsigned 16-bit storage. Convert to long integers for embedding lookup. Reserve the first shard for validation and use the others for training.

A run of 19,073 updates at 524,288 tokens is approximately ten billion training tokens. Before launching one, inspect the dataset size, disk requirements and device memory. The upstream scripts use datasets, requests and tqdm in addition to the notebook packages. The following commands run the full workflow from a build-nanogpt checkout.

```bash
python fineweb.py
torchrun --standalone --nproc_per_node=8 train_gpt2.py
```

That example assumes eight suitable GPUs and a large dataset download. For a small experiment use the earlier single-batch version in the repository history. The published training script runs its training loop at top level, so copying just the class definitions is safer for notebook exploration than importing the whole training file.

## Know what the run learned · [03:23:10](https://youtu.be/l8pRSuU81PU?t=12190)

Every 250 updates the reference loop averages 20 held-out batches. The validation loss asks how much probability the model puts on unseen text. Samples from a fixed prefix reveal fluency, repetition and formatting. A third measure asks whether the model can prefer a plausible ending.

[HellaSwag](https://github.com/karpathy/build-nanogpt/blob/master/hellaswag.py) supplies one context and four endings. Concatenate the context with each option, pad the four rows and build a mask covering only completion tokens. Shift logits and labels by one, shift the mask to match the labels and compute unreduced cross-entropy. Sum only masked positions and divide by the number of completion tokens. Choose the lowest average loss. A raw sum unfairly penalizes long endings.

## Read the morning’s plots · [03:43:05](https://youtu.be/l8pRSuU81PU?t=13385)

Random choice gets 25%. The notebook marks roughly 29.4% for GPT-2 small and 33.7% for a similarly sized GPT-3 reference. It also marks 3.2924 as the GPT-2 validation-loss baseline on this evaluation. Those lines are reference points. The run’s own measurements come from the log. The lecture’s reproduction improves on the original small GPT-2 benchmark with a different corpus and training recipe. The repository also shows generations after 10B and 40B tokens. More fluent continuations can still contradict themselves or invent facts.

The notebook’s final cell expects log124M_40B/log.txt. Point it at your actual log file to plot train, val and hella records. Check whether the optional evaluation branches ran before interpreting a missing curve. The linked script skips some evaluation paths when compilation is enabled. A model trained to continue web documents still needs further training to behave like a chat assistant.

## Further reading

- [GPT-2 report](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) and [GPT-3 paper](https://arxiv.org/abs/2005.14165) provide the architecture and training context.
- [FlashAttention](https://arxiv.org/abs/2205.14135) explains the role of memory traffic.
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) documents the training data.
- [build-nanogpt errata](https://github.com/karpathy/build-nanogpt#errata) covers fixes to autocast, token conversion and synchronization.
- [llm.c](https://github.com/karpathy/llm.c) implements related training work in C and CUDA.
