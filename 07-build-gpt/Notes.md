# Building GPT — how attention learns where to look

[Lecture](https://youtu.be/kCc8FmEb1nY) · [Notebook](gpt.ipynb) · [Original source](https://colab.research.google.com/drive/1JMLa53HDuA-i7ZBmqV7ZnA3c_fvtXnx-) · [Course index](../README.md)

Take a page of Shakespeare and hide everything after one character. Ask a model to predict the next character. Now move the cutoff one place to the right and ask again. We want to train on all those questions at once while keeping each answer hidden from its own question. That constraint explains the triangular matrix at the heart of GPT.

The [original Colab](https://colab.research.google.com/drive/1JMLa53HDuA-i7ZBmqV7ZnA3c_fvtXnx-) is included here. Its final cell contains a smaller complete model. The [lecture repository](https://github.com/karpathy/ng-video-lecture) has the larger script and its development history.

### Three models, one question

Put the Shakespeare file linked below in the working directory as input.txt and run the Python blocks in sequence. PyTorch is the only dependency for the examples. We’ll build a table that only reads the current symbol, give it a way to average the past, and finally teach it which pieces of the past deserve attention. Throughout, the target stays exactly the same.

Picture the prefix “First Citizen” followed by a colon and a newline. Local spelling helps decide which letter follows C. The convention that a speech follows a speaker’s name needs a longer pattern. Keeping the same person speaking for several lines needs even more context. A giant table indexed by the last 256 characters is out of the question. Instead we’ll give each position a way to retrieve something useful from the positions it can see.

GPT stands for **generative pretrained transformer**. Generative describes sampling a continuation. Pretraining is the stage of learning from ordinary text before specializing for a task. A transformer specifies how those predictions are computed. None of those ingredients by itself implies a model that takes conversational instructions.

## Turn the play into numbers · [00:07:52](https://youtu.be/kCc8FmEb1nY?t=472)

The [Tiny Shakespeare text](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) contains about 1.1 million characters and 65 distinct symbols. Case, punctuation, spaces and line breaks all matter. A character vocabulary makes decoding transparent. Large GPT models usually use subword tokens, which we’ll build next.

```python
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

text = Path("input.txt").read_text(encoding="utf-8")
chars = sorted(set(text))
V = len(chars)
index = {c:i for i,c in enumerate(chars)}
def encode(s):
    return [index[c] for c in s]
def decode(ids):
    return "".join(chars[i] for i in ids)

data = torch.tensor(encode(text), dtype=torch.long)
cut = int(.9 * len(data))
train, val = data[:cut], data[cut:]

def batch(stream, B=16, T=32):
    starts = torch.randint(len(stream)-T, (B,))
    x = torch.stack([stream[i:i+T] for i in starts])
    y = torch.stack([stream[i+1:i+T+1] for i in starts])
    return x,y
```

If the input is “Firs”, the targets might be “irst”. Position zero sees F and predicts i. Position one sees Fi and predicts r. The last position sees Firs and predicts t. Each row gives T training predictions, including short contexts that occur when generation has only just started. Random windows can overlap. Keep validation windows inside the held-out tail.

### Unpack a batch into the questions it asks

```python
torch.manual_seed(1337)
print(len(text), V, repr(chars[:10]))
print(encode("Hi there"), decode(encode("Hi there")))
xx,yy = batch(train,B=2,T=8)
for t in range(xx.size(1)):
    prefix = decode(xx[0,:t+1].tolist())
    answer = decode([yy[0,t].item()])
    print(repr(prefix), "predicts",repr(answer))
```

The first row alone is eight supervised examples. At the first position we can see only one token. At the last position we can see the whole row. Storing the target as a shifted copy makes the data loader simple. It also creates a dangerous opportunity to cheat. The correct answer for position t is sitting right there in the input at t+1. If attention is allowed to read that location, the loss can become wonderful while generation remains useless.

Why bother teaching the short prefixes? During training we can usually supply a full block of context. At generation time we might start with a single newline. The next prediction then has to work with one token, then two and so on. The triangular pattern trains all those lengths together.

The B dimension buys parallelism. Two rows can come from unrelated scenes or even different plays. No operation should average the histories of those two characters together. T is the dimension on which the tokens are allowed to communicate.

If you wonder why a leading newline makes a convenient start token, print repr(chars[0]). Sorting this particular alphabet places the newline at index zero. There is no universal rule that token zero means start-of-text.

## Give the bigram a job again · [00:22:11](https://youtu.be/kCc8FmEb1nY?t=1331)

An embedding table with V rows and V columns can return an entire row of next-character scores for each ID. Feed in (B,T) and get (B,T,V). Cross-entropy expects classes on its second axis for a matrix. Collapse batch and time together and pair each row with the corresponding target.

```python
bigram = nn.Embedding(V,V)
x,y = batch(train)
scores = bigram(x)
loss = F.cross_entropy(scores.reshape(-1,V), y.reshape(-1))
print(loss.item())
```

Uniform loss would be ln(65), about 4.17. Random logits can start higher. Train the table with AdamW, clearing gradients before each backward pass. To sample, use only the last position’s scores, apply softmax across the vocabulary, draw one ID and append it. Early samples are noise. Training improves local combinations but the table cannot know whether it’s inside a character’s name or a speech.

Move the working loop into a script once the pieces behave. The notebook remains a useful place to test ideas on small tensors. For evaluation, average several batches from each split under no-grad and evaluation mode, then return to training mode.

### Give the table an actual training loop

We can write the generator once for any function that maps token IDs to a score vector at every position. The bigram has no need for history, but passing a whole window makes it easy to replace later.

```python
@torch.no_grad()
def generate(net, ids, steps, limit):
    net.eval()
    for _ in range(steps):
        window = ids[:,-limit:]
        logits = net(window)
        distribution = logits[:,-1,:].softmax(dim=-1)
        next_id = torch.multinomial(distribution,num_samples=1)
        ids = torch.cat((ids,next_id),dim=1)
    return ids

start = torch.zeros(1,1,dtype=torch.long)
print("before",repr(decode(generate(bigram,start,80,32)[0].tolist())))
bigram.train()
bigram_opt = torch.optim.AdamW(bigram.parameters(),lr=.01)
for i in range(1000):
    x,y = batch(train,B=32,T=8)
    logits = bigram(x)
    loss = F.cross_entropy(logits.flatten(0,1),y.flatten())
    bigram_opt.zero_grad(set_to_none=True)
    loss.backward()
    bigram_opt.step()
print("after",repr(decode(generate(bigram,start,160,32)[0].tolist())))
```

Each row of the embedding table has 65 entries. That is 4,225 adjustable scores. If you give this network two different prefixes ending in the same character, it will always offer exactly the same next-token distribution. Try a space after a speaker label and a space in the middle of a sentence. The model has only one row for space.

You may already see vowels alternating with consonants, spaces separating word-like strings and plausible punctuation. It hasn’t learned words in the ordinary sense. It has learned which adjacent character pairs are common. Before adding attention we need to separate the width of the **internal representation** from the number of characters the final classifier scores. Let C stand for the number of features inside each position. V remains the alphabet size. They happen to be the same in this simple table but they have different jobs.

## Self-attention begins as an average · [00:42:13](https://youtu.be/kCc8FmEb1nY?t=2533)

Suppose each position has a feature vector. At position t we could summarize everything seen so far by averaging vectors zero through t. A nested loop works. A matrix multiplication gives the same result for every position at once.

```python
B,T,C = 4,8,32
x = torch.randn(B,T,C)
slow = torch.stack([x[:,:t+1].mean(1) for t in range(T)], dim=1)
allowed = torch.tril(torch.ones(T,T, dtype=torch.bool))
weights = allowed.float() / allowed.sum(1,keepdim=True)
fast = weights @ x
uniform = torch.zeros(T,T).masked_fill(~allowed, float("-inf")).softmax(-1)
print(torch.allclose(slow,fast), torch.allclose(fast,uniform @ x))
```

For T = 3 the rows are [1,0,0], [½,½,0] and [⅓,⅓,⅓]. Left multiplication constructs those weighted sums. The same matrix broadcasts across independent batch elements. The diagonal is allowed because each position predicts the **following** character.

### Trace one output row with real numbers

Give the three positions a single feature each, with values 2, 8 and 5. The first output must be 2. The second should be (2+8)/2 = 5. The third should be (2+8+5)/3 = 5. The second row of the mixing matrix has two nonzero entries. Multiplying [0.5,0.5,0] into that column gives 5 without consulting the third element. If each position has 32 coordinates, the same weights apply independently to every coordinate.

```python
v = torch.tensor([[2.],[8.],[5.]])
tri = torch.tril(torch.ones(3,3))
avg = tri / tri.sum(-1,keepdim=True)
print(avg)
print((avg @ v).squeeze(-1))
```

There is a second way to make the very same matrix. Start with all-zero scores. Zero means that every candidate is equally attractive. Disallow the upper triangle by changing those entries to negative infinity. Softmax exponentiates the allowed zeros to ones and the disallowed scores to zeros. Normalizing each row divides by its number of accessible positions.

That recasts averaging as a decision problem. Instead of hardcoding equal shares, we can calculate a different score for each pair of positions. For the first time the model can decide that the name of the speaker matters more than the comma immediately before the current word.

The softmax version looks needlessly elaborate until we replace the zeros with learned scores. Negative infinity becomes zero after exponentiation. A plain zero mask before softmax would still assign weight to the future.

## Give each position an address and a question · [01:00:18](https://youtu.be/kCc8FmEb1nY?t=3618)

A weighted sum alone cannot distinguish a rearrangement of the same key-value pairs. Add a learned position embedding to each token embedding. A position now identifies both a symbol and its place within the current window. The causal mask limits visibility, while position embeddings supply explicit location.

Each position projects its features into three vectors. A **query** describes what this position is looking for. A **key** describes what a candidate position offers. A **value** carries the information to transmit. Compute the dot product of each query with all keys in its own sequence. Apply the mask, normalize each row, then mix values. The weights now depend on the input.

### Work through a single query

Imagine a head with two-dimensional keys. At the third position the query is [1,0]. Three candidate keys are [2,0], [0,3] and [1,1]. The dot products are 2, 0 and 1. The second key has the largest length but points in a direction the query ignores. Now let the values contain unrelated information, say the probability-like features the head wants to retrieve.

```python
q = torch.tensor([[1.,0.]])
k = torch.tensor([[2.,0.],[0.,3.],[1.,1.]])
values = torch.tensor([[1.,0.],[0.,1.],[.5,.5]])
affinity = q @ k.T / 2**.5
attention = affinity.softmax(-1)
print("scores",affinity)
print("shares",attention)
print("message",attention @ values)
```

The shares are about 0.576, 0.140 and 0.284. The head transmits roughly [0.718,0.282]. The key affected the destination’s decision to listen. The value determined what the destination heard. Changing the value alone leaves the attention weights unchanged. That’s a reason to learn distinct projections for the two roles.

Now do that for every query at the same time. In a single head, X has shape (B,T,C) and each learned projection maps C features to d. Transposing only the last two dimensions of the key tensor produces (B,d,T). Matrix multiplication yields (B,T,T). Row i is the receiving position. Column j is a proposed source.

```python
class OneHead(nn.Module):
    def __init__(self,width,d):
        super().__init__()
        self.query = nn.Linear(width,d,bias=False)
        self.key = nn.Linear(width,d,bias=False)
        self.value = nn.Linear(width,d,bias=False)

    def forward(self,x):
        q,k,v = self.query(x),self.key(x),self.value(x)
        scores = q @ k.transpose(-2,-1) / k.size(-1)**.5
        T = x.size(1)
        future = torch.ones(T,T,device=x.device,dtype=torch.bool).triu(1)
        shares = scores.masked_fill(future,float("-inf")).softmax(-1)
        return shares @ v, shares

one = OneHead(32,8)
messages,shares = one(x)
print(messages.shape)
print(shares[0].detach().round(decimals=2))
```

In the first row the only legal source is the token itself, so its weight is exactly one. In the remaining rows the weights are no longer equal. No one supplied labels saying where a head should attend. If a particular mixture helps predict the next token, the loss backpropagates through the value mix, the softmax and the dot products into all three projections.

### Why a head needs a scale factor

Suppose d is 64 and the dot product has standard deviation about eight. Scores that differ by eight give a softmax weight ratio of exp(8), nearly 3,000. One candidate can dominate from the beginning. Dividing by eight brings a typical difference down to around one, giving a ratio near 2.7. More candidates then get a meaningful share of the signal. This is especially useful early in training, when the choice of which candidate wins is mostly accidental.

### Pack multiple heads into one operation

If C is 32 and we want four heads of width eight, we could construct four independent OneHead modules and concatenate their outputs. A single matrix with 96 output columns holds the same three groups of four projections. Split those into Q, K and V, then reinterpret the 32 channels in each as four groups of eight. Swapping the time and head axes makes each head an independent matrix multiplication. The implementation below also saves the triangular mask as a buffer. It should move with the model but never receive an optimizer update.

```python
class Attention(nn.Module):
    def __init__(self, C, heads, limit, drop):
        super().__init__()
        assert C % heads == 0
        self.heads = heads
        self.qkv = nn.Linear(C,3*C,bias=False)
        self.proj = nn.Linear(C,C)
        self.drop = nn.Dropout(drop)
        self.register_buffer("mask", torch.ones(limit,limit).tril().bool())

    def forward(self,x):
        B,T,C = x.shape
        H, d = self.heads, C // self.heads
        q,k,v = [t.reshape(B,T,H,d).transpose(1,2)
                 for t in self.qkv(x).chunk(3,dim=-1)]
        score = (q @ k.transpose(-2,-1)) * d**-.5
        score = score.masked_fill(~self.mask[:T,:T], float("-inf"))
        mix = self.drop(score.softmax(-1)) @ v
        joined = mix.transpose(1,2).contiguous().view(B,T,C)
        return self.drop(self.proj(joined))
```

The notebook introduces one head first. This version batches all heads. Q, K and V each have shape (B,H,T,d). The score matrix is (B,H,T,T). No dot product connects separate examples. The last transpose and view concatenate heads, then a learned projection mixes their results.

Why divide by √d? If corresponding query and key coordinates have mean zero and variance one and behave independently, the dot product has variance about d. Large scores make softmax almost one-hot at initialization. Scaling keeps choices softer. Use the width of **one head**. This incorporates the video description’s correction.

## Alternate communication and computation · [01:21:59](https://youtu.be/kCc8FmEb1nY?t=4919)

Several heads let a position consult different sources simultaneously. The feedforward network then transforms the mixed result independently at each position. Its first projection expands the width fourfold, ReLU introduces nonlinearity and the second projection returns to the original width.

Deep stacks are easier to train when each block learns an addition to a running representation. The identity path gives gradients a direct route through the stack. Normalize before each branch. LayerNorm computes statistics over the features of a single token, leaving other examples and future positions out. It needs no running batch statistics. Dropout randomly removes some branch contributions during training and is disabled in evaluation.

### Why the addition is so important

Suppose a block maps x to F(x). If the best solution needs this layer to preserve a useful feature, a plain stack has to learn how to copy that feature through another nonlinear transformation. A residual block maps x to x + F(x). It can preserve the feature simply by making the corresponding component of F small. On the way backward there is always an identity contribution in addition to the gradient through F.

The two additions happen in sequence. First the token receives an attention message. Then the feedforward network sees the **updated** token, including what it just learned from its neighbors. A single linear layer here would only recombine channels. The nonlinearity between the up and down projections gives the token a way to compute features of those combinations.

### Normalize without leaking information

In the name model we normalized one feature over a batch of examples. With a token tensor, pooling across the time dimension could let the first token’s representation depend on the last one. LayerNorm instead treats each individual token as its own population of C features. The same learned scale and shift vectors are reused at every position.

```python
features = torch.tensor([[[1.,2.,3.],[10.,20.,30.]]])
center = features.mean(-1,keepdim=True)
var = features.var(-1,correction=0,keepdim=True)
normed = (features-center)*(var+1e-5).rsqrt()
print(normed)
print(nn.LayerNorm(3)(features))
```

The two normalized rows are nearly identical despite their different magnitudes. The population variance uses divisor C here. LayerNorm has no training-time dependency on other examples or saved population estimates. In the code it appears **before** attention, before the feedforward network and once at the end of the stack. The first two normalize what each branch reads while leaving the identity path intact.

```python
class Block(nn.Module):
    def __init__(self,C,heads,limit,drop):
        super().__init__()
        self.attn = nn.Sequential(nn.LayerNorm(C), Attention(C,heads,limit,drop))
        self.ff = nn.Sequential(nn.LayerNorm(C), nn.Linear(C,4*C),
                                nn.ReLU(), nn.Linear(4*C,C), nn.Dropout(drop))

    def forward(self,x):
        x = x + self.attn(x)
        return x + self.ff(x)

class GPT(nn.Module):
    def __init__(self,V,C=64,heads=4,depth=4,limit=32,drop=0.0):
        super().__init__()
        self.limit = limit
        self.token = nn.Embedding(V,C)
        self.pos = nn.Embedding(limit,C)
        self.blocks = nn.Sequential(*(Block(C,heads,limit,drop) for _ in range(depth)))
        self.readout = nn.Sequential(nn.LayerNorm(C),nn.Linear(C,V))

    def forward(self,ids):
        pos = torch.arange(ids.size(1), device=ids.device)
        x = self.token(ids) + self.pos(pos)
        return self.readout(self.blocks(x))
```

### One cheap causality experiment

Change only the last token and compare earlier positions. If the model can see tomorrow’s answer, the earlier logits can change. Run this in evaluation mode so dropout doesn’t add unrelated randomness.

```python
probe = GPT(V).eval()
original = torch.tensor([encode("Hello")])
changed = original.clone()
changed[0,-1] = index["!"]
with torch.no_grad():
    diff = (probe(original)-probe(changed)).abs()
    print("before the edit",diff[:,:-1].max().item())
    print("at the edit",diff[:,-1].max().item())
```

The earlier outputs should agree. The last output should respond to the changed input because it is predicting the character that comes **after** the edit. The mask needs to hold at every layer. A single unmasked layer could write information from the future into the residual stream for the rest of the stack to use.

## Train small, then scale · [01:37:49](https://youtu.be/kCc8FmEb1nY?t=5869)

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model = GPT(V).to(device)
opt = torch.optim.AdamW(model.parameters(),lr=1e-3)

def objective(stream):
    x,y = batch(stream)
    return F.cross_entropy(model(x.to(device)).reshape(-1,V), y.to(device).flatten())

for step in range(5000):
    if step % 500 == 0:
        model.eval()
        with torch.no_grad():
            print(step, [sum(objective(s).item() for _ in range(20))/20
                         for s in (train,val)])
        model.train()
    loss = objective(train)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

model.eval()
ids = torch.zeros((1,1), dtype=torch.long, device=device)
with torch.no_grad():
    for _ in range(500):
        logits = model(ids[:,-model.limit:])[:,-1]
        token = torch.multinomial(logits.softmax(-1),1)
        ids = torch.cat((ids,token),dim=1)
print(decode(ids[0].tolist()))
```

Crop only the conditioning window. Keep the entire generated sequence for decoding. The model can produce more characters than its context limit because old characters fall out of view. The larger lecture script uses batches of 64, context 256, width 384, six layers, six heads, dropout 0.2 and learning rate 0.0003. Increasing T makes a dense attention matrix grow quadratically. Adjust both the batch sampler and model when changing context.

### Interpret the training run

In one small-model update the network receives 16 rows of 32 IDs. The final linear map yields 16 × 32 × 65 scores. Flattening creates 512 separate classification problems. Their mean loss determines one parameter update. The evaluation helper draws fresh windows on each call. A small increase on a single evaluation can be sampling noise. Look for a persistent separation between the training and validation curves.

In generation there is no shifted target tensor. A forward pass computes scores at all positions, but we use only the final row because we already know the rest of the text. Appending the sampled token and repeating the whole computation is simple and wasteful. The old positions cannot depend on the new character under a causal mask. Implementations that cache old keys and values exploit this fact.

Dropout behaves differently in the two phases. In training, dropping entries of the attention probability matrix removes some connections at random and rescales survivors. Individual rows after dropout need not sum to one. In evaluation the full matrix is used. Turning off gradient recording saves memory, while eval switches off the randomness. They serve different purposes.

If the training loss keeps decreasing while validation stagnates, the model may be memorizing a small play corpus. Inspect samples at several points. Clearer speaker labels and blank lines often emerge before coherent sentences. Long-range meaning and stylistic imitation are different achievements.

## From Shakespeare to ChatGPT · [01:42:39](https://youtu.be/kCc8FmEb1nY?t=6159)

An encoder can let every token read the whole input. A decoder generating text must hide future answers. In translation, an encoder can read a French sentence in full while a decoder generates English left to right. Cross-attention gets queries from the decoder and keys and values from the encoded source. In self-attention all three come from the same stream. This GPT uses just causal decoder blocks.

Pretraining rewards likely continuations. The model can learn speaker labels, line breaks and a convincing rhythm without developing reliable plots. The same objective on broad internet text produces a general document completer. To make an assistant, the lecture describes supervised instruction examples followed by human rankings of candidate responses, a reward model trained on those preferences and policy optimization against that reward. That extra training changes which continuations the model favors. A raw pretrained model has no inherent obligation to answer a question.

### What changes when training an assistant?

First imagine a web page containing a question. The text that follows might be an answer, a second question, a comment or a navigation link. All are reasonable continuations under pretraining. The next-token objective has no special preference for the continuation that would satisfy the person asking.

Supervised fine-tuning changes the examples. Training conversations contain prompts and demonstrations of useful replies with recognizable role boundaries. The same next-token machinery can now learn the pattern of answering. In the preference-training pipeline discussed in the lecture, people rank several replies to the same prompt. A separate reward model learns to predict those comparisons. Optimizing the assistant against the resulting signal can favor a helpful answer over another linguistically plausible one. The lecture uses that pipeline to distinguish the base GPT model we just built from the chat product that motivated it.

## Further reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) describes the original encoder-decoder architecture.
- [Lecture script](https://github.com/karpathy/ng-video-lecture/blob/master/gpt.py) and [nanoGPT](https://github.com/karpathy/nanoGPT) show the progression to a larger implementation.
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) describes GPT-3 scaling and evaluation.
- [InstructGPT](https://arxiv.org/abs/2203.02155) explains the instruction and preference training discussed at the end.
