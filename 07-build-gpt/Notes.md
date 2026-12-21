# Building GPT — how attention learns where to look

[Lecture](https://youtu.be/kCc8FmEb1nY) · [Notebook](gpt.ipynb) · [Original source](https://colab.research.google.com/drive/1JMLa53HDuA-i7ZBmqV7ZnA3c_fvtXnx-) · [Course index](../README.md)

Take a page of Shakespeare and hide everything after one character. Ask a model to predict the next character. Now move the cutoff one place to the right and ask again. We want to train on all those questions at once while keeping each answer hidden from its own question. That constraint explains the triangular matrix at the heart of GPT.

The [original Colab](https://colab.research.google.com/drive/1JMLa53HDuA-i7ZBmqV7ZnA3c_fvtXnx-) is included here. Its final cell contains a smaller complete model. The [lecture repository](https://github.com/karpathy/ng-video-lecture) has the larger script and its development history.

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

The softmax version looks needlessly elaborate until we replace the zeros with learned scores. Negative infinity becomes zero after exponentiation. A plain zero mask before softmax would still assign weight to the future.

## Give each position an address and a question · [01:00:18](https://youtu.be/kCc8FmEb1nY?t=3618)

A weighted sum alone cannot distinguish a rearrangement of the same key-value pairs. Add a learned position embedding to each token embedding. A position now identifies both a symbol and its place within the current window. The causal mask limits visibility, while position embeddings supply explicit location.

Each position projects its features into three vectors. A **query** describes what this position is looking for. A **key** describes what a candidate position offers. A **value** carries the information to transmit. Compute the dot product of each query with all keys in its own sequence. Apply the mask, normalize each row, then mix values. The weights now depend on the input.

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

## From Shakespeare to ChatGPT · [01:42:39](https://youtu.be/kCc8FmEb1nY?t=6159)

An encoder can let every token read the whole input. A decoder generating text must hide future answers. In translation, an encoder can read a French sentence in full while a decoder generates English left to right. Cross-attention gets queries from the decoder and keys and values from the encoded source. In self-attention all three come from the same stream. This GPT uses just causal decoder blocks.

Pretraining rewards likely continuations. The model can learn speaker labels, line breaks and a convincing rhythm without developing reliable plots. The same objective on broad internet text produces a general document completer. To make an assistant, the lecture describes supervised instruction examples followed by human rankings of candidate responses, a reward model trained on those preferences and policy optimization against that reward. That extra training changes which continuations the model favors. A raw pretrained model has no inherent obligation to answer a question.

## Further reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) describes the original encoder-decoder architecture.
- [Lecture script](https://github.com/karpathy/ng-video-lecture/blob/master/gpt.py) and [nanoGPT](https://github.com/karpathy/nanoGPT) show the progression to a larger implementation.
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) describes GPT-3 scaling and evaluation.
- [InstructGPT](https://arxiv.org/abs/2203.02155) explains the instruction and preference training discussed at the end.
