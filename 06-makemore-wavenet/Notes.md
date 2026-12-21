# Makemore 5 — building a WaveNet-style hierarchy

[Lecture](https://youtu.be/t3YJ5hKiMQ0) · [Notebook](makemore_part5_cnn1.ipynb) · [Original source](https://github.com/karpathy/nn-zero-to-hero/tree/73c3fcc741f0ec104ca850b1fb0df90e7e8d4cde/lectures/makemore) · [Course index](../README.md)

A three-letter window cannot tell us whether an ending belongs to a short name or the tail of a much longer one. We could give the model eight characters and concatenate all eight embeddings. Or we could first learn features of pairs, then features of groups of four, then combine those into a representation of the whole history. This second route is the experiment.

### Set up the experiment

Put [names.txt](https://raw.githubusercontent.com/karpathy/makemore/master/names.txt) beside your notebook. Run the code blocks in order with PyTorch and matplotlib. ID zero pads the beginning of a name and marks the decision to stop. Every letter supplies one training example and the stop decision supplies one more.

```python
from pathlib import Path
import random
import torch
from torch.nn import functional as F
import matplotlib.pyplot as plt

torch.manual_seed(42)
words = Path("names.txt").read_text().splitlines()
random.Random(42).shuffle(words)
alphabet = ".abcdefghijklmnopqrstuvwxyz"
K = 8

def windows(names):
    X,Y = [],[]
    for word in names:
        ctx = [0]*K
        for char in word+".":
            target = alphabet.index(char)
            X.append(ctx)
            Y.append(target)
            ctx = ctx[1:]+[target]
    return torch.tensor(X),torch.tensor(Y)

a,b = int(.8*len(words)),int(.9*len(words))
Xtr,Ytr = windows(words[:a])
Xdev,Ydev = windows(words[a:b])

def batch():
    ix = torch.randint(len(Xtr),(32,))
    return Xtr[ix],Ytr[ix]

Xb,Yb = batch()
print(Xb.shape,Yb.shape)
```

## Make comparisons cheap · [00:01:40](https://youtu.be/t3YJ5hKiMQ0?t=100)

Let’s begin with the flat baseline and keep it available for a direct comparison. Look up embeddings, flatten them, apply a linear layer, normalize, use tanh and project to 27 logits. A training run now lasts long enough that watching individual minibatch losses is unhelpful. Average successive groups of 1,000 log losses. The step-size drop halfway through training should become much easier to see.

```python
from torch import nn

def flat_model(width=300):
    return nn.Sequential(
        nn.Embedding(27,10), nn.Flatten(),
        nn.Linear(K*10,width,bias=False), nn.BatchNorm1d(width),
        nn.Tanh(), nn.Linear(width,27)
    )

def train(model, steps, seed=42):
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(),lr=.1)
    model.train()
    history = []
    for i in range(steps):
        if i == steps//2:
            opt.param_groups[0]["lr"] = .01
        idx = torch.randint(len(Xtr),(32,),generator=gen)
        loss = F.cross_entropy(model(Xtr[idx]),Ytr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        history.append(loss.detach().log10().item())
    return history

@torch.no_grad()
def evaluate(model,x,y):
    model.eval()
    cost = 0.
    for xb,yb in zip(x.split(2048),y.split(2048)):
        cost += F.cross_entropy(model(xb),yb,reduction="sum").item()
    return cost/len(x)

baseline = flat_model()
with torch.no_grad():
    baseline[-1].weight.mul_(.1)
lossi = train(baseline,steps=2000)
print("short run",evaluate(baseline,Xdev,Ydev))
```

The short baseline run exercises the whole path. For the lecture-length comparison use 200,000 steps in both calls to train. A fixed minibatch generator gives the same sequence of histories to both models even though their initializations consume different numbers of random draws. In evaluate, the final chunk is usually smaller. Summing costs and dividing once by the number of targets gives it its proper weight.

```python
# lossi holds log10(loss) once per update
curve = torch.tensor(lossi)
usable = len(curve) // 1000 * 1000
plt.plot(curve[:usable].view(-1,1000).mean(1))
```

An experiment needs a fixed split, an initialization seed, a parameter count, a learning-rate schedule and both training and validation losses. Keep a short log of these alongside the changes. First increase block_size to eight and **rebuild the dataset**. A variable reassignment cannot change windows created by an earlier notebook cell. Print the first few decoded examples to see the padding shift.

### What did eight letters buy us?

```python
for ctx,answer in zip(Xtr[:16],Ytr[:16]):
    print("".join(alphabet[i] for i in ctx.tolist()),"->",alphabet[answer])
```

Look at the early rows of a name. At the first decision nearly the whole context is padding. Increasing the window cannot help the model guess the first letter. At the fourth letter, even a window of length three holds the whole available prefix, although an extra boundary symbol in a longer window can signal that the prefix began there. The extra information matters most for longer histories. An improvement in average loss can hide very different improvements by position.

The price in a flat model is easy to calculate. With ten numbers per character and 300 hidden units, going from three letters to eight adds 50 inputs to each neuron. That is 15,000 more first-layer weights. The same pair of letters shifted one place to the right now connects to a different set of weights. The network has to learn for itself that a useful pattern at position two might still be useful at position four.

## Give every layer the same interface · [00:09:16](https://youtu.be/t3YJ5hKiMQ0?t=556)

The homemade Sequential container calls each layer in sequence and gathers the parameters each exposes. Embedding owns a lookup table. Flatten changes shape and owns no parameters. Linear applies its weight to the final axis. BatchNorm owns trainable scales and offsets plus running statistics. A Tanh can store the output for inspection without having weights.

This separation makes an architecture a list of operations. A missing parameter in a hand-written parameters method silently stops learning. PyTorch’s Module handles registration when you assign a parameter or submodule as an attribute. Use Sequential or ModuleList for nested modules. A plain Python list does not register its contents. Running statistics belong in buffers so they follow the module between devices and survive saving.

### See what the container actually does

The following plain Python version can forward a batch through the baseline. It collects the very same layer objects, so its weights are shared with the baseline. There’s no training algorithm hidden inside the container.

```python
class Chain:
    def __init__(self,layers):
        self.layers = list(layers)
    def __call__(self,x):
        for layer in self.layers:
            x = layer(x)
            print(type(layer).__name__,tuple(x.shape))
        return x
    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

chain = Chain(baseline)
print(sum(p.numel() for p in chain.parameters()))
scores = chain(Xb)
```

The trace goes from (32,8) to (32,8,10), then (32,80), (32,300) and eventually (32,27). Flatten is where time disappears. That is exactly the step we want to replace. In the custom class it would be easy to forget to propagate evaluation mode or to accidentally keep a stale list of parameters after replacing a layer. The standard container takes care of this bookkeeping.

## Give neighboring characters a shared operation · [00:17:11](https://youtu.be/t3YJ5hKiMQ0?t=1031)

WaveNet predicts the next audio sample using only the past. Near the bottom of its hierarchy it recognizes short patterns. Higher levels combine information across longer intervals. Our version predicts the next letter and builds a binary tree over the previous eight letters.

Imagine the history abcdefgh. The first stage combines ab, cd, ef and gh using **the same weights**. The next combines ab with cd and ef with gh. The root sees both four-character summaries. Order matters within every pair because the two inputs occupy separate columns in the concatenation.

| Stage | Input after grouping | Output after projection |
|---|---|---|
| Embedding | B × 8 IDs | B × 8 × 24 |
| Pairs | B × 4 × 48 | B × 4 × 128 |
| Groups of four | B × 2 × 256 | B × 2 × 128 |
| Whole history | B × 1 × 256 | B × 1 × 128 |
| Readout | B × 128 | B × 27 |

A matrix multiplication on a tensor of shape (B,4,48) with a matrix of shape (48,128) produces (B,4,128). The leading axes count independent applications. We get weight sharing across positions without an explicit loop.

### Try grouping numbers before grouping embeddings

```python
toy = torch.arange(16).view(1,8,2)
print(toy)
print(toy.view(1,4,4))
print(toy.view(1,4,4).stride())
```

The first character has coordinates [0,1] and the second has [2,3]. Their joined vector must be [0,1,2,3]. Viewing the tensor as (1,4,4) achieves this without any arithmetic. If you transpose the position and channel axes first, a reshape may still produce the correct dimensions with entirely different contents. A tensor of consecutive integers makes that mistake obvious.

After joining, one output feature takes a weighted sum of four numbers in this toy example. The first two coefficients act on the left character and the last two on the right character. Apply the same four coefficients to every pair. This is what it means for a feature detector to move across a sequence.

If we repeated only the view operations and never inserted a learned transformation, the final result would just be the original flat vector. The linear maps let each pair compress its input into new features. The nonlinearities let a higher stage respond to a combination of lower-level patterns. The effective receptive field, meaning the input region that can influence a unit, doubles from two to four to eight.

## Implement the tree · [00:21:36](https://youtu.be/t3YJ5hKiMQ0?t=1296)

The notebook calls the grouping layer FlattenConsecutive. This version uses PyTorch modules and keeps the time dimension until the very end. The reshape combines neighboring vectors. It never interleaves different examples.

```python
import torch
from torch import nn

class PairBlock(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.proj = nn.Linear(2*channels, width, bias=False)
        self.norm = nn.BatchNorm1d(width)

    def forward(self, x):
        B,T,C = x.shape
        assert T % 2 == 0
        z = self.proj(x.reshape(B,T//2,2*C))
        z = self.norm(z.transpose(1,2)).transpose(1,2)
        return z.tanh()

model = nn.Sequential(
    nn.Embedding(27,24),
    PairBlock(24,128),
    PairBlock(128,128),
    PairBlock(128,128),
    nn.Flatten(1),
    nn.Linear(128,27),
)
with torch.no_grad():
    model[-1].weight.mul_(.1)
print(sum(p.numel() for p in model.parameters()))  # 76579
print(model(torch.zeros(32,8,dtype=torch.long)).shape)
```

The original layer squeezes the time axis when its length reaches one. Always name the dimension when squeezing if the batch might also have length one. Accidentally dropping the batch dimension during generation can make a network work during training and fail on a single name.

### Where do the 76,579 parameters come from?

The lookup uses 27 × 24 = 648. The first projection uses 48 × 128 = 6,144. Each of the two later projections uses 256 × 128 = 32,768. Each normalization owns a gain and an offset per channel, giving 768 trainable numbers overall. The final projection uses 128 × 27 plus 27 biases. The four pair locations do **not** require four copies of the first projection.

It is worth tracing a real batch once. The shape of the input to the final linear layer is the same as it would be in an ordinary MLP. Only the computation that produced that representation has changed.

```python
model.eval()
with torch.no_grad():
    features = Xb
    for layer in model:
        features = layer(features)
        print(type(layer).__name__,tuple(features.shape))
```

The earlier zero-input call demonstrated a shape, but it also updated BatchNorm because new modules start in training mode. Reset its running buffers before the actual run. Inspection can change the very experiment we’re trying to understand.

## The normalization bug that still trains · [00:38:50](https://youtu.be/t3YJ5hKiMQ0?t=2330)

In the flat MLP a tensor has shape (B,C), so averaging dimension zero produces one statistic per feature. After grouping we have (B,T,C). Averaging dimension zero now produces a different mean and variance at every position. Broadcasting makes this legal. It silently breaks the intended sharing across time.

For the custom channels-last layer, reduce over (0,1) for three-dimensional inputs and over 0 for a matrix. Keep the dimensions during subtraction and store one running statistic per channel. PyTorch BatchNorm1d expects (B,C,T), hence the transposes above. It also uses a different training variance convention from the notebook’s custom layer. Expect modest numerical differences.

At evaluation call model.eval() before estimating losses or drawing a name. Otherwise a generated sample can depend on other examples or run into a one-value variance estimate. After validation call model.train() before resuming updates.

### Reproduce the silent bug with one feature

Take a batch of two examples with two positions each. The first position contains small values and the second contains large values.

```python
z = torch.tensor([[[1.],[101.]], [[3.],[103.]]])
for axes in ((0,), (0,1)):
    mean = z.mean(axes,keepdim=True)
    var = z.var(axes,keepdim=True,correction=0)
    normalized = (z-mean)/(var+1e-5).sqrt()
    print("means",mean.flatten().tolist())
    print(normalized.squeeze(-1))
```

With only the batch axis reduced, the means are 2 and 102. The normalized rows are both-small and both-large, approximately [−1,−1] and [1,1]. We erased the distinction between the positions. Reducing both batch and time gives a single mean of 52. Each example now has a negative first value and a positive second value. The two operations produce exactly the same output shape.

At the bottom of the real tree we have 32 × 4 values for every feature. Pooling all 128 gives one estimate shared across the four places the filter ran. Farther up, the estimate uses 64 and then 32 values. They need not be independent, but we no longer fit four separate sets of statistics for a shared detector.

## Read the experiment log · [00:45:21](https://youtu.be/t3YJ5hKiMQ0?t=2721)

These are the notebook’s recorded runs. The comparisons are more useful than any single score.

| Change | Train | Validation |
|---|---:|---:|
| Three-character baseline | 2.058 | 2.105 |
| Flat eight-character history | 1.918 | 2.027 |
| Hierarchy at similar parameter count | 1.941 | 2.029 |
| Shared normalization statistics | 1.912 | 2.022 |
| Wider hierarchy with 24-dimensional embeddings | 1.769 | 1.993 |

The larger context delivered the first clear improvement. The tree alone barely moved validation loss. Scaling capacity helped, though training improved much more than validation. To isolate the effect of the hierarchy, compare against an equally large flat model and repeat across seeds.

### Complete the training and generation path

```python
for layer in model.modules():
    if isinstance(layer,nn.BatchNorm1d):
        layer.reset_running_stats()
history = train(model,steps=2000)
print("short run",evaluate(model,Xtr,Ytr),evaluate(model,Xdev,Ydev))

@torch.no_grad()
def sample(model,limit=40):
    model.eval()
    context = [0]*K
    result = []
    for _ in range(limit):
        logits = model(torch.tensor([context]))
        token = torch.multinomial(logits.softmax(1),1).item()
        if token == 0:
            break
        result.append(alphabet[token])
        context = context[1:] + [token]
    return "".join(result)

print([sample(model) for _ in range(12)])
```

Notice the input to the model is a list containing one history. Removing the outer list turns (1,8) into (8,), so the embedding loses its batch axis. This is one reason to run the single-name generation path early. Batch size one exposes assumptions that a large training batch can hide.

The reference losses above are long runs with the notebook’s custom layers. These abbreviated runs are for comparing mechanics. A fair numerical reproduction also needs the same initialization, variance convention, step count and learning-rate schedule. Write them down before deciding that the tree helped or hurt.

## Why convolutions come next · [00:47:44](https://youtu.be/t3YJ5hKiMQ0?t=2864)

Now slide the history by one character and predict again. Computing a separate tree for every output repeats work across overlapping windows. A causal convolution applies the same local map at each time without looking ahead. With kernel width two and dilations 1, 2 and 4, a final output can depend on all eight positions. The first layer combines adjacent letters. The second reads two first-layer summaries separated by two positions. The third reaches back four.

The notebook computes a single root per history by grouping disjoint pairs. A dilated convolution can produce all aligned roots in parallel while reusing intermediate features. Left padding keeps outputs aligned without leaking future samples. The original audio architecture also uses gated activations, residual paths and skip connections. The name model isolates the hierarchical idea.

When developing a new layer, try it on a tiny tensor of consecutive integers, inspect the groups and print each intermediate shape. Once the experiment works, move reusable layers into source files and keep the notebook for inspecting the data and comparing runs.

### Turn a pair projection into a real convolution

Take one first-layer projection and split its weight into an older half and a newer half. The exact same coefficients can be arranged as a one-dimensional filter of width two. PyTorch expects the filter shape (output channels, input channels, kernel width). The projected pair used a coefficient order of (output channels, left-or-right, input channels).

```python
first = model[1].proj
embedding = model[0](Xb)
B,T,C = embedding.shape
kernel = first.weight.view(first.out_features,2,C).transpose(1,2)
pair_result = first(embedding.reshape(B,T//2,2*C))
strided = F.conv1d(embedding.transpose(1,2),kernel,stride=2).transpose(1,2)
print("disjoint pairs",pair_result.shape,strided.shape)
print((pair_result-strided).abs().max().item())

padded = F.pad(embedding.transpose(1,2),(1,0))
sliding = F.conv1d(padded,kernel,stride=1).transpose(1,2)
print("one output per position",sliding.shape)
print((sliding[:,1::2]-pair_result).abs().max().item())
```

Stride two reproduces the disjoint pairs. Stride one computes an extra result between every two of them. With left padding the result at time t uses only t−1 and t. At the second layer use stride one and dilation two. The result at t now reads first-layer outputs t−2 and t, representing positions [t−3,t−2] and [t−1,t]. At dilation four the same reasoning gives an eight-character window.

This also explains a distinction that often gets lost in a drawing. Stride changes how far we advance **between outputs**. Dilation changes how far apart we sample **within one output**. If you train on every time position simultaneously, operations that mix statistics across future positions need careful treatment as well. The single-root name model only receives past characters. A full sequence model must preserve that guarantee for every prediction it emits.

## Further reading

- [WaveNet](https://arxiv.org/abs/1609.03499) illustrates the expanding receptive field and the full audio architecture.
- [PyTorch Conv1d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv1d.html) documents channels, dilation, stride and padding.
- [PyTorch Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html) explains parameters, buffers and train/eval behavior.
