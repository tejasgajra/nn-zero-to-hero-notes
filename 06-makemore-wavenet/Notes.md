# Makemore 5 — building a WaveNet-style hierarchy

[Lecture](https://youtu.be/t3YJ5hKiMQ0) · [Notebook](makemore_part5_cnn1.ipynb) · [Original source](https://github.com/karpathy/nn-zero-to-hero/tree/73c3fcc741f0ec104ca850b1fb0df90e7e8d4cde/lectures/makemore) · [Course index](../README.md)

A three-letter window cannot tell us whether an ending belongs to a short name or the tail of a much longer one. We could give the model eight characters and concatenate all eight embeddings. Or we could first learn features of pairs, then features of groups of four, then combine those into a representation of the whole history. This second route is the experiment.

## Make comparisons cheap · [00:01:40](https://youtu.be/t3YJ5hKiMQ0?t=100)

The starting network is familiar. Look up embeddings, flatten them, apply a linear layer, normalize, use tanh and project to 27 logits. A training run now lasts long enough that watching individual minibatch losses is unhelpful. Average successive groups of 1,000 log losses. The step-size drop halfway through training should become much easier to see.

```python
# lossi holds log10(loss) once per update
curve = torch.tensor(lossi)
usable = len(curve) // 1000 * 1000
plt.plot(curve[:usable].view(-1,1000).mean(1))
```

An experiment needs a fixed split, an initialization seed, a parameter count, a learning-rate schedule and both training and validation losses. Keep a short log of these alongside the changes. First increase block_size to eight and **rebuild the dataset**. A variable reassignment cannot change windows created by an earlier notebook cell. Print the first few decoded examples to see the padding shift.

## Give every layer the same interface · [00:09:16](https://youtu.be/t3YJ5hKiMQ0?t=556)

The homemade Sequential container calls each layer in sequence and gathers the parameters each exposes. Embedding owns a lookup table. Flatten changes shape and owns no parameters. Linear applies its weight to the final axis. BatchNorm owns trainable scales and offsets plus running statistics. A Tanh can store the output for inspection without having weights.

This separation makes an architecture a list of operations. A missing parameter in a hand-written parameters method silently stops learning. PyTorch’s Module handles registration when you assign a parameter or submodule as an attribute. Use Sequential or ModuleList for nested modules. A plain Python list does not register its contents. Running statistics belong in buffers so they follow the module between devices and survive saving.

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

## The normalization bug that still trains · [00:38:50](https://youtu.be/t3YJ5hKiMQ0?t=2330)

In the flat MLP a tensor has shape (B,C), so averaging dimension zero produces one statistic per feature. After grouping we have (B,T,C). Averaging dimension zero now produces a different mean and variance at every position. Broadcasting makes this legal. It silently breaks the intended sharing across time.

For the custom channels-last layer, reduce over (0,1) for three-dimensional inputs and over 0 for a matrix. Keep the dimensions during subtraction and store one running statistic per channel. PyTorch BatchNorm1d expects (B,C,T), hence the transposes above. It also uses a different training variance convention from the notebook’s custom layer. Expect modest numerical differences.

At evaluation call model.eval() before estimating losses or drawing a name. Otherwise a generated sample can depend on other examples or run into a one-value variance estimate. After validation call model.train() before resuming updates.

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

## Why convolutions come next · [00:47:44](https://youtu.be/t3YJ5hKiMQ0?t=2864)

Now slide the history by one character and predict again. Computing a separate tree for every output repeats work across overlapping windows. A causal convolution applies the same local map at each time without looking ahead. With kernel width two and dilations 1, 2 and 4, a final output can depend on all eight positions. The first layer combines adjacent letters. The second reads two first-layer summaries separated by two positions. The third reaches back four.

The notebook computes a single root per history by grouping disjoint pairs. A dilated convolution can produce all aligned roots in parallel while reusing intermediate features. Left padding keeps outputs aligned without leaking future samples. The original audio architecture also uses gated activations, residual paths and skip connections. The name model isolates the hierarchical idea.

When developing a new layer, try it on a tiny tensor of consecutive integers, inspect the groups and print each intermediate shape. Once the experiment works, move reusable layers into source files and keep the notebook for inspecting the data and comparing runs.

## Further reading

- [WaveNet](https://arxiv.org/abs/1609.03499) illustrates the expanding receptive field and the full audio architecture.
- [PyTorch Conv1d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv1d.html) documents channels, dilation, stride and padding.
- [PyTorch Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html) explains parameters, buffers and train/eval behavior.
