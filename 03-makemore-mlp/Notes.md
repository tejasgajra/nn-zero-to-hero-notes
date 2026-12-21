# Makemore 2 — learning which characters behave alike

[Lecture](https://youtu.be/TCH_1BHY58I) · [Notebook](makemore_part2_mlp.ipynb) · [Original source](https://github.com/karpathy/nn-zero-to-hero/tree/73c3fcc741f0ec104ca850b1fb0df90e7e8d4cde/lectures/makemore) · [Course index](../README.md)

A three-letter context gives us 19,683 possible histories. A table with 27 answers for each needs 531,441 entries. Worse, seeing hundreds of examples of one history teaches the table nothing about a neighboring history. Could a model learn that swapping one vowel for another sometimes leaves the likely endings almost unchanged?

To follow along, put [names.txt](https://raw.githubusercontent.com/karpathy/makemore/master/names.txt) in your working directory. The code needs torch and matplotlib. We’ll build a small version first because two coordinates per letter let us draw the entire vocabulary on a page. Later we’ll remove that constraint and see what it was costing us.

Imagine seeing the phrase “the cat sat on the” many times, and learning something useful about “the dog sat on the” even if the exact second phrase is absent. Words can fill similar roles in a sentence. A table indexed by the full history has no built-in connection between those two rows. A model that represents cat and dog with nearby vectors can make nearby predictions. It still needs evidence to discover which words should be neighbors.

## Borrow an idea from word prediction · [00:01:48](https://youtu.be/TCH_1BHY58I?t=108)

Bengio and colleagues gave each word a small learned vector. The same vector appears everywhere that word occurs. A hidden layer combines several vectors to predict a distribution over the next word. Similar contexts can share evidence through nearby vectors and shared weights. We’ll apply the idea to characters, dispense with the optional direct input-to-output connection and use a vocabulary of 27.

### Read the diagram in the paper from bottom to top

There are three learned transformations. First, each context word retrieves a row from a matrix C. All context positions use the same C. Second, concatenate the vectors in a fixed order and mix their coordinates through a shared hidden layer. Third, produce one score per possible next word. Training adjusts the representations and the predictor together.

For an input row x made by joining the retrieved vectors, the model in the paper can be written in our row-vector convention as

$$
s=b+xW_{\rm direct}+\tanh(d+xH)U.
$$

The direct term lets each input contribute to the logits without passing through tanh. We’ll omit it initially. The nonlinear term lets evidence from multiple positions interact. One hidden unit might respond when a vowel follows a particular consonant. The network never receives a list of vowels or consonants. It discovers features only to the extent that they help predict the next character.

There is a price for sharing. A full table can assign totally unrelated distributions to any two contexts. The small neural model has fewer degrees of freedom. That restriction can be useful when we have far fewer observations than possible contexts.

A word like emma becomes five examples. The history starts at three periods, then slides through ..e, .em, emm and mma. The final label is the period. Split the list **before** expanding the windows so one record stays in one partition.

```python
import random, torch
import torch.nn.functional as F
from pathlib import Path

words = Path("names.txt").read_text().splitlines()
random.Random(42).shuffle(words)
alphabet = ".abcdefghijklmnopqrstuvwxyz"
K = 3

def dataset(names):
    X, Y = [], []
    for word in names:
        ctx = [0]*K
        for c in word + ".":
            j = alphabet.index(c)
            X.append(ctx)
            Y.append(j)
            ctx = ctx[1:] + [j]
    return torch.tensor(X), torch.tensor(Y)

a, b = int(.8*len(words)), int(.9*len(words))
Xtr, Ytr = dataset(words[:a])
Xdev, Ydev = dataset(words[a:b])
Xtest, Ytest = dataset(words[b:])
```

The training split has 182,625 decisions. Training data fits parameters, development data guides design decisions and test data estimates performance after those decisions. Repeatedly checking test loss and keeping the best version quietly turns test into another development set.

### Make one record completely visible

```python
demo_x,demo_y = dataset(["emma"])
for row,target in zip(demo_x,demo_y):
    context = "".join(alphabet[i] for i in row.tolist())
    print(row.tolist(), context, "->", alphabet[target.item()])
print(Xtr.shape,Ytr.shape)
```

You should get [0,0,0], [0,0,5], [0,5,13], [5,13,13] and [13,13,1]. The predicted IDs are 5,13,13,1,0. Notice that history moves only **after** recording the current example. Moving it before recording would place the answer in the input, giving spectacularly low training loss for a useless predictor.

The expression that slices ctx and appends a new item also allocates a new list. If we instead kept appending references to a single list and modified it in place, past examples would quietly change as we advanced the window. Print a few decoded examples whenever you change this code.

## A lookup is a linear layer in disguise · [00:12:19](https://youtu.be/TCH_1BHY58I?t=739)

Start with a 27 by 2 table C. A one-hot vector multiplied by C picks one row. PyTorch lets us write C[5] directly, or pass an entire matrix of IDs. If the IDs have shape (32,3), the result has shape (32,3,2). Repeated IDs refer to the same learned parameter row. Embeddings start random. There is no vowel label anywhere in the objective.

Try a table with predictable numbers before introducing random parameters. That makes the address arithmetic visible.

```python
demo_C = torch.arange(27*2).view(27,2).float()
lookup = demo_C[demo_x]
print(lookup.shape)
print(lookup[3])
print(F.one_hot(demo_x[3],27).float() @ demo_C)
```

For emm, entry 5 retrieves [10,11]. Both occurrences of 13 retrieve [26,27]. The one-hot calculation gives exactly the same three rows. A row can occur many times in a single minibatch. During learning, its update receives the combined influence of all those uses.

A useful way to read advanced indexing is to take the shape of the index tensor, then append whatever dimensions remain in the table after selecting one row. A scalar index gives a vector, a length-three index gives a matrix and a batch of histories gives a three-dimensional tensor.

We need six inputs to each hidden neuron. Concatenating the three slices along the feature axis works, and unbinding the middle dimension avoids hardcoding the history length. A contiguous lookup result already stores each example’s six numbers together, so a view can simply reinterpret the same storage. Strides tell PyTorch how far to jump for each index. A transpose can make a requested view impossible. Reshape is convenient when an occasional copy is acceptable.

```python
def make_model(D=2, H=100):
    g = torch.Generator().manual_seed(2147483647)
    def rand(*shape):
        return torch.randn(*shape, generator=g)
    params = [rand(27,D), rand(K*D,H), rand(H), rand(H,27), rand(27)]
    return [p.requires_grad_() for p in params]

def forward(X, params):
    C,W1,b1,W2,b2 = params
    emb = C[X]
    flat = emb.view(len(X), -1)
    h = torch.tanh(flat @ W1 + b1)
    return h @ W2 + b2

params = make_model()
print(sum(p.numel() for p in params))  # 3481
print(forward(Xtr[:32], params).shape)
```

### Why view works here

```python
left = torch.cat([lookup[:,0,:],lookup[:,1,:],lookup[:,2,:]],dim=1)
middle = torch.cat(torch.unbind(lookup,dim=1),dim=1)
right = lookup.view(len(lookup),-1)
print(left[3], middle[3], right[3])
print(lookup.stride(),right.stride())
print(lookup.data_ptr()==right.data_ptr())
```

A contiguous tensor of shape (5,3,2) has strides (6,2,1). Moving one example advances six numbers. Moving one position advances two. Moving one coordinate advances one. The flat tensor uses strides (6,1), so the row [10,11,26,27,26,27] was already in exactly the right order. The new view can point to the same storage. Concatenation had to build a result, and explicitly listing three slices tied the first version to one context length. The −1 asks PyTorch to infer the only width that preserves the number of elements.

Here is the accounting for the compact model. The parameter count includes variables the optimizer can change, and excludes every temporary result computed from them.

| Stage | Parameter dimensions | Count | Output for 32 histories |
|---|---|---:|---|
| Lookup | 27 × 2 | 54 | 32 × 3 × 2 |
| First affine map | 6 × 100 plus 100 | 700 | 32 × 100 |
| Tanh | none | 0 | 32 × 100 |
| Readout | 100 × 27 plus 27 | 2,727 | 32 × 27 |

The 27-dimensional output is necessary even though each target is a single integer. The integer tells the loss which of the 27 competing scores belongs to the observed answer.

The first matrix has separate rows for each character position. This lets the model distinguish abc from cba. Biases broadcast across examples. Tanh introduces the nonlinearity that lets hidden units respond to combinations. Without it two affine maps collapse into one. The output layer returns raw logits, one per character.

## Why use cross-entropy directly? · [00:32:49](https://youtu.be/TCH_1BHY58I?t=1969)

For one target t, the loss equals log(sum(exp(scores))) minus scores[t]. With scores [1000, 1001, 999] the naive exponentials overflow. Subtracting 1001 before exponentiation changes no probability. Cross-entropy performs a stable computation and avoids asking autograd to retain every intermediate from a hand-written expression. Give it raw logits and integer class IDs. Applying softmax beforehand would make the function treat probabilities as fresh scores.

### Derive the expression the optimizer sees

For the first five rows, we can go from logits to loss without any specialized loss function. Subtract the largest value of each row, make the weights positive, normalize and gather just one probability per example.

```python
scores = forward(demo_x,params)
shifted = scores - scores.max(1,keepdim=True).values
positive = shifted.exp()
probs = positive / positive.sum(1,keepdim=True)
chosen = probs[torch.arange(len(demo_y)),demo_y]
print(chosen)
print(-chosen.log().mean().item(), F.cross_entropy(scores,demo_y).item())
```

Pairwise indexing is doing real work. The entry at row zero uses label e, the next two use label m, and so on. Selecting all target columns for every row would give a five-by-five matrix of unrelated questions. A mean would still produce one number, so simply checking the final shape would miss the error.

Even after subtracting the maximum, a very small target probability can round down to zero. The logarithm then loses the exact finite cost. A stable implementation can instead subtract the target score directly from a log-sum-exp. For logits [1000,0] with target index 1 the right loss is approximately 1000. There is no need to represent exp(−1000) explicitly.

## First see whether it can memorize · [00:37:56](https://youtu.be/TCH_1BHY58I?t=2276)

Try only the first 32 examples. The loss should fall quickly. There is a subtle floor if two identical histories have different labels. Every first letter has the same three-period input, for instance. Even perfect memorization must distribute probability across those competing answers.

```python
def update(params, x, y, lr):
    loss = F.cross_entropy(forward(x, params), y)
    for p in params:
        p.grad = None
    loss.backward()
    with torch.no_grad():
        for p in params:
            p -= lr * p.grad
    return loss.item()

for _ in range(100):
    small_loss = update(params, Xtr[:32], Ytr[:32], .1)
print(small_loss)
```

A full pass over 182,625 rows gives an accurate direction but costs much more per step. Pick 32 random rows instead. Each gradient is noisy, yet many cheap updates make progress before a full-batch method has taken many steps.

### Why the loss can get stuck above zero on a tiny batch

Group the first 32 targets by their input triples. Suppose one triple occurs four times with labels a, a, e, i. The best possible distribution for that triple assigns one half to a and one quarter to each of e and i. Every copy must receive exactly the same prediction. We can compute this empirical lower bound for the whole batch without fitting anything.

```python
from collections import Counter,defaultdict
import math

groups = defaultdict(Counter)
for row,label in zip(Xtr[:32].tolist(),Ytr[:32].tolist()):
    groups[tuple(row)][label] += 1
floor = 0.
for ctx,histogram in groups.items():
    total = sum(histogram.values())
    floor -= sum(k*math.log(k/total) for k in histogram.values())/32
print("Best possible with this history",floor)
print("First-letter counts",groups[(0,0,0)])
```

Compare the last small_loss with this floor. A gap can mean the optimizer needs more steps or the network cannot fit all of the independent distributions. A nonzero floor is a limitation of the information given to the model. A larger hidden layer cannot tell two identical inputs apart.

With full training data there’s a second consideration. At batch size 32 the parameter update estimates the average gradient from a tiny sample. It is unlikely to be exactly the direction a full pass would give. But a full pass through 182,625 rows costs thousands of such samples. If the direction is roughly right on average, taking many noisy steps can use that time more effectively. Sampling with replacement also means that a fixed number of updates does not guarantee seeing each example exactly once.

## Find a useful step size · [00:45:40](https://youtu.be/TCH_1BHY58I?t=2740)

Sweep exponents from −3 to 0 and try ten raised to each exponent. Plot loss against the exponent. At the left little happens. In the middle loss falls. Eventually the steps can overshoot and become erratic. Pick a rate in the descending region with some room before instability. This experiment changes the weights as it goes, so restart the model afterward.

```python
import matplotlib.pyplot as plt
trial = make_model()
exponents = torch.linspace(-3, 0, 1000)
losses = []
for e in exponents.tolist():
    ix = torch.randint(len(Xtr), (32,))
    losses.append(update(trial, Xtr[ix], Ytr[ix], 10**e))
plt.plot(exponents, losses)
plt.show()
```

Read the horizontal axis carefully. At −3 we are taking steps of 0.001. At −2 that is 0.01, and at −1 it is 0.1. Equal distances on the plot multiply the rate. Adjacent losses come from different minibatches, so one unusually easy batch can make a bad rate look wonderful. Look for a sustained descent followed by a sustained increase in noise or loss. Reinitialize after the sweep because the final aggressive rates may already have spoiled the weights.

A constant rate that gets us down the steep part quickly may make the parameters bounce around a good region later. Decay is the decision to trade speed for a smaller final neighborhood. This is why the longer run uses 0.1 first and 0.01 afterward.

## Find the bottleneck · [01:00:49](https://youtu.be/TCH_1BHY58I?t=3649)

Widening the hidden layer gives the network more features, yet feeding them all through two numbers per character can still constrain it. Plot the two columns of C and annotate the points with characters. Vowels often gather together because they can serve related predictive roles. A period has a distinctive job. The axes themselves have no fixed linguistic interpretation.

Keep an actual two-dimensional model around long enough to inspect. The short run below is a visualization experiment. More steps generally give the structure time to settle.

```python
picture_model = make_model(2,200)
for step in range(10_000):
    idx = torch.randint(len(Xtr),(32,))
    update(picture_model,Xtr[idx],Ytr[idx],.1 if step < 8000 else .01)

xy = picture_model[0].detach()
plt.figure(figsize=(7,7))
plt.scatter(xy[:,0],xy[:,1],s=140,alpha=.3)
for char,(u,v) in zip(alphabet,xy.tolist()):
    plt.text(u,v,char,ha="center",va="center")
plt.axis("equal")
plt.show()
```

Pick a letter and inspect its nearest neighbors. Are they letters you could substitute while retaining plausible spellings? A learned embedding can capture predictive similarity even though the objective never directly asks for close points. The picture also hides part of the story. W1 can amplify small differences in some directions and ignore much larger differences in others. Two runs may rotate or stretch the map and still make nearly identical predictions.

A useful experiment isolates one cause at a time. Hold the embedding size at two while increasing hidden width from 100 to 200. Then hold the width fixed and increase the embedding dimension. If the first change barely helps either split, but the second helps both, that is evidence that compressing the entire context into six numbers was a bottleneck.

Try ten dimensions and 200 hidden units. This buys extra capacity at the cost of losing the easy two-dimensional picture. The following longer experiment uses the lecture’s step decay.

```python
params = make_model(D=10, H=200)
history = []
for i in range(200_000):
    ix = torch.randint(len(Xtr), (32,))
    lr = .1 if i < 100_000 else .01
    history.append(update(params, Xtr[ix], Ytr[ix], lr))

with torch.no_grad():
    for x,y in [(Xtr,Ytr), (Xdev,Ydev)]:
        print(F.cross_entropy(forward(x,params), y).item())
```

High losses on both splits suggest insufficient capacity or unfinished optimization. A widening gap with increasingly good training performance suggests overfitting. Around 2.2 validation loss is the lecture’s challenge. Change one variable at a time and record both losses. The very high initial loss is another clue. Even uniform guessing would cost only about 3.30. The next lecture investigates why our random network can start so far behind.

## Put the model in a loop · [01:13:24](https://youtu.be/TCH_1BHY58I?t=4404)

```python
with torch.no_grad():
    ctx, name = [0]*K, ""
    for _ in range(50):
        probs = forward(torch.tensor([ctx]), params).softmax(1)
        j = torch.multinomial(probs, 1).item()
        if j == 0:
            break
        name += alphabet[j]
        ctx = ctx[1:] + [j]
    print(name)
```

During training the history comes from the dataset. During sampling the model must live with its own choices. Once two different names end in the same three letters, their next distributions are identical. A larger embedding cannot recover discarded context.

### A small change from the original paper

Try a direct route from the flattened embeddings to the logits. Initialize the extra matrix to zero so the predictions initially match the existing network. Give the matrix its own trainable parameter. The direct route can learn simple preferences for letters at particular positions while the tanh path learns interactions.

```python
C,W1,b1,W2,b2 = params
direct = torch.zeros(K*C.size(1),len(alphabet),requires_grad=True)
def with_skip(x):
    flat = C[x].flatten(1)
    return forward(x,params) + flat @ direct
print(with_skip(Xtr[:8]).shape)
```

For a fair comparison train both models from matching fresh initializations, add direct to the parameters updated by SGD and evaluate on the same development data. Retrofitting an extra matrix onto an already trained solution and giving it another hundred thousand steps would confound the architectural change with extra training time.

## Further reading

- [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html) explains distributed representations and the original word model. Try its direct connection as an experiment.
- [Tensor views](https://docs.pytorch.org/docs/stable/tensor_view.html) connects reshaping, strides and memory.
- [Karpathy’s recipe for training neural networks](https://karpathy.github.io/2019/04/25/recipe/) expands on small-batch debugging and controlled experiments.
