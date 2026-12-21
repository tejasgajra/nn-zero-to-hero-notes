# Makemore 2 — learning which characters behave alike

[Lecture](https://youtu.be/TCH_1BHY58I) · [Notebook](makemore_part2_mlp.ipynb) · [Original source](https://github.com/karpathy/nn-zero-to-hero/tree/73c3fcc741f0ec104ca850b1fb0df90e7e8d4cde/lectures/makemore) · [Course index](../README.md)

A three-letter context gives us 19,683 possible histories. A table with 27 answers for each needs 531,441 entries. Worse, seeing hundreds of examples of one history teaches the table nothing about a neighboring history. Could a model learn that swapping one vowel for another sometimes leaves the likely endings almost unchanged?

## Borrow an idea from word prediction · [00:01:48](https://youtu.be/TCH_1BHY58I?t=108)

Bengio and colleagues gave each word a small learned vector. The same vector appears everywhere that word occurs. A hidden layer combines several vectors to predict a distribution over the next word. Similar contexts can share evidence through nearby vectors and shared weights. We’ll apply the idea to characters, dispense with the optional direct input-to-output connection and use a vocabulary of 27.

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

## A lookup is a linear layer in disguise · [00:12:19](https://youtu.be/TCH_1BHY58I?t=739)

Start with a 27 by 2 table C. A one-hot vector multiplied by C picks one row. PyTorch lets us write C[5] directly, or pass an entire matrix of IDs. If the IDs have shape (32,3), the result has shape (32,3,2). Repeated IDs refer to the same learned parameter row. Embeddings start random. There is no vowel label anywhere in the objective.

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

The first matrix has separate rows for each character position. This lets the model distinguish abc from cba. Biases broadcast across examples. Tanh introduces the nonlinearity that lets hidden units respond to combinations. Without it two affine maps collapse into one. The output layer returns raw logits, one per character.

## Why use cross-entropy directly? · [00:32:49](https://youtu.be/TCH_1BHY58I?t=1969)

For one target t, the loss equals log(sum(exp(scores))) minus scores[t]. With scores [1000, 1001, 999] the naive exponentials overflow. Subtracting 1001 before exponentiation changes no probability. Cross-entropy performs a stable computation and avoids asking autograd to retain every intermediate from a hand-written expression. Give it raw logits and integer class IDs. Applying softmax beforehand would make the function treat probabilities as fresh scores.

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

## Find the bottleneck · [01:00:49](https://youtu.be/TCH_1BHY58I?t=3649)

Widening the hidden layer gives the network more features, yet feeding them all through two numbers per character can still constrain it. Plot the two columns of C and annotate the points with characters. Vowels often gather together because they can serve related predictive roles. A period has a distinctive job. The axes themselves have no fixed linguistic interpretation.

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

## Further reading

- [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html) explains distributed representations and the original word model. Try its direct connection as an experiment.
- [Tensor views](https://docs.pytorch.org/docs/stable/tensor_view.html) connects reshaping, strides and memory.
- [Karpathy’s recipe for training neural networks](https://karpathy.github.io/2019/04/25/recipe/) expands on small-batch debugging and controlled experiments.
