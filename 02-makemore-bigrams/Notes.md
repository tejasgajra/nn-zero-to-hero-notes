# Makemore 1 — a language model in a table

[Lecture](https://youtu.be/PaCmpygFfXo) · [Notebook](makemore_part1_bigrams.ipynb) · [Original source](https://github.com/karpathy/nn-zero-to-hero/tree/73c3fcc741f0ec104ca850b1fb0df90e7e8d4cde/lectures/makemore) · [Course index](../README.md)

A list of names looks like a collection of finished objects. To a language model, each name is a sequence of decisions. Start a name, choose a letter, choose the next one and eventually stop. If we can assign probabilities to those decisions we can both invent names and measure how plausible an existing name is.

## Count what happens next · [00:03:03](https://youtu.be/PaCmpygFfXo?t=183)

Open [names.txt](https://raw.githubusercontent.com/karpathy/makemore/master/names.txt) in the notebook directory. It contains 32,033 names of length 2 through 15. The first one, emma, contributes five transitions. Write it as .emma. and slide a two-character window along it.

| Current | . | e | m | m | a |
|---|---|---|---|---|---|
| Next | e | m | m | a | . |

We can start with a dictionary keyed by pairs. Sorting its counts reveals common endings like a followed by the stop marker. A matrix is more convenient once we want a whole distribution at once. Distinct start and end symbols waste a column for predicting start and a row for continuing after end. One period can do both jobs because generation stops immediately after sampling it.

```python
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import Counter

words = Path("names.txt").read_text().splitlines()
chars = "." + "".join(sorted(set("".join(words))))
V = len(chars)
stoi = {c:i for i,c in enumerate(chars)}
pairs = [(a,b) for w in words for a,b in zip("."+w, w+".")]
print(Counter(pairs).most_common(10))
N = torch.zeros((V,V), dtype=torch.int32)
for a,b in pairs:
    N[stoi[a], stoi[b]] += 1
print(N[0].sum(), N[:,0].sum())
```

Both boundary totals should equal the number of names. A heatmap made with matplotlib’s imshow on N exposes common pairs as bright squares. Label the rows with current characters and the columns with next characters. The first row alone is a model of how names begin.

## Roll a weighted die · [00:24:02](https://youtu.be/PaCmpygFfXo?t=1442)

Divide every row by its own sum. Then row m answers a conditional question about the next letter given only m. A random draw uses the probabilities as weights. Sampling the highest entry every time would repeat a single path and could get stuck in a cycle.

```python
P = N.float() + 1
P /= P.sum(dim=1, keepdim=True)
rng = torch.Generator().manual_seed(2147483647)

def sample(table):
    i, letters = 0, []
    while True:
        i = torch.multinomial(table[i], 1, generator=rng).item()
        if i == 0:
            return "".join(letters)
        letters.append(chars[i])

print([sample(P) for _ in range(10)])
```

Keep the same generator across draws. Resetting its seed inside the loop restarts the random stream. A uniform row would produce mostly nonsense and take roughly 27 draws on average to see a period. Counts produce recognizable fragments, though the model forgets everything before the latest letter. In emma it uses precisely the same distribution for both m’s.

**The broadcasting trap.** Summing across columns with keepdim gives shape (27,1). Each divisor stretches horizontally. Dropping keepdim gives (27,), which PyTorch aligns with the last axis. The square table still divides successfully, but the denominator now depends on the column. Print P.sum(1) and look for 27 ones. In-place division reuses the float storage. Integer counts cannot hold fractional results.

## Put a price on surprise · [00:50:14](https://youtu.be/PaCmpygFfXo?t=3014)

The model assigns emma the product of the five probabilities in the table above. Products over an entire dataset become impossibly small. Logarithms convert them to sums. Negation turns maximizing likelihood into minimizing loss. Averaging gives the cost per prediction, including the decision to stop.

$$
L=-\frac1M\sum_{i=1}^{M}\log P[y_i\mid x_i].
$$

A perfect prediction costs zero. A uniform one costs ln(27), about 3.296 nats. On the original training data the unsmoothed bigram gets about 2.45. This is a useful baseline for the neural version.

An unseen pair has probability zero and infinite cost. The +1 above is **additive smoothing**. It gives every possible continuation one imaginary observation. For count c and row total r the probability becomes (c+1)/(r+27). Rare rows move toward uniform more than common rows. Increasing the pseudo-count strengthens that preference. A side effect is that even an empty name becomes possible.

## Learn the same table with a network · [01:02:57](https://youtu.be/PaCmpygFfXo?t=3777)

Treat each pair as an input ID and target ID. Feeding the integer 26 directly into a neuron suggests an ordering and distance between letters. A one-hot vector instead says which letter is present. Multiplying that row by W selects one row of W. Each of the 27 outputs is a score that can be positive or negative.

```python
x = torch.tensor([stoi[a] for a,b in pairs])
y = torch.tensor([stoi[b] for a,b in pairs])
print(-P[x,y].log().mean())
W = torch.randn(V, V, generator=rng, requires_grad=True)
features = F.one_hot(x[:5], num_classes=V).float()
scores = features @ W
counts = scores.exp()
probs = counts / counts.sum(1, keepdim=True)
print(-probs[torch.arange(5), y[:5]].log().mean())
```

Exponentiation makes every score a positive weight. Normalizing gives softmax. Adding a constant to an entire row leaves its probabilities unchanged, so the absolute score level has no meaning. For training, gather the rows directly and let cross-entropy handle log-softmax stably.

```python
for step in range(100):
    logits = W[x]
    loss = F.cross_entropy(logits, y) + .01 * W.square().mean()
    W.grad = None
    loss.backward()
    with torch.no_grad():
        W -= 50 * W.grad

with torch.no_grad():
    print(sample(W.softmax(1)))
```

The large step size belongs to this small table and averaged objective. Each example pushes its target up relative to competing entries. In an unregularized row the best distribution matches empirical frequencies, just what counting gave us. Zero probabilities require scores tending toward negative infinity. Penalizing large weights encourages similar logits and therefore flatter probabilities. That resembles smoothing, although the two objectives give different numbers.

## What would improve the names? · [01:54:31](https://youtu.be/PaCmpygFfXo?t=6871)

A trigram remembers two letters. Map a context (i,j) to row i times V plus j, start with two periods and shift the window after each draw. There are now 729 rows, many with very little evidence. Split names 80/10/10 before counting, tune smoothing on development names, then evaluate once on test names. Compare against the bigram on exactly those splits. A lower training loss alone may just mean the table has more places to memorize.

The next lecture deals with the explosion of rows by sharing features across similar contexts.

## Further reading

- [Karpathy’s makemore](https://github.com/karpathy/makemore) puts count-based and neural models in the same experimental setting.
- [Broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html) explains how dimensions line up.
- [Jurafsky and Martin, Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/) develops n-grams, smoothing and perplexity.
