# Makemore 1 — a language model in a table

[Lecture](https://youtu.be/PaCmpygFfXo) · [Notebook](makemore_part1_bigrams.ipynb) · [Original source](https://github.com/karpathy/nn-zero-to-hero/tree/73c3fcc741f0ec104ca850b1fb0df90e7e8d4cde/lectures/makemore) · [Course index](../README.md)

A list of names looks like a collection of finished objects. To a language model, each name is a sequence of decisions. Start a name, choose a letter, choose the next one and eventually stop. If we can assign probabilities to those decisions we can both invent names and measure how plausible an existing name is.

### Decide what a training example is

Download [names.txt](https://raw.githubusercontent.com/karpathy/makemore/master/names.txt) into the working directory. Run the blocks in order with PyTorch and matplotlib. We’ll use exactly the same raw material twice. The first time, training will take a single counting pass. The second time, we’ll start with random weights and minimize a loss. Seeing both solutions to the same problem gives us a rare chance to know in advance what a neural network ought to learn.

Take olivia. We know that o can start a name, that l sometimes comes after o and that a can finish a name. We also know that i can follow ol, but remembering that entire prefix would require more state. We’re making a deliberate assumption. Once we know the latest character, we’ll ignore everything before it. A pair of adjacent symbols is a **bigram**. A bigram model estimates the distribution of the second member of each pair given the first.

There are two ways to think about the resulting model. As a generator, it can produce a name it never saw by stitching together familiar transitions. As a scorer, it can tell us how much probability it assigns to a proposed name. Both jobs use the same numbers.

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

### Read the table before trusting it

```python
print(len(words), min(map(len,words)), max(map(len,words)))
print(words[:8], chars)
print("Number of training decisions", len(pairs))
for a,b in [(".", "e"), ("e","m"), ("m","m"), ("m","a"), ("a",".")]:
    row = N[stoi[a]]
    print(a+b, int(row[stoi[b]]), "out of", int(row.sum()))
```

There are 228,146 decisions despite there being only 32,033 names. A name of length m contributes m letter predictions and a final decision to stop. We counted the pair m followed by m only once in emma. The other occurrence of m serves as the current letter in ma. A character can therefore play both roles in neighboring examples.

Look at a period followed by e. The denominator is the number of names because every name starts somewhere. For e followed by m the denominator changes. We need the number of times e appeared as the first member of **any** pair. Dividing every entry of the matrix by the grand total would estimate the joint frequency of pairs. Generation needs a conditional distribution given the row we have already selected.

```python
import matplotlib.pyplot as plt
fig,ax = plt.subplots(figsize=(12,12))
ax.imshow(N, cmap="Blues")
for i in range(V):
    for j in range(V):
        ink = "white" if N[i,j] > N.max()/2 else "black"
        ax.text(j,i-.16, chars[i]+chars[j], ha="center", fontsize=7, color=ink)
        ax.text(j,i+.18, str(int(N[i,j])), ha="center", fontsize=7, color=ink)
ax.set(xticks=range(V), yticks=range(V), xticklabels=list(chars),
       yticklabels=list(chars), xlabel="next", ylabel="current")
plt.show()
```

Read across a row to find possible continuations. Read down a column to find possible predecessors. The brightest entry for a followed by a period has count 6,763. The first column tells us why so many generated names end in a, n or e. The diagonal counts doubled letters. The almost empty patches are equally valuable. We need a policy for an event that never happened in training.

## Roll a weighted die · [00:24:02](https://youtu.be/PaCmpygFfXo?t=1442)

Divide every row by its own sum. Then row m answers a conditional question about the next letter given only m. A random draw uses the probabilities as weights.

Try a tiny distribution first. Suppose only three outcomes are possible and their weights are 1, 2 and 7. Divide by ten. Imagine laying intervals of lengths 0.1, 0.2 and 0.7 end to end on a ruler and dropping a uniform random point on it. The third outcome gets most of the ruler. Run the experiment many times and count which interval won.

```python
demo = torch.Generator().manual_seed(9)
weights = torch.tensor([1.,2.,7.])
draws = torch.multinomial(weights, 10000, replacement=True, generator=demo)
print(draws.bincount(minlength=3) / len(draws))
```

Replacement matters. After one draw the next draw can pick the same class again. Without replacement it would be impossible to draw ten thousand times from three categories. In the name generator we draw just once per call because the selected row determines which distribution to use next. Sampling the highest entry every time would repeat a single path and could get stuck in a cycle.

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

### Why a square matrix makes the bug easy to miss

Work with two rows of made-up counts, [1,3] and [2,6]. Both favor the second continuation three to one. The row totals are [4,8]. Dividing the first row by 4 and the second by 8 should give [.25,.75] twice.

```python
toy = torch.tensor([[1.,3.],[2.,6.]])
print(toy / toy.sum(1))
print(toy / toy.sum(1, keepdim=True))
```

The first expression returns [.25,.375] and [.5,.75]. A vector of shape (2,) lines up at the right edge, as though its shape were (1,2). So every entry in the first column got divided by four. PyTorch can broadcast two dimensions if they match or one is one, working from the right. Both programs meet that requirement. Only one answers the question we intended. A non-square toy matrix would have exposed the mistake sooner.

The loop in sample has a useful invariant. At the beginning of each iteration, i is the symbol most recently emitted, or the boundary symbol at the very beginning. After we choose a new i, the previous history is gone. This explains both how little storage the generator needs and how quickly it loses track of a plausible prefix.

## Put a price on surprise · [00:50:14](https://youtu.be/PaCmpygFfXo?t=3014)

The model assigns emma the product of the five probabilities in the table above. Products over an entire dataset become impossibly small. Logarithms convert them to sums. Negation turns maximizing likelihood into minimizing loss. Averaging gives the cost per prediction, including the decision to stop.

$$
L=-\frac1M\sum_{i=1}^{M}\log P[y_i\mid x_i].
$$

A perfect prediction costs zero. A uniform one costs ln(27), about 3.296 nats. On the original training data the unsmoothed bigram gets about 2.45. This is a useful baseline for the neural version.

An unseen pair has probability zero and infinite cost. The +1 above is **additive smoothing**. It gives every possible continuation one imaginary observation. For count c and row total r the probability becomes (c+1)/(r+27). Rare rows move toward uniform more than common rows. Increasing the pseudo-count strengthens that preference. A side effect is that even an empty name becomes possible.

### Score one name without sampling

```python
def inspect_name(word, table):
    losses = []
    for left,right in zip("."+word, word+"."):
        prob = table[stoi[left], stoi[right]]
        cost = -prob.log()
        print(f"{left}{right}  p={prob.item():.5f}  cost={cost.item():.3f}")
        losses.append(cost)
    return torch.stack(losses).mean().item()

print("emma", inspect_name("emma",P))
print("andrejq", inspect_name("andrejq",P))
```

Notice that the unlikely transitions dominate the sum. Going from probability one half to one quarter costs an extra ln(2). Going from one hundredth to one two-hundredth also costs an extra ln(2). The logarithm measures a multiplicative error on an additive scale.

The probability of a particular name includes its terminating period. Without that last factor we would be scoring every string that starts with the prefix, including all longer continuations. When you compare the two words above the returned **mean** is cost per decision. To recover a whole-name probability, exponentiate the negative **sum**. The mean is useful for comparing datasets with different numbers of decisions.

One more subtlety appears when evaluating a collection of names. Averaging the mean cost of each name gives a short name the same influence as a long name. The lecture combines all pairs first, then averages. That weights each prediction equally and is what the vectorized loss below computes.

## Learn the same table with a network · [01:02:57](https://youtu.be/PaCmpygFfXo?t=3777)

Treat each pair as an input ID and target ID. Feeding the integer 26 directly into a neuron suggests an ordering and distance between letters. A one-hot vector instead says which letter is present.

For a three-symbol vocabulary, suppose the input is symbol 1. Its one-hot row is [0,1,0]. Dot that row with the first column of W and only entry W[1,0] survives. Repeat with the other columns and the result is exactly W[1,:]. Every output neuron has one parameter per possible current symbol. There is still no way for an example starting with m to teach a row starting with e. We’ve changed the optimization procedure while keeping the information available to the model fixed. Multiplying that row by W selects one row of W. Each of the 27 outputs is a score that can be positive or negative.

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

### What one backward pass changes

Freeze everything except one row. Suppose that row occurs ten times in the dataset and the observed continuations have counts [2,3,5]. Starting with logits [0,0,0] predicts one third of each outcome. On average, the model allocates too much probability to the first two and too little to the third.

For a single example with label j the cost is $-w_j+\log\sum_k\exp(w_k)$. The first term encourages the chosen score to rise. The second prevents all scores rising together from improving the objective. Average the derivative across the ten examples and it becomes

$$
[1/3,1/3,1/3]-[0.2,0.3,0.5].
$$

Descent subtracts this vector. The last score rises and the first two fall. When the probabilities match the observed frequencies the row has no further incentive to move. In the full dataset this row contributes only its fraction of all examples. A rare starting symbol therefore gets much smaller updates than a common one.

We can actually construct a neural table with exactly the same probabilities as the smoothed count model. Use the logarithm of each positive count as the score and let softmax undo the log.

```python
equivalent = (N.float()+1).log()
print((equivalent.softmax(1)-P).abs().max().item())
print(F.cross_entropy(equivalent[x],y).item())
```

The first printed value should be close to zero. If we had used raw counts as logits, a count of 100 would have received exponentially more weight than a count of 99. Taking logs gives the intended ratio of 100 to 99.

The loop above also includes a penalty. Its derivative pulls weights toward zero at every step. That pull matters more when there are few observations pushing the other way. Taking the penalty extremely high makes the rows nearly uniform. Taking it to zero lets the model drive unobserved transitions toward negligible probability. Keep the data loss separate from the penalty when comparing validation models.

The large step size belongs to this small table and averaged objective. Each example pushes its target up relative to competing entries. In an unregularized row the best distribution matches empirical frequencies, just what counting gave us. Zero probabilities require scores tending toward negative infinity. Penalizing large weights encourages similar logits and therefore flatter probabilities. That resembles smoothing, although the two objectives give different numbers.

## What would improve the names? · [01:54:31](https://youtu.be/PaCmpygFfXo?t=6871)

A trigram remembers two letters. Map a context (i,j) to row i times V plus j, start with two periods and shift the window after each draw. There are now 729 rows, many with very little evidence. Split names 80/10/10 before counting, tune smoothing on development names, then evaluate once on test names. Compare against the bigram on exactly those splits. A lower training loss alone may just mean the table has more places to memorize.

The next lecture deals with the explosion of rows by sharing features across similar contexts.

### Try the third character yourself

Here is the count version of that experiment. Each history becomes a base-27 integer. Sliding the window means dropping the older symbol and appending the new one. We reuse the boundary symbol twice at the beginning, so the very first decision still has two inputs.

```python
import random
shuffled = words.copy()
random.Random(42).shuffle(shuffled)
a,b = int(.8*len(words)), int(.9*len(words))

def examples(names, order):
    xs,ys = [],[]
    for name in names:
        ctx = 0
        for ch in name+".":
            token = stoi[ch]
            xs.append(ctx)
            ys.append(token)
            ctx = (ctx*V + token) % (V**order)
    return torch.tensor(xs),torch.tensor(ys)

for order in (1,2):
    tx,ty = examples(shuffled[:a], order)
    vx,vy = examples(shuffled[a:b], order)
    counts = torch.bincount(tx*V+ty, minlength=V**(order+1)).view(-1,V)
    for alpha in (.01,.1,1.,10.):
        table = counts.float()+alpha
        table /= table.sum(1,keepdim=True)
        print(order,alpha,round(-table[vx,vy].log().mean().item(),4))
```

With this split, smoothing by 0.1 gives about 2.453 nats on development names for a bigram and 2.223 for a trigram. At 10 the trigram jumps to 2.364. Adding ten imaginary examples to each of 27 classes injects 270 observations per history, easily overwhelming a rare pair.

The multiplication by V leaves room for a new digit. Taking the remainder modulo $V^2$ preserves only the last two digits. Counting flattened row-column addresses lets repeated pairs accumulate without an explicit Python increment per cell. Compare the four smoothing values **within** each order. An extra character is useful only if the more specific history still leaves enough observations to estimate its continuation.

## Further reading

- [Karpathy’s makemore](https://github.com/karpathy/makemore) puts count-based and neural models in the same experimental setting.
- [Broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html) explains how dimensions line up.
- [Jurafsky and Martin, Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/) develops n-grams, smoothing and perplexity.
