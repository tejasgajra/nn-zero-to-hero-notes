# Makemore 4 — backpropagation by hand

[Lecture](https://youtu.be/q8SA3rM6ckI) · [Notebook](makemore_part4_backprop.ipynb) · [Original source](https://github.com/karpathy/nn-zero-to-hero/tree/73c3fcc741f0ec104ca850b1fb0df90e7e8d4cde/lectures/makemore) · [Course index](../README.md)

The name emma gives us a surprisingly good puzzle. After reading emm, the network should predict a. How should it change the embedding for m? The letter occurred twice, in two different positions. The same embedding might also have been used in a dozen other examples. And BatchNorm means the examples affect each other. We can account for every one of those paths by following the computation backward.

Put [names.txt](https://raw.githubusercontent.com/karpathy/makemore/master/names.txt) in the working directory and run the Python blocks in order. The only package you need is PyTorch. We’ll build the full backward pass once and then reduce it to a handful of operations that are practical to train with.

## 1 · What exactly goes backward?

Before automatic differentiation became routine, adding a layer often meant writing its backward pass too. That exercise teaches you to predict failures. A saturated tanh can transmit almost no signal. A parameter can have a perfectly valid gradient of zero because the very next operation removes its effect. Autograd faithfully differentiates both programs. You have to decide whether either was the program you meant to write.

Write `dx` for the tensor whose entry i is the partial derivative of the final scalar loss L with respect to entry i of x. It has **exactly x’s shape**. If dx is +3, nudging that entry up by 0.001 changes L by roughly +0.003 for a sufficiently local linear approximation. SGD therefore moves against dx.

For y = f(x), imagine flattening both tensors. The Jacobian J has one row per output and one column per input. The chain rule gives

$$
dx_i = \sum_j dy_j\frac{\partial y_j}{\partial x_i},
\qquad dx=J^Tdy.
$$

We only need the product. For a million-element square operation we can compute it elementwise as `2*x*dy`, avoiding a trillion-entry matrix. Start with dL/dL = 1 and visit operations in reverse order. When an input feeds two branches, wait for both contributions and **add** them. For x² + x these are 2x and 1. The same rule will account for a character appearing twice.

| Forward | Reverse, given upstream g |
|---|---|
| y = a + b, same shape | both receive g |
| y = a − b | a receives g and b receives −g |
| y = a × b elementwise | a receives g × b and b receives g × a |
| y = x raised to k | x receives g × k × x raised to k−1 |
| sum over an axis | copy g along that axis |
| mean over m entries | copy g divided by m |
| broadcast a singleton dimension | sum over all the copies |
| gather rows by integer indices | scatter and add into the original rows |
| change shape | restore the original shape |

Try broadcasting by hand. Adding a length-two bias to three rows uses its first coordinate three times. If the three upstream rows are (1,2), (3,4), (5,6), the bias receives (9,12). A mean would introduce an extra factor of three. The loss already averages the examples.

## 2 · Turn names into predictions · [00:07:26](https://youtu.be/q8SA3rM6ckI?t=446)

A period plays two roles. It pads an empty history and marks the end of a name. Give it ID 0. Each name of length m contributes m+1 examples, including the decision to stop.

| history | target |
|---|---|
| ... | e |
| ..e | m |
| .em | m |
| emm | a |
| mma | . |

Split whole names before making windows so the end of a training name cannot become a validation example from that same record. Shuffling with Python and drawing minibatches with PyTorch use separate random generators.

```python
from pathlib import Path
import random
import torch
import torch.nn.functional as F

torch.set_num_threads(1)  # small CPU matrices
root = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
words = (root / "names.txt").read_text().splitlines()
alphabet = "." + "".join(sorted(set("".join(words))))
stoi = {ch: i for i, ch in enumerate(alphabet)}
V, B, D = len(alphabet), 3, 10
N, eps, seed = 32, 1e-5, 2147483647
print(len(words), max(map(len, words)), words[:8], alphabet)

def dataset(names):
    xs, ys = [], []
    for name in names:
        history = [0] * B
        for ch in name + ".":
            token = stoi[ch]
            xs.append(history)
            ys.append(token)
            history = history[1:] + [token]
    return torch.tensor(xs), torch.tensor(ys)

random.Random(42).shuffle(words)
a, b = int(.8 * len(words)), int(.9 * len(words))
train, dev, test = map(dataset, (words[:a], words[a:b], words[b:]))
print([tuple(x.shape) for x, y in (train, dev, test)])

def batch(rng):
    x, y = train
    ids = torch.randint(len(y), (N,), generator=rng)
    return x[ids], y[ids]
```

The reassignment of history matters. Mutating a single list already appended to xs would silently rewrite earlier examples. The familiar dataset has 32,033 names, longest length 15, and 27 symbols. A uniform predictor pays ln(27) ≈ 3.296 nats per character. Natural logs give nats. Exponentiating mean loss gives perplexity.

### Set up the small network

A lookup table C gives each symbol ten learned numbers. Concatenating three vectors preserves order. The first ten rows of W1 act on the oldest character and the last ten on the newest. A hidden unit sees all thirty inputs. BatchNorm normalizes each unit across examples, then learns a scale and offset per unit. Tanh bounds its output. The last affine map returns unrestricted scores called logits.

```python
def initialize(width, dtype):
    rng = torch.Generator().manual_seed(seed)
    def normal(*shape):
        return torch.randn(*shape, generator=rng, dtype=dtype)
    p = dict(
        C=normal(V, D),
        W1=normal(B*D, width) * ((5/3) / (B*D)**0.5),
        b1=.1 * normal(width),
        W2=.1 * normal(width, V),
        b2=.1 * normal(V),
        gain=1 + .1 * normal(1, width),
        bias=.1 * normal(1, width),
    )
    print("parameters", sum(t.numel() for t in p.values()))
    return p, rng

p, rng = initialize(64, torch.float64)
C, W1, b1, W2, b2, gain, bias = p.values()
X, Y = batch(rng)
n = len(Y)
rows = torch.arange(n)
```

The inverse square root of fan-in compensates for summing 30 random terms. The factor 5/3 is a conventional gain for tanh. Small output weights limit initial confidence. For debugging, randomly perturb even the offsets and normalization scale. A missing multiplication by gain is invisible when gain is exactly one. Zero output weights would block the entire first-layer gradient on the first step. We keep b1 to see what becomes of it.

| Tensor | First minibatch | Meaning of a row |
|---|---|---|
| X, Y | 32×3, 32 | history and target ID |
| C | 27×10 | embedding of one symbol |
| emb, flat | 32×3×10, 32×30 | one history before and after concatenation |
| W1, b1 | 30×64, 64 | input weights, shared offset |
| z, centered, raw, pre, h | 32×64 | successive hidden representations |
| mu, var, inv, gain, bias | 1×64 | one statistic or parameter per feature |
| W2, b2 | 64×27, 27 | output weights, shared offset |
| logits, probs | 32×27 | one score or probability per symbol |
| peak, total, reciprocal | 32×1 | one scalar per example |

In the notebook, flat is embcat, z is hprebn, centered is bndiff, inv is bnvar_inv, raw is bnraw and pre is hpreact. Keep the two reductions straight. Softmax works horizontally **across classes**. BatchNorm works vertically **across examples**. Keeping a reduced dimension of size one documents which way a value should broadcast.

## 3 · Exercise 1 — expose the whole graph · [00:13:01](https://youtu.be/q8SA3rM6ckI?t=781)

```python
emb = C[X]
flat = emb.reshape(n, -1)
z = flat @ W1 + b1
mu = z.sum(0, keepdim=True) / n
centered = z - mu
squared = centered.square()
var = squared.sum(0, keepdim=True) / (n-1)
inv = (var + eps).pow(-0.5)
raw = centered * inv
pre = gain * raw + bias
h = pre.tanh()
logits = h @ W2 + b2

peak, winner = logits.max(dim=1, keepdim=True)
shifted = logits - peak
counts = shifted.exp()
total = counts.sum(1, keepdim=True)
reciprocal = total.pow(-1)
probs = counts * reciprocal
logp = probs.log()
chosen = logp[rows, Y]
loss = -chosen.mean()
print("initial loss", loss.item())
```

Why subtract the largest score? For [1000, 1001, 999], exponentiation overflows even in double precision. Subtract 1001 and the scores become [−1, 0, −2]. The probabilities are unchanged because every exponential was multiplied by the same positive constant, which cancels in the ratio. Now the largest exponential is 1 and the denominator lies between 1 and V. A very negative shifted score can still underflow to zero. Taking its logarithm is unsafe. The expanded graph is a microscope for this batch. Use fused cross-entropy for training.

`logp[rows, Y]` pairs the two index arrays. With Y = [2,0], we select (0,2) and (1,0). Writing `logp[:, Y]` would select both columns from both rows. That different objective can still produce a scalar and train.

### 3.1 · From the loss to probabilities

The negative mean has slope −1/n for every selected value. All other log probabilities have zero direct effect on the loss. Undo the gather by placing those derivatives back into a matrix of zeros. The local slope of log p is 1/p. A true class with tiny probability therefore gets a large negative derivative at this point.

```python
dchosen = torch.full_like(chosen, -1/n)
dlogp = torch.zeros_like(logp)
dlogp[rows, Y] = dchosen
dprobs = dlogp / probs
```

Why is assignment safe here? Even repeated class IDs live in distinct rows. Later the embedding lookup will revisit the very same destination.

### 3.2 · The denominator connects every class

For one row write c for counts, s for their sum and r = 1/s. Each pⱼ = cⱼr. Temporarily holding r fixed gives the direct contribution r dpⱼ. But changing **any** c changes s, hence r, hence the true class probability. The shared scalar receives the sum of all products cⱼ dpⱼ. Differentiate the reciprocal to get −1/s², then copy ds to all counts.

```python
dcounts = reciprocal * dprobs             # direct branch only
dreciprocal = (counts * dprobs).sum(1, keepdim=True)
dtotal = -total.pow(-2) * dreciprocal
dcounts += dtotal.expand_as(counts)      # denominator branch
dshifted = counts * dcounts             # exp is its own derivative
```

Try counts [2, 3, 5] and target 1 for one example. Then dp = [0, −10/3, 0], dr = −10, ds = 0.1. The direct derivative [0, −1/3, 0] gains 0.1 everywhere. Multiply by counts and you get [0.2, −0.7, 0.5]. The two wrong classes now receive positive gradients even though neither log probability was selected.

### 3.3 · Undo the stability shift

Each shifted score contains one positive copy of its own logit and one negative copy of the row maximum. The maximum sends its gradient to the winning index. The indexed max operation saved that index during the forward pass. In a tie this follows the selected winner. A reduction that splits gradients across tied maxima would have a different local rule.

```python
dpeak = -dshifted.sum(1, keepdim=True)
dlogits = dshifted.clone()
dlogits.scatter_add_(1, winner, dpeak)
```

The surprise is that dpeak is essentially zero. Shifting a row by any common amount leaves the loss unchanged. Its directional derivative along the all-ones vector is therefore zero, which is exactly the sum of the row derivatives. Keeping the branch makes the computation graph explicit and accounts for roundoff.

### 3.4 · Matrix multiplication without memorizing transposes

Let A have shape n×d, W have shape d×k and U = AW + b. A single output is

$$
U_{ij}=\sum_r A_{ir}W_{rj}+b_j.
$$

First fix one input entry Aᵢᵣ. It participates in all k outputs of row i with coefficients Wᵣⱼ. Now fix Wᵣⱼ. It participates in column j of every example with coefficients Aᵢᵣ. Finally bⱼ is shared by the entire column.

$$
dA_{ir}=\sum_j dU_{ij}W_{rj},\quad
dW_{rj}=\sum_i A_{ir}dU_{ij},\quad
db_j=\sum_i dU_{ij}.
$$

That gives dU Wᵀ, Aᵀ dU and a column sum. Each example contributes an outer product to dW. Shape matching is a quick check, but square matrices can hide a wrong transpose.

```python
dh = dlogits @ W2.T
dW2 = h.T @ dlogits
db2 = dlogits.sum(0)
dpre = dh * (1 - h.square())
```

For tanh, differentiate (exp(2x)−1)/(exp(2x)+1) to get 1−tanh²(x). The saved output h already contains the expensive part. At h = 0 the signal passes unchanged. At h = 0.999 the multiplier is about 0.002. Several saturated layers can make early gradients practically vanish.

### 3.5 · BatchNorm, one branch at a time

Focus on **one hidden feature**. It has 32 values, one from each example. The learned gain and bias are shared across those 32 values. They receive sums over examples. Each normalized value receives the upstream derivative times the gain.

```python
dgain = (raw * dpre).sum(0, keepdim=True)
dbias = dpre.sum(0, keepdim=True)
draw = gain * dpre
```

Now raw = centered × inv. Here inv is the reciprocal **standard deviation** with epsilon inside the square root. The notebook name bnvar_inv can be misleading. Every centered value has two jobs. It supplies the numerator directly and participates in estimating the denominator. Begin the numerator branch and collect the gradient of the single shared inverse standard deviation.

```python
dcentered = inv * draw
dinv = (centered * draw).sum(0, keepdim=True)
dvar = -0.5 * (var + eps).pow(-1.5) * dinv
dsquared = dvar.expand_as(squared) / (n-1)
dcentered += 2 * centered * dsquared
```

The exponent −1/2 drops to −3/2. Epsilon is constant, so the inner derivative with respect to variance is one. Every square enters the variance with coefficient 1/(n−1). Only after adding the square branch is dcentered complete.

### A closer look at variance · [01:05:17](https://youtu.be/q8SA3rM6ckI?t=3917)

**Why divide by n−1?** Suppose independent samples Xᵢ have population mean m and variance σ². Expanding around their sample mean gives

$$
\sum_i (X_i-\bar X)^2
=\sum_i(X_i-m)^2-n(\bar X-m)^2.
$$

The first term has expectation nσ². The second has expectation n Var(X̄) = σ². The expected residual sum of squares is therefore (n−1)σ². Estimating the mean from the same data uses one degree of freedom. With two examples, once you know one centered value, the other must be its negative.

This is Bessel’s correction. It makes the sample **variance** unbiased under those assumptions. It does not make the square root unbiased. The lecture uses this convention in the training forward pass. [PyTorch BatchNorm1d](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html) uses divisor n for training normalization and the corrected estimate for its running variance. Both choices have well-defined derivatives. The backward denominator must match the forward denominator. Here n must exceed one even with epsilon, because division by n−1 happens first.

Finally centered = z − mu. Every row contributes negatively to the shared mean. Every z also contributes 1/n to that mean. So the mean path subtracts the average upstream gradient from every row.

```python
dmu = -dcentered.sum(0, keepdim=True)
dz = dcentered + dmu / n
dflat = dz @ W1.T
dW1 = flat.T @ dz
db1 = dz.sum(0)
print("largest first bias gradient", db1.abs().max().item())
```

The columns of dz sum to zero. Adding the same b1 to every example shifts the mean by exactly b1, so subtraction cancels it. An almost-zero db1 is the right answer. The learned bias **after** normalization survives and can change where tanh operates.

### 3.6 · Back into the lookup table

Reshaping concatenated embeddings changes which coordinates we use to describe the numbers. Restore the old coordinates. For the lookup, write out the forward assignment emb[i,j,:] = C[X[i,j],:]. Every use of a row sends a vector back to that row.

```python
demb = dflat.reshape_as(emb)
dC = torch.zeros_like(C)
for i in range(n):
    for j in range(B):
        dC[X[i, j]] += demb[i, j]

fast_C = torch.zeros_like(C)
fast_C.index_add_(0, X.reshape(-1), demb.reshape(-1, D))
```

For `emm`, add the second and third vectors to row m, along with every other occurrence of m in the batch. The two vectors usually differ because they came through different rows of W1. Row 0 often receives many contributions from padding. Unused rows receive exactly zero. The integer IDs act as addresses and have no ordinary continuous derivative.

Avoid `dC[X] += demb` with repeated indices. Advanced indexing can read the same old value several times and overwrite updates. The explicit loop works because each addition finishes before the next read. The vectorized index_add_ specifies a reduction for repeated destinations.

## 4 · Exercise 2 — differentiate cross-entropy as a unit · [01:26:31](https://youtu.be/q8SA3rM6ckI?t=5191)

Forget the implementation for a moment. Let s be a single row of logits, t the correct index and S the sum of exponentials. Move the logarithm inside the quotient **on paper**.

$$
\ell=-\log\frac{e^{s_t}}{S}=-s_t+\log S,
\qquad S=\sum_k e^{s_k}.
$$

The first term contributes −1 only when j = t. The second contributes exp(sⱼ)/S for every j since only one summand depends on sⱼ. Include the batch mean to get

$$
\frac{\partial L}{\partial s_{ij}}=
\frac{p_{ij}-\mathbf 1[j=t_i]}{n}.
$$

You can independently derive this from the softmax Jacobian. The quotient rule gives ∂pₖ/∂sⱼ = pₖ(δₖⱼ − pⱼ). Multiply the target row by −1/pₜ from the logarithm. The apparently dangerous reciprocal cancels. No need to construct a 27×27 matrix for each example.

```python
def score_grad(scores, targets):
    g = scores.softmax(dim=1)
    g[torch.arange(len(targets)), targets] -= 1
    return g / len(targets)

short_logits = score_grad(logits, Y)
print("target", alphabet[Y[0].item()])
print("probabilities", probs[0])
print("gradient before averaging", n * short_logits[0])
print("row sum error", short_logits.sum(1).abs().max().item())
```

For a correct prediction with probability 0.99 the target gradient before averaging is −0.01. For a confident mistake with probability 0.001 on the target it is −0.999. Gradient descent pushes up the true score and pushes down the others in proportion to the probability mass they took. The total upward and downward pressure balances. Shared parameters mean a real update affects many predictions simultaneously.

**Read the gradient as an image.** Each line below is an example and each column a symbol. The minus marks the target and darker positive marks indicate wrong classes that attracted more mass. This is a terminal version of the notebook’s gradient heatmap.

```python
print(alphabet)
for line in n * short_logits:
    print("".join("-" if v < 0 else "#" if v > .08 else
                  "+" if v > .04 else "." for v in line.tolist()))
```

The formula assumes one integer target per row, equal weights and mean reduction. A sum loss removes the division by n. With a normalized soft target distribution q, the same derivation gives p−q before averaging. Ignored labels or class weights require revisiting the reduction.

## 5 · Exercise 3 — compress BatchNorm · [01:36:37](https://youtu.be/q8SA3rM6ckI?t=5797)

A common wrong answer is simply gain × inv × dpre. That would be correct if the mean and variance were fixed. During training, changing one z changes the normalization of **every** example in its column. We can express those interactions with two column reductions.

Work in one column. Write xᵢ for zᵢ, cᵢ for its centered value, r for inv, uᵢ for raw, and yᵢ for pre. Call the upstream derivative gᵢ. Let m = n−1.

$$
\mu=\frac{1}{n}\sum_i x_i,\quad c_i=x_i-\mu,\quad
v=\frac{1}{m}\sum_i c_i^2,\quad r=(v+\epsilon)^{-1/2},
\quad u_i=c_i r,\quad y_i=\gamma u_i+\beta.
$$

**Step 1.** Perturb a single input xⱼ. The mean changes by 1/n per unit perturbation, so ∂cᵢ/∂xⱼ = δᵢⱼ − 1/n. The symbol δ is 1 on the diagonal and 0 elsewhere.

**Step 2.** Follow the perturbation into the variance. The mean term disappears because the centered values sum to zero.

$$
\frac{\partial v}{\partial x_j}
=\frac{2}{m}\sum_i c_i(\delta_{ij}-1/n)
=\frac{2c_j}{m},\qquad
\frac{\partial r}{\partial x_j}
=-\frac{r^3 c_j}{m}.
$$

**Step 3.** Apply the product rule to cᵢr. Two of the three factors of r pair with cᵢ and cⱼ to form normalized values.

$$
\frac{\partial y_i}{\partial x_j}
=\gamma\left[r(\delta_{ij}-1/n)-\frac{r^3 c_i c_j}{m}\right]
=\gamma r\left[\delta_{ij}-\frac1n-\frac{u_i u_j}{m}\right].
$$

**Step 4.** Multiply each output derivative by gᵢ and sum over i. The diagonal selects gⱼ. The shared shift yields a mean. The remaining term measures alignment with the normalized feature.

$$
dx_j=\gamma r\left[g_j-\frac{1}{n}\sum_i g_i
-\frac{u_j}{n-1}\sum_i g_i u_i\right].
$$

```python
def norm_grad(g, u, scale, r):
    m = len(g) - 1
    offset_grad = g.sum(0, keepdim=True)
    scale_grad = (g * u).sum(0, keepdim=True)
    dx = scale * r * (g - offset_grad / len(g) - u * scale_grad / m)
    return dx, scale_grad, offset_grad

short_z, short_gain, short_bias = norm_grad(dpre, raw, gain, inv)
```

The reductions are exactly the gradients of bias and gain. Reuse them. If you factor 1/n outside the brackets as in the notebook, the last term inside acquires n/(n−1). Replacing both denominators with n changes the function you differentiated.

**A geometric interpretation.** A common shift of all inputs vanishes upon centering, so the input gradient sums to zero. Scaling all centered inputs by a positive constant also scales their standard deviation. With epsilon zero and positive variance these changes cancel, making dx perpendicular to u. With epsilon present, ∑u² = (n−1)v/(v+ε). Substituting this into the derivative above gives ∑u dx = γr ε/(v+ε) ∑u g. Expect a small residual when v dominates epsilon. For near-constant features the residual can matter.

### A three-example BatchNorm backward pass on paper

Take one feature with x = [1, 2, 3], gain 2 and bias 0. For this calculation only, use zero epsilon since the variance is positive. The mean is 2. Centering gives [−1, 0, 1]. The corrected variance is (1+0+1)/2 = 1, so r = 1 and u = [−1, 0, 1].

Suppose the loss reads only the first normalized output, giving g = [1, 0, 0]. Work through the three terms.

1. The direct term is [1, 0, 0].
2. Subtracting the mean gives [2/3, −1/3, −1/3].
3. The dot product of g with u is −1. Subtracting u times −1/2 gives [1/6, −1/3, 1/6].
4. Multiplying by γr = 2 gives **[1/3, −2/3, 1/3]**.

Even the third input gets a positive derivative. Increasing it raises the mean, which makes the first centered value more negative. It also increases the standard deviation, which moves the first normalized value toward zero. The second effect wins. Check that the three derivatives sum to zero and that their dot product with [−1, 0, 1] is zero. With frozen statistics the same upstream vector would give [2, 0, 0].

## 6 · Exercise 4 — train without autograd · [01:50:02](https://youtu.be/q8SA3rM6ckI?t=6602)

Start over with 200 hidden units and float32. The long version exposed each path through the graph. The short version saves work. We use PyTorch for tensor operations and for the scalar forward loss. The gradients below are computed explicitly. No optimizer object or gradient tape is involved.

```python
@torch.no_grad()
def step(p, x, y, lr):
    C, W1, b1, W2, b2, gain, bias = p.values()
    a = C[x].reshape(len(x), B*D)
    z = a @ W1 + b1
    mu = z.mean(0, keepdim=True)
    inv = (z.var(0, correction=1, keepdim=True) + eps).rsqrt()
    raw = (z - mu) * inv
    h = (gain * raw + bias).tanh()
    scores = h @ W2 + b2
    loss = F.cross_entropy(scores, y)

    ds = score_grad(scores, y)
    dh = ds @ W2.T
    dpre = dh * (1 - h.square())
    dz, dgain, dbias = norm_grad(dpre, raw, gain, inv)
    da = dz @ W1.T
    dC = torch.zeros_like(C)
    dC.index_add_(0, x.flatten(), da.reshape(-1, D))
    grads = dict(C=dC, W1=a.T @ dz, b1=dz.sum(0),
                 W2=h.T @ ds, b2=ds.sum(0), gain=dgain, bias=dbias)
    for key, param in p.items():
        param.add_(grads[key], alpha=-lr)
    return loss.item(), grads

p, rng = initialize(200, torch.float32)
steps = 200_000
history = []
for i in range(steps):
    lr = .1 if i < steps // 2 else .01
    value, _ = step(p, *batch(rng), lr)
    history.append(value)
    if i % 10_000 == 0:
        print(f"step {i:6d}   minibatch loss {value:.4f}")
print("last 100 losses, averaged", sum(history[-100:]) / len(history[-100:]))
```

Compute **all** gradients before mutating a single weight. Otherwise dh might use the new W2 while h came from the old W2. That hybrid is no longer the derivative of the forward pass. Here each step allocates a fresh gradient dictionary. There are no accumulated .grad buffers to reset.

The learning rate drops tenfold halfway through. Individual minibatches vary in difficulty. To see the underlying trend, average successive blocks of log losses. A falling log loss means improvement. Report the actual cross-entropy in nats for evaluation.

```python
curve = torch.tensor(history).log10()
if len(curve) >= 1000:
    smooth = curve[:len(curve)//1000*1000].reshape(-1, 1000).mean(1)
    print("mean log10 loss every 10 blocks", smooth[::10].tolist())
```

### Freeze the training distribution

Generation uses one context at a time. A one-row mean would equal that row, centering would erase its content, and corrected variance would be undefined. Even with a larger batch, changing the neighboring names should never change a prediction at inference.

Estimate the mean and variance of the **first affine outputs** using the final weights and training contexts only. The notebook processes the whole dataset at once. Here we merge chunks to limit memory. For groups of sizes a and b whose means differ by δ, the combined sum of squared deviations equals their two internal sums plus δ²ab/(a+b). The extra term captures differences between group means. Averaging chunk variances alone would miss it.

```python
@torch.no_grad()
def calibrate(p, x):
    count = 0
    mean = 0.
    ss = 0.
    for block in x.split(4096):
        a = p["C"][block].reshape(len(block), -1)
        z = (a @ p["W1"] + p["b1"]).double()
        k = len(z)
        local = z.mean(0, keepdim=True)
        delta = local - mean
        ss = ss + (z-local).square().sum(0, keepdim=True)
        ss = ss + delta.square() * (count*k/(count+k))
        mean = mean + delta * (k/(count+k))
        count += k
    return mean.float(), (ss/(count-1) + eps).rsqrt().float()

stats = calibrate(p, train[0])

@torch.no_grad()
def predict(p, x, stats):
    mean, r = stats
    a = p["C"][x].reshape(len(x), -1)
    z = a @ p["W1"] + p["b1"]
    h = ((z-mean) * r * p["gain"] + p["bias"]).tanh()
    return h @ p["W2"] + p["b2"]

@torch.no_grad()
def evaluate(split):
    x, y = split
    total = 0.
    for xb, yb in zip(x.split(4096), y.split(4096)):
        total += F.cross_entropy(predict(p, xb, stats), yb, reduction="sum").item()
    return total / len(y)

print("train", evaluate(train), "validation", evaluate(dev))
```

Sum the losses and divide by the number of examples so the short final chunk has the correct weight. Keep test data untouched while making modeling decisions. The [reference notebook](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part4_backprop.ipynb) reports about 2.072 train and 2.116 validation. Treat these as scale checks. Random initialization, floating-point order and minibatch draws can shift the final result.

### Generate a name

Start with three periods. Sample one categorical outcome from the predicted probabilities, append it and slide the context. Stop at ID 0. Argmax would always follow the same path from the same initial history. Sampling lets a likely prefix branch into many endings. The 50-step cap guards against runaway generation. An ellipsis flags truncation.

```python
sample_rng = torch.Generator().manual_seed(seed + 10)
for _ in range(20):
    context = [0] * B
    letters = []
    for _ in range(50):
        scores = predict(p, torch.tensor([context]), stats)
        token = torch.multinomial(scores.softmax(1), 1, generator=sample_rng).item()
        if token == 0:
            break
        letters.append(alphabet[token])
        context = context[1:] + [token]
    else:
        letters.append("…")
    print("".join(letters))
```

The model can learn local spelling patterns. Once two prefixes end in the same three characters, they have exactly the same next-character distribution. No amount of extra training can recover the missing history in this architecture.

### What the full run looks like


After 200,000 updates with 12,297 parameters, the calibrated losses were **2.07108 train** and **2.11187 validation**. The first five samples were carlah, amelle, khi, mri, reigh. Compare losses before comparing spellings. Small probability differences can change an early draw and every character that follows it.

## 7 · When the model behaves unexpectedly

| Symptom | Experiment |
|---|---|
| Loss differs from fused cross-entropy | Print chosen.shape. It must be (32,). Check class-axis normalization and underflow. |
| Only the true logit gets a gradient | Inspect dtotal. The denominator path must reach all classes. |
| Every gradient is 32 times too small | Find a second division by batch size. Shared parameters receive sums. |
| Only dz fails after simplifying | Compare the variance correction and the denominator of the raw × scale_grad term. |
| db1 is nearly zero | Add a constant vector to z and recompute the centered values. They should agree. |
| dC fails mainly for periods | Compare the explicit accumulation loop with your indexed write. |
| Validation changes with batch size | Check that predict uses frozen training statistics. |

**A final paper test.** Set every upstream derivative in one BatchNorm column to 1. The bias gradient is n. The gain gradient is zero because the normalized values sum to zero. The input gradient is zero because the direct term cancels its mean. Then try the same test with frozen statistics. The input derivative is now γr for each example. The forward values can be identical in both experiments even though the functions respond differently to perturbations. That distinction is why understanding the graph matters.

## Further reading

- [Yes you should understand backprop](https://karpathy.medium.com/yes-you-should-understand-backprop-e2f06eab496b) explains why understanding derivatives helps debug working code.
- [Batch Normalization](https://arxiv.org/abs/1502.03167) develops the layer’s forward and backward equations.
- [Bessel’s correction](https://math.oxford.emory.edu/site/math117/besselCorrection/) explains the statistics behind the denominator.
