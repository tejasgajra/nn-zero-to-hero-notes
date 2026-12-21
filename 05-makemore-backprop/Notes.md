# Makemore 4 — backpropagation by hand

[Lecture](https://youtu.be/q8SA3rM6ckI) · [Notebook](makemore_part4_backprop.ipynb) · [Original source](https://github.com/karpathy/nn-zero-to-hero/tree/73c3fcc741f0ec104ca850b1fb0df90e7e8d4cde/lectures/makemore) · [Course index](../README.md)

The name emma gives us a surprisingly good puzzle. After reading emm, the network should predict a. How should it change the embedding for m? The letter occurred twice, in two different positions. The same embedding might also have been used in a dozen other examples. And BatchNorm means the examples affect each other. We can account for every one of those paths by following the computation backward.

## Give each intermediate a name · [00:07:26](https://youtu.be/q8SA3rM6ckI?t=446)

Micrograd tracked scalars. Here each variable is an entire tensor. Write dx for the derivative of the final loss with respect to x. Its shape is always the shape of x. An entry of +2 means a tiny increase in that input raises the loss about twice as much, with everything else held fixed.

The notebook starts with 32 histories of three characters, ten numbers per embedding, 64 hidden units and 27 possible targets. It deliberately includes a redundant first bias and perturbs the usual normalization parameters. That makes it easier to see the effect of each operation. Use the initialization and minibatch cells in the notebook, then follow these shorter variable names.

```python
import torch
import torch.nn.functional as F
n = len(Yb)
rows = torch.arange(n)
eps = 1e-5
emb = C[Xb]                            # (32, 3, 10)
a = emb.flatten(1)                     # (32, 30)
z = a @ W1 + b1                        # (32, 64)
mu = z.mean(0, keepdim=True)
c = z - mu
v = c.square().sum(0, keepdim=True) / (n-1)
r = (v + eps).rsqrt()
u = c * r
pre = bngain * u + bnbias
h = pre.tanh()
s = h @ W2 + b2                        # (32, 27)
peak, winner = s.max(1, keepdim=True)
counts = (s - peak).exp()
total = counts.sum(1, keepdim=True)
inv = total.pow(-1)
p = counts * inv
loss = -p.log()[rows, Yb].mean()
```

Two axes do very different jobs. Softmax compares classes **within a row**. Normalization compares examples **within a column**. Keeping singleton dimensions lets each statistic broadcast in the right direction.

## First exercise — walk backward one operation at a time · [00:13:01](https://youtu.be/q8SA3rM6ckI?t=781)

Start at the negative mean. Only the selected log probability in each row contributes, with derivative −1/n. The derivative of log p is 1/p. So far every wrong class has received zero. Where will it get a learning signal?

```python
dlogp = torch.zeros_like(p)
dlogp[rows, Yb] = -1/n
dp = dlogp / p
dcounts = dp * inv
dinv = (dp * counts).sum(1, keepdim=True)
dtotal = -dinv / total.square()
dcounts = dcounts + dtotal
dshift = dcounts * counts
dpeak = -dshift.sum(1, keepdim=True)
ds = dshift.scatter_add(1, winner, dpeak)
```

The denominator is shared. Increasing a wrong class’s count increases the total and steals probability from the correct answer. Every count therefore has a direct contribution and another through the denominator. The reverse of broadcasting is summing over the copies. The reverse of summing is distributing the incoming derivative to each term.

Subtracting the row maximum prevents exponential overflow. All scores have a direct path through the subtraction, while the selected maximum gets an extra contribution. In exact arithmetic that extra term is zero. Raising every score by the same amount leaves the distribution unchanged, so the derivatives across the row sum to zero.

For an affine map $S=HW+b$, a particular weight multiplies the same input coordinate for every example. Its derivative adds those products across the batch. Each hidden coordinate, meanwhile, influences every class. This gives two matrix products with different transposes.

```python
dW2 = h.T @ ds
db2 = ds.sum(0)
dh = ds @ W2.T
dpre = dh * (1 - h.square())
dgain = (dpre * u).sum(0, keepdim=True)
dbias = dpre.sum(0, keepdim=True)
du = dpre * bngain
```

Tanh already gave us h, so its local slope is just one minus h squared. Each gain and offset is shared across all examples. Sum their contributions over dimension zero.

## Why the variance has a different denominator · [01:05:17](https://youtu.be/q8SA3rM6ckI?t=3917)

Subtracting the mean forces the centered values to sum to zero. Once you know n−1 of them the last is determined. For independent samples from a common distribution, estimating the mean from those same observations removes one variance’s worth of expected squared deviation. Dividing the sum by n−1 gives an unbiased estimate of population variance. This is Bessel’s correction.

The lecture uses the corrected estimate for training. PyTorch’s built-in BatchNorm uses n in the training forward pass. Either convention can be differentiated. Keep the denominator consistent with your actual code. Epsilon prevents division by zero for a constant feature but cannot make n−1 valid in a one-example batch.

```python
dc = du * r
dr = (du * c).sum(0, keepdim=True)
dv = -.5 * (v + eps).pow(-1.5) * dr
dc = dc + 2 * c * dv / (n-1)
dmu = -dc.sum(0, keepdim=True)
dz = dc + dmu/n

dW1 = a.T @ dz
db1 = dz.sum(0)
da = dz @ W1.T
demb = da.reshape_as(emb)
dC = torch.zeros_like(C)
dC.index_add_(0, Xb.flatten(), demb.flatten(0,1))
```

The centered input appears in the numerator and in the variance. Add both paths before differentiating the mean. The last mean operation subtracts the average derivative in each column. This explains why db1 vanishes. Any constant added to z also appears in its mean.

Now we can answer the opening puzzle. Undo concatenation, then add each ten-number derivative to the embedding row named by its character ID. Both copies of m update the same row. Their contributions differ because their positions use different slices of W1. An ordinary indexed assignment could overwrite one contribution. The notebook makes the accumulation explicit with nested loops.

## Second exercise — simplify the entire loss · [01:26:31](https://youtu.be/q8SA3rM6ckI?t=5191)

For a single example with target t, expanding the logarithm gives

$$
L=-s_t+\log\sum_j e^{s_j}.
$$

The first term contributes −1 at t. The second contributes the softmax probability at every coordinate. Average over the batch and the whole backward pass through cross-entropy fits into three lines.

```python
ds = s.softmax(1)
ds[rows, Yb] -= 1
ds /= n
```

With probabilities [0.2, 0.3, 0.5] and the middle answer correct, the derivative before averaging is [0.2, −0.7, 0.5]. Descent raises the correct answer and lowers its competitors in proportion to the mass they took. This is why a picture of the gradient has one negative spot per row. A confident mistake creates a strong correction.

## Third exercise — simplify BatchNorm · [01:36:37](https://youtu.be/q8SA3rM6ckI?t=5797)

Focus on one feature. Changing one input changes the mean by 1/n and the variance by twice its centered value divided by n−1. Differentiating the reciprocal square root adds a factor of $-r^3/2$. The factor of two cancels, and two copies of r combine with centered values to form normalized values u.

After collecting terms, the input derivative consists of the direct signal, a correction for changing the mean, and a correction for changing the scale. The last two reductions are already available as the bias and gain derivatives.

```python
dz = bngain * r * (dpre - dbias/n - u*dgain/(n-1))
```

If every example sends the same upstream signal into one feature, subtracting its mean removes it entirely. With fixed inference statistics the mean and variance cannot respond, so only the direct term would remain.

## Fourth exercise — train with these derivatives · [01:50:02](https://youtu.be/q8SA3rM6ckI?t=6602)

Reinitialize the network with 200 hidden units. For each step sample 32 examples, run through the logits, use fused cross-entropy for the loss and compute ds with the short expression. Follow the output layer backward, substitute the compact normalization formula, then finish the first layer and lookup. Put the computation inside a no-grad context and update only after every derivative is ready.

```python
# End of one training iteration, after the manual backward pass
lr = .1 if i < 100_000 else .01
params = [C, W1, b1, W2, b2, bngain, bnbias]
grads = [dC, dW1, db1, dW2, db2, dgain, dbias]
with torch.no_grad():
    for param, grad in zip(params, grads):
        param.add_(grad, alpha=-lr)
```

Changing W2 before computing dh would mix two different networks in the same step. The notebook trains for 200,000 updates, then measures the final first-layer mean and variance across training contexts. Freeze those for evaluation and generation. Its reported training and validation losses are about 2.072 and 2.116. Sampling still starts with three periods and ends when the model draws the boundary token. The visible behavior is familiar. Now every parameter update has an explanation.

## Further reading

- [Yes you should understand backprop](https://karpathy.medium.com/yes-you-should-understand-backprop-e2f06eab496b) explains why understanding derivatives helps debug working code.
- [Batch Normalization](https://arxiv.org/abs/1502.03167) develops the layer’s forward and backward equations.
- [Bessel’s correction](https://math.oxford.emory.edu/site/math117/besselCorrection/) explains the statistics behind the denominator.
