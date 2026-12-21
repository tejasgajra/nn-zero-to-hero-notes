# Makemore 3 — why a network can start out confidently wrong

[Lecture](https://youtu.be/P6sfmUTpUmc) · [Notebook](makemore_part3_bn.ipynb) · [Original source](https://github.com/karpathy/nn-zero-to-hero/tree/73c3fcc741f0ec104ca850b1fb0df90e7e8d4cde/lectures/makemore) · [Course index](../README.md)

An untrained model knows nothing about names. With 27 choices, assigning every character equal probability would cost about 3.296 nats. If the first minibatch costs much more, the model has already formed strong opinions. Before changing the learning rate or adding layers, find out where they came from.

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
K = 3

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

## Start at the predictions · [00:04:19](https://youtu.be/P6sfmUTpUmc?t=259)

Imagine four logits [0, 0, 0, 0]. Any target costs ln(4). Change one score to 10. Now that class is almost certain. A different target will cost about 10. In the previous MLP we added hundreds of random contributions to each score. Even if the average score across random seeds is zero, any one prediction can be wildly uneven.

Shrink the final weight matrix and zero its bias. The loss curve no longer needs a long opening stretch just to undo the initial confidence. Setting the last weights exactly to zero would also give uniform predictions, but would block the signal to the hidden layer on the first step. Small nonzero values let learning start immediately.

### Watch an overconfident mistake form

We’ll keep the inputs fixed while changing the final layer. Start with the initialization from the MLP lecture. For the first example, inspect the largest predicted probability alongside the probability of the actual next character.

```python
C = torch.randn(27,10)
W1,b1 = torch.randn(30,200),torch.randn(200)
W2,b2 = torch.randn(200,27),torch.randn(27)
hidden = (C[Xb].flatten(1) @ W1 + b1).tanh()
for scale in (1., .1, .01, 0.):
    logits = scale * (hidden @ W2 + b2)
    p = logits[0].softmax(0)
    print(scale, "loss", round(F.cross_entropy(logits,Yb).item(),3),
          "highest", p.max().item(), "true", p[Yb[0]].item())
```

At scale zero every example has exactly the same loss. At scale one a few examples can be lucky and receive a small loss, while others are so unlikely that they dominate the batch average. Shrinking the scores makes the predicted distribution flatter. The target may still rank last, but the penalty for guessing wrong is now modest.

This explains the shape of an early learning curve with a steep vertical drop followed by a long slow tail. A lot of those first steps were spent unlearning extreme random scores. On a graph with a large vertical range, meaningful changes from 2.2 to 2.1 can become almost invisible. Plot the logarithm of the loss or zoom in on the later steps to see what the network is doing after that initial correction.

Why avoid making the output weights large if we can just train longer? For a finite training budget, every step spent repairing an avoidable initialization is a step we could have spent learning structure. It can also change which parts of the network receive useful gradients early on. The first loss is a cheap diagnostic before committing to a long run.

## Look inside the hidden layer · [00:12:59](https://youtu.be/P6sfmUTpUmc?t=779)

The next problem hides behind apparently reasonable outputs. Tanh maps a large positive input to almost 1 and a large negative input to almost −1. Its derivative is $1-h^2$. A hidden unit at 0.999 transmits just 0.002 times the incoming gradient. Multiple saturated layers multiply those small factors.

Return to the same minibatch so that changes in the plot come from the weights. Look at the values entering tanh, then the values leaving it.

```python
import matplotlib.pyplot as plt
z = C[Xb].flatten(1) @ W1 + b1
h = z.tanh()
fig, axes = plt.subplots(1,3, figsize=(13,3))
axes[0].hist(z.detach().flatten().tolist(), bins=50)
axes[1].hist(h.detach().flatten().tolist(), bins=50)
axes[2].imshow(h.detach().abs() > .99, cmap="gray", aspect="auto")
plt.show()
```

In the image a row represents an example and a column a neuron. A few white pixels mean saturation on some examples. An all-white column means that neuron barely learns from this batch. Check other batches before calling it permanently inactive. A ReLU stuck on its negative side can have exactly zero derivative. Sigmoid saturates at both ends too. Leaky ReLU and smoother alternatives change these local slopes.

### Follow the signal through a saturated unit

A dot product here adds 30 contributions. If the input coordinates are roughly independent with unit variance and so are the weights, a typical preactivation has a standard deviation near 5.5. At x = 5, tanh is about 0.99991. If the upstream derivative were 1, the derivative reaching x would be about 0.00018. The other 29 inputs of that neuron all depend on the same small multiplier. Once a unit saturates, changing any of its incoming weights has little effect on that example.

```python
for multiplier in (1., .2, .02):
    z = C[Xb].flatten(1) @ (W1*multiplier) + .01*b1
    h = z.tanh()
    print(multiplier, "pre std",round(z.std().item(),3),
          "out std",round(h.std().item(),3),
          "saturated %",round(100*(h.abs()>.99).float().mean().item(),2))
```

A tempting response is to keep shrinking W1 until saturation disappears. At the smallest multiplier nearly all inputs fall near the origin, where tanh is almost a straight line. A long chain of tiny linear transformations can send activations toward zero. The goal is to maintain a useful spread while leaving enough neurons in a region where their outputs can change.

For a ReLU, the distinction between a silent activation and a dead neuron is especially important. Seeing a zero for one batch element is normal. If a large update pushes a neuron to the negative side for **every** training input, its derivative is zero everywhere on that data. A leaky negative branch can still transmit some signal. This is one reason to inspect distributions across examples instead of following just a single scalar loss.

## Predict the scale instead of guessing · [00:27:53](https://youtu.be/P6sfmUTpUmc?t=1673)

Take a dot product of d independent zero-mean inputs and weights with unit variance. Each product has variance one. Adding d terms gives variance d, hence standard deviation √d. Dividing weights by √d restores the scale under those assumptions. Repeat this experiment with a few hundred random rows and inspect the standard deviation before and after the matrix multiply.

A nonlinearity changes the distribution again. Kaiming initialization accounts for rectifiers, giving a gain of √2 for ReLU. The notebook borrows the fan-in rule with a conventional tanh gain of 5/3. It is a starting point for this network. Multiplying many matrices can still shrink or amplify signals.

```python
import torch
D, H, K = 10, 200, 3
C = torch.randn(27,D)
W1 = torch.randn(K*D,H) * ((5/3)/(K*D)**.5)
W2 = torch.randn(H,27) * .01
b2 = torch.zeros(27)
```

We can separate the effect of width from the choice of nonlinearity. Generate a new matrix for each fan-in and look at the scale of its output before tanh. The first number should grow with width while the second stays near one.

```python
for d in (10,100,1000):
    x = torch.randn(512,d)
    w = torch.randn(d,128)
    y = x @ w
    print(d,round(y.std().item(),2),round((y/d**.5).std().item(),2))
```

Our matrices are written in input-by-output order because we compute x @ W. PyTorch’s Linear stores output-by-input weights and computes x @ weight.T. That detail matters when using initialization helpers that infer fan-in from a matrix shape. For a hand-written W shaped (30,200), the fan-in is 30. Scaling it as if 200 inputs were being summed would shrink it too much.

Making **every** parameter zero creates a different failure. Hidden units stay identical, hidden outputs vanish, and the zero readout prevents a gradient reaching earlier layers. The output bias can still learn overall letter frequencies. A falling loss can therefore coexist with a model that ignores its input.

Trace that failure through one step. The gradient of W2 is the hidden activation transposed times the score gradient. At zero initialization every hidden activation is zero, so W2 remains zero. The gradient reaching the hidden layer is the score gradient times W2 transposed, also zero. The only term that can move is b2, which receives the sum of score gradients over the batch. On the next step nothing about the hidden representation has changed. The best this system can do is approximate the same unconditional letter distribution for every context.

## Normalize each hidden feature · [00:40:40](https://youtu.be/P6sfmUTpUmc?t=2440)

Instead of hoping the scale stays reasonable throughout training, collect each hidden feature’s values across the minibatch. Subtract its mean and divide by its standard deviation with an epsilon for stability. Then allow the feature to learn a preferred scale γ and offset β. Start them at one and zero. The network can now choose which part of tanh to use.

```python
gain, offset = torch.ones(1,H), torch.zeros(1,H)
params = [C,W1,W2,b2,gain,offset]
for p in params:
    p.requires_grad_()
running_mean, running_var = torch.zeros(1,H), torch.ones(1,H)

def scores(x, training=True):
    z = C[x].flatten(1) @ W1
    if training:
        mu = z.mean(0, keepdim=True)
        var = z.var(0, correction=1, keepdim=True)
        with torch.no_grad():
            running_mean.lerp_(mu, .01)
            running_var.lerp_(var, .01)
    else:
        mu, var = running_mean, running_var
    raw = (z-mu) * (var+1e-5).rsqrt()
    return (gain*raw+offset).tanh() @ W2 + b2
```

### Why the statistics belong to features

Consider three examples giving two hidden features with values [1,100], [2,120] and [3,140]. The means are 2 and 120. The corrected standard deviations are 1 and 20. After centering and scaling, both columns become approximately [−1,0,1]. Their raw magnitudes differed by orders of magnitude, yet both are now in a useful range for tanh. If the second feature should be active only for unusually large values, its learned offset can move the threshold.

A single global mean would mix the two unrelated units. A mean across columns would compare the coordinates of one example with each other. The reduction dimension is part of the model definition. In our implementation the mean has shape (1,200) and subtraction broadcasts it across 32 rows.

The running estimates solve a different problem from the minibatch estimates. During training, the average of the current 32 values depends on the current weights and must participate in differentiation. The running copy is a record for later. With a mixing fraction of 0.01 each update keeps 99% of the old estimate and adds 1% of the new measurement. A measurement k steps old carries a factor of $0.99^k$. Recording that history in the autograd graph would retain graphs from previous steps. That’s why the moving-average update alone runs under no-grad.

The first linear bias disappears because subtracting the batch mean cancels any constant shift. The offset after normalization remains useful. The example tracks variance. The early notebook also demonstrates tracking standard deviation directly. Match the saved statistic to the inference formula. The later custom layer and the next article use corrected variance. PyTorch’s built-in BatchNorm uses the uncorrected variance in its training forward pass.

Training now mixes examples. A name’s prediction depends partly on the other names in its batch. This introduces noise that can regularize, but tiny or unrepresentative batches can make it troublesome. At generation time a single context cannot estimate its own variance. Freeze the running statistics, or after training compute them once using every training context with the final weights. Never calibrate on validation examples.

For inference we can even fold normalization into the preceding affine map. With $s=\gamma/\sqrt{v+\epsilon}$, multiply each output column of W by its s and replace b by $(b-\mu)s+\beta$. This works because the statistics are fixed. Convolution followed by BatchNorm uses the same idea per output channel.

### Train, then remove the normalization operation

Run the shallow network using the parameters above. You can reduce the number of steps while exploring. The running averages need time to settle, so we’ll also measure the final network directly on training data.

```python
history = []
for i in range(200_000):
    xb,yb = batch()
    loss = F.cross_entropy(scores(xb),yb)
    for p in params:
        p.grad = None
    loss.backward()
    lr = .1 if i < 100_000 else .01
    with torch.no_grad():
        for p in params:
            p -= lr*p.grad
    history.append(loss.item())

with torch.no_grad():
    print("running estimates",F.cross_entropy(scores(Xdev,False),Ydev).item())
    ztrain = C[Xtr].flatten(1) @ W1
    running_mean.copy_(ztrain.mean(0,keepdim=True))
    running_var.copy_(ztrain.var(0,keepdim=True))
    del ztrain
    factor = gain * (running_var+1e-5).rsqrt()
    folded_W = W1 * factor
    folded_b = offset - running_mean * factor
    flat = C[Xdev].flatten(1)
    folded_scores = (flat @ folded_W + folded_b).tanh() @ W2 + b2
    print("calibrated loss",F.cross_entropy(folded_scores,Ydev).item())
    print("largest logit difference",(folded_scores-scores(Xdev,False)).abs().max().item())
```

The two losses use different estimates of the same training population. The last line compares two implementations using **identical** statistics. Expect a small difference from rearranging floating-point products. You can now serve the model using one ordinary affine map and tanh. If the weights continue to change, recalibrate or go back to training behavior.

## What a deeper network reveals · [01:04:50](https://youtu.be/P6sfmUTpUmc?t=3890)

Look at the repeated convolution, normalization and activation sequence inside ResNet. Many convolutions omit bias because normalization follows. Residual paths give information a route past the nonlinear branch. Initializing the last normalization scale of a residual branch to zero can make the block start close to the identity. That is a targeted use of zeros with a separate path for information.

The notebook’s shallow model went from about 2.168 validation loss to 2.13 after shrinking the readout, then roughly 2.10 after reducing saturation. The fan-in rule and BatchNorm gave similar losses. The important gain was learning how to keep a deeper stack trainable.

## Turn the model into instruments · [01:18:35](https://youtu.be/P6sfmUTpUmc?t=4715)

Build Linear, BatchNorm1d and Tanh as callable objects. Each stores its most recent output and exposes its parameters. A loop feeds the tensor through the list, and another gathers trainable tensors. Running means and variances are state that must survive inference, but SGD should never update them. The final layer needs small initial logits. When normalization follows the readout, reduce its gain instead of shrinking weights that normalization would immediately rescale.

### Build a second experiment with interchangeable layers

The notebook constructs its own objects to reveal what a module stores. Here we can run the same experiment with PyTorch modules. Toggle normalization, remove tanh entirely or change the gain. A hidden block is always a matrix followed by the chosen normalization and activation. We leave the final scores unrestricted.

```python
from torch import nn

def deep(normalize, nonlinear=True, scale=5/3):
    layers = [nn.Embedding(27,10),nn.Flatten()]
    d = 30
    for _ in range(5):
        layer = nn.Linear(d,100,bias=not normalize)
        nn.init.normal_(layer.weight,std=scale/d**.5)
        layers.append(layer)
        if normalize:
            layers.append(nn.BatchNorm1d(100))
        if nonlinear:
            layers.append(nn.Tanh())
        d = 100
    layers.append(nn.Linear(d,27))
    nn.init.normal_(layers[-1].weight,std=.01)
    nn.init.zeros_(layers[-1].bias)
    return nn.Sequential(*layers)

def inspect_layers(model,x,y):
    model.zero_grad(set_to_none=True)
    saved = []
    for layer in model:
        x = layer(x)
        if isinstance(layer,(nn.Linear,nn.Tanh)):
            x.retain_grad()
            saved.append((type(layer).__name__,x))
    F.cross_entropy(x,y).backward()
    for label,t in saved:
        print(label, "output", round(t.detach().std().item(),3),
              "gradient", f"{t.grad.std().item():.2e}")
    return saved

for use_bn,use_tanh,g in [(False,False,1.),(False,True,1.),(False,True,5/3),
                           (True,True,5/3)]:
    network = deep(use_bn,use_tanh,g)
    saved = inspect_layers(network,Xb,Yb)
parameters = list(network.parameters())
lr = .1
```

Start by reading the output column from top to bottom and the gradient column from bottom to top. Pure linear layers near unit scale give a baseline. With tanh reintroduced at gain one, each layer clips some variation, so downstream signals can become progressively smaller. The higher gain compensates for some of that shrinkage. BatchNorm actively adjusts the preactivation statistics. Compare like layers with like layers because the last projection intentionally has a different scale.

For a stack of five hidden layers, a single loss number gives little guidance. Inspect four views of the same step.

1. **Activations.** Compare tanh histograms layer by layer. A spike at zero indicates shrinking signals. Twin peaks at ±1 suggest saturation. Record means, standard deviations and the fraction beyond ±0.97.
2. **Activation gradients.** Ask the intermediate outputs to retain gradients before backward. Large changes in spread from late to early layers reveal amplification or decay. Temporarily remove nonlinearities to isolate what the matrix scales are doing. A stack of linear maps can still have unstable gradients.
3. **Parameter gradients.** Compare weight distributions with gradient distributions. A large gradient may matter very little against an even larger weight scale.
4. **Relative updates.** Track the proposed step’s standard deviation divided by the parameter’s standard deviation over time. A log ratio of −3 means a typical update is about a thousandth of the weight scale. Treat it as a rough reference, especially when a matrix starts near zero.

```python
# After loss.backward(), before the SGD update
for p in parameters:
    if p.ndim == 2 and p.grad is not None and p.std() > 0:
        ratio = (lr * p.grad).std() / p.detach().std()
        print(tuple(p.shape), ratio.clamp_min(1e-12).log10().item())
```

Repeat with normalization between the linear maps and tanh. Compare the spreads and the trajectories. Switch every normalization layer to evaluation mode before drawing names. Disabling gradient recording alone leaves training behavior unchanged.

### Turn a single measurement into a learning curve

```python
matrices = [p for p in network.parameters() if p.ndim==2]
traces = [[] for _ in matrices]
network.train()
for i in range(1000):
    xb,yb = batch()
    network.zero_grad(set_to_none=True)
    F.cross_entropy(network(xb),yb).backward()
    with torch.no_grad():
        for line,p in zip(traces,matrices):
            line.append((lr*p.grad.std()/p.std()).clamp_min(1e-12).log10().item())
        for p in network.parameters():
            p -= lr*p.grad
for j,line in enumerate(traces):
    plt.plot(line,label=f"matrix {j}")
plt.axhline(-3,ls="--",color="black")
plt.legend()
plt.show()
network.eval()
with torch.no_grad():
    print(F.cross_entropy(network(Xdev),Ydev).item())
```

A matrix with a tiny initial scale can show a dramatic first relative update. Look at where the curves settle. If one layer keeps moving a hundred times faster than its neighbors, inspect its initialization and normalization before changing the learning rate for every layer. The diagnostic measures the actual SGD step here. An optimizer with momentum or adaptive scaling changes the relationship between a raw gradient and the step it takes.

## Further reading

- [Delving Deep into Rectifiers](https://arxiv.org/abs/1502.01852) derives initialization for rectifiers.
- [Batch Normalization](https://arxiv.org/abs/1502.03167) gives the original algorithm and inference transformation.
- [Rethinking “Batch” in BatchNorm](https://arxiv.org/abs/2105.07576) explores how the choice of batch affects the model.
- [Torchvision ResNet implementation](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py) shows how normalization and residual paths fit together.
