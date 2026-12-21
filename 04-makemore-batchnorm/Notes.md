# Makemore 3 — why a network can start out confidently wrong

[Lecture](https://youtu.be/P6sfmUTpUmc) · [Notebook](makemore_part3_bn.ipynb) · [Original source](https://github.com/karpathy/nn-zero-to-hero/tree/73c3fcc741f0ec104ca850b1fb0df90e7e8d4cde/lectures/makemore) · [Course index](../README.md)

An untrained model knows nothing about names. With 27 choices, assigning every character equal probability would cost about 3.296 nats. If the first minibatch costs much more, the model has already formed strong opinions. Before changing the learning rate or adding layers, find out where they came from.

## Start at the predictions · [00:04:19](https://youtu.be/P6sfmUTpUmc?t=259)

Imagine four logits [0, 0, 0, 0]. Any target costs ln(4). Change one score to 10. Now that class is almost certain. A different target will cost about 10. In the previous MLP we added hundreds of random contributions to each score. Even if the average score across random seeds is zero, any one prediction can be wildly uneven.

Shrink the final weight matrix and zero its bias. The loss curve no longer needs a long opening stretch just to undo the initial confidence. Setting the last weights exactly to zero would also give uniform predictions, but would block the signal to the hidden layer on the first step. Small nonzero values let learning start immediately.

## Look inside the hidden layer · [00:12:59](https://youtu.be/P6sfmUTpUmc?t=779)

The next problem hides behind apparently reasonable outputs. Tanh maps a large positive input to almost 1 and a large negative input to almost −1. Its derivative is $1-h^2$. A hidden unit at 0.999 transmits just 0.002 times the incoming gradient. Multiple saturated layers multiply those small factors.

Use a minibatch from the notebook. Look at the values entering tanh, then the values leaving it.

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

Making **every** parameter zero creates a different failure. Hidden units stay identical, hidden outputs vanish, and the zero readout prevents a gradient reaching earlier layers. The output bias can still learn overall letter frequencies. A falling loss can therefore coexist with a model that ignores its input.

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

The first linear bias disappears because subtracting the batch mean cancels any constant shift. The offset after normalization remains useful. The example tracks variance. The early notebook also demonstrates tracking standard deviation directly. Match the saved statistic to the inference formula. The later custom layer and the next article use corrected variance. PyTorch’s built-in BatchNorm uses the uncorrected variance in its training forward pass.

Training now mixes examples. A name’s prediction depends partly on the other names in its batch. This introduces noise that can regularize, but tiny or unrepresentative batches can make it troublesome. At generation time a single context cannot estimate its own variance. Freeze the running statistics, or after training compute them once using every training context with the final weights. Never calibrate on validation examples.

For inference we can even fold normalization into the preceding affine map. With $s=\gamma/\sqrt{v+\epsilon}$, multiply each output column of W by its s and replace b by $(b-\mu)s+\beta$. This works because the statistics are fixed. Convolution followed by BatchNorm uses the same idea per output channel.

## What a deeper network reveals · [01:04:50](https://youtu.be/P6sfmUTpUmc?t=3890)

Look at the repeated convolution, normalization and activation sequence inside ResNet. Many convolutions omit bias because normalization follows. Residual paths give information a route past the nonlinear branch. Initializing the last normalization scale of a residual branch to zero can make the block start close to the identity. That is a targeted use of zeros with a separate path for information.

The notebook’s shallow model went from about 2.168 validation loss to 2.13 after shrinking the readout, then roughly 2.10 after reducing saturation. The fan-in rule and BatchNorm gave similar losses. The important gain was learning how to keep a deeper stack trainable.

## Turn the model into instruments · [01:18:35](https://youtu.be/P6sfmUTpUmc?t=4715)

Build Linear, BatchNorm1d and Tanh as callable objects. Each stores its most recent output and exposes its parameters. A loop feeds the tensor through the list, and another gathers trainable tensors. Running means and variances are state that must survive inference, but SGD should never update them. The final layer needs small initial logits. When normalization follows the readout, reduce its gain instead of shrinking weights that normalization would immediately rescale.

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

## Further reading

- [Delving Deep into Rectifiers](https://arxiv.org/abs/1502.01852) derives initialization for rectifiers.
- [Batch Normalization](https://arxiv.org/abs/1502.03167) gives the original algorithm and inference transformation.
- [Rethinking “Batch” in BatchNorm](https://arxiv.org/abs/2105.07576) explores how the choice of batch affects the model.
- [Torchvision ResNet implementation](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py) shows how normalization and residual paths fit together.
