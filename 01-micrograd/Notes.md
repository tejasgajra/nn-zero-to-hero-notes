# Micrograd — how a neural network learns

[Lecture](https://youtu.be/VMj-3S1tku0) · [Notebook 1](micrograd_lecture_first_half_roughly.ipynb) · [Notebook 2](micrograd_lecture_second_half_roughly.ipynb) · [Original source](https://github.com/karpathy/nn-zero-to-hero/tree/73c3fcc741f0ec104ca850b1fb0df90e7e8d4cde/lectures/micrograd) · [Course index](../README.md)

Suppose a number buried in the middle of a program changes by a tiny amount. Will the final result go up or down? Once we can answer that for every weight in a neural network, training becomes a loop of small edits to those numbers. Micrograd makes the whole mechanism small enough to read.

## Change one thing at a time · [00:08:08](https://youtu.be/VMj-3S1tku0?t=488)

Take $f(x)=3x^2-4x+5$. Near 3 its slope is 14. We can discover that without symbolic calculus by nudging x a little.

```python
def f(x):
    return 3*x*x - 4*x + 5

h = 1e-5
print((f(3 + h) - f(3)) / h)  # about 14
```

Large h measures a slope over too wide an interval. Extremely small h loses accuracy when two nearly equal floating-point numbers are subtracted. Plotting the curve helps explain why the slope changes sign. Stepping right raises the output on one side of the minimum and lowers it on the other.

Now take $d=ab+c$. Change a while holding b and c still. Each unit of a buys b units of d, so its partial derivative is b. Similarly the other two derivatives are a and 1. Numerically perturbing millions of separate parameters would require millions of forward evaluations. A single reverse traversal can reuse the work.

## Give numbers a memory · [00:19:09](https://youtu.be/VMj-3S1tku0?t=1149)

Wrap each scalar in a Value. Along with its data, store the operation that created it and references to its immediate inputs. Python’s special methods let us write ordinary arithmetic while constructing this directed acyclic graph. In the notebook, Graphviz draws each value with its label, numerical data and gradient. Separate operation nodes make it easy to see which inputs feed which result.

Try a concrete graph. Let a = 2, b = −3, c = 10 and f = −2. Compute e = ab = −6, d = e + c = 4 and L = df = −8. Start at the right edge with ∂L/∂L = 1.

| Node | How it affects L | Derivative |
|---|---|---:|
| d | multiplication by f | −2 |
| f | multiplication by d | 4 |
| e and c | each feeds the sum with slope one | −2 each |
| a | its local slope b times the derivative at e | 6 |
| b | its local slope a times the derivative at e | −4 |

Increase a by 0.01 alone and L rises by 0.06. If we wanted a larger L we could move all leaves a small distance along their gradients. In training we usually define a loss to minimize, so we reverse that sign.

## A neuron is a short arithmetic program · [00:52:52](https://youtu.be/VMj-3S1tku0?t=3172)

A neuron computes $o=\tanh(x_1w_1+x_2w_2+b)$. With inputs (2, 0), weights (−3, 1) and bias about 6.88137, its inner sum is about 0.88137 and its output about 0.7071. The tanh slope is $1-o^2$, roughly 0.5. The first weight therefore gets derivative 1 and the second gets 0. An input of zero turns off that weight’s influence for this example. The derivative with respect to the second **input** is still 0.5.

We could expand tanh as $(e^{2x}-1)/(e^{2x}+1)$ and backpropagate through each tiny step. Or we can treat tanh as one operation and use the saved output. The choice of primitive changes the size of the graph while preserving the calculus.

## Teach each operation one local rule · [01:09:02](https://youtu.be/VMj-3S1tku0?t=4142)

Here is a compact engine for the operations needed below. A closure remembers the operands and reads the output gradient when its turn arrives. Addition sends the incoming derivative to both sides. Multiplication also multiplies by the opposite operand.

```python
import math

class Value:
    def __init__(self, data, parents=()):
        self.data, self.grad = data, 0.0
        self.parents = parents
        self.pull = lambda: None

    def __add__(self, other):
        b = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + b.data, (self, b))
        def pull():
            self.grad += out.grad
            b.grad += out.grad
        out.pull = pull
        return out

    __radd__ = __add__

    def __mul__(self, other):
        b = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * b.data, (self, b))
        def pull():
            self.grad += b.data * out.grad
            b.grad += self.data * out.grad
        out.pull = pull
        return out

    __rmul__ = __mul__

    def tanh(self):
        out = Value(math.tanh(self.data), (self,))
        def pull():
            self.grad += (1 - out.data**2) * out.grad
        out.pull = pull
        return out

    def backward(self):
        seen, order = set(), []
        def visit(v):
            if v in seen:
                return
            seen.add(v)
            for parent in v.parents:
                visit(parent)
            order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            v.pull()
```

Why the traversal? If two branches share a node, both branches need to finish contributing before that node passes anything upstream. Visiting parents first and then reversing the list achieves precisely this. The visited set schedules each node once. The two additions inside pull still run independently. For x times x both operands point to the same object, so x receives x + x. Replacing either accumulation with assignment silently loses a path.

The notebook adds powers, negation, subtraction, division and exp. For a constant exponent k, multiply the upstream signal by $kx^{k-1}$. This gives reciprocals at k = −1. Division becomes multiplication by a reciprocal, and subtraction becomes addition after multiplying by −1. Reverse operators handle expressions like 2 times a Value when Python tries the ordinary number first.

## From one neuron to a trainable network · [01:43:55](https://youtu.be/VMj-3S1tku0?t=6235)

A layer is several independent neurons reading the same input. A multilayer perceptron feeds the resulting list to the next layer. The shape 3 → 4 → 4 → 1 uses 16 + 20 + 5 = 41 parameters including biases. Each example builds a fresh path through the same parameter objects.

```python
import random
random.seed(42)

def layer(nin, nout):
    return [([Value(random.uniform(-1, 1)) for _ in range(nin)], Value(0.0))
            for _ in range(nout)]

net = [layer(3, 4), layer(4, 4), layer(4, 1)]
params = [v for group in net for w, b in group for v in [*w, b]]

def predict(x):
    for group in net:
        x = [sum((wi*xi for wi, xi in zip(w, x)), b).tanh() for w, b in group]
    return x[0]

xs = [[2, 3, -1], [3, -1, .5], [.5, 1, 1], [1, 1, -1]]
ys = [1, -1, -1, 1]
for step in range(100):
    errors = [predict(x) + (-y) for x, y in zip(xs, ys)]
    loss = sum(e*e for e in errors)
    for p in params:
        p.grad = 0.0
    loss.backward()
    for p in params:
        p.data -= .05 * p.grad
print([round(predict(x).data, 3) for x in xs])
```

Squaring keeps opposite errors from cancelling. The sum lets every example vote on every parameter. Clear the old gradients before the next backward pass because accumulation also persists across iterations. A step that's too large can throw tanh into a nearly flat region. A tiny step barely changes the predictions.

## Where PyTorch takes over · [02:14:03](https://youtu.be/VMj-3S1tku0?t=8043)

In PyTorch a tensor with requires_grad enabled plays the role of Value. Compute the neuron with tensor arithmetic, call backward on the scalar output and inspect the leaf tensors’ grad fields. One matrix multiplication can stand for thousands of scalar operations. Underneath, a backward rule still consumes an upstream derivative and saved forward values. The lecture follows tanh down to its native implementation to make that connection concrete.

The published micrograd library separates the arithmetic engine from Module, Neuron, Layer and MLP. It uses ReLU in hidden layers and can leave the final score linear. Its classification demo combines a margin loss with a weight penalty. The small scalar engine remains useful precisely because you can trace every dependency.

## Further reading

- [Micrograd engine](https://github.com/karpathy/micrograd/blob/master/micrograd/engine.py) and [network layers](https://github.com/karpathy/micrograd/blob/master/micrograd/nn.py) show how the notebook becomes a library.
- [CS231n on backpropagation](https://cs231n.github.io/optimization-2/) develops the circuit interpretation with more examples.
- [PyTorch autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html) explains graph construction and saved tensors.
