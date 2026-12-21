# Micrograd — how a neural network learns

[Lecture](https://youtu.be/VMj-3S1tku0) · [Notebook 1](micrograd_lecture_first_half_roughly.ipynb) · [Notebook 2](micrograd_lecture_second_half_roughly.ipynb) · [Original source](https://github.com/karpathy/nn-zero-to-hero/tree/73c3fcc741f0ec104ca850b1fb0df90e7e8d4cde/lectures/micrograd) · [Course index](../README.md)

Suppose a number buried in the middle of a program changes by a tiny amount. Will the final result go up or down? Once we can answer that for every weight in a neural network, training becomes a loop of small edits to those numbers. Micrograd makes the whole mechanism small enough to read.

### What we’re building

Imagine a function that takes three numbers and returns one number. We’ll specify the behavior we want by giving it four examples and saying which outputs should be close to +1 and which should be close to −1. We won’t tell it the formula. Instead, we’ll give it 41 adjustable numbers. The interesting question is how to move all 41 after seeing how badly the function did.

The program we’re about to write has two jobs. On the way forward it evaluates arithmetic and records how it got the result. On the way back it attaches one new number to each intermediate result. That number tells us how sensitive the final answer is to that intermediate. Once we have that machinery, changing the architecture or changing the error function won’t require deriving a new training algorithm.

Run the Python blocks in order. Everything through the first trained network uses the standard library. The final comparison uses PyTorch. A **scalar** here is one ordinary number. Starting with scalars lets us see every multiplication a larger library would hide inside a matrix.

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

### What the little h is doing

The derivative at a point is the limit of the difference quotient as h approaches zero. For our polynomial, expand the numerator before dividing.

$$
f(x+h)-f(x)=6xh+3h^2-4h
$$

Dividing by h gives $6x-4+3h$. At x = 3 the finite difference is 14 plus a small error of 3h. Now the extra digits in the Python result have an explanation. At x = −3 the slope is −22. At x = 2/3 the slope vanishes. A small positive step at that minimum still changes the output, but the change is proportional to the **square** of the step. The derivative describes only the first-order part.

Here is the same experiment with three inputs. Watch which number gets nudged and leave the other two alone.

```python
def expression(a, b, c):
    return a*b + c

point = [2., -3., 10.]
base = expression(*point)
for j in range(len(point)):
    perturbed = point.copy()
    perturbed[j] += h
    print(j, (expression(*perturbed) - base) / h)
```

The results are roughly −3, 2 and 1. Together they form the **gradient** of d with respect to (a,b,c). For simultaneous small moves, the change in d is approximately

$$
\Delta d \approx -3\Delta a + 2\Delta b + \Delta c.
$$

If a and b both move, the exact answer includes the extra product of their changes. That product is why moving a long way using the slope at the starting point can miss the mark.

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

### The chain rule has units

Suppose we know that an extra unit of e produces one extra unit of d. We also know that one extra unit of d decreases L by two. Multiplying those rates gives the effect of e on L. In derivative notation the intermediate d appears on opposite sides of the two fractions.

$$
\frac{\partial L}{\partial e}
=\frac{\partial L}{\partial d}\frac{\partial d}{\partial e}
=(-2)(1).
$$

Take the longer route from a. An increase of 0.01 in a decreases e by 0.03, which decreases d by 0.03, which increases L by 0.06. The two negative slopes cancel. We didn’t have to look inside the calculation of f to work out any of that. Each operation needs to know its own local slope and the sensitivity passed to its output.

Try one actual optimization step. We want to **increase** L in this little experiment. Start from the original leaves, move them together and recompute all intermediates. Changing a leaf does not retroactively recalculate numbers already stored in Python variables.

```python
def objective(a,b,c,f):
    return (a*b+c)*f

leaves = [2.,-3.,10.,-2.]
grad = [6.,-4.,-2.,4.]
moved = [v + .01*g for v,g in zip(leaves,grad)]
print(objective(*leaves), objective(*moved))
print("Predicted increase", .01*sum(g*g for g in grad))
```

The first-order prediction is an increase of 0.72. The actual result differs slightly because multiplication introduces interactions. The first-order change is positive because we added the gradient to the inputs, making the predicted change a sum of squares. Subtract the gradient instead and that prediction becomes negative. This is the reasoning behind gradient descent.

## A neuron is a short arithmetic program · [00:52:52](https://youtu.be/VMj-3S1tku0?t=3172)

A neuron computes $o=\tanh(x_1w_1+x_2w_2+b)$. With inputs (2, 0), weights (−3, 1) and bias about 6.88137, its inner sum is about 0.88137 and its output about 0.7071. The tanh slope is $1-o^2$, roughly 0.5. The first weight therefore gets derivative 1 and the second gets 0. An input of zero turns off that weight’s influence for this example. The derivative with respect to the second **input** is still 0.5.

We could expand tanh as $(e^{2x}-1)/(e^{2x}+1)$ and backpropagate through each tiny step. Or we can treat tanh as one operation and use the saved output. The choice of primitive changes the size of the graph while preserving the calculus.

It helps to sketch the graph before implementing the class.

```text
x1 ──┐
     × ── x1w1 ─┐
w1 ──┘          │
                + ── sum ─┐
x2 ──┐          │         + ── n ── tanh ── o
     × ── x2w2 ─┘    b ───┘
w2 ──┘
```

Starting at o, write 1 above the output. At n write 0.5. Both inputs of the last addition inherit that 0.5, so the bias is already finished. Continue through the other plus. Each multiplication now receives 0.5 at its output. Send half the weight to each input and half the input to each weight. The four results in order x₁, w₁, x₂, w₂ are −1.5, 1, 0.5 and 0. Notice how little of this procedure involved knowing what a neuron is. A product behaves exactly like a product anywhere else.

The graph also tells us what information to keep. Each value needs its numerical result and a place for a gradient, initially zero. Each operation must remember which values produced it. A leaf has no parents and no work to do on the way back. A label like x1 is useful for a drawing, but calculus only cares about the identity of the object. Two different weights can both currently store 2.0.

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

### Read a closure like a saved instruction

When Python evaluates `a * b` it calls `a.__mul__(b)`. The method constructs an output object and returns it. The nested function survives that return because the output stores a reference to it. When we later call `out.pull()`, that function still knows which a, b and out it belongs to. It reads the gradient that has arrived in the meantime. Calling it during the forward pass would be premature.

Here’s the earlier graph using the engine. The last column of the hand calculation should now appear directly on the objects.

```python
a,b,c,f = [Value(v) for v in leaves]
e = a*b
d = e+c
L = d*f
L.backward()
for name, node in zip("abcfedL", [a,b,c,f,e,d,L]):
    print(name, node.data, node.grad)
```

The list built by visit is a **topological ordering**. In this example a valid order is a, b, e, c, d, f, L. There are other valid orders. What matters is that each input appears before everything that consumes it. Running the list backward means the gradient on an intermediate is complete by the time its own rule reads it.

### A bug that a chain of operations won’t expose

Consider $y=(x+1)(2x)$ at x = 3. The left factor is 4 and the right factor is 6. The path through the left factor gives x a contribution of 6. The other path gives 4 times 2, or 8. We need both.

```python
x = Value(3.)
left = x + 1
right = 2*x
y = left*right
y.backward()
print(y.data, x.grad)  # 24, 14
```

If we recursively propagated into x immediately on reaching it, a shared intermediate could pass back a partial derivative and then get visited again. Scheduling each operation once and accumulating incoming contributions are two separate requirements. Both matter for networks because every training example reuses the same weights.

### Replace one primitive with several

To see what a library implementer can choose, extend the class with exp and constant powers. These methods return ordinary Value objects, so any expression built from them works with the same backward traversal.

```python
def power(self,k):
    out = Value(self.data**k, (self,))
    def pull():
        self.grad += k * self.data**(k-1) * out.grad
    out.pull = pull
    return out

def exponential(self):
    out = Value(math.exp(self.data), (self,))
    def pull():
        self.grad += out.data * out.grad
    out.pull = pull
    return out

Value.__pow__ = power
Value.exp = exponential
Value.__neg__ = lambda self: self * -1
Value.__sub__ = lambda self,b: self + (-b)
Value.__rsub__ = lambda self,b: b + (-self)
Value.__truediv__ = lambda self,b: self * b**-1
Value.__rtruediv__ = lambda self,b: b * self**-1

n = Value(0.881373587)
u = (2*n).exp()
o = (u-1)/(u+1)
o.backward()
print(o.data, n.grad)
```

Here u feeds both the numerator and the denominator. The numerator path contributes $1/(u+1)$ and the denominator path contributes $-(u-1)/(u+1)^2$. Combine them and multiply by the derivative of exp(2n), which is 2u. The result is $4u/(u+1)^2$, equal to $1-o^2$. Building a primitive for tanh saves intermediates and lets the implementation avoid overflowing exp at large positive inputs. We’ll use the primitive for training.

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

### Follow one training iteration

The first group in net contains four pairs of a weight list and a bias. Each weight list has length three. The expression inside sum starts from the bias object and adds one product per coordinate. A single call to predict therefore creates four hidden outputs, passes those to another four neurons and finally obtains a single signed prediction.

Suppose that prediction is 0.2 and its target is 1. The error is −0.8 and its squared contribution is 0.64. Differentiating the square sends −1.6 to the prediction. The last tanh multiplies this by $1-0.2^2=0.96$. That gives −1.536 at the final preactivation. A positive learning rate and a negative derivative will increase the final bias on behalf of this example. Another example with target −1 might want the opposite. The loss adds their votes.

There are two kinds of objects to distinguish when running the loop again. The parameter objects persist. Every sum, product and tanh output is newly constructed. Clearing only the persistent parameter gradients works because the temporary objects start fresh. Calling backward repeatedly on the same saved graph with this small engine would also require clearing the intermediate gradients.

Inspect the four predictions. A result close to the four labels shows the network can fit these examples. We have learned almost nothing about new inputs. To say anything about generalization we would need examples that played no part in choosing the weights. That distinction becomes important once we start training on names.

## Where PyTorch takes over · [02:14:03](https://youtu.be/VMj-3S1tku0?t=8043)

In PyTorch a tensor with requires_grad enabled plays the role of Value. Compute the neuron with tensor arithmetic, call backward on the scalar output and inspect the leaf tensors’ grad fields. One matrix multiplication can stand for thousands of scalar operations. Underneath, a backward rule still consumes an upstream derivative and saved forward values. The lecture follows tanh down to its native implementation to make that connection concrete.

The published micrograd library separates the arithmetic engine from Module, Neuron, Layer and MLP. It uses ReLU in hidden layers and can leave the final score linear. Its classification demo combines a margin loss with a weight penalty. The small scalar engine remains useful precisely because you can trace every dependency.

### The same neuron with four tensor leaves

```python
import torch

x1,w1,x2,w2,bias = [torch.tensor(v,dtype=torch.float64,requires_grad=True)
                     for v in (2.,-3.,0.,1.,6.881373587)]
output = torch.tanh(x1*w1 + x2*w2 + bias)
output.backward()
print(output.item(), [round(t.grad.item(),4) for t in (x1,w1,x2,w2,bias)])
```

PyTorch records the operations because these floating-point inputs ask for gradients. The result has an associated backward function. Calling backward on the scalar supplies the initial one. The leaves keep their accumulated derivatives, while most intermediates release the information after use. The numbers should look familiar even though our Python closures have been replaced by library code.

If you follow the native tanh rule, its important inputs are the saved result and the gradient flowing in. This is the same economy we used in Value.tanh. Libraries spend a great deal of engineering effort on how to apply that rule efficiently across devices and data types. The chain rule itself survived the move from five numbers to millions.

## Further reading

- [Companion exercise](https://colab.research.google.com/drive/1FPTx1RXtBfc4MaTkf7viZZD4U2F9gtKN) gives you another expression to differentiate.

- [Micrograd engine](https://github.com/karpathy/micrograd/blob/master/micrograd/engine.py) and [network layers](https://github.com/karpathy/micrograd/blob/master/micrograd/nn.py) show how the notebook becomes a library.
- [CS231n on backpropagation](https://cs231n.github.io/optimization-2/) develops the circuit interpretation with more examples.
- [PyTorch autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html) explains graph construction and saved tensors.
