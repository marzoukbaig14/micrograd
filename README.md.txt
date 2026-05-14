# micrograd

A scalar-valued autograd engine implemented from scratch in pure Python.

Implements backpropagation over a dynamically built computation graph,
supporting `+`, `*`, `tanh`, `exp`, `**` operations with full chain rule
gradient computation. Includes a small neural network library (Neuron,
Layer, MLP) built on top of the engine.

Built to understand what PyTorch's autograd is actually doing under the hood.

## Usage

```python
from micrograd.engine import Value

x = Value(2.0)
y = Value(-3.0)
z = x * y + x.tanh()
z.backward()

print(x.grad)  # dz/dx
print(y.grad)  # dz/dy
```

## Training a neural net

```python
from micrograd.nn import MLP

model = MLP(3, [4, 4, 1])
xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5]]
ys = [1.0, -1.0]

for step in range(100):
    ypred = [model(x) for x in xs]
    loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))
    for p in model.parameters():
        p.grad = 0.0
    loss.backward()
    for p in model.parameters():
        p.data += -0.01 * p.grad
```

## Inspired by
[Andrej Karpathy's micrograd](https://github.com/karpathy/micrograd)