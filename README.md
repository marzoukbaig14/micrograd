# micrograd

A scalar-valued automatic differentiation engine built from scratch in pure Python, 
with a small neural network library on top of it.

Implements backpropagation over a dynamically constructed computation graph. 
Every operation (`+`, `*`, `tanh`, `exp`, `**`) records itself in a graph of 
`Value` objects, and a single `loss.backward()` call propagates gradients through 
the entire network via the chain rule.

Built to understand what PyTorch's autograd is actually doing under the hood 
before using it as a black box.

## What's in here

- `engine.py` — the `Value` class: forward ops, backward closures, topological sort, backprop
- `nn.py` — `Neuron`, `Layer`, `MLP` built entirely on top of `Value`
- `demo.py` — full walkthrough: simple expressions → single neuron → training an MLP

## Usage

```python
from engine import Value

a = Value(2.0)
b = Value(-3.0)
c = a * b + a.tanh()
c.backward()

print(a.grad)   # dc/da
print(b.grad)   # dc/db
```

## Training a network

```python
from nn import MLP

model = MLP(3, [4, 4, 1])

xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0]

for step in range(100):
    ypred = [model(x) for x in xs]
    loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))
    for p in model.parameters():
        p.grad = 0.0
    loss.backward()
    for p in model.parameters():
        p.data += -0.05 * p.grad
```

## Inspired by
[Andrej Karpathy's micrograd](https://github.com/karpathy/micrograd)
