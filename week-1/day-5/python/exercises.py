"""
Day 5 — Implement Micrograd (Karpathy style)

Реализуй минимальный autograd engine — класс Value.
Это то что делает PyTorch, но в ~50 строках.

После реализации все assert должны проходить.
"""

import math

class Value:
    """
    Хранит скаляр и его градиент.
    Строит computation graph для backpropagation.
    """

    def __init__(self, data: float, _children=(), _op='', label=''):
        self.data = data
        self.grad = 0.0            # градиент (инициализируем 0)
        self._backward = lambda: None  # функция для backprop
        self._prev = set(_children)    # предыдущие узлы в графе
        self._op = _op             # операция которая создала этот узел
        self.label = label

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # ─── Арифметика ───────────────────────────────

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            # TODO: dL/dself = dL/dout * 1
            # TODO: dL/dother = dL/dout * 1
            pass  # замени pass реализацией

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            # TODO: dL/dself = dL/dout * other.data
            # TODO: dL/dother = dL/dout * self.data
            pass  # замени pass реализацией

        out._backward = _backward
        return out

    def __pow__(self, exp: float):
        out = Value(self.data ** exp, (self,), f'**{exp}')

        def _backward():
            # TODO: d(x^n)/dx = n * x^(n-1)
            pass  # замени pass реализацией

        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0, self.data), (self,), 'relu')

        def _backward():
            # TODO: grad проходит только если data > 0
            pass  # замени pass реализацией

        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), 'tanh')

        def _backward():
            # TODO: d(tanh(x))/dx = 1 - tanh(x)²
            pass  # замени pass реализацией

        out._backward = _backward
        return out

    # ─── Backward pass ────────────────────────────

    def backward(self):
        """
        Запустить backpropagation от этого узла.
        Используем топологическую сортировку чтобы
        обойти граф в правильном порядке.
        """
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        self.grad = 1.0  # dL/dL = 1
        for node in reversed(topo):
            node._backward()

    # ─── Вспомогательные операторы ────────────────

    def __neg__(self):         return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other):  return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1


# ─────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────
print("=" * 50)
print("Day 5: Micrograd Tests")
print("=" * 50)

print("\n[Test 1] Addition backward")
a = Value(3.0)
b = Value(4.0)
c = a + b         # c = 7
c.backward()
assert abs(a.grad - 1.0) < 1e-5, f"dc/da should be 1, got {a.grad}"
assert abs(b.grad - 1.0) < 1e-5, f"dc/db should be 1, got {b.grad}"
print("  ✅ Addition gradients correct")

print("\n[Test 2] Multiplication backward")
a = Value(3.0)
b = Value(4.0)
c = a * b         # c = 12
c.backward()
assert abs(a.grad - 4.0) < 1e-5, f"dc/da should be 4 (=b), got {a.grad}"
assert abs(b.grad - 3.0) < 1e-5, f"dc/db should be 3 (=a), got {b.grad}"
print("  ✅ Multiplication gradients correct")

print("\n[Test 3] Chain rule: c = (a + b) * a")
a = Value(2.0)
b = Value(3.0)
c = (a + b) * a   # c = 5 * 2 = 10
c.backward()
# dc/da = a + b + a = 2*a + b = 4+3 = 7
# dc/db = a = 2
assert abs(a.grad - 7.0) < 1e-5, f"dc/da should be 7, got {a.grad}"
assert abs(b.grad - 2.0) < 1e-5, f"dc/db should be 2, got {b.grad}"
print("  ✅ Chain rule correct")

print("\n[Test 4] Tanh activation")
x = Value(0.0)
y = x.tanh()
y.backward()
# d(tanh(0))/dx = 1 - tanh(0)² = 1 - 0 = 1
assert abs(x.grad - 1.0) < 1e-5, f"d(tanh(0))/dx should be 1, got {x.grad}"
print("  ✅ Tanh gradient correct")

print("\n[Test 5] Compare with PyTorch")
import torch

# Same computation: L = (a * b + a) ** 2
a_val, b_val = 2.0, 3.0
a_t = torch.tensor(a_val, requires_grad=True)
b_t = torch.tensor(b_val, requires_grad=True)
L_t = (a_t * b_t + a_t) ** 2
L_t.backward()

a_v = Value(a_val)
b_v = Value(b_val)
L_v = (a_v * b_v + a_v) ** 2
L_v.backward()

assert abs(a_v.grad - a_t.grad.item()) < 1e-4, \
    f"dL/da: micrograd={a_v.grad:.4f}, pytorch={a_t.grad.item():.4f}"
assert abs(b_v.grad - b_t.grad.item()) < 1e-4, \
    f"dL/db: micrograd={b_v.grad:.4f}, pytorch={b_t.grad.item():.4f}"
print(f"  ✅ Matches PyTorch! dL/da={a_v.grad:.4f}, dL/db={b_v.grad:.4f}")

print("\n" + "=" * 50)
print("🎉 Micrograd complete! You implemented backprop from scratch.")
print("=" * 50)
