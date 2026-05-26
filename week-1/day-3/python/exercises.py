"""
Day 3 — PyTorch Autograd Exercises
Цель: понять как PyTorch считает градиенты автоматически.
"""
import torch

print("=" * 50)
print("Day 3: Autograd Exercises")
print("=" * 50)

# ─────────────────────────────────────────────────
# Exercise 1: Первый градиент
# ─────────────────────────────────────────────────
print("\n[Exercise 1] First Gradient")

x = torch.tensor(4.0, requires_grad=True)

# TODO: Вычисли y = x³ - 2x² + 1
y = None  # замени None

# TODO: Вызови backward
# TODO: Найди x.grad (аналитически: dy/dx = 3x² - 4x = 3*16 - 16 = 32)
# your code here

expected_grad = 3 * 4**2 - 4 * 4  # = 32
assert x.grad is not None, "Вызови y.backward()"
assert torch.isclose(x.grad, torch.tensor(expected_grad * 1.0)), \
    f"Expected grad={expected_grad}, got {x.grad.item()}"
print(f"  ✅ dy/dx at x=4: {x.grad.item()} (expected {expected_grad})")

# ─────────────────────────────────────────────────
# Exercise 2: Градиент для матричного умножения
# ─────────────────────────────────────────────────
print("\n[Exercise 2] Gradient through matmul")

W = torch.randn(3, 2, requires_grad=True)
x = torch.randn(2)

# TODO: Вычисли y = W @ x (matrix-vector product)
y = None  # замени None

# TODO: Вычисли scalar loss = y.sum() и вызови backward
loss = None  # замени None

# Ожидаемый grad_W: каждая строка = x (потому что d(Wx)/dW_ij = x_j)
assert W.grad is not None, "Вызови backward"
assert W.grad.shape == (3, 2), f"grad W shape должен быть (3,2), got {W.grad.shape}"
print(f"  ✅ W.grad shape: {W.grad.shape}")

# ─────────────────────────────────────────────────
# Exercise 3: Накопление градиентов (типичный баг)
# ─────────────────────────────────────────────────
print("\n[Exercise 3] Gradient Accumulation Bug")

w = torch.tensor(2.0, requires_grad=True)

for step in range(3):
    loss = w ** 2
    loss.backward()

# БЕЗ zero_grad градиенты накопились!
# dL/dw = 2w = 4, но за 3 шага накопилось 4+4+4=12
print(f"  Gradient after 3 backward() calls WITHOUT zero_grad: {w.grad.item()}")
assert w.grad.item() == 12.0, "Должно быть 12 — градиенты накопились"

# TODO: Теперь исправь — обнуляй градиент перед каждым шагом
w2 = torch.tensor(2.0, requires_grad=True)
for step in range(3):
    # TODO: обнули градиент
    loss = w2 ** 2
    loss.backward()

assert w2.grad.item() == 4.0, f"После zero_grad должно быть 4.0, got {w2.grad.item()}"
print(f"  ✅ Gradient with zero_grad: {w2.grad.item()} (correct!)")

# ─────────────────────────────────────────────────
# Exercise 4: Ручной vs автоматический градиент
# ─────────────────────────────────────────────────
print("\n[Exercise 4] Manual vs Autograd comparison")

def sigmoid(x):
    return 1 / (1 + torch.exp(-x))

def sigmoid_derivative_manual(x_val: float) -> float:
    """
    Аналитическая производная sigmoid:
    d/dx sigmoid(x) = sigmoid(x) * (1 - sigmoid(x))
    """
    # TODO: реализуй
    return None

x_val = 1.5
x_torch = torch.tensor(x_val, requires_grad=True)
y_torch = sigmoid(x_torch)
y_torch.backward()

manual_grad = sigmoid_derivative_manual(x_val)
auto_grad = x_torch.grad.item()

assert manual_grad is not None, "Реализуй sigmoid_derivative_manual"
assert abs(manual_grad - auto_grad) < 1e-6, \
    f"Manual: {manual_grad:.6f}, Auto: {auto_grad:.6f} — должны совпадать"
print(f"  ✅ Manual grad: {manual_grad:.6f}, AutoGrad: {auto_grad:.6f} — match!")

print("\n" + "=" * 50)
print("Autograd exercises done!")
print("=" * 50)
