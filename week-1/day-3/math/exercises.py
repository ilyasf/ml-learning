"""
Day 3 — Chain Rule / Backprop Math Exercises
Считай градиенты вручную, потом проверяй через PyTorch.
"""
import torch
import math

print("=" * 50)
print("Day 3: Chain Rule Exercises")
print("=" * 50)

# ─────────────────────────────────────────────────
# Exercise 1: Chain rule вручную
# ─────────────────────────────────────────────────
print("\n[Exercise 1] Manual chain rule")

# f(x) = (2x + 3)⁴  при x = 1
# Найди df/dx вручную, затем проверь

def manual_grad_ex1(x_val: float) -> float:
    """
    f(x) = (2x + 3)⁴
    Hint: df/dx = 4*(2x+3)³ * 2
    """
    # TODO: реализуй
    return None

x_torch = torch.tensor(1.0, requires_grad=True)
f = (2 * x_torch + 3) ** 4
f.backward()

manual = manual_grad_ex1(1.0)
assert manual is not None, "Реализуй функцию"
assert abs(manual - x_torch.grad.item()) < 1e-4, \
    f"Manual: {manual}, PyTorch: {x_torch.grad.item()}"
print(f"  ✅ df/dx at x=1: manual={manual}, pytorch={x_torch.grad.item()}")

# ─────────────────────────────────────────────────
# Exercise 2: Градиент через два слоя
# ─────────────────────────────────────────────────
print("\n[Exercise 2] Two-layer gradient")

# Однонейронная сеть:
# h = relu(w1 * x)
# y = w2 * h
# L = (y - target)²
#
# Найди dL/dw1 при: x=2, w1=0.5, w2=3, target=4

def manual_dL_dw1(x, w1, w2, target):
    """
    Посчитай вручную через chain rule:
    dL/dw1 = dL/dy * dy/dh * dh/dw1
    """
    # TODO: реализуй шаг за шагом
    # h = relu(w1 * x) = max(0, w1*x)
    # y = w2 * h
    # L = (y - target)²
    # dL/dy = 2*(y - target)
    # dy/dh = w2
    # dh/dw1 = x (если w1*x > 0, иначе 0)
    return None

# PyTorch verification
x, w1, w2, target = 2.0, 0.5, 3.0, 4.0
w1_t = torch.tensor(w1, requires_grad=True)
w2_t = torch.tensor(w2, requires_grad=True)
x_t  = torch.tensor(x)

h = torch.relu(w1_t * x_t)
y = w2_t * h
L = (y - target) ** 2
L.backward()

manual = manual_dL_dw1(x, w1, w2, target)
assert manual is not None, "Реализуй функцию"
assert abs(manual - w1_t.grad.item()) < 1e-4, \
    f"Manual: {manual:.4f}, PyTorch: {w1_t.grad.item():.4f}"
print(f"  ✅ dL/dw1: manual={manual:.4f}, pytorch={w1_t.grad.item():.4f}")

# ─────────────────────────────────────────────────
# Exercise 3: Gradient Descent вручную
# ─────────────────────────────────────────────────
print("\n[Exercise 3] Manual Gradient Descent")

# Минимизируй f(x) = x² + 4x + 4 = (x+2)²
# Минимум очевидно при x = -2
# Реализуй gradient descent вручную (без PyTorch optimizer)

def gradient_descent(start_x: float, lr: float, steps: int) -> float:
    """
    Выполни gradient descent для f(x) = x² + 4x + 4.
    df/dx = 2x + 4
    Возвращай x после всех шагов.
    """
    x = start_x
    for _ in range(steps):
        # TODO: вычисли градиент и обнови x
        grad = None  # df/dx = ?
        x = None     # x = x - lr * grad
    return x

final_x = gradient_descent(start_x=10.0, lr=0.1, steps=100)
assert final_x is not None, "Реализуй функцию"
assert abs(final_x - (-2.0)) < 0.01, f"Должно сойтись к -2.0, got {final_x:.4f}"
print(f"  ✅ Converged to x={final_x:.4f} (expected -2.0)")

print("\n" + "=" * 50)
print("Chain rule exercises done!")
print("=" * 50)
