"""
Day 2 — Python for ML Exercises
Запусти: python exercises.py
Все assert должны проходить — тогда ты всё понял.
"""

import numpy as np
import torch

print("=" * 50)
print("Day 2: Python for ML Exercises")
print("=" * 50)

# ─────────────────────────────────────────────────
# Exercise 1: Numpy basics
# ─────────────────────────────────────────────────
print("\n[Exercise 1] Numpy basics")

# TODO: Создай матрицу 4x3 из случайных чисел (нормальное распределение)
A = None  # замени None

# TODO: Создай вектор b размером (3,) из единиц
b = None  # замени None

# TODO: Вычисли y = A @ b (матрица-вектор умножение)
y = None  # замени None

# Проверка
assert A is not None and A.shape == (4, 3), "A должна иметь shape (4, 3)"
assert b is not None and b.shape == (3,), "b должна иметь shape (3,)"
assert y is not None and y.shape == (4,), f"y должна иметь shape (4,), got {y.shape if y is not None else None}"
print("  ✅ Exercise 1 passed!")

# ─────────────────────────────────────────────────
# Exercise 2: Broadcasting
# ─────────────────────────────────────────────────
print("\n[Exercise 2] Broadcasting")

# Имитируем batch: 8 примеров, 4 фичи
X = np.random.randn(8, 4)
bias = np.array([0.1, 0.2, 0.3, 0.4])  # shape (4,)

# TODO: Добавь bias к каждой строке X (используй broadcasting, без loop)
X_biased = None  # замени None

assert X_biased is not None and X_biased.shape == (8, 4), "X_biased должна иметь shape (8, 4)"
assert np.allclose(X_biased[0] - X[0], bias), "Bias не добавлен правильно"
print("  ✅ Exercise 2 passed!")

# ─────────────────────────────────────────────────
# Exercise 3: Linear Layer from scratch
# ─────────────────────────────────────────────────
print("\n[Exercise 3] Linear Layer")

def linear_layer(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Реализуй linear layer: output = X @ W + b
    X: (batch_size, in_features)
    W: (in_features, out_features)
    b: (out_features,)
    return: (batch_size, out_features)
    """
    # TODO: реализуй
    return None  # замени None

X = np.random.randn(16, 32)   # 16 примеров, 32 входных фичи
W = np.random.randn(32, 64)   # → 64 выходных фичи
b = np.zeros(64)

result = linear_layer(X, W, b)
assert result is not None and result.shape == (16, 64), f"Expected shape (16, 64), got {result.shape if result is not None else None}"
print("  ✅ Exercise 3 passed!")

# ─────────────────────────────────────────────────
# Exercise 4: PyTorch tensors
# ─────────────────────────────────────────────────
print("\n[Exercise 4] PyTorch Tensors")

# TODO: Создай torch tensor из numpy массива X
X_np = np.array([[1.0, 2.0], [3.0, 4.0]])
X_torch = None  # замени None — используй torch.from_numpy или torch.tensor

# TODO: Вычисли сумму всех элементов (используй .sum())
total = None  # замени None

assert X_torch is not None and isinstance(X_torch, torch.Tensor), "X_torch должен быть torch.Tensor"
assert total is not None and float(total) == 10.0, f"Сумма должна быть 10.0, got {total}"
print("  ✅ Exercise 4 passed!")

# ─────────────────────────────────────────────────
# Exercise 5: GPU check (бонус)
# ─────────────────────────────────────────────────
print("\n[Exercise 5] GPU (bonus)")

if torch.cuda.is_available():
    # TODO: Создай random tensor 1000x1000 и перенеси на GPU
    t = None  # замени None — torch.randn(...).cuda()

    # TODO: Вычисли матричное умножение t @ t.T
    result = None  # замени None

    if t is not None and result is not None:
        assert result.shape == (1000, 1000), "Неправильный shape"
        print(f"  ✅ GPU matmul passed! Device: {result.device}")
    else:
        print("  ⬜ GPU exercise not implemented yet")
else:
    print("  ⬜ No GPU available, skipping")

print("\n" + "=" * 50)
print("Done! Fix any ❌ before moving to Day 3.")
print("=" * 50)
