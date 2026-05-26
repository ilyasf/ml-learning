# Python for ML — Notes

## Numpy Essentials

```python
import numpy as np

# Создание массивов
a = np.array([1, 2, 3])           # 1D вектор, shape (3,)
A = np.array([[1, 2], [3, 4]])    # 2D матрица, shape (2, 2)
z = np.zeros((3, 4))              # матрица нулей
r = np.random.randn(3, 4)        # нормальное распределение

# Shape — всегда проверяй!
print(a.shape)   # (3,)
print(A.shape)   # (2, 2)

# Matrix multiplication — самая важная операция в ML
# y = X @ W  ←  это linear layer без bias
X = np.random.randn(32, 784)   # 32 примера, 784 фич (как MNIST)
W = np.random.randn(784, 128)  # веса: 784 → 128
y = X @ W                       # shape: (32, 128)
```

## Broadcasting

```python
# Broadcast: numpy "растягивает" меньший массив
a = np.array([1, 2, 3])   # shape (3,)
b = 2                      # скаляр
print(a + b)               # [3, 4, 5] — b broadcast к (3,)

# В ML это используется для добавления bias:
y = X @ W + b   # b shape (128,) broadcast к (32, 128)
```

## PyTorch vs Numpy

```python
import torch

# Почти то же самое, но с GPU поддержкой и autograd
t = torch.tensor([1.0, 2.0, 3.0])
t_gpu = t.cuda()   # перенести на GPU

# Основные отличия:
# - torch.Tensor вместо np.ndarray
# - .cuda() / .to(device) для GPU
# - requires_grad=True для автодифференцирования
```

## Type Hints (важно для ML кода)

```python
import torch
from torch import Tensor

def linear(x: Tensor, w: Tensor, b: Tensor) -> Tensor:
    return x @ w + b

# Помогает понимать что ожидает функция
# В ML коде всегда смотри на типы — это документация
```

## List Comprehensions

```python
# Вместо loop:
squares = [x**2 for x in range(10)]

# С условием:
evens = [x for x in range(20) if x % 2 == 0]

# В ML — для быстрого создания слоёв:
layers = [torch.nn.Linear(128, 128) for _ in range(6)]
```

---

## Key Insight

В нейросети почти всё сводится к:
```
output = input @ weights + bias
```
Linear algebra — это язык нейросетей. Каждый layer = матричное умножение.
