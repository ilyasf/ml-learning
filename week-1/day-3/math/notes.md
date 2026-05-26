# Chain Rule = Backpropagation — Notes

> Backpropagation — это просто chain rule применённый к вычислительному графу.

## Chain Rule (напоминание)

```
Если z = f(g(x)), то:
dz/dx = (dz/dg) * (dg/dx) = f'(g(x)) * g'(x)
```

## Простой пример: один нейрон

```
Входы:  x = 2, w = 3, b = 1
Forward: 
  u = x * w       = 6
  v = u + b        = 7
  L = v²           = 49

Backward (chain rule):
  dL/dv = 2v       = 14
  dL/du = dL/dv * dv/du = 14 * 1 = 14
  dL/dw = dL/du * du/dw = 14 * x = 14 * 2 = 28
  dL/db = dL/dv * dv/db = 14 * 1 = 14
```

Именно это вычисляет PyTorch при `.backward()`.

## Зачем нам градиенты?

Gradient descent: двигаем веса в сторону **убывания** loss:
```
w_new = w_old - lr * dL/dw
```

Градиент dL/dw показывает: "если увеличить w на ε, loss вырастет на dL/dw * ε".
Значит двигаться нужно в противоположную сторону.

## Вычислительный граф

```
x ──→ [× w] ──→ u ──→ [+ b] ──→ v ──→ [²] ──→ L
        ↑                  ↑
        w                  b

Backprop идёт справа налево, на каждом узле применяет chain rule.
```

## Производные базовых операций (нужно знать наизусть)

| Операция | Forward | Backward |
|----------|---------|----------|
| z = x + y | z | dL/dx = dL/dz, dL/dy = dL/dz |
| z = x * y | xy | dL/dx = dL/dz * y, dL/dy = dL/dz * x |
| z = x² | x² | dL/dx = dL/dz * 2x |
| z = exp(x) | eˣ | dL/dx = dL/dz * eˣ |
| z = log(x) | ln(x) | dL/dx = dL/dz / x |
| z = max(0,x) | ReLU | dL/dx = dL/dz if x>0 else 0 |

## Gradient Flow в нейросети

```
Loss ← Linear ← ReLU ← Linear ← ReLU ← Linear ← Input

Backprop:
dL/d(layer_n) → dL/d(layer_n-1) → ... → dL/d(layer_1)
```

На каждом шаге: локальный градиент * входящий градиент (chain rule).
