# Linear Algebra in ML — Notes

> Ты это знаешь. Цель — увидеть знакомые вещи в ML-нотации.

## Dot Product → Similarity

```
a · b = Σ aᵢbᵢ = ||a|| ||b|| cos(θ)
```

**В ML**: dot product измеряет похожесть двух векторов.
В attention механизме: `score(q, k) = q · k / √d` — насколько query похож на key.

## Matrix Multiplication → Linear Transformation

```
Y = XW,  где X: (n, d), W: (d, m) → Y: (n, m)
```

**В ML**: каждая строка X — это один пример (вектор фич).
W — это матрица весов. Умножение = применить трансформацию ко всем примерам одновременно.

Один linear layer нейросети:
```
output = input @ W + b
```
Это именно то что делает `torch.nn.Linear`.

## Transpose

```
(AB)ᵀ = BᵀAᵀ
```

**В ML**: часто видишь `X.T` или `X.transpose(-1, -2)` в attention:
```
attention = softmax(Q @ K.T / sqrt(d_k)) @ V
```

## Norms → Regularization

```
||w||₂ = √(Σ wᵢ²)   ← L2 norm
||w||₁ = Σ |wᵢ|      ← L1 norm
```

**В ML**:
- L2 regularization (weight decay): штрафует большие веса, предотвращает overfitting
- L1 regularization: делает веса sparse (много нулей)

## Eigenvalues → Understanding Training

```
Av = λv
```

**В ML**: собственные значения матрицы Гессиана (Hessian) показывают "кривизну" loss landscape.
Большие eigenvalues → крутые склоны → нужен маленький learning rate.
Именно поэтому Adam optimizer лучше SGD в большинстве случаев.

---

## Key Intuition

Вся нейросеть — это серия матричных умножений с нелинейностями между ними:

```
x → Linear → ReLU → Linear → ReLU → ... → Linear → output
     (x@W+b)  (max(0,x))
```

Если убрать нелинейности, несколько linear layers = один linear layer.
Нелинейности (ReLU, GELU и т.д.) делают сеть способной аппроксимировать любую функцию.
