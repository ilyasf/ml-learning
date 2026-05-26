# PyTorch Autograd — Notes

## Computation Graph

PyTorch строит граф вычислений на лету (dynamic graph).
Каждая операция над тензором с `requires_grad=True` записывается.

```python
import torch

x = torch.tensor(3.0, requires_grad=True)
y = x ** 2       # y = x²
z = y * 2 + 1    # z = 2x² + 1

# PyTorch запомнил: z зависит от y, y зависит от x
# Граф: x → y → z

z.backward()     # вычислить dz/dx через chain rule
print(x.grad)    # dz/dx = 4x = 12.0
```

## Chain Rule в коде

```python
# Функция: z = (x * w + b)²
# dz/dw = 2(x*w+b) * x   ← chain rule

x = torch.tensor(2.0)
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

z = (x * w + b) ** 2   # = (2*3+1)² = 49

z.backward()
print(w.grad)  # dz/dw = 2*(2*3+1)*2 = 28
print(b.grad)  # dz/db = 2*(2*3+1)*1 = 14
```

## Training Loop Pattern

```python
# Стандартный паттерн — запомни его
optimizer = torch.optim.SGD([w, b], lr=0.01)

for epoch in range(100):
    # 1. Forward pass
    output = model(X)
    
    # 2. Compute loss
    loss = criterion(output, y_true)
    
    # 3. Zero gradients (ВАЖНО: иначе накапливаются)
    optimizer.zero_grad()
    
    # 4. Backward pass (вычислить градиенты)
    loss.backward()
    
    # 5. Update weights
    optimizer.step()
```

## Зачем zero_grad()?

PyTorch по умолчанию **накапливает** градиенты (прибавляет к `.grad`).
Если не обнулять — градиенты суммируются за несколько шагов.
Это полезно иногда (gradient accumulation), но обычно нежелательно.

## detach() и no_grad()

```python
# Когда НЕ нужно считать градиенты (inference, evaluation):
with torch.no_grad():
    output = model(X)   # быстрее, меньше памяти

# Получить numpy из тензора с градиентом:
value = tensor.detach().numpy()
```
