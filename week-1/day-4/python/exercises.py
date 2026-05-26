"""
Day 4 — First Neural Network
Обучи нейросеть аппроксимировать sin(x).
Запусти: python exercises.py
"""
import torch
import torch.nn as nn
import math

print("=" * 50)
print("Day 4: First Neural Network")
print("=" * 50)

# ─────────────────────────────────────────────────
# Exercise 1: Linear Layer с нуля
# ─────────────────────────────────────────────────
print("\n[Exercise 1] Linear Layer from scratch")

class MyLinear(nn.Module):
    """
    Реализуй linear layer без использования nn.Linear.
    y = x @ W.T + b
    """
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        # TODO: создай параметры W и b используя nn.Parameter
        # Hint: self.W = nn.Parameter(torch.randn(...) * 0.01)
        self.W = None  # shape: (out_features, in_features)
        self.b = None  # shape: (out_features,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: реализуй forward pass
        # y = x @ self.W.T + self.b
        return None

layer = MyLinear(4, 8)
x = torch.randn(16, 4)  # batch=16, features=4

if layer.W is not None:
    out = layer(x)
    assert out.shape == (16, 8), f"Expected (16,8), got {out.shape}"
    assert out.requires_grad, "Output должен иметь grad (параметры require_grad)"
    print("  ✅ MyLinear works!")
else:
    print("  ⬜ Implement MyLinear first")

# ─────────────────────────────────────────────────
# Exercise 2: Сеть для аппроксимации sin(x)
# ─────────────────────────────────────────────────
print("\n[Exercise 2] Approximate sin(x)")

# Данные: x от -π до π, y = sin(x)
X_train = torch.linspace(-math.pi, math.pi, 1000).unsqueeze(1)  # (1000, 1)
y_train = torch.sin(X_train)

# TODO: Создай нейросеть:
# Input(1) → Linear(32) → Tanh → Linear(32) → Tanh → Linear(1)
# Используй nn.Sequential

model = None  # замени None

# TODO: Создай MSE loss и Adam optimizer (lr=0.01)
criterion = None  # nn.MSELoss()
optimizer = None  # torch.optim.Adam(model.parameters(), lr=0.01)

if model is not None and criterion is not None and optimizer is not None:
    # Training loop
    losses = []
    for epoch in range(2000):
        optimizer.zero_grad()
        pred = model(X_train)
        loss = criterion(pred, y_train)
        loss.backward()
        optimizer.step()

        if epoch % 200 == 0:
            losses.append(loss.item())
            print(f"    Epoch {epoch:4d} | Loss: {loss.item():.6f}")

    final_loss = losses[-1]
    assert final_loss < 0.01, f"Loss должен быть < 0.01 после обучения, got {final_loss:.6f}"
    print(f"  ✅ Training complete! Final loss: {final_loss:.6f}")
else:
    print("  ⬜ Implement model, criterion, and optimizer first")

# ─────────────────────────────────────────────────
# Exercise 3: Сравни SGD vs Adam
# ─────────────────────────────────────────────────
print("\n[Exercise 3] SGD vs Adam")

def train_epochs(optimizer_class, lr, epochs=500):
    """Обучи простую сеть и верни финальный loss."""
    net = nn.Sequential(
        nn.Linear(1, 32), nn.Tanh(),
        nn.Linear(32, 32), nn.Tanh(),
        nn.Linear(32, 1)
    )
    opt = optimizer_class(net.parameters(), lr=lr)
    crit = nn.MSELoss()

    for _ in range(epochs):
        opt.zero_grad()
        loss = crit(net(X_train), y_train)
        loss.backward()
        opt.step()

    return loss.item()

sgd_loss = train_epochs(torch.optim.SGD, lr=0.01)
adam_loss = train_epochs(torch.optim.Adam, lr=0.01)

print(f"  SGD  final loss: {sgd_loss:.6f}")
print(f"  Adam final loss: {adam_loss:.6f}")
print(f"  {'✅ Adam wins (as expected)' if adam_loss < sgd_loss else '🤔 SGD did better — try different lr?'}")

print("\n" + "=" * 50)
print("Neural network exercises done!")
print("=" * 50)
