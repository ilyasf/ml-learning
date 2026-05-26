"""
Day 6 — Bigram Language Model

Построй простейшую языковую модель которая учится предсказывать
следующую букву в имени.

Датасет: скачай names.txt из https://github.com/karpathy/makemore/blob/master/names.txt
Положи его рядом: week-1/day-6/python/names.txt
"""

import torch
import torch.nn.functional as F
import random
import os

print("=" * 50)
print("Day 6: Bigram Language Model")
print("=" * 50)

# Загрузка данных
data_path = os.path.join(os.path.dirname(__file__), "names.txt")
if not os.path.exists(data_path):
    print("⚠️  names.txt not found!")
    print("   Скачай: https://raw.githubusercontent.com/karpathy/makemore/master/names.txt")
    print("   Положи в: week-1/day-6/python/names.txt")
    # Создадим маленький fake dataset для теста
    words = ["emma", "olivia", "ava", "isabella", "sophia", "mia", "charlotte"]
    print(f"   Using {len(words)} example words for now.\n")
else:
    words = open(data_path).read().splitlines()
    print(f"  Loaded {len(words)} names\n")

# ─────────────────────────────────────────────────
# Part 1: Bigram counts (statistical approach)
# ─────────────────────────────────────────────────
print("[Part 1] Statistical Bigram Model")

# Все уникальные символы + специальный токен '.' для начала/конца
chars = sorted(set(''.join(words)))
chars = ['.'] + chars
stoi = {c: i for i, c in enumerate(chars)}  # char → index
itos = {i: c for c, i in stoi.items()}       # index → char
vocab_size = len(chars)
print(f"  Vocabulary size: {vocab_size} chars")

# TODO: Заполни матрицу N где N[i][j] = сколько раз символ j идёт после i
N = torch.zeros((vocab_size, vocab_size), dtype=torch.int32)

for w in words:
    chs = ['.'] + list(w) + ['.']  # добавляем start/end токены
    for ch1, ch2 in zip(chs, chs[1:]):
        # TODO: увеличь N[stoi[ch1]][stoi[ch2]] на 1
        pass  # замени pass

# TODO: Создай матрицу вероятностей P из N
# P[i] = вероятности следующего символа после i
# Hint: normalize each row (добавь 1 для smoothing: N + 1)
P = None  # замени None — (vocab_size, vocab_size) матрица вероятностей

def generate_name_statistical(P, itos, stoi, max_len=20):
    """Сгенерируй имя sampling из матрицы вероятностей P."""
    name = []
    idx = stoi['.']  # начинаем с start токена
    for _ in range(max_len):
        # TODO: sample следующий символ из P[idx]
        # Hint: torch.multinomial(P[idx], 1).item()
        next_idx = None  # замени None
        if next_idx == stoi['.']: break
        name.append(itos[next_idx])
        idx = next_idx
    return ''.join(name)

if P is not None:
    print("  Generated names (statistical):")
    for _ in range(5):
        print(f"    {generate_name_statistical(P, itos, stoi)}")
else:
    print("  ⬜ Implement P matrix first")

# ─────────────────────────────────────────────────
# Part 2: Neural Bigram Model
# ─────────────────────────────────────────────────
print("\n[Part 2] Neural Bigram Model (nn.Embedding)")

# Подготовить датасет: пары (input_char, next_char)
xs, ys = [], []
for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        xs.append(stoi[ch1])
        ys.append(stoi[ch2])

xs = torch.tensor(xs)
ys = torch.tensor(ys)
print(f"  Dataset size: {len(xs)} bigrams")

import torch.nn as nn

# TODO: Создай простую сеть:
# Embedding(vocab_size, vocab_size) — это и есть наша "нейросеть"
# Это эквивалентно матрице весов которую мы оптимизируем

# TODO: Реализуй training loop
# - Forward: logits = embedding(xs)
# - Loss: F.cross_entropy(logits, ys)
# - Backward + Adam step
# - 100 эпох

model = None  # nn.Embedding(vocab_size, vocab_size)
optimizer = None  # torch.optim.Adam(model.parameters(), lr=0.1)

if model is not None:
    for epoch in range(100):
        logits = model(xs)
        loss = F.cross_entropy(logits, ys)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 20 == 0:
            print(f"    Epoch {epoch} | Loss: {loss.item():.4f}")

    def generate_name_neural(model, itos, stoi, max_len=20):
        """Сгенерируй имя из нейросетевой модели."""
        name = []
        idx = stoi['.']
        with torch.no_grad():
            for _ in range(max_len):
                logits = model(torch.tensor([idx]))
                probs = F.softmax(logits, dim=1)
                next_idx = torch.multinomial(probs, 1).item()
                if next_idx == stoi['.']: break
                name.append(itos[next_idx])
                idx = next_idx
        return ''.join(name)

    print("\n  Generated names (neural):")
    for _ in range(5):
        print(f"    {generate_name_neural(model, itos, stoi)}")
else:
    print("  ⬜ Implement neural model first")

print("\n" + "=" * 50)
print("Day 6 done! You built a language model.")
print("=" * 50)
