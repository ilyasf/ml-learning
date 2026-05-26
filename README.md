# ML Learning Journey 🧠

> Цель: понять как работают LLM изнутри, научиться fine-tuning и training на локальной машине.
> Setup: Windows + RTX 4090 24GB | Python 3/10 → target 7/10 | Math: strong

---

## Progress Tracker

### Week 1 — Foundation & Setup

| Day | Тема | Статус |
|-----|------|--------|
| Day 1 | Environment setup + первый запуск модели | ⬜ |
| Day 2 | Python for ML + Linear Algebra refresher | ⬜ |
| Day 3 | PyTorch: тензоры, autograd | ⬜ |
| Day 4 | First neural network + Gradient Descent | ⬜ |
| Day 5 | Karpathy: micrograd (backprop с нуля) | ⬜ |
| Day 6 | Karpathy: makemore (bigram LM) | ⬜ |
| Day 7 | Recap + первый HuggingFace inference | ⬜ |

> Замени ⬜ на ✅ когда день завершён.

---

## Folder Structure

```
ml-learning/
├── README.md              ← ты здесь (master tracker)
├── resources.md           ← книги, курсы, ссылки
└── week-1/
    ├── README.md          ← week overview
    ├── day-1/             ← Setup
    │   ├── setup/
    │   └── tools/
    ├── day-2/             ← Python + Math: Linear Algebra
    │   ├── python/
    │   └── math/
    ├── day-3/             ← PyTorch + Math: Calculus
    │   ├── python/
    │   └── math/
    ├── day-4/             ← Neural Net + Gradient Descent
    │   ├── python/
    │   └── math/
    ├── day-5/             ← Karpathy micrograd
    │   └── python/
    ├── day-6/             ← Karpathy makemore
    │   └── python/
    └── day-7/             ← Recap + HuggingFace
        └── python/
```

---

## How to use

Каждая папка дня содержит:
- `README.md` — tasks checklist + что изучить
- `notes.md` — конспект (заполняй сам во время изучения)
- `exercises.py` — задачки с `# TODO` которые нужно решить
- Запускай `python exercises.py` чтобы проверить себя

---

## Quick Commands (запускай из WSL2)

```bash
# Проверить что GPU виден
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# Запустить exercises конкретного дня
python week-1/day-2/python/exercises.py

# Запустить все exercises сразу
find week-1 -name "exercises.py" | xargs -I {} python {}
```
