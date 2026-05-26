# Day 5 — Karpathy: micrograd (Backprop с нуля)

**Тема**: Смотришь видео Karpathy и параллельно строишь свой autograd engine.
**Время**: ~3 часа (видео 2.5ч + упражнения)
**Ресурс**: https://youtu.be/VMj-3S1tku0 — "The spelled-out intro to neural networks and backpropagation"

---

## Tasks

- [ ] Посмотреть видео Karpathy (micrograd, ~2.5 часа)
- [ ] Клонировать его репо: `git clone https://github.com/karpathy/micrograd`
- [ ] Прочитать `micrograd/engine.py` — 100 строк кода, весь autograd
- [ ] Запустить `python/exercises.py` — реализовать свою Value class
- [ ] Сравнить свою реализацию с Karpathy

---

## Notes

**Как устроен класс Value в micrograd:**

**Почему топологическая сортировка нужна для backward:**

**Чем micrograd отличается от PyTorch:**

**Самое удивительное что я узнал:**

---

## Key Insight

micrograd — это ~150 строк Python и весь backpropagation работает.
PyTorch делает то же самое, но на C++/CUDA для скорости.
Концептуально — то же самое.

---

## Done?

- [ ] Посмотрел видео полностью
- [ ] Реализовал Value class который считает градиенты
- [ ] Понимаешь как topological sort связан с backprop
