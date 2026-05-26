# Day 3 — PyTorch Autograd + Calculus / Chain Rule

**Тема**: PyTorch как инструмент дифференцирования. Calculus — chain rule это и есть backpropagation.
**Время**: ~2.5 часа
**Ресурс**: Deep Learning with PyTorch Ch.3 + Karpathy micrograd intro

---

## Tasks

### PyTorch Autograd (1.5 часа)
- [ ] Понять что такое `requires_grad=True`
- [ ] Понять computation graph — как PyTorch строит граф
- [ ] Вызвать `.backward()` и посмотреть `.grad`
- [ ] Понять `.zero_grad()` — зачем нужно обнулять
- [ ] Пройти `python/exercises.py`

### Math: Chain Rule = Backprop (1 час)
- [ ] Вспомнить chain rule: d/dx[f(g(x))] = f'(g(x)) * g'(x)
- [ ] Понять как chain rule применяется к вычислительному графу
- [ ] Вычислить градиенты вручную для простой сети
- [ ] Сравнить с тем что выдаёт PyTorch
- [ ] Пройти `math/exercises.py`

---

## Notes

**Что такое computation graph:**

**Почему нужно .zero_grad() перед каждым шагом:**

**Chain rule в нейросети (своими словами):**

**Зачем нам градиенты в ML:**

---

## Done?

- [ ] Можешь объяснить что происходит при `.backward()` без гугла
- [ ] Вычислил градиент вручную и совпало с PyTorch
- [ ] Понимаешь связь между chain rule и backpropagation
