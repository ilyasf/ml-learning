# Day 6 — Karpathy: makemore (Bigram Language Model)

**Тема**: Первая языковая модель. Предсказание следующего символа.
**Время**: ~3 часа (видео ~1.5ч + код)
**Ресурс**: https://youtu.be/PaCmpygFfXo — "makemore part 1: bigram"
**Репо**: https://github.com/karpathy/makemore

---

## Tasks

- [ ] Посмотреть видео makemore part 1
- [ ] Скачать датасет names.txt (есть в репо Karpathy)
- [ ] Реализовать bigram model на counting (без нейросети)
- [ ] Реализовать bigram model как нейросеть (nn.Embedding)
- [ ] Понять что такое negative log likelihood loss
- [ ] Сгенерировать имена из модели
- [ ] Пройти `python/exercises.py`

---

## Notes

**Что такое bigram model:**

**Зачем log в negative log likelihood:**

**Связь между counting model и neural model:**

**Как sampling работает (как модель "придумывает" следующий символ):**

---

## Key Insight

Языковая модель = функция P(next_token | context).
Bigram — самый простой случай: P(next | previous).
GPT делает то же самое но с attention и тысячами tokens контекста.

---

## Done?

- [ ] Модель генерирует (плохие но) имена
- [ ] Понимаешь что такое перплексия (perplexity)
- [ ] Можешь объяснить зачем softmax в language modeling
