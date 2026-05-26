# Resources

## Books (priority order)

| # | Книга | Зачем | Где |
|---|-------|-------|-----|
| 1 | **Build a Large Language Model From Scratch** — Raschka | Строит GPT с нуля, PyTorch, fine-tuning | Manning (купить) |
| 2 | **NLP with Transformers** — Tunstall, von Werra, Wolf | HuggingFace стек, fine-tuning практика | O'Reilly Safari |
| 3 | **Mathematics for Machine Learning** — Deisenroth et al. | Знакомая математика в ML-нотации | mml-book.github.io (free) |
| 4 | **Deep Learning** — Goodfellow, Bengio, Courville | Классика, справочник | deeplearningbook.org (free) |
| 5 | **Deep Learning with PyTorch** — Stevens et al. | PyTorch как инструмент | O'Reilly Safari |

---

## Courses (priority order)

| # | Курс | Зачем | Где |
|---|------|-------|-----|
| 1 | **Neural Networks: Zero to Hero** — Karpathy | Строит всё с нуля, лучший для матиков | YouTube (free) |
| 2 | **Practical Deep Learning** — fast.ai | Top-down, быстро до практики | fastai.com (free) |
| 3 | **HuggingFace NLP Course** | Официальный курс по экосистеме | huggingface.co/learn (free) |
| 4 | **Finetuning LLMs** — DeepLearning.ai | Быстрый практический старт | deeplearning.ai |

---

## Key Libraries

```
transformers    # HuggingFace: модели, tokenizers
datasets        # HuggingFace: датасеты
peft            # LoRA, QLoRA fine-tuning
trl             # RLHF, DPO, SFT training
accelerate      # multi-GPU, mixed precision
bitsandbytes    # 4-bit/8-bit quantization
unsloth         # оптимизированный fine-tuning для одной GPU
```

---

## Tools

| Инструмент | Зачем |
|-----------|-------|
| **Ollama** | Запустить модели локально (ollama.com) |
| **LM Studio** | GUI для моделей, скачать с HuggingFace (lmstudio.ai) |
| **text-generation-webui** | Максимум контроля, много опций |

---

## Key Papers (читать по мере продвижения)

- [ ] [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — оригинальный трансформер
- [ ] [LoRA: Low-Rank Adaptation](https://arxiv.org/abs/2106.09685) — основной метод fine-tuning
- [ ] [QLoRA](https://arxiv.org/abs/2305.14314) — quantized LoRA, для одной GPU
- [ ] [DPO: Direct Preference Optimization](https://arxiv.org/abs/2305.18290) — альтернатива RLHF

---

## Useful Links

- https://huggingface.co/models — библиотека моделей
- https://huggingface.co/datasets — датасеты
- https://github.com/unslothai/unsloth — Unsloth notebooks
- https://wandb.ai — трекинг экспериментов (бесплатный тир)
