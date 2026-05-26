"""
Day 7 — HuggingFace First Inference

Запусти настоящую LLM через HuggingFace.
Потребует ~4-8GB VRAM для маленькой модели.

Рекомендуемые модели для первого запуска:
  - "Qwen/Qwen2.5-0.5B-Instruct"  (~1GB)
  - "microsoft/phi-2"               (~3GB)
  - "meta-llama/Llama-3.2-1B"      (~2GB)
"""

from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch

print("=" * 50)
print("Day 7: HuggingFace Inference")
print("=" * 50)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n  Using device: {device}")
if device == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ─────────────────────────────────────────────────
# Exercise 1: Pipeline API (high-level)
# ─────────────────────────────────────────────────
print("\n[Exercise 1] Pipeline API")

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # маленькая, быстро качается

# TODO: Создай text-generation pipeline
# generator = pipeline("text-generation", model=MODEL, device=device, torch_dtype=torch.float16)
generator = None  # замени None

if generator is not None:
    # TODO: Сгенерируй текст на промпт "The meaning of life is"
    # result = generator("The meaning of life is", max_new_tokens=50, do_sample=True, temperature=0.7)
    result = None  # замени None
    print(f"  Generated: {result[0]['generated_text']}")
    print("  ✅ Pipeline works!")
else:
    print("  ⬜ Implement generator first")

# ─────────────────────────────────────────────────
# Exercise 2: Tokenizer (понять как работает)
# ─────────────────────────────────────────────────
print("\n[Exercise 2] Tokenizer")

# TODO: Загрузи tokenizer для модели
# tokenizer = AutoTokenizer.from_pretrained(MODEL)
tokenizer = None  # замени None

if tokenizer is not None:
    text = "Hello, I am learning about large language models!"

    # TODO: Токенизируй текст
    tokens = None  # tokenizer.encode(text, return_tensors="pt")
    print(f"  Text: {text}")
    print(f"  Token IDs: {tokens[0].tolist()[:10]}...")
    print(f"  Num tokens: {tokens.shape[1]}")

    # TODO: Декодируй обратно в текст
    decoded = None  # tokenizer.decode(tokens[0])
    print(f"  Decoded: {decoded}")

    # Посмотри на отдельные токены
    token_strs = [tokenizer.decode([t]) for t in tokens[0].tolist()]
    print(f"  Tokens: {token_strs}")
    print("  ✅ Tokenizer works!")
else:
    print("  ⬜ Implement tokenizer first")

# ─────────────────────────────────────────────────
# Exercise 3: Temperature эксперимент
# ─────────────────────────────────────────────────
print("\n[Exercise 3] Temperature Experiment")

prompt = "Once upon a time"

if generator is not None:
    for temp in [0.1, 0.7, 1.5]:
        # TODO: Генерируй с разной temperature, смотри как меняется креативность
        result = None  # generator(prompt, max_new_tokens=30, do_sample=True, temperature=temp)
        if result:
            generated = result[0]['generated_text'][len(prompt):]
            print(f"  temp={temp}: ...{generated[:60]}")
    print("  ✅ Low temp = deterministic, high temp = creative/chaotic")
else:
    print("  ⬜ Implement generator first")

# ─────────────────────────────────────────────────
# Exercise 4: Загрузить модель вручную (низкоуровнево)
# ─────────────────────────────────────────────────
print("\n[Exercise 4] Manual model loading")

# TODO: Загрузи модель и tokenizer вручную
# model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to(device)
# tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = None
tokenizer2 = None

if model is not None and tokenizer2 is not None:
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")
    print(f"  Model layers: {len(list(model.modules()))}")

    # TODO: Сделай inference вручную (encode → generate → decode)
    input_ids = tokenizer2.encode("Python is", return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = model.generate(input_ids, max_new_tokens=20, do_sample=False)
    output_text = tokenizer2.decode(output_ids[0])
    print(f"  Output: {output_text}")
    print("  ✅ Manual inference works!")
else:
    print("  ⬜ Implement manual loading first")

print("\n" + "=" * 50)
print("🎉 Week 1 Complete!")
print("You went from setup → autograd → language models in 7 days.")
print("=" * 50)
