# Day 1 — Environment Setup + First Model Run

**Тема**: Поднять всё окружение, запустить первую модель, почувствовать разницу между моделями.
**Время**: ~2.5 часа

---

## Tasks

### Setup (1.5 часа)
- [ ] Установить WSL2 с Ubuntu 22.04
- [ ] Установить CUDA toolkit в WSL2
- [ ] Установить Miniconda в WSL2
- [ ] Создать conda env `llm` с Python 3.11
- [ ] Установить PyTorch с CUDA поддержкой
- [ ] Запустить `verify_setup.py` — убедиться что GPU виден

### First Contact с моделями (1 час)
- [ ] Установить Ollama (ollama.com)
- [ ] Запустить `ollama run llama3.2:3b` — маленькая модель
- [ ] Запустить `ollama run llama3.1:8b` — средняя
- [ ] Почувствовать разницу в скорости и качестве ответов
- [ ] Попробовать задать один и тот же вопрос обеим моделям

---

## Notes

> Заполняй во время/после изучения

**Что такое WSL2 и зачем:**

**Как устроен conda env:**

**Что такое CUDA:**

**Разница между 3B и 8B моделью:**

---

## Commands

```bash
# WSL2 (в PowerShell от администратора)
wsl --install -d Ubuntu-22.04

# После установки WSL2, в Ubuntu терминале:
# CUDA
wget https://developer.download.nvidia.com/compute/cuda/12.4.0/local_installers/cuda_12.4.0_550.54.14_linux.run
sudo sh cuda_12.4.0_550.54.14_linux.run --toolkit --silent

# Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

# PyTorch env
conda create -n llm python=3.11 -y
conda activate llm
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install transformers datasets peft trl accelerate bitsandbytes unsloth

# Проверка
python tools/verify_setup.py

# Ollama
curl -fsSL https://ollama.com/install.sh | sh
ollama run llama3.2:3b
```

---

## Done?

- [ ] GPU виден в Python (`torch.cuda.is_available() == True`)
- [ ] Пообщался с локальной моделью
- [ ] Записал что-то в Notes выше
