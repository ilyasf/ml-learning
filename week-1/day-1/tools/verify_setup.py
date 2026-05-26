"""
Day 1 — Setup Verification
Запусти: python verify_setup.py
Всё должно быть GREEN ✅
"""

def check(label, fn):
    try:
        result = fn()
        print(f"  ✅ {label}: {result}")
        return True
    except Exception as e:
        print(f"  ❌ {label}: {e}")
        return False

print("\n🔍 Checking environment...\n")

# Python version
import sys
check("Python version", lambda: sys.version.split()[0])

# PyTorch
check("PyTorch import", lambda: __import__("torch").__version__)

import torch
check("CUDA available", lambda: str(torch.cuda.is_available()))
check("CUDA device", lambda: torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")
check("CUDA memory (GB)", lambda: f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}" if torch.cuda.is_available() else "N/A")

# GPU tensor test
def gpu_tensor_test():
    if not torch.cuda.is_available():
        return "skipped (no GPU)"
    x = torch.randn(1000, 1000).cuda()
    y = x @ x.T
    return f"1000x1000 matmul OK, result shape: {y.shape}"

check("GPU tensor computation", gpu_tensor_test)

# HuggingFace
check("transformers import", lambda: __import__("transformers").__version__)
check("datasets import", lambda: __import__("datasets").__version__)
check("peft import", lambda: __import__("peft").__version__)

print("\n✨ Setup check complete!\n")
print("If all green — you're ready to go.")
print("If CUDA is red — make sure you installed PyTorch with --index-url https://download.pytorch.org/whl/cu124\n")
