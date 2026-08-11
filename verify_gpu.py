# -*- coding: utf-8 -*-
r"""
GPU Verification Script
========================
Run this after installing all packages to confirm:
1. PyTorch can see your GPU
2. CUDA is working
3. You have enough VRAM for training
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print("=" * 55)
print("  GPU Verification for LLM Fine-Tuning")
print("=" * 55)

# 1. Check Python version
print(f"\n[OK] Python version: {sys.version}")

# 2. Check PyTorch
try:
    import torch
    print(f"[OK] PyTorch version: {torch.__version__}")
except ImportError:
    print("[FAIL] PyTorch NOT installed! Run install.bat first.")
    sys.exit(1)

# 3. Check CUDA
if torch.cuda.is_available():
    print(f"[OK] CUDA available  : YES")
    print(f"[OK] CUDA version    : {torch.version.cuda}")
    print(f"[OK] GPU Name        : {torch.cuda.get_device_name(0)}")

    # VRAM info
    total_vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    free_vram, _ = torch.cuda.mem_get_info()
    free_vram = free_vram / 1e9
    print(f"[OK] Total VRAM      : {total_vram:.1f} GB")
    print(f"[OK] Free VRAM       : {free_vram:.1f} GB")

    if free_vram >= 4.0:
        print(f"\n*** GREAT! You have {free_vram:.1f}GB free VRAM - QLoRA will work! ***")
    else:
        print(f"\n[WARN] Only {free_vram:.1f}GB free. Close other apps to free VRAM.")
else:
    print("[FAIL] CUDA NOT available - PyTorch cannot see your GPU!")

# 4. Check other libraries
print("\n--- Checking Libraries ---")
libraries = {
    "transformers": "transformers",
    "peft":         "peft",
    "trl":          "trl",
    "datasets":     "datasets",
    "accelerate":   "accelerate",
    "bitsandbytes": "bitsandbytes",
}

all_good = True
for name, module in libraries.items():
    try:
        lib = __import__(module)
        version = getattr(lib, "__version__", "installed")
        print(f"  [OK]   {name:<15} v{version}")
    except ImportError:
        print(f"  [FAIL] {name:<15} NOT INSTALLED")
        all_good = False

# 5. Check Unsloth
try:
    import unsloth
    print(f"  [OK]   {'unsloth':<15} installed")
except ImportError:
    print(f"  [WARN] {'unsloth':<15} not installed yet")

print("\n" + "=" * 55)
if torch.cuda.is_available() and all_good:
    print(">>> EVERYTHING IS READY! You can start training! <<<")
else:
    print(">>> Some things need fixing. Check [FAIL] items above.")
print("=" * 55)
