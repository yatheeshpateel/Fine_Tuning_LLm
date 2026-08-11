@echo off
echo.
echo ============================================================
echo  FINAL LLM Fine-Tuning Setup - No Unsloth (Windows Safe)
echo  Standard HuggingFace QLoRA - same results, fully stable
echo ============================================================
echo.

SET PIP="C:\Users\Siddesh D G\.conda\envs\llm_finetune\Scripts\pip.exe"

echo [1/4] Installing PyTorch 2.5.1 CUDA (GPU version, strictly locked)...
%PIP% install torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
echo.

echo [2/4] Installing HuggingFace libraries (strictly locked)...
%PIP% install ^
    transformers==4.46.3 ^
    datasets==3.2.0 ^
    huggingface-hub==0.26.2 ^
    tokenizers==0.20.3 ^
    accelerate==1.1.1
echo.

echo [3/4] Installing Fine-Tuning libraries (strictly locked)...
%PIP% install ^
    peft==0.13.2 ^
    trl==0.12.2 ^
    scipy
echo.

echo [4/4] Installing bitsandbytes (Windows-safe, --no-deps to lock torch)...
%PIP% install bitsandbytes==0.43.3 --no-deps
echo.

echo ============================================================
echo  ALL DONE! Now run:
echo  ^& "C:\Users\Siddesh D G\.conda\envs\llm_finetune\python.exe" verify_gpu.py
echo ============================================================
pause
