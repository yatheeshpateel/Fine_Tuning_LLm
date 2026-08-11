# 🦙 Fine-Tuning Llama 3.2 1B on a 6GB Laptop GPU — From Zero to HuggingFace

> **"I fine-tuned a real LLM on my 6GB laptop GPU, for free, in ~25 minutes."**

---

## 🎯 Project Goal

Fine-tune **Meta's Llama 3.2 1B** to convert **plain English → SQL queries** using **QLoRA** on a local RTX 3050 6GB GPU.

```
Input:  "Show top 5 highest paid employees hired after 2022"
Output: SELECT * FROM employees WHERE hire_date > '2022-01-01'
        ORDER BY salary DESC LIMIT 5;
```

---

## 🗂️ Project Structure

```
Fine_Tuning_LLm/
│
├── README.md              ← Project overview (this file)
├── requirements.txt       ← All Python packages with explanations
├── install.bat            ← One-click installer for Windows
├── verify_gpu.py          ← Confirms GPU + all libraries are working
├── .gitignore             ← Excludes outputs/ and cache from GitHub
│
├── configs/
│   └── qlora_config.yaml  ← All training hyperparameters in one place
│
├── src/
│   ├── data_prep.py       ← Loads + formats the Text-to-SQL dataset
│   ├── train.py           ← Main QLoRA training script
│   └── inference.py       ← Test your fine-tuned model
│
├── notebooks/             ← Jupyter notebooks (coming in Module 3)
│   ├── 01_explore_dataset.ipynb
│   ├── 02_train_qlora.ipynb
│   └── 03_inference_test.ipynb
│
├── outputs/               ← Saved model after training (git-ignored)
└── docs/                  ← Deep-dive documentation (coming soon)
    ├── module_1_theory.md
    └── environment_setup.md
```

---

## ✅ Module Progress

| Module | Topic | Status |
|---|---|---|
| 1 | Theory — Tokens, Transformers, LoRA, QLoRA | ✅ Done |
| 2 | Environment — Python, PyTorch CUDA, all libraries | ✅ Done |
| 3 | Dataset — Load & explore `gretelai/synthetic_text_to_sql` | 🔜 Next |
| 4 | Training — QLoRA fine-tuning, watch loss drop 2.0 → 0.4 | ⬜ |
| 5 | Testing — Run inference, test English → SQL | ⬜ |
| 6 | Deploy — Upload to HuggingFace, write Model Card | ⬜ |
| 7 | Blog — Write Medium/LinkedIn post | ⬜ |

---

## 🖥️ Hardware

| Component | This Project |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 6GB Laptop |
| VRAM Free | 5.4 GB |
| RAM | 16 GB |
| OS | Windows 11 |
| CUDA | 12.1 (Driver: 13.0) |

---

## 📦 Tech Stack — What & Why

| Library | Version | Purpose |
|---|---|---|
| PyTorch | 2.5.1+cu121 | GPU math engine |
| transformers | 4.46.3 | Load Llama model |
| peft | 0.13.2 | LoRA/QLoRA — trains only 0.65% of params |
| trl | 0.12.2 | SFTTrainer — handles training loop |
| datasets | 3.2.0 | Load Text-to-SQL dataset |
| accelerate | 1.1.1 | GPU optimization |
| bitsandbytes | 0.43.3 | 4-bit quantization — shrinks model VRAM |

---

## 🚀 Setup

```bash
# 1. Create conda environment
conda create -n llm_finetune python=3.11 -y

# 2. Install all libraries
.\install.bat

# 3. Verify GPU works
python verify_gpu.py
```

---

## 📊 Dataset

**`gretelai/synthetic_text_to_sql`** — 100,000+ English → SQL pairs

```python
from datasets import load_dataset
dataset = load_dataset("gretelai/synthetic_text_to_sql", split="train")
```

---

## 🧠 Why QLoRA?

```
Full fine-tuning  →  needs 80 GB VRAM  ❌
LoRA              →  needs 12 GB VRAM  ❌
QLoRA             →  needs  2.5 GB VRAM ✅  ← We use this
```

---

## 🤗 Model on HuggingFace

After training:
👉 `https://huggingface.co/yatheeshpateel/llama-3.2-1b-text-to-sql`

---

## 👤 Author

**Yatheesh Pateel**
- GitHub: [yatheeshpateel](https://github.com/yatheeshpateel)
- HuggingFace: [@yatheeshpateel](https://huggingface.co/yatheeshpateel)

> ⭐ Star this repo if it helped you fine-tune your first LLM!
