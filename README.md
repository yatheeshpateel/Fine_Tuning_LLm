# 🦙 Fine-Tuning Llama 3.2 1B on a 6GB Laptop GPU — From Zero to HuggingFace

> **"I fine-tuned a real LLM on my 6GB laptop GPU, for free, in ~25 minutes."**  
> This repository documents the complete journey — theory, code, training, and deployment.

---

## 🎯 Project Goal

Fine-tune **Meta's Llama 3.2 1B** model to convert **plain English → SQL queries** using the **QLoRA** technique, entirely on a local laptop GPU (NVIDIA RTX 3050 6GB) — no cloud, no cost.

```
Input:  "Show top 5 highest paid employees hired after 2022"
Output: SELECT * FROM employees WHERE hire_date > '2022-01-01'
        ORDER BY salary DESC LIMIT 5;
```

---

## 🧠 Why This Project?

| Reason | Detail |
|---|---|
| 📚 Learn LLM fine-tuning deeply | Understand every line of code, not just copy-paste |
| 💻 Prove it works on low VRAM | 6GB is enough with the right technique (QLoRA) |
| 🤗 Publish to HuggingFace | Build a real, public model anyone can use |
| ✍️ Write a blog about it | Document your journey on Medium / LinkedIn |

---

## 🗂️ Project Structure

```
Fine_Tuning_LLm/
│
├── README.md                  ← You are here
├── environment.yml            ← Conda environment (reproducible setup)
├── requirements.txt           ← Pip dependencies
│
├── notebooks/
│   ├── 01_explore_dataset.ipynb     ← Understand the dataset
│   ├── 02_train_qlora.ipynb         ← Full training notebook
│   └── 03_inference_test.ipynb      ← Test the fine-tuned model
│
├── src/
│   ├── data_prep.py           ← Format dataset into prompt template
│   ├── train.py               ← Training script (CLI-runnable)
│   └── inference.py           ← Run inference on your fine-tuned model
│
├── configs/
│   └── qlora_config.yaml      ← All hyperparameters in one place
│
├── outputs/                   ← Saved model adapters (gitignored)
└── docs/
    ├── module_1_theory.md     ← Deep dive: Tokens, Transformers, LoRA, QLoRA
    └── environment_setup.md   ← Step-by-step setup guide
```

---

## 🔧 Hardware Requirements

| Component | Minimum | This Project |
|---|---|---|
| GPU VRAM | 4 GB | ✅ 6 GB (RTX 3050) |
| RAM | 8 GB | ✅ 16 GB |
| Storage | 10 GB free | ✅ 137 GB free |
| OS | Windows/Linux/Mac | ✅ Windows 11 |
| CUDA | 11.8+ | ✅ CUDA 13.0 |

---

## 🛠️ Tech Stack — What We Use & Why

### 1. 🐍 Python 3.11
**Why?** The standard language for all ML/AI work. Unsloth requires Python 3.11 (not 3.12).

---

### 2. 🅰️ Anaconda / Conda
**Why?** Creates an **isolated environment** so your fine-tuning packages don't break your other Python projects.  
Think of it like a "sandbox" — everything inside is separate from everything outside.

```bash
conda create -n llm_finetune python=3.11 -y
conda activate llm_finetune
```

---

### 3. 🔥 PyTorch (with CUDA)
**Why?** PyTorch is the deep learning framework that runs on your GPU.  
It's the engine that does the matrix math during training.  
We install the **CUDA version** so it uses your RTX 3050 GPU (not CPU).

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

---

### 4. ⚡ Unsloth
**Why?** The **fastest and most memory-efficient** way to fine-tune LLMs in 2025/2026.  
- **2x faster** than standard HuggingFace training  
- **60-70% less VRAM** than standard LoRA  
- Makes training on 6GB GPU possible  
- Supports Llama, Mistral, Gemma, Phi, Qwen

```bash
pip install unsloth
```

> Without Unsloth: ~5.8GB VRAM needed → barely fits  
> With Unsloth: ~2.5GB VRAM needed → runs comfortably ✅

---

### 5. 🤗 Transformers (HuggingFace)
**Why?** The standard library to load any LLM (Llama, Mistral, Gemma, etc.).  
Unsloth is built ON TOP of transformers — it wraps and accelerates it.

```bash
pip install transformers
```

---

### 6. 📦 PEFT (Parameter-Efficient Fine-Tuning)
**Why?** This is the library that implements **LoRA and QLoRA** mathematically.  
Instead of training all 1 billion parameters, PEFT trains only ~8 million (0.65%).  
This is WHY we can fine-tune on a laptop GPU.

```bash
pip install peft
```

> **The math:** Original model has W (weight matrix). LoRA adds two small matrices A and B.  
> Instead of updating W (huge), we only train A and B (tiny). W stays frozen.

---

### 7. 🏋️ TRL (Transformer Reinforcement Learning)
**Why?** Provides the `SFTTrainer` — the training loop that handles:
- Batching your dataset
- Computing the loss
- Updating the LoRA weights
- Logging the training progress

```bash
pip install trl
```

---

### 8. 📊 Datasets (HuggingFace)
**Why?** One-line loading of any dataset from HuggingFace Hub.  
We use `gretelai/synthetic_text_to_sql` — 100k+ English→SQL pairs.

```bash
pip install datasets
```

```python
from datasets import load_dataset
dataset = load_dataset("gretelai/synthetic_text_to_sql", split="train")
```

---

### 9. 🔢 BitsAndBytes
**Why?** The library that does **4-bit quantization** (the "Q" in QLoRA).  
It converts model weights from 16-bit floats → 4-bit integers.  
This is HOW a 1B model (normally 2GB) fits in just ~500MB of VRAM.

```bash
pip install bitsandbytes
```

> **Memory math:**  
> 1B parameters × 2 bytes (float16) = **2 GB**  
> 1B parameters × 0.5 bytes (int4) = **0.5 GB** ← BitsAndBytes does this

---

### 10. 🚀 Accelerate (HuggingFace)
**Why?** Makes training work seamlessly across CPU/GPU/multi-GPU.  
Automatically handles moving tensors to the right device.

```bash
pip install accelerate
```

---

## 📊 The Dataset

**`gretelai/synthetic_text_to_sql`** from HuggingFace

| Property | Detail |
|---|---|
| Size | 100,000+ examples |
| Format | English question + SQL schema + SQL answer |
| Why this dataset? | Clean, structured, perfect for a beginner fine-tuning project |
| License | Apache 2.0 (free to use) |

**Sample:**
```json
{
  "sql_prompt": "What is the total revenue by product category?",
  "sql_context": "CREATE TABLE sales (product_category TEXT, revenue REAL)",
  "sql": "SELECT product_category, SUM(revenue) FROM sales GROUP BY product_category"
}
```

---

## 🧪 The Fine-Tuning Technique: QLoRA

### Why NOT full fine-tuning?
Full fine-tuning = update all 1 billion weights = needs **40GB+ VRAM** = impossible on a laptop.

### Why LoRA?
LoRA (Low-Rank Adaptation) = freeze all original weights, add tiny trainable matrices.  
Only 0.65% of parameters are trained → fits in 6GB VRAM.

### Why QLoRA?
QLoRA = LoRA + 4-bit quantization.  
Base model loaded in 4-bit (saves 75% memory), LoRA adapters trained in 16-bit (keeps quality).

```
Standard Fine-Tuning:  needs ~80 GB VRAM  ❌
LoRA Fine-Tuning:      needs ~12 GB VRAM  ❌
QLoRA Fine-Tuning:     needs ~2.5 GB VRAM ✅ ← We use this
```

---

## 🗓️ Training Configuration

```yaml
# configs/qlora_config.yaml
model_name: "unsloth/Llama-3.2-1B-Instruct"
dataset: "gretelai/synthetic_text_to_sql"

# LoRA settings
lora_rank: 16          # How many adapter dimensions (higher = more capacity, more VRAM)
lora_alpha: 16         # Scaling factor
lora_dropout: 0.0      # No dropout for efficiency
target_modules:        # Which layers get LoRA adapters
  - q_proj             # Query projection (attention)
  - k_proj             # Key projection (attention)
  - v_proj             # Value projection (attention)
  - o_proj             # Output projection (attention)
  - gate_proj          # Feed-forward network
  - up_proj
  - down_proj

# Training settings
batch_size: 2
gradient_accumulation: 4   # Effective batch size = 2 × 4 = 8
max_steps: 200
learning_rate: 2e-4
optimizer: "adamw_8bit"    # Memory-efficient optimizer
max_seq_length: 2048
```

---

## 🚀 Quick Start

### Step 1: Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/Fine_Tuning_LLm.git
cd Fine_Tuning_LLm
```

### Step 2: Create conda environment
```bash
conda create -n llm_finetune python=3.11 -y
conda activate llm_finetune
```

### Step 3: Install dependencies
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install unsloth transformers peft trl datasets bitsandbytes accelerate
```

### Step 4: Verify GPU is working
```python
import torch
print(torch.cuda.is_available())       # Should print: True
print(torch.cuda.get_device_name(0))   # Should print: NVIDIA GeForce RTX 3050 Laptop GPU
print(torch.cuda.mem_get_info())       # Should show ~6GB free
```

### Step 5: Run training
```bash
python src/train.py
```

---

## 📈 Expected Training Results

| Metric | Start | End |
|---|---|---|
| Training Loss | ~2.0 | ~0.3–0.4 |
| Time | — | ~20–30 minutes |
| VRAM Used | 0 MB | ~2.5 GB |
| Parameters Trained | 0 | ~8M (0.65% of 1.2B) |

---

## 🤗 Model on HuggingFace

After training, the fine-tuned adapter will be published at:  
👉 `https://huggingface.co/YOUR_USERNAME/llama-3.2-1b-text-to-sql`

---

## 📝 Blog Post

The full story of this project is written up at:  
👉 Medium: *"I Fine-Tuned a Real LLM on My 6GB Laptop GPU — For Free"*

---

## 📖 Learning Resources

| Topic | Resource |
|---|---|
| QLoRA Paper | [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) |
| LoRA Paper | [LoRA: Low-Rank Adaptation of LLMs](https://arxiv.org/abs/2106.09685) |
| Unsloth Docs | [unsloth.ai](https://unsloth.ai) |
| HuggingFace PEFT | [huggingface.co/docs/peft](https://huggingface.co/docs/peft) |

---

## 📄 License

MIT License — free to use, modify, and share.

---

## 👤 Author

**Yatheesh**  
- HuggingFace: [@YOUR_USERNAME](https://huggingface.co/YOUR_USERNAME)  
- LinkedIn: [Your LinkedIn]  
- Medium: [Your Medium]

---

> ⭐ If this helped you, give the repo a star! It helps others find it.
