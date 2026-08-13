"""
train.py — QLoRA Fine-tuning Script
=====================================
This is the main training script.
It loads Llama 3.2 1B, applies QLoRA, and trains on Text-to-SQL data.

Run with:
    python src/train.py
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from data_prep import load_and_prepare_dataset

# ── Config ───────────────────────────────────────────────────────────────────
MODEL_NAME    = "meta-llama/Llama-3.2-1B-Instruct"
OUTPUT_DIR    = "./outputs"
NUM_SAMPLES   = 5000
MAX_STEPS     = 200

# ── Step 1: Load Model in 4-bit (QLoRA) ─────────────────────────────────────
def load_model_4bit(model_name):
    """
    Load the model in 4-bit quantization.
    This is the 'Q' in QLoRA — shrinks model from 2GB to 0.5GB in VRAM.
    """
    print(f"Loading model: {model_name}")
    print(f"GPU Memory before: {torch.cuda.mem_get_info()[0]/1e9:.1f} GB free")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,                        # 4-bit loading
        bnb_4bit_quant_type="nf4",               # NormalFloat4 format
        bnb_4bit_compute_dtype=torch.float16,    # Compute in float16
        bnb_4bit_use_double_quant=True           # Extra memory saving
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",                        # Auto-assign to GPU
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name) # downloads the specific tokenizer which used in the model training. 
    tokenizer.pad_token = tokenizer.eos_token
    # Required for training setting the filler character 
    # when we are training in a batch of multiple sentances , all sentances in that batch must be exact same length 
    # if one sentances is small and another one is big , the computer add filler character to the shorter one to make them equal.
    # here,eos_token is the filler character.

    print(f"GPU Memory after loading: {torch.cuda.mem_get_info()[0]/1e9:.1f} GB free")
    return model, tokenizer


# ── Step 2: Apply LoRA Adapters ──────────────────────────────────────────────
def apply_lora(model):
    """
    Add LoRA adapters to the model.
    Only these adapters are trained — the base model stays frozen.
    """
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,                    # Rank — 16 dimensions in adapter matrices
        lora_alpha=16,           # Scaling factor
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[         # Which layers get LoRA
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    # Expected: trainable params: ~8M || all params: ~1.2B || trainable: 0.65%

    return model


# ── Step 3: Train ────────────────────────────────────────────────────────────
def train(model, tokenizer, dataset):
    """Run the training loop using SFTTrainer."""
    
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        max_steps=MAX_STEPS,
        per_device_train_batch_size=2,  #it takes 2 sample inputs from datasets 
        gradient_accumulation_steps=4, #every 8 sample it will update the A and B 
        learning_rate=2e-4, # 0.0002
        warmup_steps=10,
        logging_steps=10,
        save_steps=100, # save the model every 100 steps
        optim="adamw_8bit", # algorithm used for optimization
        dataset_text_field="text",
        max_seq_length=2048,
        fp16=True,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
    )

    print("\nStarting training...")
    print("Watch the loss go from ~2.0 → ~0.4 as the model learns!")
    print("-" * 60)

    trainer.train()

    print("\nTraining complete! Saving model...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model saved to: {OUTPUT_DIR}")


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  QLoRA Fine-tuning: Llama 3.2 1B → Text-to-SQL")
    print("=" * 60)

    # Load data
    dataset = load_and_prepare_dataset(NUM_SAMPLES)

    # Load model in 4-bit
    model, tokenizer = load_model_4bit(MODEL_NAME)

    # Apply LoRA
    model = apply_lora(model)

    # Train!
    train(model, tokenizer, dataset)

    print("\nDone! Your fine-tuned model is in ./outputs/")
    print("Next step: run src/inference.py to test it!")
