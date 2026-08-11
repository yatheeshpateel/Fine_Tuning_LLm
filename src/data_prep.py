"""
data_prep.py — Dataset Preparation for Text-to-SQL Fine-tuning
===============================================================
This script:
1. Loads the gretelai/synthetic_text_to_sql dataset
2. Formats each sample into a prompt template
3. Tokenizes the data ready for training

Run with:
    python src/data_prep.py
"""

from datasets import load_dataset


# ── Prompt Template ──────────────────────────────────────────────────────────
# This is what we feed to the model during training.
# The model learns to fill in the SQL given the question + schema.

PROMPT_TEMPLATE = """Below is a SQL question with its database schema.
Write the correct SQL query.

### Question:
{question}

### Schema:
{schema}

### SQL:
{sql}"""


def format_sample(sample):
    """Convert a raw dataset sample into our prompt format."""
    return {
        "text": PROMPT_TEMPLATE.format(
            question=sample["sql_prompt"],
            schema=sample["sql_context"],
            sql=sample["sql"]
        )
    }


def load_and_prepare_dataset(num_samples=5000):
    """
    Load dataset from HuggingFace and format it.
    
    Args:
        num_samples: How many training samples to use
        
    Returns:
        Formatted dataset ready for SFTTrainer
    """
    print(f"Loading dataset: gretelai/synthetic_text_to_sql")
    dataset = load_dataset("gretelai/synthetic_text_to_sql", split="train")
    
    print(f"Total samples available: {len(dataset)}")
    print(f"Using: {num_samples} samples for training")
    
    # Take a subset for faster training
    dataset = dataset.select(range(num_samples))
    
    # Format into prompt template
    dataset = dataset.map(format_sample)
    
    print(f"\nSample prompt:")
    print("-" * 50)
    print(dataset[0]["text"][:500])
    print("-" * 50)
    
    return dataset


if __name__ == "__main__":
    dataset = load_and_prepare_dataset(num_samples=5000)
    print(f"\nDataset ready! {len(dataset)} samples formatted.")
