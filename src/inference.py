"""
inference.py — Test Your Fine-tuned Model
==========================================
After training, run this to test your model with real questions.

Run with:
    python src/inference.py
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_BASE = "meta-llama/Llama-3.2-1B-Instruct"
ADAPTER_DIR = "./outputs"

PROMPT_TEMPLATE = """Below is a SQL question with its database schema.
Write the correct SQL query.

### Question:
{question}

### Schema:
{schema}

### SQL:
"""


def load_finetuned_model():
    """Load the base model + our fine-tuned LoRA adapters."""
    print("Loading fine-tuned model...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_BASE)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_BASE,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    # Load our trained LoRA adapters on top
    model = PeftModel.from_pretrained(model, ADAPTER_DIR)
    model.eval()

    print("Model loaded!")
    return model, tokenizer


def generate_sql(model, tokenizer, question, schema):
    """Generate SQL for a given question and schema."""
    prompt = PROMPT_TEMPLATE.format(question=question, schema=schema)

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.1,          # Low temperature = more precise SQL
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Extract only the SQL part (after ### SQL:)
    sql = generated.split("### SQL:")[-1].strip()
    return sql


if __name__ == "__main__":
    model, tokenizer = load_finetuned_model()

    # Test examples
    tests = [
        {
            "question": "Show the top 5 highest paid employees",
            "schema": "CREATE TABLE employees (id INT, name TEXT, salary REAL, department TEXT)"
        },
        {
            "question": "Count how many orders were placed in 2024",
            "schema": "CREATE TABLE orders (id INT, customer_id INT, order_date DATE, amount REAL)"
        },
        {
            "question": "Find all products with price less than 100",
            "schema": "CREATE TABLE products (id INT, name TEXT, price REAL, category TEXT)"
        }
    ]

    print("\n" + "=" * 60)
    print("  Testing Fine-tuned Text-to-SQL Model")
    print("=" * 60)

    for i, test in enumerate(tests, 1):
        print(f"\nTest {i}:")
        print(f"Question: {test['question']}")
        print(f"Schema:   {test['schema'][:60]}...")
        sql = generate_sql(model, tokenizer, test["question"], test["schema"])
        print(f"SQL:      {sql}")
        print("-" * 60)
