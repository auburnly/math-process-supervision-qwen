"""A beginner-friendly script to build SFT data for Qwen-style training.

Input:
- processed GSM8K jsonl made by preprocess_gsm8k_variants.py

Output:
- SFT-ready jsonl with:
  - prompt
  - response
  - messages
"""

from pathlib import Path
import json


def read_jsonl(path):
    """Read a jsonl file into a Python list."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def build_prompt(problem):
    """Build the user-side prompt for Qwen SFT."""
    prompt = "Solve the following math word problem.\n"
    prompt += "Show your work when appropriate.\n\n"
    prompt += f"Problem: {problem}"
    return prompt



def build_messages(problem, target_text):
    """Build a simple chat-style training sample."""
    prompt = build_prompt(problem)

    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": target_text},
    ]

    return messages



def convert_rows(rows):
    """Convert processed rows into SFT-ready rows."""
    converted = []

    for row in rows:
        prompt = build_prompt(row["problem"])
        response = row["target_text"]
        messages = build_messages(row["problem"], row["target_text"])

        converted.append(
            {
                "problem": row["problem"],
                "prompt": prompt,
                "response": response,
                "messages": messages,
                "final_answer": row["final_answer"],
                "variant": row["variant"],
                "source_split": row["source_split"],
                "source_index": row["source_index"],
            }
        )

    return converted


def save_jsonl(path, rows):
    """Save rows into a jsonl file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    # We start with one experiment version first.
    variant = "reasoning_answer"

    input_dir = Path(f"data/processed/gsm8k/{variant}")
    output_dir = Path(f"data/sft/gsm8k/{variant}")

    for split_name in ["train", "validation", "test"]:
        input_path = input_dir / f"{split_name}.jsonl"
        output_path = output_dir / f"{split_name}.jsonl"

        rows = read_jsonl(input_path)
        converted_rows = convert_rows(rows)
        save_jsonl(output_path, converted_rows)

    print(f"Done. Built SFT dataset for variant: {variant}")


if __name__ == "__main__":
    main()
