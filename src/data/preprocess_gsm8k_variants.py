"""Preprocess GSM8K into experiment variants used by this project.

This script builds three supervision targets from raw GSM8K:
- answer_only
- reasoning_answer
- formatted_reasoning_answer
"""

from pathlib import Path
import json
import random

from datasets import load_dataset


SEED = 42
VAL_RATIO = 0.1


def clean_text(text):
    """Do a very small amount of cleaning."""
    return text.strip()


def split_gsm8k_answer(answer_text):
    """Split GSM8K answer into reasoning and final answer.

    GSM8K usually stores answers like:
    "reasoning ... #### final_answer"
    """
    parts = answer_text.split("####")

    if len(parts) != 2:
        raise ValueError(f"Cannot split answer: {answer_text}")

    reasoning = clean_text(parts[0])
    final_answer = clean_text(parts[1])
    return reasoning, final_answer


def build_target_text(variant, reasoning, final_answer):
    """Build the text that the model should learn to output."""
    if variant == "answer_only":
        return f"Final Answer: {final_answer}"

    if variant == "reasoning_answer":
        return f"Reasoning:\n{reasoning}\n\nFinal Answer: {final_answer}"

    if variant == "formatted_reasoning_answer":
        sentences = [item.strip() for item in reasoning.split("\n") if item.strip()]

        # If the original reasoning is one long line, keep it as one step for now.
        # We can improve this later.
        step_lines = []
        for i, sentence in enumerate(sentences, start=1):
            step_lines.append(f"Step {i}: {sentence}")

        step_text = "\n".join(step_lines)
        return f"{step_text}\n\nFinal Answer: {final_answer}"

    raise ValueError(f"Unknown variant: {variant}")


def process_rows(rows, split_name, variant):
    """Convert raw GSM8K rows into processed training examples."""
    processed = []

    for idx, row in enumerate(rows):
        problem = clean_text(row["question"])
        reasoning, final_answer = split_gsm8k_answer(row["answer"])
        target_text = build_target_text(variant, reasoning, final_answer)

        processed.append(
            {
                "problem": problem,
                "reasoning": reasoning,
                "final_answer": final_answer,
                "target_text": target_text,
                "source_split": split_name,
                "source_index": idx,
                "variant": variant,
            }
        )

    return processed


def save_jsonl(path, rows):
    """Save a list of dictionaries into a jsonl file."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_preview(path, rows, preview_count=3):
    """Save a few examples so we can manually inspect them."""
    path.parent.mkdir(parents=True, exist_ok=True)

    preview_rows = rows[:preview_count]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(preview_rows, f, ensure_ascii=False, indent=2)


def split_train_and_validation(train_rows):
    """Split official train into our train/validation."""
    random.seed(SEED)
    random.shuffle(train_rows)

    val_size = int(len(train_rows) * VAL_RATIO)
    val_rows = train_rows[:val_size]
    new_train_rows = train_rows[val_size:]
    return new_train_rows, val_rows


def main():
    # 1. Load GSM8K from Hugging Face
    dataset = load_dataset("openai/gsm8k", "main")

    # 2. Turn dataset objects into normal Python lists
    train_rows = list(dataset["train"])
    test_rows = list(dataset["test"])

    # 3. Split official train into our train/validation
    train_rows, val_rows = split_train_and_validation(train_rows)

    # 4. Prepare output folders
    base_output_dir = Path("data/processed/gsm8k")
    preview_dir = Path("data/previews")

    variants = [
        "answer_only",
        "reasoning_answer",
        "formatted_reasoning_answer",
    ]

    # 5. Build and save the three experiment variants
    for variant in variants:
        train_processed = process_rows(train_rows, "train", variant)
        val_processed = process_rows(val_rows, "validation", variant)
        test_processed = process_rows(test_rows, "test", variant)

        variant_dir = base_output_dir / variant
        save_jsonl(variant_dir / "train.jsonl", train_processed)
        save_jsonl(variant_dir / "validation.jsonl", val_processed)
        save_jsonl(variant_dir / "test.jsonl", test_processed)

        save_preview(preview_dir / f"{variant}_preview.json", train_processed)

    print("Done. Processed GSM8K files have been saved.")


if __name__ == "__main__":
    main()
