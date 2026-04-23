"""Inspect token lengths before training."""

from pathlib import Path
import json
import statistics

from transformers import AutoTokenizer


MODEL_NAME = "Qwen/Qwen2.5-Math-7B-Instruct"
DATA_PATH = Path("data/sft/gsm8k/reasoning_answer/train.jsonl")
SAMPLE_SIZE = 200


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def main():
    rows = read_jsonl(DATA_PATH)
    rows = rows[:SAMPLE_SIZE]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    lengths = []

    for row in rows:
        text = row["prompt"] + "\n\n" + row["response"]
        token_ids = tokenizer(text, add_special_tokens=True)["input_ids"]
        lengths.append(len(token_ids))

    print(f"Checked samples: {len(lengths)}")
    print(f"Min length: {min(lengths)}")
    print(f"Max length: {max(lengths)}")
    print(f"Average length: {statistics.mean(lengths):.2f}")
    print(f"Median length: {statistics.median(lengths)}")

    sorted_lengths = sorted(lengths)
    idx_90 = int(0.9 * len(sorted_lengths)) - 1
    idx_95 = int(0.95 * len(sorted_lengths)) - 1

    print(f"P90 length: {sorted_lengths[idx_90]}")
    print(f"P95 length: {sorted_lengths[idx_95]}")


if __name__ == "__main__":
    main()
