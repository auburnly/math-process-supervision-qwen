"""A first formal GSM8K evaluation script for reasoning_answer_lora_v1.

Compared with the smoke evaluation script:
1. it points to the v1 formal training output directory
2. it is intended for a more serious GSM8K evaluation run
3. by default it evaluates the full GSM8K test split
"""

from pathlib import Path
import json
import re

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL_NAME = "Qwen/Qwen2.5-Math-7B-Instruct"
ADAPTER_DIR = "outputs/reasoning_answer_lora_v1"
TEST_FILE = "data/sft/gsm8k/reasoning_answer/test.jsonl"
RESULT_FILE = "outputs/reasoning_answer_lora_v1/gsm8k_eval.json"

# None means: evaluate the full test file.
MAX_TEST_SAMPLES = None
MAX_NEW_TOKENS = 256
GENERATION_BATCH_SIZE = 64


def read_jsonl(path):
    """Read a jsonl file into a Python list."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def load_model_and_tokenizer():
    """Load the base model, then attach the LoRA adapter."""
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Left padding is friendlier for decoder-only batched generation.
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
    )

    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model.eval()
    model.config.use_cache = True

    return model, tokenizer


def extract_final_answer(text):
    """Try to extract the final answer from generated text."""
    if "Final Answer:" in text:
        return text.split("Final Answer:")[-1].strip()

    matches = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    if matches:
        return matches[-1]

    return text.strip()


def normalize_answer(text):
    """Apply a small amount of normalization before comparison."""
    text = text.strip()
    text = text.replace(",", "")
    text = text.replace("$", "")
    text = text.rstrip(".")
    return text


def generate_responses(model, tokenizer, prompts):
    """Generate assistant responses for a batch of prompts."""
    inputs = tokenizer(prompts, return_tensors="pt", padding=True)
    inputs = {key: value.to(model.device) for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    prompt_length = inputs["input_ids"].shape[1]
    generated_ids = outputs[:, prompt_length:]
    response_texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    return response_texts


def evaluate_rows(rows, model, tokenizer):
    """Run generation and compute simple exact-match accuracy."""
    results = []
    correct = 0
    has_reasoning_count = 0
    has_final_answer_tag_count = 0
    fully_formatted_count = 0

    for batch_start in range(0, len(rows), GENERATION_BATCH_SIZE):
        batch_rows = rows[batch_start : batch_start + GENERATION_BATCH_SIZE]
        batch_prompts = [row["prompt"] for row in batch_rows]
        batch_prediction_texts = generate_responses(model, tokenizer, batch_prompts)

        for offset, (row, prediction_text) in enumerate(
            zip(batch_rows, batch_prediction_texts),
            start=1,
        ):
            idx = batch_start + offset
            gold_answer = normalize_answer(row["final_answer"])
            predicted_answer = normalize_answer(extract_final_answer(prediction_text))
            has_reasoning = "Reasoning:" in prediction_text
            has_final_answer_tag = "Final Answer:" in prediction_text

            if has_reasoning:
                has_reasoning_count += 1

            if has_final_answer_tag:
                has_final_answer_tag_count += 1

            if has_reasoning and has_final_answer_tag:
                fully_formatted_count += 1

            is_correct = predicted_answer == gold_answer
            if is_correct:
                correct += 1

            results.append(
                {
                    "index": idx,
                    "problem": row["problem"],
                    "gold_answer": gold_answer,
                    "prediction_text": prediction_text,
                    "predicted_answer": predicted_answer,
                    "has_reasoning": has_reasoning,
                    "has_final_answer_tag": has_final_answer_tag,
                    "is_correct": is_correct,
                }
            )

        print(f"Processed {min(batch_start + len(batch_rows), len(rows))}/{len(rows)} samples...")

    accuracy = correct / len(rows) if rows else 0.0
    format_metrics = {
        "has_reasoning_count": has_reasoning_count,
        "has_final_answer_tag_count": has_final_answer_tag_count,
        "fully_formatted_count": fully_formatted_count,
        "has_reasoning_rate": has_reasoning_count / len(rows) if rows else 0.0,
        "has_final_answer_tag_rate": has_final_answer_tag_count / len(rows) if rows else 0.0,
        "fully_formatted_rate": fully_formatted_count / len(rows) if rows else 0.0,
    }
    return accuracy, results, format_metrics


def save_results(path, accuracy, rows, format_metrics):
    """Save evaluation results to json."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    content = {
        "num_samples": len(rows),
        "accuracy": accuracy,
        "generation_batch_size": GENERATION_BATCH_SIZE,
        "format_metrics": format_metrics,
        "results": rows,
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(content, f, indent=2, ensure_ascii=False)


def main():
    rows = read_jsonl(TEST_FILE)

    if MAX_TEST_SAMPLES is not None:
        rows = rows[:MAX_TEST_SAMPLES]

    model, tokenizer = load_model_and_tokenizer()
    accuracy, results, format_metrics = evaluate_rows(rows, model, tokenizer)
    save_results(RESULT_FILE, accuracy, results, format_metrics)

    print(f"Done. Evaluated {len(rows)} samples.")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Reasoning rate: {format_metrics['has_reasoning_rate']:.4f}")
    print(f"Final Answer tag rate: {format_metrics['has_final_answer_tag_rate']:.4f}")
    print(f"Fully formatted rate: {format_metrics['fully_formatted_rate']:.4f}")
    print(f"Saved results to: {RESULT_FILE}")


if __name__ == "__main__":
    main()
