"""Smoke-test GSM8K evaluation script for reasoning_answer LoRA."""

from pathlib import Path
import json
import re

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL_NAME = "Qwen/Qwen2.5-Math-7B-Instruct"
ADAPTER_DIR = "outputs/reasoning_answer_lora_simple"
TEST_FILE = "data/sft/gsm8k/reasoning_answer/test.jsonl"
RESULT_FILE = "outputs/reasoning_answer_lora_simple/gsm8k_smoke_eval.json"

MAX_TEST_SAMPLES = 20
MAX_NEW_TOKENS = 256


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

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
    )

    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model.eval()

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


def generate_response(model, tokenizer, prompt):
    """Generate the assistant response for one prompt."""
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {key: value.to(model.device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    prompt_length = inputs["input_ids"].shape[1]
    generated_ids = outputs[0][prompt_length:]
    response_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return response_text


def evaluate_rows(rows, model, tokenizer):
    """Run generation and compute simple exact-match accuracy."""
    results = []
    correct = 0

    for idx, row in enumerate(rows, start=1):
        prompt = row["prompt"]
        gold_answer = normalize_answer(row["final_answer"])

        prediction_text = generate_response(model, tokenizer, prompt)
        predicted_answer = normalize_answer(extract_final_answer(prediction_text))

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
                "is_correct": is_correct,
            }
        )

        print(
            f"[{idx}/{len(rows)}] gold={gold_answer} | pred={predicted_answer} | correct={is_correct}"
        )

    accuracy = correct / len(rows) if rows else 0.0
    return accuracy, results


def save_results(path, accuracy, rows):
    """Save evaluation results to json."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    content = {
        "num_samples": len(rows),
        "accuracy": accuracy,
        "results": rows,
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(content, f, indent=2, ensure_ascii=False)


def main():
    rows = read_jsonl(TEST_FILE)
    rows = rows[:MAX_TEST_SAMPLES]

    model, tokenizer = load_model_and_tokenizer()
    accuracy, results = evaluate_rows(rows, model, tokenizer)
    save_results(RESULT_FILE, accuracy, results)

    print(f"Done. Evaluated {len(rows)} samples.")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Saved results to: {RESULT_FILE}")


if __name__ == "__main__":
    main()
