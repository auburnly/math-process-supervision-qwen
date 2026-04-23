"""A first formal LoRA training script for reasoning_answer.

This script is the next step after the smoke test:
1. keep the same overall training logic
2. switch to more realistic training settings
3. train on the full local train/validation split

We keep the structure intentionally close to train_lora_reasoning_smoke.py
so the user can compare the two files line by line.
"""

from pathlib import Path
import json

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


MODEL_NAME = "Qwen/Qwen2.5-Math-7B-Instruct"

TRAIN_FILE = "data/sft/gsm8k/reasoning_answer/train.jsonl"
VAL_FILE = "data/sft/gsm8k/reasoning_answer/validation.jsonl"

OUTPUT_DIR = "outputs/reasoning_answer_lora_v1"

# Compared with the smoke test, we now use a more realistic max length.
MAX_LENGTH = 384

# None means: use the full split.
MAX_TRAIN_SAMPLES = None
MAX_VAL_SAMPLES = None

LEARNING_RATE = 2e-4
NUM_EPOCHS = 2
TRAIN_BATCH_SIZE = 1
EVAL_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8


def load_local_dataset():
    """Load local jsonl files as a Hugging Face dataset."""
    dataset = load_dataset(
        "json",
        data_files={
            "train": TRAIN_FILE,
            "validation": VAL_FILE,
        },
    )

    if MAX_TRAIN_SAMPLES is not None:
        train_size = min(MAX_TRAIN_SAMPLES, len(dataset["train"]))
        dataset["train"] = dataset["train"].select(range(train_size))

    if MAX_VAL_SAMPLES is not None:
        val_size = min(MAX_VAL_SAMPLES, len(dataset["validation"]))
        dataset["validation"] = dataset["validation"].select(range(val_size))

    return dataset


def load_model_and_tokenizer():
    """Load Qwen and wrap it with LoRA."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    model = get_peft_model(model, lora_config)
    model.config.use_cache = False

    return model, tokenizer


def tokenize_example(example, tokenizer):
    """Turn one SFT row into model inputs and labels.

    We only compute loss on the assistant response.
    Prompt tokens get label -100 so they are ignored by the loss.
    """
    prompt_ids = tokenizer(example["prompt"], add_special_tokens=False)["input_ids"]
    response_ids = tokenizer(example["response"], add_special_tokens=False)["input_ids"]

    input_ids = prompt_ids + response_ids + [tokenizer.eos_token_id]
    labels = [-100] * len(prompt_ids) + response_ids + [tokenizer.eos_token_id]
    attention_mask = [1] * len(input_ids)

    input_ids = input_ids[:MAX_LENGTH]
    labels = labels[:MAX_LENGTH]
    attention_mask = attention_mask[:MAX_LENGTH]

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


class SimpleDataCollator:
    """Pad input_ids, attention_mask, and labels into a batch."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        max_len = max(len(feature["input_ids"]) for feature in features)

        input_ids = []
        attention_mask = []
        labels = []

        for feature in features:
            pad_len = max_len - len(feature["input_ids"])

            input_ids.append(
                feature["input_ids"] + [self.tokenizer.pad_token_id] * pad_len
            )
            attention_mask.append(feature["attention_mask"] + [0] * pad_len)
            labels.append(feature["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def save_run_config():
    """Save a small record of the main training setup."""
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    config = {
        "model_name": MODEL_NAME,
        "train_file": TRAIN_FILE,
        "val_file": VAL_FILE,
        "max_length": MAX_LENGTH,
        "max_train_samples": MAX_TRAIN_SAMPLES,
        "max_val_samples": MAX_VAL_SAMPLES,
        "learning_rate": LEARNING_RATE,
        "num_epochs": NUM_EPOCHS,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
    }

    with open(Path(OUTPUT_DIR) / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def main():
    dataset = load_local_dataset()
    model, tokenizer = load_model_and_tokenizer()

    tokenized_dataset = dataset.map(
        lambda example: tokenize_example(example, tokenizer),
        remove_columns=dataset["train"].column_names,
    )

    data_collator = SimpleDataCollator(tokenizer)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=True,
        report_to="none",
        remove_unused_columns=False,
        gradient_checkpointing=True,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        data_collator=data_collator,
    )

    model.print_trainable_parameters()
    save_run_config()

    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("Done. reasoning_answer v1 LoRA training finished.")


if __name__ == "__main__":
    main()
