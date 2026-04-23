"""Plot training curves from Hugging Face Trainer state files.

This script is meant for the formal training runs once `trainer_state.json`
files have been synced back from remote outputs.
"""

from pathlib import Path
import argparse
import json

import matplotlib.pyplot as plt


DEFAULT_OUTPUT_DIR = Path("reports/figures")


def load_trainer_state(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_log_series(log_history):
    train_steps = []
    train_loss = []
    eval_steps = []
    eval_loss = []

    for item in log_history:
        if "loss" in item and "eval_loss" not in item and "step" in item:
            train_steps.append(item["step"])
            train_loss.append(item["loss"])

        if "eval_loss" in item and "step" in item:
            eval_steps.append(item["step"])
            eval_loss.append(item["eval_loss"])

    return train_steps, train_loss, eval_steps, eval_loss


def plot_training_curve(trainer_state_path, title, output_name):
    state = load_trainer_state(trainer_state_path)
    log_history = state.get("log_history", [])
    train_steps, train_loss, eval_steps, eval_loss = extract_log_series(log_history)

    if not train_steps and not eval_steps:
        raise ValueError(f"No usable log history found in {trainer_state_path}")

    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5.5))

    if train_steps:
        ax.plot(train_steps, train_loss, marker="o", linewidth=2, markersize=4, label="train loss", color="#2A9D8F")

    if eval_steps:
        ax.plot(eval_steps, eval_loss, marker="s", linewidth=2, markersize=5, label="eval loss", color="#E07A5F")

    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(DEFAULT_OUTPUT_DIR / output_name, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trainer_state", help="Path to trainer_state.json")
    parser.add_argument("--title", default="Training Curve")
    parser.add_argument("--output-name", default="training_curve.png")
    args = parser.parse_args()

    plot_training_curve(Path(args.trainer_state), args.title, args.output_name)
    print(f"Saved curve to: {DEFAULT_OUTPUT_DIR / args.output_name}")


if __name__ == "__main__":
    main()
