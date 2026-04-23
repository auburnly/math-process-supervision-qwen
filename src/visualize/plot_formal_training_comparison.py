"""Plot polished training-curve comparisons for the three formal runs."""

from pathlib import Path
import json

import matplotlib.pyplot as plt


OUTPUT_DIR = Path("reports/figures")
TRAINER_STATES = {
    "answer_only": Path("outputs_bundle/outputs/answer_only_lora_v1/checkpoint-1682/trainer_state.json"),
    "reasoning_answer": Path("outputs_bundle/outputs/reasoning_answer_lora_v1/checkpoint-1682/trainer_state.json"),
    "formatted_reasoning": Path("outputs_bundle/outputs/formatted_reasoning_lora_v1/checkpoint-1682/trainer_state.json"),
}

LABELS = {
    "answer_only": "answer_only v1",
    "reasoning_answer": "reasoning_answer v1",
    "formatted_reasoning": "formatted_reasoning v1",
}

COLORS = {
    "answer_only": "#4C566A",
    "reasoning_answer": "#2A9D8F",
    "formatted_reasoning": "#E07A5F",
}


def load_trainer_state(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_series(log_history):
    train_steps = []
    train_losses = []
    eval_steps = []
    eval_losses = []

    for item in log_history:
        if "loss" in item and "eval_loss" not in item and "step" in item:
            train_steps.append(item["step"])
            train_losses.append(item["loss"])

        if "eval_loss" in item and "step" in item:
            eval_steps.append(item["step"])
            eval_losses.append(item["eval_loss"])

    return train_steps, train_losses, eval_steps, eval_losses


def smooth(values, window=5):
    if len(values) < window:
        return values

    smoothed = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        chunk = values[start : i + 1]
        smoothed.append(sum(chunk) / len(chunk))
    return smoothed


def plot_loss_comparison(series_by_run):
    fig, ax = plt.subplots(figsize=(10.5, 6))

    for key, series in series_by_run.items():
        train_steps, train_losses, eval_steps, eval_losses = series
        ax.plot(
            train_steps,
            smooth(train_losses, window=5),
            linewidth=2.6,
            color=COLORS[key],
            label=LABELS[key],
        )
        ax.scatter(
            eval_steps,
            eval_losses,
            color=COLORS[key],
            s=64,
            edgecolor="white",
            linewidth=0.9,
            zorder=3,
        )

    ax.set_title("Training Loss Trajectories Across Supervision Strategies", fontsize=15, fontweight="bold")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(frameon=False)
    ax.text(
        0.01,
        0.96,
        "Circles mark validation loss checkpoints at the end of each epoch.",
        transform=ax.transAxes,
        fontsize=10,
        va="top",
        color="#333333",
    )

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "formal_training_loss_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_final_eval_loss(series_by_run):
    labels = []
    values = []
    colors = []

    for key, series in series_by_run.items():
        _, _, _, eval_losses = series
        labels.append(LABELS[key])
        values.append(eval_losses[-1])
        colors.append(COLORS[key])

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    bars = ax.bar(labels, values, color=colors, width=0.62)
    ax.set_title("Final Validation Loss by Supervision Strategy", fontsize=15, fontweight="bold")
    ax.set_ylabel("Eval loss")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.008,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "formal_eval_loss_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    series_by_run = {}
    for key, path in TRAINER_STATES.items():
        state = load_trainer_state(path)
        series_by_run[key] = extract_series(state.get("log_history", []))

    plot_loss_comparison(series_by_run)
    plot_final_eval_loss(series_by_run)
    print(f"Saved training comparison figures to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
