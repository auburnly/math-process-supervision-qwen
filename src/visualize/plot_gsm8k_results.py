"""Plot public-facing summary figures for the formal GSM8K comparison."""

from pathlib import Path
import json

import matplotlib.pyplot as plt


RESULTS_FILE = Path("reports/data/formal_gsm8k_results.json")
OUTPUT_DIR = Path("reports/figures")

COLORS = {
    "answer_only": "#4C566A",
    "reasoning_answer": "#2A9D8F",
    "formatted_reasoning": "#E07A5F",
}


def load_results():
    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def percent(x):
    return x * 100.0


def annotate_bars(ax, bars, values):
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.0,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )


def make_accuracy_chart(experiments):
    labels = [exp["name"] for exp in experiments]
    values = [percent(exp["accuracy"]) for exp in experiments]
    colors = [COLORS[exp["short_name"]] for exp in experiments]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(labels, values, color=colors, width=0.62)

    ax.set_title("GSM8K Accuracy by Supervision Strategy", fontsize=15, fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 90)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    annotate_bars(ax, bars, values)

    ax.text(
        0.01,
        0.96,
        "Process supervision yields a large gain; structured reasoning adds a small further improvement.",
        transform=ax.transAxes,
        fontsize=10,
        va="top",
        color="#333333",
    )

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "gsm8k_accuracy_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_behavior_chart(experiments):
    labels = [exp["name"] for exp in experiments]
    structure_values = [percent(exp["structure_rate"]) for exp in experiments]
    final_values = [percent(exp["final_answer_tag_rate"]) for exp in experiments]
    colors = [COLORS[exp["short_name"]] for exp in experiments]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    bars1 = axes[0].bar(labels, structure_values, color=colors, width=0.62)
    axes[0].set_title("Reasoning / Step Structure Emission", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Rate (%)")
    axes[0].set_ylim(0, 110)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_axisbelow(True)
    annotate_bars(axes[0], bars1, structure_values)

    bars2 = axes[1].bar(labels, final_values, color=colors, width=0.62)
    axes[1].set_title("Final Answer Tag Rate", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Rate (%)")
    axes[1].set_ylim(0, 110)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].set_axisbelow(True)
    annotate_bars(axes[1], bars2, final_values)

    fig.suptitle("Output Behavior on GSM8K", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "gsm8k_format_behavior.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_gain_chart(experiments):
    acc_map = {exp["short_name"]: percent(exp["accuracy"]) for exp in experiments}
    labels = [
        "reasoning_answer\nvs answer_only",
        "formatted_reasoning\nvs reasoning_answer",
    ]
    values = [
        acc_map["reasoning_answer"] - acc_map["answer_only"],
        acc_map["formatted_reasoning"] - acc_map["reasoning_answer"],
    ]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    bars = ax.bar(labels, values, color=["#2A9D8F", "#E07A5F"], width=0.58)
    ax.set_title("Accuracy Gain from Better Supervision", fontsize=15, fontweight="bold")
    ax.set_ylabel("Accuracy gain (percentage points)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    annotate_bars(ax, bars, values)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "gsm8k_accuracy_gain.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_results()
    experiments = data["experiments"]
    make_accuracy_chart(experiments)
    make_behavior_chart(experiments)
    make_gain_chart(experiments)
    print(f"Saved figures to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
