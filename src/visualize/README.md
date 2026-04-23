# Visualization

This folder contains plotting scripts for public-facing figures.

- `plot_gsm8k_results.py`
  - builds the main comparison figures used in the repository from
    `reports/data/formal_gsm8k_results.json`
- `plot_formal_training_comparison.py`
  - builds side-by-side training and validation loss comparisons for the three
    formal runs once the remote `outputs/` directory has been synced locally
- `plot_training_curves.py`
  - builds training-loss / eval-loss curves from a synced
    `trainer_state.json`

Typical usage:

```bash
python src/visualize/plot_gsm8k_results.py
python src/visualize/plot_formal_training_comparison.py
python src/visualize/plot_training_curves.py outputs/reasoning_answer_lora_v1/checkpoint-1682/trainer_state.json --title "Reasoning Supervision Training Curve" --output-name reasoning_training_curve.png
```
