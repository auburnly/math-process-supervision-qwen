# Data

This repository keeps the final SFT-ready GSM8K data used by the three main
experiments.

Current structure:

```text
data/
  sft/
    gsm8k/
      answer_only/
      reasoning_answer/
      formatted_reasoning_answer/
```

Intermediate preprocessing artifacts such as `data/processed/` and
`data/previews/` are local-only and ignored by Git.
