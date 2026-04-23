# Experiment Summary

## Title

Process Supervision for Math Finetuning: A Controlled Study on
`Qwen2.5-Math-7B-Instruct`

## Objective

This project investigates whether supervising the **reasoning process** improves
mathematical reasoning finetuning relative to supervising only the final answer.

The central comparison is:

- `answer_only`: train the model to output only `Final Answer: ...`
- `reasoning_answer`: train the model to output both reasoning text and the
  final answer
- `formatted_reasoning_answer`: train the model to output explicit
  `Step 1 / Step 2 / ... / Final Answer`

The goal is not to introduce a complex new method, but to isolate the effect of
supervision target design under a controlled setup.

## Experimental Setup

- Base model: `Qwen/Qwen2.5-Math-7B-Instruct`
- Finetuning method: `LoRA`
- Training dataset: `GSM8K train`
- Test dataset: `GSM8K test`
- Main metric: exact-match accuracy on extracted final answer

To keep the comparison fair, the two main experiments share:

- the same base model
- the same LoRA setup
- the same training epochs
- the same tokenizer and evaluation logic
- similar training budget

The main difference is the supervision target.

## Formal Results

| Experiment | Accuracy | Structure / Reasoning Rate | `Final Answer:` Tag Rate |
|---|---:|---:|---:|
| `answer_only v1` | `37.98%` | `0.00%` | `100.00%` |
| `reasoning_answer v1` | `80.14%` | `100.00%` | `96.59%` |
| `formatted_reasoning v1` | `80.52%` | `100.00% step-tag` | `95.91%` |

### Main Finding

Two main findings emerge:

- `reasoning_answer v1` outperforms `answer_only v1` by about
  **42.16 percentage points** on full `GSM8K test`.
- `formatted_reasoning v1` further improves over `reasoning_answer v1` by about
  **0.38 percentage points** while preserving highly consistent structured
  reasoning output.

Together, these form the central result of the project so far.

## Interpretation

The results support four clear conclusions.

### 1. Process supervision materially improves math performance

The difference between `37.98%` and `80.14%` is too large to interpret as a
small formatting effect. Under this setup, supervising the reasoning process
substantially improves mathematical problem solving.

### 2. Format learning is not the same as reasoning ability

`answer_only v1` achieves a perfect `Final Answer:` tag rate (`100%`), which
means the model learns the required output format very well. However, it still
performs poorly on actual problem solving (`37.98%` accuracy).

This suggests that correct output formatting alone is far from sufficient for
math reasoning.

### 3. Process supervision improves both behavior and competence

`reasoning_answer v1` not only reaches much higher accuracy, but also emits
reasoning text on every test sample (`100% reasoning rate`). This means process
supervision changes both:

- **what the model says**
- **how well the model solves problems**

### 4. Structured reasoning gives a small but meaningful extra gain

`formatted_reasoning v1` slightly outperforms `reasoning_answer v1`
(`80.52%` vs `80.14%`) while also learning an explicit `Step 1 / Step 2 / ...`
style consistently (`100% step-tag rate`).

This suggests that once process supervision is already present, making the
reasoning structure more explicit can still provide a small additional benefit.

## Qualitative Observations

Inspection of individual predictions shows that many `reasoning_answer v1`
outputs follow the desired structure closely:

```text
Reasoning:
...

Final Answer: ...
```

The remaining failures are often genuine reasoning mistakes rather than pure
formatting failures. Representative examples include:

- house flipping profit predicted `7500` instead of gold `70000`
- glasses discount total predicted `104` instead of gold `64`
- interrupted download problem predicted `100` instead of gold `160`

This suggests that once process supervision is added, the next bottleneck is
less about "can the model produce reasoning text?" and more about "can the
model execute the reasoning correctly?".

For the structured variant, the key qualitative observation is different:

- the model reliably learns explicit step tags
- the gain over plain reasoning supervision is positive but modest

So the structured format appears to help a little, but it does not completely
change the underlying difficulty of the reasoning task.

## Limitation

Although the structured variant improves step-format consistency, `Final
Answer:` is still not perfectly stable (`95.91%`, slightly below
`reasoning_answer v1` at `96.59%`).

So the project currently suggests:

- process supervision is the major driver of performance gain
- additional structural formatting can help a little
- but formatting alone is not the main bottleneck

## Current Conclusion

Under a controlled LoRA finetuning setup on `Qwen2.5-Math-7B-Instruct`,
**process supervision strongly outperforms answer-only supervision on GSM8K**,
and **explicit step-by-step formatting provides a small additional gain** on
top of reasoning supervision.

At the current stage of the project, this is the main result that should be
highlighted in the repository, project summary, and internship outreach
materials.
