# Dual Process SLM Moral

This repository contains code for running and analyzing dual-process prompting experiments on moral valence classification. The workflow uses a causal language model to predict whether a value-related descriptor supports, opposes, or depends on the situation, then parses and evaluates the generated answers.

## Repository Layout

- `code/`: Python scripts for inference, evaluation, and analysis.
- `config/`: Prompt templates used by inference.
- `data/`: Input data, generated JSON results, and analysis artifacts.
- `main_papers/`: Reference papers related to the project.
- `src/`: Shell script for batch inference runs.

## Setup

Install the Python dependencies first:

```bash
pip install -r requirements.txt
```

The inference scripts use Hugging Face models such as Qwen 2.5 Instruct variants, so you may also need access to the model weights and enough GPU memory for the selected model.

## Typical Workflow

1. Run inference to generate raw model outputs in `data/output/`.
2. Evaluate the generated JSON files to produce combined metrics.
3. Run the analysis scripts to create plots and summary tables under `data/output/analysis/`.

## Common Commands

Run a single inference job:

```bash
python3 code/infer.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --tokenizer Qwen/Qwen2.5-1.5B-Instruct \
  --data_file data/input/valence_test.csv \
  --prompt_file config/prompt.yaml \
  --experiment dual_process \
  --output_path data/output/qwen2.5_1.5B_results.json
```

Build the combined evaluation summary:

```bash
python3 code/eval.py
```

Generate the analysis figures and supplementary tables:

```bash
python3 code/analysis.py
python3 code/supplementary_slow_label_distribution.py
python3 code/supplementary_valence_distribution.py
```

Run the batch shell script:

```bash
bash src/run_infer.sh
```

## Outputs

- Inference results: `data/output/*_results.json`
- Combined metrics: `data/output/combined_evaluation_metrics.json`
- Plots and supplementary files: `data/output/analysis/`