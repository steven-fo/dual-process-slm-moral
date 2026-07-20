# Config

This folder stores prompt templates used by the inference pipeline.

## Files

- `prompt.yaml`: YAML prompt templates for the `fast`, `slow`, `anchor`, and `experiment` prompt modes.

## Purpose

`code/infer.py` loads this file to format the model input before each generation call. The placeholders used by the templates are:

- `{situation}`
- `{vrd}`
- `{text}`
- `{anchor}` where applicable

## Usage

The file is read automatically when you run inference, for example:

```bash
python3 code/infer.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --tokenizer Qwen/Qwen2.5-1.5B-Instruct \
  --data_file data/input/valence_test.csv \
  --prompt_file config/prompt.yaml \
  --experiment dual_process \
  --output_path data/output/qwen2.5_1.5B_results.json
```

If you change the prompts, rerun inference and then rerun evaluation and analysis so the derived metrics and figures stay in sync.