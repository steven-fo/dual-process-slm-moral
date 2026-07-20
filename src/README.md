# Src

This folder contains shell helpers for batch execution.

## Script

- `run_infer.sh`: loops over the supported Qwen models and experiment modes, then calls `code/infer.py` for each run.

## How To Run

Run it from the repository root so the relative paths resolve correctly:

```bash
bash src/run_infer.sh
```

No extra environment variables are required.

## Outputs

The script writes JSON results to `data/output/`, using filenames such as:

- `qwen2.5_1.5B_results.json`
- `qwen2.5_7B_anchored_results.json`
- `qwen2.5_3B_experiment_results.json`