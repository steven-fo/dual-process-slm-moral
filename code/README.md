# Code

This folder contains the main Python entry points for the project.

## Scripts

- `infer.py`: runs model inference for the dual-process, anchoring, or experiment prompt modes and saves JSON outputs.
- `eval.py`: parses generated results and writes combined evaluation metrics.
- `analysis.py`: builds charts, confusion matrices, and summary tables from the saved results.
- `supplementary_slow_label_distribution.py`: creates a focused slow-label distribution analysis for overthinking cases.
- `supplementary_valence_distribution.py`: plots the valence distribution for the first 1000 input rows.

## How To Run

Install dependencies from the repository root first:

```bash
pip install -r requirements.txt
```

Run inference from the repository root so the relative paths in the scripts resolve correctly:

```bash
python3 code/infer.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --tokenizer Qwen/Qwen2.5-1.5B-Instruct \
  --data_file data/input/valence_test.csv \
  --prompt_file config/prompt.yaml \
  --experiment dual_process \
  --output_path data/output/qwen2.5_1.5B_results.json
```

Create the combined metrics file:

```bash
python3 code/eval.py
```

Generate analysis outputs:

```bash
python3 code/analysis.py
python3 code/supplementary_slow_label_distribution.py
python3 code/supplementary_valence_distribution.py
```

## Notes

- The scripts assume they are launched from the repository root.
- The inference code uses the prompt templates in `config/prompt.yaml`.
- Results are written to `data/output/` and analysis artifacts to `data/output/analysis/`.