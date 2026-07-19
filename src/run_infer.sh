#!/bin/bash

INPUT_PATH="data/input/valence_test.csv"
PROMPT_FILE="config/prompt.yaml"
OUTPUT_DIR="data/output"

# Model
MODELS=("Qwen/Qwen2.5-1.5B-Instruct" "Qwen/Qwen2.5-3B-Instruct" "Qwen/Qwen2.5-7B-Instruct")
EXPERIMENTS=("dual_process" "anchoring" "experiment")

mkdir -p "${OUTPUT_DIR}"

# Run inference
for MODEL in "${MODELS[@]}"; do
    MODEL_SHORT=$(basename "${MODEL}")
    echo "Using model: ${MODEL_SHORT}"

    for EXPERIMENT in "${EXPERIMENTS[@]}"; do
        if [ "${EXPERIMENT}" = "anchoring" ]; then
            OUTPUT_PATH="${OUTPUT_DIR}/${MODEL_SHORT}_anchored_results.json"
        elif [ "${EXPERIMENT}" = "experiment" ]; then
            OUTPUT_PATH="${OUTPUT_DIR}/${MODEL_SHORT}_experiment_results.json"
        else
            OUTPUT_PATH="${OUTPUT_DIR}/${MODEL_SHORT}_results.json"
        fi

        if [ -f "${OUTPUT_PATH}" ]; then
            echo "Output file ${OUTPUT_PATH} already exists, skipping ${MODEL_SHORT} (${EXPERIMENT})"
            continue
        fi

        # Run
        echo "Starting inference (${EXPERIMENT})"
        python3 "code/infer.py" \
            --model "${MODEL}" \
            --tokenizer "${MODEL}" \
            --data_file "${INPUT_PATH}" \
            --prompt_file "${PROMPT_FILE}" \
            --experiment "${EXPERIMENT}" \
            --size "${SIZE}" \
            --output_path "${OUTPUT_PATH}"

        echo "Completed processing ${MODEL_SHORT} (${EXPERIMENT})"
    done
done