#!/bin/bash

# ======================================================================================
# ScienceQA Automated Evaluation Script
#
# Generates experiment names automatically from codebase, config, and timestamp.
#
# Usage:
# ./scienceqa.sh <codebase_path> [model_path]
# 
# Note: pass configuration via the ABLATION_CONFIG environment variable.
# ======================================================================================

set -eu -o pipefail

# --- Suppress repetitive Hugging Face / Transformers warnings unless overridden ---
if [ -z "${TRANSFORMERS_VERBOSITY:-}" ]; then
    export TRANSFORMERS_VERBOSITY="error"
fi
if [ -z "${PYTHONWARNINGS:-}" ]; then
    export PYTHONWARNINGS="ignore:.*do_sample.*top_p.*:UserWarning,ignore:.*do_sample.*temperature.*:UserWarning"
fi


# --- Argument validation and model path ---
if [ "$#" -eq 1 ]; then
    # Use default model path when only one argument is provided
    MODEL_PATH="liuhaotian/llava-v1.5-7b"
    echo "Model path not specified; using default: ${MODEL_PATH}"
elif [ "$#" -eq 2 ]; then
    # Use the second argument as the model path when provided
    MODEL_PATH="$2"
    echo "Using specified model path: ${MODEL_PATH}"
else
    echo "Error: invalid number of arguments."
    echo "Usage: $0 <codebase_path> [model_path]"
    exit 1
fi

# Common variables
MODEL_CODEBASE_PATH="$1"
if [ -n "${ABLATION_CONFIG:-}" ]; then
    echo "Using evaluation config: ${ABLATION_CONFIG}"
fi

# --- Common variables ---
# MODEL_CODEBASE_PATH is set during argument parsing

# --- Generate experiment name ---
function generate_experiment_name() {
    local codebase_path="$1"
    
    # Extract codebase name
    local codebase_name=$(basename "$codebase_path")
    
    # Current timestamp
    local timestamp=$(date +"%Y%m%d_%H%M%S")
    
    # Check whether an evaluation config is set
    local config_name="baseline"
    if [ -n "${ABLATION_CONFIG:-}" ]; then
        # Extract config name from file path
        config_name=$(basename "${ABLATION_CONFIG}" .json)
        echo "Detected evaluation config: ${config_name}" >&2
    else
        echo "No evaluation config detected; using baseline mode" >&2
    fi
    
    # Format: <codebase>_<config>_ScienceQA_<timestamp>
    echo "${codebase_name}_${config_name}_scienceqa_${timestamp}"
}

EXPERIMENT_NAME=$(generate_experiment_name "$MODEL_CODEBASE_PATH")

DATASETS_ROOT="${DATASETS_ROOT:-${MODEL_CODEBASE_PATH}/data}"
ANSWERS_DIR="${DATASETS_ROOT}/scienceqa/answers"
ANSWERS_FILE="${ANSWERS_DIR}/${EXPERIMENT_NAME}.jsonl"

# --- Main evaluation workflow ---
echo "============================================================"
echo "Starting ScienceQA evaluation"
echo "Codebase: ${MODEL_CODEBASE_PATH}"
echo "Experiment: ${EXPERIMENT_NAME}"
echo "Model Path: ${MODEL_PATH}"
echo "============================================================"

# --- Enter codebase directory ---
if [ ! -d "$MODEL_CODEBASE_PATH" ]; then
    echo "Error: codebase path does not exist: ${MODEL_CODEBASE_PATH}"
    exit 1
fi
cd "$MODEL_CODEBASE_PATH"

# --- Step 1: Generate model answers ---
echo "--- ScienceQA Step 1: Generate model answers ---"
mkdir -p "$ANSWERS_DIR"
python -m llava.eval.model_vqa_science \
    --model-path "${MODEL_PATH}" \
    --question-file "${DATASETS_ROOT}/scienceqa/llava_test_CQM-A.json" \
    --image-folder "${DATASETS_ROOT}/scienceqa/images/test" \
    --answers-file "${ANSWERS_FILE}" \
    --single-pred-prompt \
    --temperature 0 \
    --conv-mode vicuna_v1

# --- Step 2: Evaluate results ---
echo "--- ScienceQA Step 2: Evaluate results ---"
python llava/eval/eval_science_qa.py \
    --base-dir "${DATASETS_ROOT}/scienceqa" \
    --result-file "${ANSWERS_FILE}" \
    --output-file "${ANSWERS_DIR}/${EXPERIMENT_NAME}_output.jsonl" \
    --output-result "${ANSWERS_DIR}/${EXPERIMENT_NAME}_result.json"

echo "ScienceQA evaluation completed."

# --- Token statistics summary (if enabled) ---
if [ -n "${ABLATION_CONFIG:-}" ]; then
    echo
    echo "--- ScienceQA token statistics summary ---"
    cd "$MODEL_CODEBASE_PATH"
    python -c "
try:
    import sys
    sys.path.insert(0, 'ablation_experiments')
    from core.token_statistics import print_token_statistics_summary, get_token_batch_count, save_token_statistics_summary
    import os
    
    sample_count = get_token_batch_count()
    if sample_count > 0:
        print_token_statistics_summary()
        
        # Save statistics file
        output_dir = 'ablation_experiments/results'
        os.makedirs(output_dir, exist_ok=True)
        save_file = f'{output_dir}/scienceqa_token_stats_${EXPERIMENT_NAME}.json'
        save_token_statistics_summary(save_file)
        print(f'Token statistics saved to: {save_file}')
    else:
        print('No token statistics found (collection may be disabled).')
except ImportError:
    print('Token statistics module not found; skipping summary.')
except Exception as e:
    print(f'Failed to export token statistics: {e}')
"
fi
