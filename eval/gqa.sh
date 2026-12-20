#!/bin/bash

# ======================================================================================
# GQA Automated Evaluation Script
#
# Generates experiment names automatically from codebase, config, and timestamp.
#
# Usage:
# ./gqa.sh <codebase_path> [model_path]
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
    MODEL_PATH="liuhaotian/llava-v1.5-7b"
    echo "Model path not specified; using default: ${MODEL_PATH}"
elif [ "$#" -eq 2 ]; then
    MODEL_PATH="$2"
    echo "Using specified model path: ${MODEL_PATH}"
else
    echo "Error: invalid number of arguments."
    echo "Usage: $0 <codebase_path> [model_path]"
    exit 1
fi

# --- Common variables ---
MODEL_CODEBASE_PATH="$1"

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
    
    # Format: <codebase>_<config>_GQA_<timestamp>
    echo "${codebase_name}_${config_name}_gqa_${timestamp}"
}

EXPERIMENT_NAME=$(generate_experiment_name "$MODEL_CODEBASE_PATH")

DATASETS_ROOT="${DATASETS_ROOT:-${MODEL_CODEBASE_PATH}/data}"
GQA_ROOT="${DATASETS_ROOT}/gqa"
ANSWERS_DIR="${GQA_ROOT}/answers"
ANSWERS_FILE="${ANSWERS_DIR}/${EXPERIMENT_NAME}.jsonl"
TESTDEV_SPLIT="llava_gqa_testdev_balanced"
QUESTION_FILE="${GQA_ROOT}/${TESTDEV_SPLIT}.jsonl"
CONVERTED_FILE="${ANSWERS_DIR}/${EXPERIMENT_NAME}_testdev_balanced_predictions.json"

# --- Main evaluation workflow ---
echo "============================================================"
echo "Starting GQA evaluation"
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
echo "--- GQA Step 1: Generate model answers ---"
mkdir -p "$ANSWERS_DIR"
if [ ! -f "$QUESTION_FILE" ]; then
    echo "Error: GQA testdev question file not found: ${QUESTION_FILE}"
    exit 1
fi
python -m llava.eval.model_vqa_loader     --model-path "${MODEL_PATH}"     --question-file "${QUESTION_FILE}"     --image-folder "${GQA_ROOT}/data/images"     --answers-file "${ANSWERS_FILE}"     --temperature 0     --conv-mode vicuna_v1

# --- Step 2: Convert answer format ---
echo "--- GQA Step 2: Convert answer format ---"
python scripts/convert_gqa_for_eval.py     --src "${ANSWERS_FILE}"     --dst "${CONVERTED_FILE}"

# --- Step 3: Evaluate results ---
echo "--- GQA Step 3: Evaluate results ---"
cd "${GQA_ROOT}/data"
if [ -f "eval_llava15_testdev_patch.py" ]; then
    python eval_llava15_testdev_patch.py         --tier testdev_balanced         --questions "testdev_balanced_questions.json"         --predictions "${CONVERTED_FILE}"
else
    echo "Warning: GQA patched eval script not found; skipping scoring."
    echo "Converted answers saved to: ${CONVERTED_FILE}"
fi

echo "GQA evaluation completed."

# --- Token statistics summary (if enabled) ---
if [ -n "${ABLATION_CONFIG:-}" ]; then
    echo
    echo "--- GQA token statistics summary ---"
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
        save_file = f'{output_dir}/gqa_token_stats_${EXPERIMENT_NAME}.json'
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
