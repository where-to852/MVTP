#!/bin/bash

# ======================================================================================
# MME Automated Evaluation Script
#
# Generates experiment names automatically from codebase, config, and timestamp.
#
# Usage:
# ./mme.sh <codebase_path> [model_path]
#
# Example (default model):
# ./mme.sh /path/to/my/llava/fork
#
# Example (custom model):
# ./mme.sh /path/to/llava/fork /path/to/my/other/model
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
    
    # Format: <codebase>_<config>_MME_<timestamp>
    echo "${codebase_name}_${config_name}_mme_${timestamp}"
}

EXPERIMENT_NAME=$(generate_experiment_name "$MODEL_CODEBASE_PATH")

DATASETS_ROOT="${DATASETS_ROOT:-${MODEL_CODEBASE_PATH}/data}"
MME_ROOT="${DATASETS_ROOT}/MME"
ANSWERS_FILE="${MME_ROOT}/answers/${EXPERIMENT_NAME}.jsonl"

if [ -d "${MME_ROOT}/MME_Benchmark_release_version/MME_Benchmark" ]; then
    MME_IMAGE_ROOT="${MME_ROOT}/MME_Benchmark_release_version/MME_Benchmark"
elif [ -d "${MME_ROOT}/MME_Benchmark_release_version" ]; then
    MME_IMAGE_ROOT="${MME_ROOT}/MME_Benchmark_release_version"
else
    echo "Error: MME image directory not found."
    echo "Expected one of:"
    echo "  - ${MME_ROOT}/MME_Benchmark_release_version/MME_Benchmark"
    echo "  - ${MME_ROOT}/MME_Benchmark_release_version"
    exit 1
fi

# --- Main evaluation workflow ---
echo "============================================================"
echo "Starting MME evaluation"
echo "Codebase: ${MODEL_CODEBASE_PATH}"
echo "Experiment: ${EXPERIMENT_NAME}"
echo "Model Path: ${MODEL_PATH}"
echo "MME Image Directory: ${MME_IMAGE_ROOT}"
echo "============================================================"

# --- Enter codebase directory ---
if [ ! -d "$MODEL_CODEBASE_PATH" ]; then
    echo "Error: codebase path does not exist: ${MODEL_CODEBASE_PATH}"
    exit 1
fi
cd "$MODEL_CODEBASE_PATH"

# --- Step 1: Generate model answers ---
echo
echo "--- Step 1: Generate model answers (.jsonl) ---"
mkdir -p "$(dirname "$ANSWERS_FILE")"
python -m llava.eval.model_vqa_loader \
    --model-path "${MODEL_PATH}" \
    --question-file "${MME_ROOT}/llava_mme.jsonl" \
    --image-folder "${MME_IMAGE_ROOT}" \
    --answers-file "${ANSWERS_FILE}" \
    --temperature 0 \
    --conv-mode vicuna_v1
echo "Answer file generated: ${ANSWERS_FILE}"

# --- Step 2: Convert answer format ---
echo
echo "--- Step 2: Convert answer format for scoring ---"
cd "$MME_ROOT"
python convert_answer_to_mme.py --experiment "${EXPERIMENT_NAME}"
echo "Answer conversion complete; output directory: eval_tool/answers/${EXPERIMENT_NAME}/"


# --- Step 3: Compute final score ---
echo
echo "--- Step 3: Compute final score ---"
if [ -d "eval_tool" ]; then
    cd eval_tool
    if [ -f "calculation_ori.py" ]; then
        python calculation_ori.py --results_dir "answers/${EXPERIMENT_NAME}"
    elif [ -f "calculation.py" ]; then
        python calculation.py --results_dir "answers/${EXPERIMENT_NAME}"
    else
        echo "Warning: MME scoring script not found; skipping scoring."
    fi
else
    echo "Warning: MME/eval_tool directory not found; skipping scoring."
fi

echo
echo "============================================================"
echo "MME evaluation completed."
echo "============================================================"

# --- Step 4: Verify token statistics output ---
# Check whether model_vqa_loader already generated the token statistics file
results_dir="${MODEL_CODEBASE_PATH}/ablation_experiments/results"
token_stats_file="${results_dir}/token_stats_${EXPERIMENT_NAME}.json"

if [ -f "$token_stats_file" ]; then
    echo
    if [ -n "${ABLATION_CONFIG:-}" ]; then
        echo "Token statistics saved to: $token_stats_file (config mode)"
    else
        echo "Token statistics saved to: $token_stats_file (baseline mode)"
    fi
else
    echo
    echo "--- Step 4: Fallback token statistics check ---"
    echo "Primary statistics output not found; attempting fallback collection..."
    cd "$MODEL_CODEBASE_PATH"
    python -c "
try:
    import sys
    from ablation_experiments.core.token_statistics import print_token_statistics_summary, get_token_batch_count, save_token_statistics_summary
    import os
    
    sample_count = get_token_batch_count()
    if sample_count > 0:
        is_baseline = not bool(os.environ.get('ABLATION_CONFIG'))
        mode_text = 'baseline' if is_baseline else 'configured'
        print(f'Found token statistics ({mode_text}); generating summary...')
        print_token_statistics_summary()
        
        # Save statistics file
        output_dir = 'ablation_experiments/results'
        os.makedirs(output_dir, exist_ok=True)
        save_file = f'{output_dir}/mme_token_stats_${EXPERIMENT_NAME}.json'
        save_token_statistics_summary(save_file)
        print(f'Token statistics saved to: {save_file}')
    else:
        print('No token statistics found; verify that the statistics module is enabled.')
except ImportError:
    print('Token statistics module not found; skipping summary.')
except Exception as e:
    print(f'Failed to export token statistics: {e}')
"
fi
