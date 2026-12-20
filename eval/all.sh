#!/bin/bash

# ======================================================================================
# Unified Multi-Task Evaluation Launcher
#
# Runs one or more benchmark evaluation scripts and automatically generates
# experiment names and log files.
#
# Usage:
#   ./all.sh <codebase_path> [task_list|all] [model_path] [--ablation-config <config>]
#
# Examples:
#   1. Run all benchmarks with the default model:
#      ./all.sh /path/to/MVTP all
#   2. Run selected benchmarks:
#      ./all.sh /path/to/MVTP "mme,textvqa"
#   3. Run all benchmarks with a specified model and configuration:
#      ./all.sh /path/to/MVTP all /path/to/model --ablation-config multi_layer_cls_head_attention
#   4. Specify configuration via environment variable:
#      export ABLATION_CONFIG=/path/to/config.json
#      ./all.sh /path/to/MVTP all
# ======================================================================================

set -eu -o pipefail

# Suppress repetitive Hugging Face / Transformers warnings unless overridden
if [ -z "${TRANSFORMERS_VERBOSITY:-}" ]; then
    export TRANSFORMERS_VERBOSITY="error"
fi
if [ -z "${PYTHONWARNINGS:-}" ]; then
    export PYTHONWARNINGS="ignore:.*do_sample.*top_p.*:UserWarning,ignore:.*do_sample.*temperature.*:UserWarning"
fi

ALL_AVAILABLE_SCRIPTS=(mme.sh scienceqa.sh textvqa.sh gqa.sh mmbench.sh pope.sh)

# --- Argument validation and parsing ---
if [ "$#" -lt 1 ]; then
    echo "Error: invalid number of arguments."
    echo "Usage: $0 <codebase_path> [task_list|all] [model_path] [--ablation-config <config>]"
    echo "Examples:"
    echo "  $0 /path/to/MVTP all"
    echo "  $0 /path/to/MVTP mme,textvqa --ablation-config multi_layer_cls_head_attention"
    echo "  $0 /path/to/MVTP all /path/to/model --ablation-config baseline"
    exit 1
fi

MODEL_CODEBASE_PATH="$1"

if [ ! -d "$MODEL_CODEBASE_PATH" ]; then
    echo "Error: codebase path does not exist: ${MODEL_CODEBASE_PATH}"
    exit 1
fi

# Default settings
BENCHMARK_INPUT="all"
if [ -n "${MODEL_PATH:-}" ]; then
    MODEL_PATH_IS_DEFAULT=false
else
    MODEL_PATH="liuhaotian/llava-v1.5-7b"
    MODEL_PATH_IS_DEFAULT=true
fi
ABLATION_CONFIG="${ABLATION_CONFIG:-}"

# Parse remaining arguments
shift 1
while [[ $# -gt 0 ]]; do
    case $1 in
        --ablation-config)
            ABLATION_CONFIG="$2"
            shift 2
            ;;
        --ablation-config=*)
            ABLATION_CONFIG="${1#*=}"
            shift
            ;;
        --*)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
        *)
            if [[ "$1" != *"/"* ]] && [[ "$1" != *".sh"* ]] && [[ "$1" != "--"* ]]; then
                BENCHMARK_INPUT="$1"
            else
                if [ "$MODEL_PATH_IS_DEFAULT" = true ]; then
                    MODEL_PATH="$1"
                    MODEL_PATH_IS_DEFAULT=false
                fi
            fi
            shift
            ;;
    esac
done

# --- Resolve evaluation configuration ---
setup_ablation_config() {
    if [ -n "$ABLATION_CONFIG" ]; then
        ABLATION_BASE_DIR="${MODEL_CODEBASE_PATH}/ablation_experiments/configs"

        if [ -f "$ABLATION_CONFIG" ]; then
            ABLATION_CONFIG_PATH="$ABLATION_CONFIG"
        elif [ -f "${ABLATION_BASE_DIR}/templates/${ABLATION_CONFIG}.json" ]; then
            ABLATION_CONFIG_PATH="${ABLATION_BASE_DIR}/templates/${ABLATION_CONFIG}.json"
        elif [ -f "${ABLATION_BASE_DIR}/custom/${ABLATION_CONFIG}.json" ]; then
            ABLATION_CONFIG_PATH="${ABLATION_BASE_DIR}/custom/${ABLATION_CONFIG}.json"
        elif [ -f "${ABLATION_BASE_DIR}/${ABLATION_CONFIG}" ]; then
            ABLATION_CONFIG_PATH="${ABLATION_BASE_DIR}/${ABLATION_CONFIG}"
        else
            echo "Error: configuration file not found: $ABLATION_CONFIG"
            echo "Supported formats:"
            echo "  - Config name: baseline, multi_layer_cls_head_attention"
            echo "  - Relative path: custom/my_config.json"
            echo "  - Absolute path: /full/path/to/config.json"
            exit 1
        fi

        if ! python3 -m json.tool "$ABLATION_CONFIG_PATH" > /dev/null 2>&1; then
            echo "Error: invalid JSON in configuration file: $ABLATION_CONFIG_PATH"
            exit 1
        fi

        export ABLATION_CONFIG="$ABLATION_CONFIG_PATH"
        echo "Evaluation config: $ABLATION_CONFIG_PATH"
    else
        if [ -n "${ABLATION_CONFIG:-}" ]; then
            echo "Using config from environment: $ABLATION_CONFIG"
        else
            unset ABLATION_CONFIG
            echo "No configuration specified; using default baseline behavior."
        fi
    fi
}

setup_ablation_config

# --- Generate experiment name ---
function generate_experiment_name() {
    local codebase_path="$1"
    local benchmark_input="$2"

    local codebase_name=$(basename "$codebase_path")
    local timestamp=$(date +"%Y%m%d_%H%M%S")

    local config_name="baseline"
    if [ -n "${ABLATION_CONFIG:-}" ]; then
        config_name=$(basename "${ABLATION_CONFIG}" .json)
    fi

    local benchmark_name="$benchmark_input"
    if [ "$benchmark_input" != "all" ]; then
        benchmark_name=$(echo "$benchmark_input" | tr ',' '_' | sed 's/\.sh//g')
    fi

    echo "${codebase_name}_${config_name}_${benchmark_name}_${timestamp}"
}

EXPERIMENT_NAME=$(generate_experiment_name "$MODEL_CODEBASE_PATH" "$BENCHMARK_INPUT")

# --- Logging setup ---
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)
LOG_DIR="${SCRIPT_DIR}/eval_logs"
LOG_FILE="${LOG_DIR}/${EXPERIMENT_NAME}.log"
mkdir -p "$LOG_DIR"

# --- Resolve benchmark scripts to run ---
SCRIPTS_TO_RUN=()
if [ "$BENCHMARK_INPUT" == "all" ]; then
    SCRIPTS_TO_RUN=("${ALL_AVAILABLE_SCRIPTS[@]}")
    echo "Running all available benchmarks..."
else
    echo "Running selected benchmarks: ${BENCHMARK_INPUT}"
    for bench_name in $(echo "$BENCHMARK_INPUT" | tr ',' ' '); do
        script_name="${bench_name}.sh"
        is_valid=false
        for available_script in "${ALL_AVAILABLE_SCRIPTS[@]}"; do
            if [ "$(basename "$available_script")" == "$script_name" ]; then
                SCRIPTS_TO_RUN+=("$available_script")
                is_valid=true
                break
            fi
        done
        if [ "$is_valid" = false ]; then
            echo "Warning: unknown benchmark '${bench_name}'; skipping."
        fi
    done
fi

if [ ${#SCRIPTS_TO_RUN[@]} -eq 0 ]; then
    echo "Error: no valid benchmark tasks selected."
    exit 1
fi

# --- Write run header to log file ---
{
    echo "============================================================"
    echo "                  Experiment Run Log"
    echo "============================================================"
    echo "Experiment Name:    ${EXPERIMENT_NAME}"
    echo "Run Start Time:     $(date '+%Y-%m-%d %H:%M:%S')"
    echo "Codebase Path:      ${MODEL_CODEBASE_PATH}"
    if [ "$MODEL_PATH_IS_DEFAULT" = true ]; then
        echo "Model Path:         ${MODEL_PATH} (Default)"
    else
        echo "Model Path:         ${MODEL_PATH} (Specified)"
    fi
    echo "Benchmarks To Run:  ${BENCHMARK_INPUT}"
    if [ -n "${ABLATION_CONFIG:-}" ]; then
        if [ -n "${ABLATION_CONFIG_PATH:-}" ]; then
            echo "Ablation Config:    $(basename "${ABLATION_CONFIG}" .json)"
            echo "Config File:        ${ABLATION_CONFIG_PATH}"
            if command -v jq >/dev/null 2>&1; then
                echo "Config Summary:"
                echo "  - Enabled:        $(jq -r '.enabled // false' "$ABLATION_CONFIG_PATH")"
                echo "  - Selection:      $(jq -r '.selection.method // "N/A"' "$ABLATION_CONFIG_PATH")"
                echo "  - Clustering:     $(jq -r '.clustering.method // "N/A"' "$ABLATION_CONFIG_PATH")"
            fi
        else
            echo "Ablation Config:    $(basename "${ABLATION_CONFIG}" .json)"
            echo "Config File:        ${ABLATION_CONFIG}"
        fi
    else
        echo "Ablation Config:    baseline"
    fi
    echo "------------------------------------------------------------"
    echo
} > "$LOG_FILE"

# --- Execute evaluation tasks ---
TOTAL_SCRIPTS=${#SCRIPTS_TO_RUN[@]}

{
    CURRENT_SCRIPT_NUM=1

    for script in "${SCRIPTS_TO_RUN[@]}"; do
        echo "################################################################################"
        echo "### [${CURRENT_SCRIPT_NUM}/${TOTAL_SCRIPTS}] Starting evaluation task: ${script}"
        echo "################################################################################"

        COMMAND=(bash "${SCRIPT_DIR}/${script}" "${MODEL_CODEBASE_PATH}")
        if [ "$MODEL_PATH_IS_DEFAULT" = false ]; then
            COMMAND+=("${MODEL_PATH}")
        fi

        "${COMMAND[@]}"

        echo "### Task ${script} completed."
        echo
        CURRENT_SCRIPT_NUM=$((CURRENT_SCRIPT_NUM + 1))
    done

} | tee -a "$LOG_FILE"

{
    echo
    echo "============================================================"
    echo "All selected evaluation tasks have completed."
    echo "Run End Time:       $(date '+%Y-%m-%d %H:%M:%S')"
    echo "============================================================"
} >> "$LOG_FILE"

echo "============================================================"
echo "All selected evaluation tasks have completed."
echo "============================================================"
