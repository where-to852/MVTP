#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY_SCRIPT="${SCRIPT_DIR}/benchmark_efficiency.py"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEFAULT_MODEL_PATH="${MODEL_PATH:-}"
DEFAULT_IMAGE_FILE="${MVTP_TEST_IMAGE:-}"
MVTP_CONFIG="${REPO_ROOT}/ablation_experiments/configs/custom/multi_layer_cls_head_attention.json"

usage() {
    cat <<'EOF'
Usage:
  bash eval/benchmark_efficiency.sh [mvtp|<codebase_path>] [extra_args...]

Examples:
  bash eval/benchmark_efficiency.sh mvtp
  bash eval/benchmark_efficiency.sh mvtp --num-samples 20
  bash eval/benchmark_efficiency.sh /path/to/other/llava \
    --token-stats-mode off --image-file /path/to/image.jpg

Set MODEL_PATH before running. Optionally override defaults with PYTHON_BIN and MVTP_TEST_IMAGE.
EOF
}

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
    usage
    exit 0
fi

if [ -z "$DEFAULT_MODEL_PATH" ]; then
    echo "Error: set MODEL_PATH to a LLaVA model directory before running." >&2
    exit 1
fi

CODEBASE_INPUT="${1:-mvtp}"
if [ "$#" -gt 0 ]; then
    shift
fi

TOKEN_STATS_MODE="off"
DEFAULT_ABLATION_CONFIG=""
case "$CODEBASE_INPUT" in
    mvtp)
        CODEBASE_PATH="$REPO_ROOT"
        TOKEN_STATS_MODE="auto"
        DEFAULT_ABLATION_CONFIG="$MVTP_CONFIG"
        ;;
    *)
        CODEBASE_PATH="$CODEBASE_INPUT"
        ;;
esac

if [ ! -d "$CODEBASE_PATH" ]; then
    echo "Error: codebase path does not exist: $CODEBASE_PATH" >&2
    exit 1
fi

HAS_ABLATION_CONFIG=false
for arg in "$@"; do
    case "$arg" in
        --ablation-config|--ablation-config=*)
            HAS_ABLATION_CONFIG=true
            break
            ;;
    esac
done

if [ -n "$DEFAULT_ABLATION_CONFIG" ] && [ "$HAS_ABLATION_CONFIG" = false ]; then
    set -- --ablation-config "$DEFAULT_ABLATION_CONFIG" "$@"
fi

if [ "$#" -eq 0 ] || { [ "$#" -eq 2 ] && [ "$1" = "--ablation-config" ]; }; then
    set -- \
        "$@" \
        --image-file "${DEFAULT_IMAGE_FILE:?Set MVTP_TEST_IMAGE to a local image path}" \
        --prompt "Describe the image briefly." \
        --warmup-samples 1 \
        --num-samples 10 \
        --max-new-tokens 32
fi

exec "$PYTHON_BIN" "$PY_SCRIPT" \
    --codebase-path "$CODEBASE_PATH" \
    --model-path "$DEFAULT_MODEL_PATH" \
    --token-stats-mode "$TOKEN_STATS_MODE" \
    "$@"
