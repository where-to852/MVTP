#!/bin/bash

# ======================================================================================
# MMBench Automated Evaluation Script
#
# Generates experiment names automatically from codebase, config, and timestamp.
#
# Usage:
# ./mmbench.sh <codebase_path> [model_path]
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
    
    # Format: <codebase>_<config>_MMBench_<timestamp>
    echo "${codebase_name}_${config_name}_mmbench_${timestamp}"
}

EXPERIMENT_NAME=$(generate_experiment_name "$MODEL_CODEBASE_PATH")

DATASETS_ROOT="${DATASETS_ROOT:-${MODEL_CODEBASE_PATH}/data}"
MMBENCH_ROOT="${DATASETS_ROOT}/mmbench"
ANSWERS_DIR="${MMBENCH_ROOT}/answers"
ANSWERS_FILE="${ANSWERS_DIR}/${EXPERIMENT_NAME}.jsonl"
SUBMISSION_FILE="${ANSWERS_DIR}/${EXPERIMENT_NAME}_submission.xlsx"

# --- Main evaluation workflow ---
echo "============================================================"
echo "Starting MMBench evaluation"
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
echo "--- MMBench Step 1: Generate model answers (circular evaluation) ---"
mkdir -p "$ANSWERS_DIR"
python -m llava.eval.model_vqa_mmbench \
    --model-path "${MODEL_PATH}" \
    --question-file "${MMBENCH_ROOT}/mmbench_dev_20230712.tsv" \
    --answers-file "${ANSWERS_FILE}" \
    --lang en \
    --single-pred-prompt \
    --all-rounds

# --- Step 2: Convert to submission format ---
echo "--- MMBench Step 2: Convert to submission format ---"
python -c "
import pandas as pd
import json
import openpyxl

def convert_for_submission(answers_file, tsv_file, output_file):
    # Load original TSV file
    df = pd.read_csv(tsv_file, sep='\t')
    
    # Load model answers (circular evaluation format)
    circular_answers = {}
    with open(answers_file, 'r') as f:
        for line in f:
            answer = json.loads(line)
            qid = answer['question_id']
            round_id = answer.get('round_id', 0)
            
            if qid not in circular_answers:
                circular_answers[qid] = {}
            circular_answers[qid][round_id] = answer['text']
    
    # Compute circular evaluation accuracy
    predictions = []
    correct_circular = 0
    correct_simple = 0
    total = 0
    
    for idx in df['index']:
        if idx in circular_answers:
            round_answers = circular_answers[idx]
            
            # Extract predictions across all rounds
            round_predictions = []
            for round_id in sorted(round_answers.keys()):
                raw_pred = round_answers[round_id].strip().upper()
                
                # Normalize prediction to option letter
                if raw_pred in ['A', 'B', 'C', 'D']:
                    pred = raw_pred
                elif 'A' in raw_pred:
                    pred = 'A'
                elif 'B' in raw_pred:
                    pred = 'B'
                elif 'C' in raw_pred:
                    pred = 'C'
                elif 'D' in raw_pred:
                    pred = 'D'
                else:
                    pred = 'A'  # Default fallback option
                
                round_predictions.append(pred)
            
            # Use round-0 prediction for submission
            final_pred = round_predictions[0] if round_predictions else 'A'
            predictions.append(final_pred)
            
            # Compute accuracy
            correct_answer = df[df['index'] == idx]['answer'].iloc[0]
            if pd.notna(correct_answer):
                total += 1
                correct_answer_str = str(correct_answer).strip().upper()
                original_answer_idx = ord(correct_answer_str) - ord('A')
                
                # Simple accuracy (round 0)
                if final_pred == correct_answer_str:
                    correct_simple += 1
                
                # Circular accuracy (check expected shifted answer in every round)
                if len(round_predictions) > 1:
                    # Compute expected ground-truth option for each round
                    all_rounds_correct = True
                    
                    for round_id, pred in enumerate(round_predictions):
                        # Compute shifted ground-truth option index after circular rotation
                        expected_answer_idx = (original_answer_idx - round_id) % 4
                        expected_answer = chr(ord('A') + expected_answer_idx)
                        
                        if pred != expected_answer:
                            all_rounds_correct = False
                            break
                    
                    if all_rounds_correct:
                        correct_circular += 1
                else:
                    # If only one round exists, circular accuracy equals simple accuracy
                    if final_pred == correct_answer_str:
                        correct_circular += 1
        else:
            predictions.append('A')  # Default fallback option
    
    df['prediction'] = predictions
    
    # Drop unused columns
    columns_to_remove = ['hint', 'category', 'source', 'image', 'comment', 'l2-category', 'split']
    for col in columns_to_remove:
        if col in df.columns:
            df = df.drop(columns=[col])
    
    # Save as Excel file
    df.to_excel(output_file, index=False)
    print(f'Submission file saved to: {output_file}')
    
    # Print accuracy metrics
    if total > 0:
        simple_accuracy = correct_simple / total * 100
        circular_accuracy = correct_circular / total * 100
        accuracy_drop = simple_accuracy - circular_accuracy
        
        print(f'MMBench Simple accuracy (round 0): {correct_simple}/{total} = {simple_accuracy:.2f}%')
        print(f'MMBench circular accuracy (all rounds consistent): {correct_circular}/{total} = {circular_accuracy:.2f}%')
        print(f'Circular accuracy drop: {accuracy_drop:.2f}%')
        print(f'MMBench final accuracy (circular): {circular_accuracy:.2f}%')
    else:
        print('Cannot compute accuracy: ground-truth answers missing.')

# Run conversion
convert_for_submission(
    '${ANSWERS_FILE}',
    '${MMBENCH_ROOT}/mmbench_dev_20230712.tsv',
    '${SUBMISSION_FILE}'
)
"

echo "MMBench evaluation completed."
echo "Answers file: ${ANSWERS_FILE}"
echo "Submission file: ${SUBMISSION_FILE}"

# --- Token statistics summary (if enabled) ---
if [ -n "${ABLATION_CONFIG:-}" ]; then
    echo
    echo "--- MMBench token statistics summary ---"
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
        save_file = f'{output_dir}/mmbench_token_stats_${EXPERIMENT_NAME}.json'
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
