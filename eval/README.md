# Evaluation Guide

This directory provides the unified `all.sh` entry point and individual dataset scripts. All scripts read datasets from `DATASETS_ROOT`; when it is unset, they default to the repository's `data/` directory.

## Prerequisites

```bash
conda activate mvtp
export MODEL_PATH=/path/to/llava-v1.5-7b
export LLM_TOKENIZER_PATH="$MODEL_PATH"
export DATASETS_ROOT=/path/to/datasets
```

## Common Commands

Run the six evaluations used in the paper:

```bash
bash eval/all.sh "$PWD" \
  "scienceqa,textvqa,pope,mme,mmbench,gqa" \
  "$MODEL_PATH" \
  --ablation-config multi_layer_cls_head_attention
```

Run selected tasks:

```bash
bash eval/all.sh "$PWD" "mme,textvqa" "$MODEL_PATH" \
  --ablation-config multi_layer_cls_head_attention
```

Run an individual script:

```bash
bash eval/mme.sh "$PWD" "$MODEL_PATH"
```

`--ablation-config` accepts a configuration name, a repository-relative path, or an absolute path. Omitting it uses the baseline behavior.

## Dataset Layout

Prepare the corresponding directories for the datasets you plan to evaluate:

```text
$DATASETS_ROOT/
├── MME/
│   ├── llava_mme.jsonl
│   ├── convert_answer_to_mme.py
│   ├── MME_Benchmark_release_version/
│   ├── eval_tool/
│   └── answers/
├── scienceqa/
│   ├── llava_test_CQM-A.json
│   ├── pid_splits.json
│   ├── problems.json
│   ├── images/test/
│   └── answers/
├── textvqa/
│   ├── llava_textvqa_val_v051_ocr.jsonl
│   ├── TextVQA_0.5.1_val.json
│   ├── train_images/
│   └── answers/
├── pope/
│   ├── llava_pope_test.jsonl
│   ├── val2014/
│   ├── coco/
│   └── answers/
├── mmbench/
│   ├── mmbench_dev_20230712.tsv
│   └── answers/
└── gqa/
    ├── llava_gqa_testdev_balanced.jsonl
    ├── answers/
    └── data/
        ├── images/
        ├── testdev_balanced_questions.json
        └── eval_llava15_testdev_patch.py
```

ScienceQA and some question JSONL files must be generated from official data using the conversion scripts under the repository's `scripts/` directory.

## Output Locations

- Model answers: `$DATASETS_ROOT/<dataset>/answers/`
- Token statistics: `ablation_experiments/results/`
- Unified evaluation logs: `eval/eval_logs/`

All result directories are excluded through `.gitignore` to prevent accidental commits.

## Troubleshooting

- **Model not found:** verify `MODEL_PATH` and `LLM_TOKENIZER_PATH`.
- **Question file or image not found:** compare the error with the directory layout under `DATASETS_ROOT`.
- **Configuration not applied:** confirm that the `--ablation-config` name exists under `ablation_experiments/configs/`.
- **MME or GQA generates answers without scores:** confirm that the corresponding official grading script is present in the dataset directory.
