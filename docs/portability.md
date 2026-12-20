# Installation and Portability

## Reference Environment

- Python 3.10.20
- PyTorch 2.0.1 with CUDA 11.7
- torchvision 0.15.2
- Transformers 4.31.0
- Tokenizers 0.13.3
- scikit-learn 1.2.2
- Accelerate 0.21.0
- PEFT 0.4.0

## Installation

```bash
conda env create -f environment.yml
conda activate mvtp
pip install -e .
```

## Inference and Evaluation Environment Variables

| Variable | Description |
| --- | --- |
| `MODEL_PATH` | Local LLaVA model directory or Hugging Face model ID |
| `LLM_TOKENIZER_PATH` | LLaVA/Vicuna tokenizer path; setting it explicitly is recommended for local models |
| `VISION_TOWER_PATH` | Local CLIP vision encoder path |
| `TEXT_ENCODER_PATH` | Local CLIP text encoder path |
| `ABLATION_CONFIG` | Configuration name, absolute path, or repository-relative path |
| `DATASETS_ROOT` | Evaluation dataset root; defaults to the repository's `data/` directory |

Recommended setup:

```bash
export MODEL_PATH=/path/to/llava-v1.5-7b
export LLM_TOKENIZER_PATH="$MODEL_PATH"
export VISION_TOWER_PATH=/path/to/clip-vit-large-patch14-336
export TEXT_ENCODER_PATH="$VISION_TOWER_PATH"
export DATASETS_ROOT=/path/to/datasets
```

## Main Entry Points

- MVTP configuration: `ablation_experiments/configs/custom/multi_layer_cls_head_attention.json`
- Unified evaluation: `eval/all.sh`
- General inference: `llava.eval.model_vqa_loader`

See [`eval/README.md`](../eval/README.md) for the dataset layout and evaluation commands.
