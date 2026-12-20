# MVTP

**Distribution-Aware Retraining-Free Visual Token Pruning for Vision-Language Models**

Official inference and evaluation implementation of **MVTP**, a retraining-free visual token pruning method for vision-language models. MVTP combines multi-layer CLS visual saliency selection, head-level image–text scoring, and diversity-preserving token clustering.

**Authors:** Ning Zhang, Hongrong Cheng, Pengcheng Zhang, Peiyang Li, Zhengxian Guan, and Jiaqi Feng  
*University of Electronic Science and Technology of China, Chengdu, China*

## Method Overview

MVTP selects visual tokens in three stages without retraining:

1. **Multi-layer visual saliency selection:** aggregates CLS attention across selected vision encoder layers (layers 20–23 by default) to retain visually salient tokens.
2. **Multi-layer text-conditioned selection:** aggregates head-level vision–text similarity across selected layers (layers 0–3 by default) to recover tokens relevant to the input question.
3. **Diversity completion:** clusters the remaining tokens (cluster size 32) and retains representative tokens to reduce redundancy while preserving semantic coverage.

The default MVTP configuration is provided in [`multi_layer_cls_head_attention.json`](ablation_experiments/configs/custom/multi_layer_cls_head_attention.json), with a configured retention rate upper bound of 10.5%.

## Installation

```bash
cd MVTP

conda env create -f environment.yml
conda activate mvtp
pip install -e .
```

The development environment uses Python 3.10, PyTorch 2.0.1, CUDA 11.7, and Transformers 4.31.0. See [`docs/portability.md`](docs/portability.md) for the full dependency list and environment variables.

## Prepare Models and Data

Set the paths to your local LLaVA checkpoint and benchmark datasets:

```bash
export MODEL_PATH=/path/to/llava-v1.5-7b
export LLM_TOKENIZER_PATH="$MODEL_PATH"
export DATASETS_ROOT=/path/to/datasets
```

See [`eval/README.md`](eval/README.md) for the expected dataset directory layout.

## Evaluation

Run all six benchmarks with the MVTP configuration:

```bash
bash eval/all.sh "$PWD" \
  "scienceqa,textvqa,pope,mme,mmbench,gqa" \
  "$MODEL_PATH" \
  --ablation-config multi_layer_cls_head_attention
```

Run a single benchmark (for example, MME):

```bash
bash eval/all.sh "$PWD" mme "$MODEL_PATH" --ablation-config multi_layer_cls_head_attention
```

To benchmark inference efficiency on a local image:

```bash
export MVTP_TEST_IMAGE=/path/to/image.jpg
bash eval/benchmark_efficiency.sh mvtp
```

See [`eval/README.md`](eval/README.md) for evaluation options and output paths, and [`ablation_experiments/README.md`](ablation_experiments/README.md) for configuration details.

## Tests

Run the lightweight configuration and command-dispatch check:

```bash
python tests/test_rc_package.py
```

Run the full unit test suite (including PyTorch hook lifecycle checks):

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
```

## Citation

```bibtex
@misc{zhang2026mvtp,
  title={Distribution-Aware Retraining-Free Visual Token Pruning for Vision-Language Models},
  author={Zhang, Ning and Cheng, Hongrong and Zhang, Pengcheng and Li, Peiyang and Guan, Zhengxian and Feng, Jiaqi},
  year={2026}
}
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).
