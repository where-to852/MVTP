# MVTP

**Distribution-Aware Retraining-Free Visual Token Pruning for Vision-Language Models**

*NLPCC 2026*

Official inference and evaluation implementation of **MVTP**, a retraining-free visual token pruning method for vision-language models built upon [LLaVA-1.5](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fhaotian-liu%2FLLaVA) and [Recoverable Compression (RC, AAAI 2025)](https://github.com/banjiuyufen/RecoverableCompression). MVTP combines multi-layer visual saliency selection, head-level vision–text relevance scoring, and diversity-preserving clustering to preserve semantic distribution at a low token retention rate.

**Authors:** Ning Zhang, Hongrong Cheng, Pengcheng Zhang, Peiyang Li, Zhengxian Guan, and Jiaqi Feng  
*University of Electronic Science and Technology of China, Chengdu, China*

## Method Overview

MVTP selects visual tokens in three stages without retraining:

1. **Multi-layer visual saliency selection:** aggregates CLS attention across vision encoder layers 20–23 to retain visually salient tokens.
2. **Multi-layer text-conditioned selection:** aggregates head-level vision–text similarity across layers 0–3 to recover tokens relevant to the input question.
3. **Diversity completion:** clusters the remaining tokens (`cluster_size=32`) and retains representative tokens to reduce redundancy while preserving semantic coverage.

The default MVTP configuration is [multi\_layer\_cls\_head\_attention.json](https://www.google.com/search?q=ablation_experiments%2Fconfigs%2Fcustom%2Fmulti_layer_cls_head_attention.json), with a configured retention rate upper bound of 10.5%.

## Main Results

On **LLaVA-1.5-7B**, MVTP retains **9.6%** of visual tokens on average and achieves **93.82%** average performance retention across five benchmarks:

| Method | KR (%) | SQA | TextVQA | GQA | POPE | MME | Avg. Retention |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Original | 100.0 | 69.5 | 58.2 | 62.0 | 85.9 | 1862.1 | 100.00% |
| FastV | 10.1 | 51.1 | 47.8 | 46.1 | 48.0 | 1463.4 | 72.90% |
| SparseVLM | 10.1 | 62.2 | 51.8 | 52.7 | 75.1 | 1531.2 | 86.62% |
| VisionZip | 10.1 | 69.0 | 55.5 | 55.1 | 69.0 | 1558.3 | 89.52% |
| RC | 9.3 | 69.4 | 54.6 | 51.4 | 72.9 | 1572.6 | 89.20% |
| **MVTP** | **9.6** | **69.5** | **55.5** | **55.1** | **80.6** | **1693.9** | **93.82%** |

*KR denotes the visual token retention rate; RC denotes Recoverable Compression.*

## Installation

```bash
git clone https://github.com/where-to852/MVTP.git
cd MVTP

conda env create -f environment.yml
conda activate mvtp
pip install -e .
```

The verified environment uses Python 3.10, PyTorch 2.0.1, CUDA 11.7, and Transformers 4.31.0. See [docs/portability.md](https://www.google.com/search?q=docs%2Fportability.md) for the complete dependency list and environment variables.

## Prepare Models and Data

Set the paths to your local LLaVA checkpoint and benchmark datasets:

```bash
export MODEL_PATH=/path/to/llava-v1.5-7b
export LLM_TOKENIZER_PATH="$MODEL_PATH"
export DATASETS_ROOT=/path/to/datasets
```

See [eval/README.md](https://www.google.com/search?q=eval%2FREADME.md) for the expected dataset directory layout.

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

See [eval/README.md](https://www.google.com/search?q=eval%2FREADME.md) for detailed options and output paths, and [ablation\_experiments/README.md](https://www.google.com/search?q=ablation_experiments%2FREADME.md) for configuration details.

## Tests

Run the lightweight configuration and command-dispatch check:

```bash
python tests/test_rc_package.py
```

Run the full unit test suite (including PyTorch hook lifecycle checks):

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
```

## Repository Layout

```text
MVTP/
├── ablation_experiments/  # Pruning strategies, configs, and token statistics
├── docs/                  # Environment and portability guide
├── eval/                  # Unified evaluation launcher and benchmark scripts
├── llava/                 # LLaVA and MVTP core implementation
├── scripts/               # Dataset format conversion scripts
├── tests/                 # Unit tests
├── environment.yml        # Conda environment specification
└── pyproject.toml         # Package configuration
```

## Citation

```bibtex
@misc{zhang2026mvtp,
  title={Distribution-Aware Retraining-Free Visual Token Pruning for Vision-Language Models},
  author={Zhang, Ning and Cheng, Hongrong and Zhang, Pengcheng and Li, Peiyang and Guan, Zhengxian and Feng, Jiaqi},
  year={2026}
}
```

## Acknowledgements

This codebase builds upon [LLaVA](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fhaotian-liu%2FLLaVA) and [Recoverable Compression (AAAI 2025)](https://arxiv.org/abs/2409.01179) ([code](https://github.com/banjiuyufen/RecoverableCompression)).

## License

This project is licensed under the [Apache License 2.0](https://www.google.com/search?q=LICENSE).
