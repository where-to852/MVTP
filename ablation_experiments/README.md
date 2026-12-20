# Evaluation Configurations

Run the following commands from the repository root after completing the [setup instructions](../README.md).

| Mode | Configuration | Description |
| --- | --- | --- |
| Baseline | [baseline](configs/templates/baseline.json) | Uses the default baseline pruning behavior without multi-layer overrides. |
| MVTP | [multi_layer_cls_head_attention](configs/custom/multi_layer_cls_head_attention.json) | Aggregates CLS attention from layers 20–23 and head-level vision–text similarity from layers 0–3. |

```bash
bash eval/all.sh "$PWD" mme "$MODEL_PATH" --ablation-config baseline
bash eval/all.sh "$PWD" mme "$MODEL_PATH" --ablation-config multi_layer_cls_head_attention
```

Layer ranges are inclusive and zero-based. The MVTP configuration uses all attention heads, token clustering with `cluster_size=32`, and a dynamic retention rate capped at 10.5% (`max_compression_ratio=0.105`).

See the [evaluation guide](../eval/README.md) for dataset layout and output paths.
