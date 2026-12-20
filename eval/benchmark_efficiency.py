#!/usr/bin/env python3
"""
Benchmark efficiency metrics for MVTP/LLaVA.

Measures:
- KR (visual token keep ratio) from the existing token statistics collector
- Prefill latency and throughput
- Decode throughput
- Peak GPU memory during one request
- Prefill activation-storing proxy

The script supports either:
- a single image/prompt pair, repeated multiple times
- a json/jsonl question file with an image folder
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import importlib
import importlib.util
import inspect
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, Iterable, List, Optional

import torch
from PIL import Image


EVAL_DIR = Path(__file__).resolve().parent
LLAVA_ROOT = EVAL_DIR.parent
MVTP_ROOT = LLAVA_ROOT


BYTES_PER_GB = 1024 ** 3


class RuntimeHandles:
    def __init__(
        self,
        codebase_root: Path,
        ablation_root: Optional[Path],
        constants: ModuleType,
        conversation: ModuleType,
        mm_utils: ModuleType,
        builder: ModuleType,
        utils: ModuleType,
        get_token_collector: Optional[Callable[[], Any]],
    ):
        self.codebase_root = codebase_root
        self.ablation_root = ablation_root
        self.constants = constants
        self.conversation = conversation
        self.mm_utils = mm_utils
        self.builder = builder
        self.utils = utils
        self.get_token_collector = get_token_collector


def load_json_maybe_path(raw_value: Optional[str]) -> Optional[Any]:
    if not raw_value:
        return None
    candidate = Path(raw_value).expanduser()
    if candidate.exists():
        with candidate.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(raw_value)


def load_callable_spec(spec: Optional[str]) -> Optional[Callable[..., Any]]:
    if not spec:
        return None
    if ":" not in spec:
        raise ValueError(f"Invalid hook spec {spec!r}; expected <module:func> or </path/to/file.py:func>.")

    target, func_name = spec.rsplit(":", 1)
    func_name = func_name.strip()
    if not func_name:
        raise ValueError(f"Invalid hook spec {spec!r}; missing function name.")

    if target.endswith(".py") or os.path.sep in target:
        hook_path = Path(target).expanduser().resolve()
        if not hook_path.exists():
            raise FileNotFoundError(f"Hook file not found: {hook_path}")
        module_name = f"benchmark_hook_{hook_path.stem}_{abs(hash(str(hook_path)))}"
        spec_obj = importlib.util.spec_from_file_location(module_name, hook_path)
        if spec_obj is None or spec_obj.loader is None:
            raise ImportError(f"Unable to load hook module from file: {hook_path}")
        module = importlib.util.module_from_spec(spec_obj)
        spec_obj.loader.exec_module(module)
    else:
        module = importlib.import_module(target)

    hook = getattr(module, func_name, None)
    if hook is None or not callable(hook):
        raise AttributeError(f"Hook function {func_name!r} not found in {target!r}")
    return hook


def apply_model_hook(
    hook: Optional[Callable[..., Any]],
    model: Any,
    tokenizer: Any,
    image_processor: Any,
    context_len: Any,
    runtime: RuntimeHandles,
    args: argparse.Namespace,
    hook_config: Optional[Any],
) -> tuple[Any, Any, Any, Any]:
    if hook is None:
        return tokenizer, model, image_processor, context_len

    result = hook(
        model=model,
        tokenizer=tokenizer,
        image_processor=image_processor,
        context_len=context_len,
        runtime=runtime,
        args=args,
        hook_config=hook_config,
    )
    if result is None:
        return tokenizer, model, image_processor, context_len
    if isinstance(result, tuple) and len(result) == 4:
        return result
    if isinstance(result, dict):
        return (
            result.get("tokenizer", tokenizer),
            result.get("model", model),
            result.get("image_processor", image_processor),
            result.get("context_len", context_len),
        )
    raise TypeError("Model hook must return None, a 4-tuple, or a dict with replacement objects.")


def apply_request_hook(
    hook: Optional[Callable[..., Any]],
    model: Any,
    tokenizer: Any,
    sample: Dict[str, Any],
    runtime: RuntimeHandles,
    args: argparse.Namespace,
    hook_config: Optional[Any],
) -> Dict[str, Any]:
    if hook is None:
        return sample
    result = hook(
        model=model,
        tokenizer=tokenizer,
        sample=sample,
        runtime=runtime,
        args=args,
        hook_config=hook_config,
    )
    if result is None:
        return sample
    if isinstance(result, dict):
        if "sample" in result and isinstance(result["sample"], dict):
            return result["sample"]
        return result
    raise TypeError("Request hook must return None or a sample dict.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark KR, latency, throughput, and memory.")
    parser.add_argument(
        "--codebase-path",
        type=str,
        default=str(MVTP_ROOT),
        help="Target codebase root, for example MVTP or another LLaVA checkout.",
    )
    parser.add_argument("--model-path", type=str, default=os.environ.get("MODEL_PATH"), help="Model path.")
    parser.add_argument("--model-base", type=str, default=None, help="Optional model base for LoRA.")
    parser.add_argument("--conv-mode", type=str, default="auto", help="Conversation template. Use 'auto' to infer.")
    parser.add_argument("--ablation-config", type=str, default=None, help="Config name or path for ABLATION_CONFIG.")
    parser.add_argument(
        "--model-hook",
        type=str,
        default=None,
        help="Optional hook spec <module:func> or </path/to/file.py:func> applied after model loading.",
    )
    parser.add_argument(
        "--request-hook",
        type=str,
        default=None,
        help="Optional hook spec <module:func> or </path/to/file.py:func> applied before each request.",
    )
    parser.add_argument(
        "--hook-config",
        type=str,
        default=None,
        help="Optional JSON string or JSON file path passed to hooks.",
    )
    parser.add_argument(
        "--token-stats-mode",
        type=str,
        choices=("auto", "on", "off"),
        default="auto",
        help="Whether to require token statistics support from the target codebase.",
    )

    parser.add_argument("--image-file", type=str, default=None, help="Single local image file.")
    parser.add_argument("--prompt", type=str, default="Describe the image in detail.", help="Prompt for single-image mode.")
    parser.add_argument(
        "--fixed-prompt",
        type=str,
        default=None,
        help="Override dataset question text and use the same prompt for every sampled image.",
    )
    parser.add_argument("--question-file", type=str, default=None, help="Question json/jsonl file.")
    parser.add_argument("--image-folder", type=str, default=None, help="Image root for question-file mode.")
    parser.add_argument("--num-samples", type=int, default=10, help="Number of measured samples.")
    parser.add_argument("--warmup-samples", type=int, default=1, help="Number of warmup samples.")

    parser.add_argument("--max-new-tokens", type=int, default=32, help="Maximum generated tokens.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Generation temperature. 0 means greedy.")
    parser.add_argument("--top-p", type=float, default=None, help="Optional top-p sampling.")
    parser.add_argument("--ignore-eos", action="store_true", help="Ignore EOS and force decoding until max-new-tokens.")
    parser.add_argument("--num-beams", type=int, default=1, help="Beam size. Only 1 is supported in manual decode mode.")
    parser.add_argument("--load-8bit", action="store_true", help="Load model in 8-bit.")
    parser.add_argument("--load-4bit", action="store_true", help="Load model in 4-bit.")

    parser.add_argument(
        "--output-file",
        type=str,
        default=None,
        help="Optional output json path. Defaults to eval/efficiency_results/<timestamp>.json",
    )
    return parser.parse_args()


def resolve_model_codebase_path(input_path: str) -> Path:
    base = Path(input_path).expanduser().resolve()
    if (base / "llava").is_dir():
        return base
    for nested in ("LLaVA", "LLAVA"):
        candidate = base / nested
        if (candidate / "llava").is_dir():
            return candidate
    raise FileNotFoundError(f"Unable to resolve codebase path with llava package: {input_path}")


def setup_codebase_imports(codebase_root: Path) -> Optional[Path]:
    ablation_root = codebase_root / "ablation_experiments"
    if str(codebase_root) not in sys.path:
        sys.path.insert(0, str(codebase_root))
    if ablation_root.is_dir() and str(ablation_root) not in sys.path:
        sys.path.insert(0, str(ablation_root))
    return ablation_root if ablation_root.is_dir() else None


def load_runtime_handles(codebase_root: Path, token_stats_mode: str) -> RuntimeHandles:
    ablation_root = setup_codebase_imports(codebase_root)

    constants = importlib.import_module("llava.constants")
    conversation = importlib.import_module("llava.conversation")
    mm_utils = importlib.import_module("llava.mm_utils")
    builder = importlib.import_module("llava.model.builder")
    utils = importlib.import_module("llava.utils")

    get_token_collector = None
    if ablation_root is not None:
        try:
            token_statistics = importlib.import_module("core.token_statistics")
            get_token_collector = getattr(token_statistics, "get_current_token_collector", None)
        except ImportError:
            if token_stats_mode == "on":
                raise
    elif token_stats_mode == "on":
        raise RuntimeError(f"Token statistics requested, but {codebase_root} has no ablation_experiments directory.")

    return RuntimeHandles(
        codebase_root=codebase_root,
        ablation_root=ablation_root,
        constants=constants,
        conversation=conversation,
        mm_utils=mm_utils,
        builder=builder,
        utils=utils,
        get_token_collector=get_token_collector,
    )


def resolve_ablation_config(config_arg: Optional[str], codebase_root: Path) -> Optional[str]:
    if not config_arg:
        return None

    ablation_root = codebase_root / "ablation_experiments"
    if not ablation_root.is_dir():
        raise FileNotFoundError(
            f"Ablation config requested, but target codebase has no ablation_experiments: {codebase_root}"
        )

    raw = Path(config_arg).expanduser()
    candidates = [raw]
    if not raw.suffix:
        candidates.append(ablation_root / "configs" / f"{config_arg}.json")
    candidates.append(ablation_root / "configs" / config_arg)

    for candidate in candidates:
        if candidate.exists():
            return str(candidate.resolve())

    raise FileNotFoundError(f"Unable to resolve ablation config: {config_arg}")


def infer_conv_mode(model_name: str, requested: str) -> str:
    if requested != "auto":
        return requested
    lower = model_name.lower()
    if "llama-2" in lower:
        return "llava_llama_2"
    if "mistral" in lower:
        return "mistral_instruct"
    if "yi-" in lower:
        return "yi_chat"
    if "v1.6-34b" in lower:
        return "chatml_direct"
    if "phi-2" in lower:
        return "phi"
    if "v1.5" in lower or "v1" in lower:
        return "llava_v1"
    if "mpt" in lower:
        return "mpt"
    return "llava_v0"


def load_questions(question_file: str) -> List[Dict[str, Any]]:
    path = Path(question_file).expanduser()
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("questions", "data", "samples"):
            if isinstance(payload.get(key), list):
                return payload[key]
    raise ValueError(f"Unsupported question file format: {question_file}")


def resolve_image_path(image_root: str, image_name: str) -> str:
    root = Path(image_root).expanduser()
    direct = root / image_name
    if direct.exists():
        return str(direct)

    normalized = image_name.replace("\\", "/")
    candidates = []

    if "/images/" in normalized:
        candidates.append(root / normalized.replace("/images/", "/"))

    parts = Path(normalized).parts
    if len(parts) >= 2:
        candidates.append(root / parts[0] / parts[-1])
    candidates.append(root / Path(normalized).name)

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    return str(direct)


def build_samples(args: argparse.Namespace) -> List[Dict[str, Any]]:
    if args.question_file:
        if not args.image_folder:
            raise ValueError("--image-folder is required when --question-file is used")
        records = load_questions(args.question_file)
        samples = []
        for idx, record in enumerate(records[: args.num_samples + args.warmup_samples]):
            image_name = record.get("image")
            prompt = args.fixed_prompt or record.get("text") or record.get("prompt") or record.get("question")
            if not image_name or not prompt:
                raise ValueError(f"Question record is missing image/text fields: {record}")
            samples.append(
                {
                    "sample_id": record.get("question_id", idx),
                    "image_path": resolve_image_path(args.image_folder, image_name),
                    "prompt": prompt,
                }
            )
        return samples

    if not args.image_file:
        raise ValueError("Provide either --image-file or --question-file")

    image_path = str(Path(args.image_file).expanduser())
    total = args.num_samples + args.warmup_samples
    return [
        {
            "sample_id": idx,
            "image_path": image_path,
            "prompt": args.prompt,
        }
        for idx in range(total)
    ]


def build_prompt_text(prompt: str, model_config: Any, conv_mode: str, runtime: RuntimeHandles) -> str:
    default_image_token = runtime.constants.DEFAULT_IMAGE_TOKEN
    default_im_start_token = runtime.constants.DEFAULT_IM_START_TOKEN
    default_im_end_token = runtime.constants.DEFAULT_IM_END_TOKEN
    if getattr(model_config, "mm_use_im_start_end", False):
        user_prompt = default_im_start_token + default_image_token + default_im_end_token + "\n" + prompt
    else:
        user_prompt = default_image_token + "\n" + prompt

    conv = runtime.conversation.conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], user_prompt)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


def prepare_sample(
    sample: Dict[str, Any],
    tokenizer: Any,
    image_processor: Any,
    model: Any,
    conv_mode: str,
    runtime: RuntimeHandles,
) -> Dict[str, Any]:
    image = Image.open(sample["image_path"]).convert("RGB")

    process_images = runtime.mm_utils.process_images
    try:
        processed = process_images([image], image_processor, model.config, return_padding_mask=True)
    except TypeError:
        try:
            processed = process_images([image], image_processor, model.config)
        except Exception:
            processed = image_processor.preprocess(image, return_tensors="pt")["pixel_values"]
    except Exception:
        processed = image_processor.preprocess(image, return_tensors="pt")["pixel_values"]

    if isinstance(processed, tuple):
        image_tensor = processed[0]
        padding_masks = processed[1] if len(processed) > 1 else None
        padding_mask = padding_masks[0] if padding_masks else None
    else:
        image_tensor = processed
        padding_mask = None

    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)

    prompt_text = build_prompt_text(sample["prompt"], model.config, conv_mode, runtime)
    input_ids = runtime.mm_utils.tokenizer_image_token(
        prompt_text,
        tokenizer,
        runtime.constants.IMAGE_TOKEN_INDEX,
        return_tensors="pt",
    ).unsqueeze(0)

    return {
        "sample_id": sample["sample_id"],
        "image_path": sample["image_path"],
        "prompt": sample["prompt"],
        "prompt_text": prompt_text,
        "input_ids": input_ids,
        "image_tensor": image_tensor,
        "padding_mask": padding_mask,
    }


def get_vision_tower(model: Any) -> Any:
    if hasattr(model, "get_model") and hasattr(model.get_model(), "get_vision_tower"):
        return model.get_model().get_vision_tower()
    if hasattr(model, "get_vision_tower"):
        return model.get_vision_tower()
    return None


def get_model_device(model: Any) -> torch.device:
    if hasattr(model, "device"):
        return model.device
    return next(model.parameters()).device


def apply_padding_mask(vision_tower: Any, padding_mask: Any) -> None:
    if vision_tower is not None and padding_mask is not None and hasattr(vision_tower, "set_padding_mask"):
        vision_tower.set_padding_mask(padding_mask)


def clear_padding_mask(vision_tower: Any) -> None:
    if vision_tower is not None and hasattr(vision_tower, "clear_padding_mask"):
        vision_tower.clear_padding_mask()


def synchronize_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def current_memory(device: torch.device) -> Dict[str, float]:
    if device.type != "cuda":
        return {"allocated_gb": 0.0, "reserved_gb": 0.0}
    return {
        "allocated_gb": torch.cuda.memory_allocated(device) / BYTES_PER_GB,
        "reserved_gb": torch.cuda.memory_reserved(device) / BYTES_PER_GB,
    }


def sample_with_temperature(logits: torch.Tensor, temperature: float, top_p: Optional[float]) -> torch.Tensor:
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled_logits = logits / temperature
    if top_p is not None and 0 < top_p < 1:
        sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_mask = cumulative_probs > top_p
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False
        filtered_logits = scaled_logits.clone()
        mask = torch.zeros_like(filtered_logits, dtype=torch.bool).scatter_(-1, sorted_indices, sorted_mask)
        filtered_logits[mask] = float("-inf")
        scaled_logits = filtered_logits

    probs = torch.softmax(scaled_logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def run_single_request(
    model: Any,
    tokenizer: Any,
    sample: Dict[str, Any],
    max_new_tokens: int,
    temperature: float,
    top_p: Optional[float],
    ignore_eos: bool,
    request_hook: Optional[Callable[..., Any]] = None,
    hook_config: Optional[Any] = None,
    runtime: Optional[RuntimeHandles] = None,
    args: Optional[argparse.Namespace] = None,
) -> Dict[str, Any]:
    device = get_model_device(model)
    vision_tower = get_vision_tower(model)

    if request_hook is not None:
        if runtime is None or args is None:
            raise ValueError("runtime and args are required when using request hooks")
        sample = apply_request_hook(request_hook, model, tokenizer, sample, runtime, args, hook_config)

    input_ids = sample["input_ids"].to(device=device, non_blocking=True)
    image_tensor = sample["image_tensor"].to(device=device, dtype=model.dtype, non_blocking=True)
    padding_mask = sample["padding_mask"]

    input_attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    apply_padding_mask(vision_tower, padding_mask)

    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        synchronize_if_needed(device)
        baseline_mem = current_memory(device)

        with torch.inference_mode():
            prefill_start = time.perf_counter()
            prefill_outputs = model(
                input_ids=input_ids,
                attention_mask=input_attention_mask,
                images=image_tensor,
                use_cache=True,
                return_dict=True,
            )
            synchronize_if_needed(device)
            prefill_elapsed_s = time.perf_counter() - prefill_start

            past_key_values = prefill_outputs.past_key_values
            if past_key_values is not None:
                prefill_sequence_tokens = int(past_key_values[0][0].shape[-2])
            else:
                prefill_sequence_tokens = int(prefill_outputs.logits.shape[1])

            if device.type == "cuda":
                prefill_peak_allocated_gb = torch.cuda.max_memory_allocated(device) / BYTES_PER_GB
                prefill_peak_reserved_gb = torch.cuda.max_memory_reserved(device) / BYTES_PER_GB
            else:
                prefill_peak_allocated_gb = baseline_mem["allocated_gb"]
                prefill_peak_reserved_gb = baseline_mem["reserved_gb"]

            generated_tokens = []
            next_token = sample_with_temperature(prefill_outputs.logits[:, -1, :], temperature, top_p)
            generated_tokens.append(next_token)

            decode_generated_tokens = 0
            decode_elapsed_s = 0.0
            eos_token_id = tokenizer.eos_token_id

            first_token_is_eos = eos_token_id is not None and next_token.item() == eos_token_id
            if max_new_tokens > 1 and (ignore_eos or not first_token_is_eos):
                decode_start = time.perf_counter()
                attention_mask = torch.ones(
                    (input_ids.shape[0], prefill_sequence_tokens),
                    dtype=torch.long,
                    device=device,
                )
                current_token = next_token

                for _ in range(max_new_tokens - 1):
                    decode_outputs = model(
                        input_ids=current_token,
                        attention_mask=attention_mask,
                        past_key_values=past_key_values,
                        images=image_tensor,
                        use_cache=True,
                        return_dict=True,
                    )
                    past_key_values = decode_outputs.past_key_values
                    current_token = sample_with_temperature(decode_outputs.logits[:, -1, :], temperature, top_p)
                    generated_tokens.append(current_token)
                    decode_generated_tokens += 1

                    if past_key_values is not None:
                        attention_mask = torch.ones(
                            (input_ids.shape[0], past_key_values[0][0].shape[-2]),
                            dtype=torch.long,
                            device=device,
                        )

                    if not ignore_eos and eos_token_id is not None and current_token.item() == eos_token_id:
                        break

                synchronize_if_needed(device)
                decode_elapsed_s = time.perf_counter() - decode_start

        if device.type == "cuda":
            peak_reserved_gb = torch.cuda.max_memory_reserved(device) / BYTES_PER_GB
            peak_allocated_gb = torch.cuda.max_memory_allocated(device) / BYTES_PER_GB
        else:
            peak_reserved_gb = baseline_mem["reserved_gb"]
            peak_allocated_gb = baseline_mem["allocated_gb"]

        output_ids = torch.cat(generated_tokens, dim=1) if generated_tokens else torch.empty((1, 0), dtype=torch.long)
        decoded_text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip() if generated_tokens else ""

        storing_activation_gb = max(0.0, prefill_peak_allocated_gb - baseline_mem["allocated_gb"])
        runtime_reserved_delta_gb = max(0.0, peak_reserved_gb - baseline_mem["reserved_gb"])
        runtime_allocated_delta_gb = max(0.0, peak_allocated_gb - baseline_mem["allocated_gb"])
        e2e_elapsed_s = prefill_elapsed_s + decode_elapsed_s

        return {
            "sample_id": sample["sample_id"],
            "text_prompt_tokens": int(input_ids.shape[1]),
            "prefill_sequence_tokens": prefill_sequence_tokens,
            "prefill_time_ms": prefill_elapsed_s * 1000.0,
            "prefill_tokens_per_s": (
                prefill_sequence_tokens / prefill_elapsed_s if prefill_elapsed_s > 0 else None
            ),
            "decode_generated_tokens": decode_generated_tokens,
            "total_generated_tokens": len(generated_tokens),
            "decode_time_ms": decode_elapsed_s * 1000.0,
            "decode_tokens_per_s": (
                decode_generated_tokens / decode_elapsed_s
                if decode_elapsed_s > 0 and decode_generated_tokens > 0
                else None
            ),
            "e2e_time_ms": e2e_elapsed_s * 1000.0,
            "e2e_output_tokens_per_s": (
                len(generated_tokens) / e2e_elapsed_s if e2e_elapsed_s > 0 and generated_tokens else None
            ),
            "baseline_allocated_gb": baseline_mem["allocated_gb"],
            "baseline_reserved_gb": baseline_mem["reserved_gb"],
            "prefill_peak_allocated_gb": prefill_peak_allocated_gb,
            "prefill_peak_reserved_gb": prefill_peak_reserved_gb,
            "total_peak_allocated_gb": peak_allocated_gb,
            "total_peak_reserved_gb": peak_reserved_gb,
            "storing_activation_gb": storing_activation_gb,
            "runtime_reserved_delta_gb": runtime_reserved_delta_gb,
            "runtime_allocated_delta_gb": runtime_allocated_delta_gb,
            "decoded_text": decoded_text,
        }
    finally:
        clear_padding_mask(vision_tower)


def maybe_reset_token_stats() -> None:
    collector = None
    if _RUNTIME.get_token_collector is not None:
        collector = _RUNTIME.get_token_collector()
    if collector is not None:
        collector.clear_batch_stats()


def get_token_summary() -> Optional[Dict[str, Any]]:
    if _RUNTIME.get_token_collector is None:
        return None
    collector = _RUNTIME.get_token_collector()
    if collector is None or collector.get_batch_count() == 0:
        return None
    return collector.get_batch_summary()


def mean_of(values: Iterable[Optional[float]]) -> Optional[float]:
    filtered = [value for value in values if value is not None]
    if not filtered:
        return None
    return statistics.fmean(filtered)


def summarize_results(results: List[Dict[str, Any]], token_summary: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    aggregate = {
        "sample_count": len(results),
        "avg_prefill_time_ms": mean_of(result["prefill_time_ms"] for result in results),
        "avg_prefill_tokens_per_s": mean_of(result["prefill_tokens_per_s"] for result in results),
        "avg_decode_tokens_per_s": mean_of(result["decode_tokens_per_s"] for result in results),
        "avg_e2e_time_ms": mean_of(result["e2e_time_ms"] for result in results),
        "avg_e2e_output_tokens_per_s": mean_of(result["e2e_output_tokens_per_s"] for result in results),
        "avg_resident_memory_gb": mean_of(result["baseline_reserved_gb"] for result in results),
        "avg_request_peak_reserved_gb": mean_of(result["total_peak_reserved_gb"] for result in results),
        "avg_request_peak_allocated_gb": mean_of(result["total_peak_allocated_gb"] for result in results),
        "avg_total_memory_gb": mean_of(result["total_peak_reserved_gb"] for result in results),
        "avg_storing_activation_gb": mean_of(result["storing_activation_gb"] for result in results),
        "avg_runtime_reserved_delta_gb": mean_of(result["runtime_reserved_delta_gb"] for result in results),
        "avg_runtime_allocated_delta_gb": mean_of(result["runtime_allocated_delta_gb"] for result in results),
        "avg_prefill_sequence_tokens": mean_of(result["prefill_sequence_tokens"] for result in results),
        "avg_text_prompt_tokens": mean_of(result["text_prompt_tokens"] for result in results),
        "avg_total_generated_tokens": mean_of(result["total_generated_tokens"] for result in results),
        "avg_decode_generated_tokens": mean_of(result["decode_generated_tokens"] for result in results),
        "max_total_memory_gb": max(result["total_peak_reserved_gb"] for result in results),
    }

    if token_summary:
        avg_stats = token_summary["average_stats"]
        time_stats = token_summary["total_time_stats"]
        aggregate.update(
            {
                "avg_keep_ratio": avg_stats["overall_compression_ratio"],
                "avg_keep_ratio_percent": avg_stats["overall_compression_ratio"] * 100.0,
                "avg_original_visual_tokens": avg_stats["original_tokens"],
                "avg_final_visual_tokens": avg_stats["final_tokens"],
                "avg_selection_time_ms": time_stats["total_selection_time_ms"] / token_summary["sample_count"],
                "avg_clustering_time_ms": time_stats["total_clustering_time_ms"] / token_summary["sample_count"],
                "avg_token_pipeline_time_ms": time_stats["avg_time_per_sample_ms"],
            }
        )
    else:
        aggregate["avg_keep_ratio"] = None
        aggregate["avg_keep_ratio_percent"] = None

    return aggregate


def print_summary(aggregate: Dict[str, Any], token_summary: Optional[Dict[str, Any]]) -> None:
    print("\n" + "=" * 72)
    print("Efficiency Benchmark Summary")
    print("=" * 72)
    print(f"Samples: {aggregate['sample_count']}")
    if aggregate["avg_keep_ratio_percent"] is not None:
        print(f"KR: {aggregate['avg_keep_ratio_percent']:.2f}%")
    else:
        print("KR: unavailable")
    print(f"Prefill time: {aggregate['avg_prefill_time_ms']:.2f} ms")
    print(f"Prefill throughput: {aggregate['avg_prefill_tokens_per_s']:.2f} tok/s")
    if aggregate["avg_decode_tokens_per_s"] is not None:
        print(f"Decode throughput: {aggregate['avg_decode_tokens_per_s']:.2f} tok/s")
    else:
        print("Decode throughput: unavailable")
    if aggregate["avg_e2e_output_tokens_per_s"] is not None:
        print(f"E2E output throughput: {aggregate['avg_e2e_output_tokens_per_s']:.2f} tok/s")
    else:
        print("E2E output throughput: unavailable")
    print(f"E2E time: {aggregate['avg_e2e_time_ms']:.2f} ms")
    print(f"Resident memory: {aggregate['avg_resident_memory_gb']:.2f} GB")
    print(f"Request peak reserved: {aggregate['avg_request_peak_reserved_gb']:.2f} GB")
    print(f"Request peak allocated: {aggregate['avg_request_peak_allocated_gb']:.2f} GB")
    print(f"Runtime reserved delta: {aggregate['avg_runtime_reserved_delta_gb']:.2f} GB")
    print(f"Storing activation: {aggregate['avg_storing_activation_gb']:.2f} GB")
    if token_summary:
        print(f"Selection time: {aggregate['avg_selection_time_ms']:.2f} ms")
        print(f"Clustering time: {aggregate['avg_clustering_time_ms']:.2f} ms")
        print(f"Token pipeline time: {aggregate['avg_token_pipeline_time_ms']:.2f} ms")
    print("=" * 72)


def default_output_file() -> Path:
    output_dir = EVAL_DIR / "efficiency_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    return output_dir / f"efficiency_{timestamp}.json"


def main() -> None:
    global _RUNTIME
    args = parse_args()
    if not args.model_path:
        raise ValueError("--model-path is required (or set MODEL_PATH in the environment)")
    if args.num_beams != 1:
        raise ValueError("This benchmark script only supports --num-beams 1")

    codebase_root = resolve_model_codebase_path(args.codebase_path)
    _RUNTIME = load_runtime_handles(codebase_root, args.token_stats_mode)
    model_hook = load_callable_spec(args.model_hook)
    request_hook = load_callable_spec(args.request_hook)
    hook_config = load_json_maybe_path(args.hook_config)
    resolved_ablation = resolve_ablation_config(args.ablation_config, codebase_root)
    if resolved_ablation:
        os.environ["ABLATION_CONFIG"] = resolved_ablation

    _RUNTIME.utils.disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = _RUNTIME.mm_utils.get_model_name_from_path(model_path)
    conv_mode = infer_conv_mode(model_name, args.conv_mode)

    tokenizer, model, image_processor, context_len = _RUNTIME.builder.load_pretrained_model(
        model_path,
        args.model_base,
        model_name,
        load_8bit=args.load_8bit,
        load_4bit=args.load_4bit,
    )
    tokenizer, model, image_processor, context_len = apply_model_hook(
        model_hook,
        model,
        tokenizer,
        image_processor,
        context_len,
        _RUNTIME,
        args,
        hook_config,
    )
    model.eval()

    samples = build_samples(args)
    prepared_samples = [
        prepare_sample(sample, tokenizer, image_processor, model, conv_mode, _RUNTIME)
        for sample in samples
    ]

    warmup = min(args.warmup_samples, len(prepared_samples))
    warmup_samples = prepared_samples[:warmup]
    measured_samples = prepared_samples[warmup : warmup + args.num_samples]
    if not measured_samples:
        raise ValueError("No measured samples available after warmup.")

    for sample in warmup_samples:
        run_single_request(
            model,
            tokenizer,
            sample,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            ignore_eos=args.ignore_eos,
            request_hook=request_hook,
            hook_config=hook_config,
            runtime=_RUNTIME,
            args=args,
        )

    maybe_reset_token_stats()

    results = []
    for sample in measured_samples:
        results.append(
            run_single_request(
                model,
                tokenizer,
                sample,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                ignore_eos=args.ignore_eos,
                request_hook=request_hook,
                hook_config=hook_config,
                runtime=_RUNTIME,
                args=args,
            )
        )

    token_summary = get_token_summary()
    aggregate = summarize_results(results, token_summary)
    print_summary(aggregate, token_summary)

    output_path = Path(args.output_file).expanduser() if args.output_file else default_output_file()
    payload = {
        "config": {
            "codebase_path": str(codebase_root),
            "model_path": model_path,
            "model_base": args.model_base,
            "model_name": model_name,
            "conv_mode": conv_mode,
            "ablation_config": resolved_ablation,
            "image_file": args.image_file,
            "question_file": args.question_file,
            "image_folder": args.image_folder,
            "fixed_prompt": args.fixed_prompt,
            "num_samples": len(measured_samples),
            "warmup_samples": warmup,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "ignore_eos": args.ignore_eos,
            "context_len": context_len,
            "device": str(get_model_device(model)),
        },
        "aggregate": aggregate,
        "token_summary": token_summary,
        "per_sample": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    print(f"Saved benchmark results to: {output_path}")


if __name__ == "__main__":
    main()
