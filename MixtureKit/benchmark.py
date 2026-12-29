"""
Benchmarks of merged models against their experts, with lm-evaluation-harness.

    mixturekit benchmark benchmark.yaml

The configuration lists the models (the experts and the merged models, Hub ids or
directories) and the lm-evaluation-harness tasks. The scores and the parameters (total and
active per token) are written as a Markdown table; the raw results are kept in a JSON file,
and the models already evaluated there are skipped when the command runs again.
"""

from __future__ import annotations

import gc
import inspect as py_inspect
import json
import math
import os
import re
import time
from typing import Any, Callable, Dict, Optional, Tuple

# The metric reported for a task: the first one found
METRICS = [
    "acc_norm,none",
    "acc,none",
    "exact_match,strict-match",
    "exact_match,flexible-extract",
    "exact_match,none",
    "f1,none",
    "pass@1,create_test",
]
# What changes the scores: a model evaluated with other settings is evaluated again
SCORE_SETTINGS = ("num_fewshot", "limit", "dtype", "apply_chat_template", "include_path")

DEFAULTS: Dict[str, Any] = {
    "num_fewshot": None,
    "batch_size": "auto",
    "limit": None,
    "dtype": "bfloat16",
    "apply_chat_template": False,
    "output": "benchmark.md",
    "include_path": None,
    "device": None,  # cuda, mps or cpu; the first one available by default
    "profile_throughput": False,
    "throughput_prompt": "Hello world",
    "throughput_tokens": 16,
}

# Metrics that are NOT on a 0..1 fraction scale (must not be multiplied by 100)
_RAW_METRIC_EXACT = {
    "bleu",
    "chrf",
    "ter",
    "sacrebleu",
    "bits_per_byte",
    "bpb",
    "ppl",
    "perplexity",
    "loss",
    "mse",
    "mae",
    "rmse",
}
_RAW_METRIC_SUBSTRINGS = ("perplexity", "bits_per_byte")


def _is_valid_score(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_percent_metric(metric_name: Optional[str]) -> bool:
    if not metric_name:
        return True
    lower = metric_name.lower()
    if lower in _RAW_METRIC_EXACT:
        return False
    return not any(sub in lower for sub in _RAW_METRIC_SUBSTRINGS)


def _md_cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def main_metric(task_results: Dict[str, Any]) -> Tuple[Optional[str], Optional[float]]:
    """The name and value of the metric reported for a task, from its lm-eval results."""
    if not isinstance(task_results, dict):
        return None, None
    for metric in METRICS:
        value = task_results.get(metric)
        if _is_valid_score(value):
            return metric.split(",")[0], float(value)
    for metric, value in task_results.items():
        if _is_valid_score(value) and "stderr" not in metric and metric != "alias":
            return metric.split(",")[0], float(value)
    return None, None


def _instantiate_for_count(config: Any) -> Any:
    import torch
    import transformers
    from transformers import AutoModel, AutoModelForCausalLM

    with torch.device("meta"):
        try:
            return AutoModelForCausalLM.from_config(config, trust_remote_code=True)
        except ValueError:
            # Multimodal models (e.g. Gemma3, Mistral3) cannot be built with AutoModelForCausalLM
            for auto_name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
                auto_cls = getattr(transformers, auto_name, None)
                if auto_cls is not None:
                    try:
                        return auto_cls.from_config(config, trust_remote_code=True)
                    except ValueError:
                        pass
            try:
                return AutoModel.from_config(config, trust_remote_code=True)
            except ValueError:
                text_config = config.get_text_config() if hasattr(config, "get_text_config") else None
                if text_config is not None and text_config is not config:
                    return AutoModelForCausalLM.from_config(text_config, trust_remote_code=True)
                raise


_EXPERT_INDEX_RE = re.compile(r"(?:^|\.)experts\.(?:expert_)?(\d+)\.")
_INTER_DIM0_SUFFIXES = (
    ".gate_proj.weight",
    ".gate_proj.bias",
    ".up_proj.weight",
    ".up_proj.bias",
    ".w1.weight",
    ".w1.bias",
    ".w3.weight",
    ".w3.bias",
    ".fc1.weight",
    ".fc1.bias",
)
_INTER_DIM1_SUFFIXES = (
    ".down_proj.weight",
    ".w2.weight",
    ".fc2.weight",
)


def count_parameters(model_id: str) -> Tuple[int, int]:
    """
    The number of parameters of a model and the number used for every token: for BTX,
    traditional MoE, and native exported MoEs (e.g. Mixtral, Qwen3-MoE, Qwen2-MoE,
    Granite-MoE), the routed experts count num_experts_per_tok / num_experts times.
    Supports heterogeneous ``expert_intermediate_sizes`` by computing exact total
    parameters and expected active parameters across differing expert widths.
    """
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    model = _instantiate_for_count(config)
    raw_params = [(name, tuple(param.shape), param.numel()) for name, param in model.named_parameters()]
    del model
    gc.collect()

    raw_expert_widths = getattr(config, "expert_intermediate_sizes", None)
    if raw_expert_widths is None and text_config is not config:
        raw_expert_widths = getattr(text_config, "expert_intermediate_sizes", None)
    expert_widths = (
        [int(w) for w in raw_expert_widths]
        if isinstance(raw_expert_widths, (list, tuple))
        and len(raw_expert_widths) > 0
        and all(isinstance(w, int) and not isinstance(w, bool) and w > 0 for w in raw_expert_widths)
        else None
    )
    heterogeneous_widths = expert_widths is not None and len(set(expert_widths)) > 1
    base_inter = getattr(config, "intermediate_size", None)
    if base_inter is None and text_config is not config:
        base_inter = getattr(text_config, "intermediate_size", None)

    # Check whether the instantiated meta model already reflects heterogeneous widths
    needs_width_adjustment = False
    if heterogeneous_widths and expert_widths is not None and isinstance(base_inter, int) and base_inter > 0:
        observed_widths: Dict[int, int] = {}
        for name, shape, _ in raw_params:
            match = _EXPERT_INDEX_RE.search(name)
            if not match:
                continue
            idx = int(match.group(1))
            if idx in observed_widths:
                continue
            if name.endswith(_INTER_DIM0_SUFFIXES) and len(shape) >= 1:
                observed_widths[idx] = shape[0]
            elif name.endswith(_INTER_DIM1_SUFFIXES) and len(shape) >= 2:
                observed_widths[idx] = shape[1]
        if observed_widths and all(
            0 <= idx < len(expert_widths) and w == base_inter
            for idx, w in observed_widths.items()
        ) and any(
            0 <= idx < len(expert_widths) and w != expert_widths[idx]
            for idx, w in observed_widths.items()
        ):
            needs_width_adjustment = True

    total = 0
    shared = 0
    for name, shape, numel in raw_params:
        is_routed = (
            ".experts." in name
            or name.startswith("experts.")
            or ".block_sparse_moe.input_linear" in name
            or ".block_sparse_moe.output_linear" in name
        )
        effective_numel = numel
        if is_routed and needs_width_adjustment and expert_widths is not None and isinstance(base_inter, int):
            match = _EXPERT_INDEX_RE.search(name)
            if match:
                idx = int(match.group(1))
                if 0 <= idx < len(expert_widths):
                    target_w = expert_widths[idx]
                    if name.endswith(_INTER_DIM0_SUFFIXES) and len(shape) >= 1 and shape[0] == base_inter:
                        effective_numel = math.prod((target_w, *shape[1:]))
                    elif name.endswith(_INTER_DIM1_SUFFIXES) and len(shape) >= 2 and shape[1] == base_inter:
                        effective_numel = math.prod((shape[0], target_w, *shape[2:]))
        total += effective_numel
        if not is_routed:
            shared += effective_numel

    routed = total - shared
    method = getattr(config, "moe_method", None)
    if method == "bts":
        active: float = float(total)  # BTS runs every expert in parallel
    elif method in ("btx", "traditional"):
        n_experts = getattr(config, "num_experts", None) or (
            len(expert_widths) if expert_widths is not None else None
        )
        top_k = getattr(config, "num_experts_per_tok", None)
        if n_experts and top_k:
            # Expected active parameters under uniform top-k routing:
            # shared + sum_e (top_k / n_experts) * routed_e = shared + routed * top_k / n_experts
            active = shared + routed * top_k / n_experts
        else:
            active = float(total)
    else:
        # Native MoE models (exported Mixtral, Qwen3-MoE, Qwen2-MoE, Granite-MoE, etc.)
        n_experts = (
            getattr(text_config, "num_local_experts", None)
            or getattr(text_config, "num_experts", None)
            or getattr(text_config, "n_routed_experts", None)
        )
        top_k = getattr(text_config, "num_experts_per_tok", None)
        if n_experts and top_k and routed > 0:
            active = shared + routed * top_k / n_experts
        else:
            active = float(total)
    return total, int(active)


def _clear_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if getattr(torch, "mps", None) is not None and getattr(torch.backends, "mps", None) is not None:
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
    except Exception:
        pass


def _sync_device(device: str) -> None:
    try:
        import torch

        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        elif (
            device == "mps"
            and getattr(torch, "mps", None) is not None
            and getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available()
        ):
            torch.mps.synchronize()
    except Exception:
        pass


def _resolve_profile_dtype(dtype: Optional[Any], device: str) -> Any:
    import torch

    device_str = str(device)
    if dtype is None or dtype == "auto":
        if device_str.startswith("cuda"):
            try:
                if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
                    return torch.float16
            except Exception:
                pass
            return torch.bfloat16
        return torch.float32
    if isinstance(dtype, torch.dtype):
        candidate = dtype
    elif isinstance(dtype, str):
        cleaned = dtype.strip().replace("torch.", "")
        candidate = getattr(torch, cleaned, None)
        if not isinstance(candidate, torch.dtype):
            raise ValueError(f"Unsupported dtype for throughput profiling: {dtype!r}")
    else:
        raise ValueError(f"Unsupported dtype for throughput profiling: {dtype!r}")

    if candidate == torch.float16 and device_str == "cpu":
        return torch.float32
    return candidate


def _extract_scalar_token_id(value: Any) -> Optional[int]:
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, int) and not isinstance(item, bool):
                return int(item)
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    return None


def _resolve_pad_token_id(tokenizer: Any, model: Any) -> int:
    text_cfg = (
        model.config.get_text_config()
        if hasattr(model.config, "get_text_config")
        else model.config
    )
    gen_cfg = getattr(model, "generation_config", None)
    for candidate in (
        getattr(tokenizer, "pad_token_id", None),
        getattr(model.config, "pad_token_id", None),
        getattr(text_cfg, "pad_token_id", None),
        getattr(gen_cfg, "pad_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
        getattr(model.config, "eos_token_id", None),
        getattr(text_cfg, "eos_token_id", None),
        getattr(gen_cfg, "eos_token_id", None),
    ):
        resolved = _extract_scalar_token_id(candidate)
        if resolved is not None:
            return resolved
    return 0


def profile_throughput(
    model_path: str,
    prompt: str = "Hello world",
    num_tokens: int = 16,
    device: Optional[str] = None,
    dtype: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Measure token generation throughput and latency for a local or Hub causal LM.

    Parameters
    ----------
    model_path: str
        Local checkpoint directory or Hugging Face model id.
    prompt: str, default="Hello world"
        Input prompt used to seed generation.
    num_tokens: int, default=16
        Number of new tokens to generate during timing.
    device: str, optional
        Target device (``"cuda"``, ``"mps"``, or ``"cpu"``); auto-detected when omitted.
    dtype: str or torch.dtype, optional
        Model dtype; defaults to ``bfloat16`` on CUDA and ``float32`` on CPU/MPS.

    Returns
    -------
    dict
        ``{"tokens_per_sec", "latency_ms", "ms_per_token", "num_tokens", "device"}``.
    """
    if not isinstance(model_path, str) or not model_path.strip():
        raise ValueError("model_path must be a non-empty string")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if isinstance(num_tokens, bool) or not isinstance(num_tokens, int) or num_tokens <= 0:
        raise ValueError(f"num_tokens must be a positive integer, got {num_tokens!r}")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ._streaming import dtype_kwargs
    from .routing import default_device

    resolved_device = str(device if device is not None else default_device())
    resolved_dtype = _resolve_profile_dtype(dtype, resolved_device)

    model = None
    tokenizer = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            **dtype_kwargs(resolved_dtype),
        )
        model = model.to(resolved_device).eval()

        text_cfg = (
            model.config.get_text_config()
            if hasattr(model.config, "get_text_config")
            else model.config
        )
        max_pos = getattr(text_cfg, "max_position_embeddings", None) or getattr(
            text_cfg, "n_positions", None
        )

        encoded = tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"]
        attn_mask = encoded.get("attention_mask")
        if input_ids.shape[-1] == 0:
            fallback_id = _extract_scalar_token_id(getattr(tokenizer, "bos_token_id", None))
            if fallback_id is None:
                fallback_id = _extract_scalar_token_id(getattr(tokenizer, "eos_token_id", None))
            if fallback_id is None:
                fallback_id = 0
            input_ids = torch.tensor([[fallback_id]], dtype=torch.long)
            attn_mask = torch.ones_like(input_ids)
        elif attn_mask is None:
            attn_mask = torch.ones_like(input_ids)

        effective_new_tokens = num_tokens
        if max_pos is not None:
            max_pos_int = int(max_pos)
            max_prompt_len = max(1, max_pos_int - 1)
            if input_ids.shape[-1] > max_prompt_len:
                input_ids = input_ids[:, :max_prompt_len]
                attn_mask = attn_mask[:, :max_prompt_len]
            effective_new_tokens = max(1, min(num_tokens, max_pos_int - int(input_ids.shape[-1])))

        first_param = next(model.parameters(), None)
        model_device = first_param.device if first_param is not None else torch.device(resolved_device)
        input_ids = input_ids.to(model_device)
        attn_mask = attn_mask.to(model_device)

        pad_id = _resolve_pad_token_id(tokenizer, model)

        with torch.no_grad():
            # Single warmup forward pass
            model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            _sync_device(resolved_device)

            t0 = time.perf_counter()
            try:
                gen_kwargs: Dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "max_new_tokens": effective_new_tokens,
                    "min_new_tokens": effective_new_tokens,
                    "do_sample": False,
                    "pad_token_id": pad_id,
                }
                output_ids = model.generate(**gen_kwargs)
                generated_tokens = max(1, int(output_ids.shape[-1] - input_ids.shape[-1]))
            except Exception:
                # Fallback greedy decode loop if model.generate fails on a custom config;
                # reset timer so failed generate() overhead is not counted in fallback latency.
                _sync_device(resolved_device)
                t0 = time.perf_counter()
                cur_ids = input_ids
                cur_mask = attn_mask
                one_col = torch.ones((cur_ids.shape[0], 1), dtype=cur_mask.dtype, device=model_device)
                for _ in range(effective_new_tokens):
                    logits = model(input_ids=cur_ids, attention_mask=cur_mask, use_cache=False).logits[:, -1, :]
                    next_tok = logits.argmax(dim=-1, keepdim=True)
                    cur_ids = torch.cat([cur_ids, next_tok], dim=-1)
                    cur_mask = torch.cat([cur_mask, one_col], dim=-1)
                generated_tokens = effective_new_tokens
            _sync_device(resolved_device)
            elapsed_s = max(time.perf_counter() - t0, 1e-9)

        latency_ms = elapsed_s * 1000.0
        tokens_per_sec = generated_tokens / elapsed_s
        ms_per_token = latency_ms / generated_tokens
        return {
            "tokens_per_sec": round(float(tokens_per_sec), 3),
            "latency_ms": round(float(latency_ms), 3),
            "ms_per_token": round(float(ms_per_token), 3),
            "num_tokens": int(generated_tokens),
            "device": str(resolved_device),
        }
    finally:
        del model
        del tokenizer
        _clear_memory()


def _evaluate(model_id: str, settings: Dict[str, Any]) -> Dict[str, Any]:
    import lm_eval

    # Pass dict so local paths containing commas or '=' are never misparsed
    model_args = {
        "pretrained": model_id,
        "trust_remote_code": True,
        "dtype": settings["dtype"],
    }
    task_manager = None
    if settings["include_path"]:  # a directory of your own task definitions
        from lm_eval.tasks import TaskManager

        task_manager = TaskManager(include_path=settings["include_path"])
    from .routing import default_device

    output = lm_eval.simple_evaluate(
        model="hf",
        model_args=model_args,
        device=settings["device"] or default_device(),
        tasks=list(settings["tasks"]),
        num_fewshot=settings["num_fewshot"],
        batch_size=settings["batch_size"],
        limit=settings["limit"],
        apply_chat_template=settings["apply_chat_template"],
        task_manager=task_manager,
    )
    if not output or "results" not in output:
        return {}
    return output["results"]


def _billions(n: int) -> str:
    return f"{n / 1e9:.2f}B" if n >= 1e8 else f"{n / 1e6:.1f}M"


def table(settings: Dict[str, Any], results: Dict[str, Any]) -> str:
    """The Markdown table of the scores, one row per model and one column per task."""
    tasks = list(settings["tasks"])
    show_throughput = bool(settings.get("profile_throughput", False)) or any(
        isinstance(results.get(m["name"], {}).get("throughput"), dict)
        and _is_valid_score(results.get(m["name"], {}).get("throughput", {}).get("tokens_per_sec"))
        for m in settings["models"]
    )
    header = ["Model", "Parameters", "Active"]
    task_metrics: Dict[str, Optional[str]] = {}
    for task in tasks:
        metric = next(
            (main_metric(r["tasks"].get(task, {}))[0] for r in results.values() if task in r.get("tasks", {})),
            None,
        )
        task_metrics[task] = metric
        header.append(_md_cell(f"{task} ({metric})" if metric else task))
    if show_throughput:
        header.append("tok/s")
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]

    any_pct = False
    any_raw = False
    for model in settings["models"]:
        result = results.get(model["name"])
        if result is None:
            continue
        row = [
            _md_cell(model["name"]),
            _billions(result["parameters"]),
            _billions(result["active_parameters"]),
        ]
        for task in tasks:
            metric_name, value = main_metric(result.get("tasks", {}).get(task, {}))
            if value is None:
                row.append("–")
            elif _is_percent_metric(metric_name or task_metrics.get(task)):
                any_pct = True
                row.append(f"{100 * value:.1f}")
            else:
                any_raw = True
                row.append(f"{value:.2f}" if abs(value) < 100 else f"{value:.1f}")
        if show_throughput:
            tp = result.get("throughput")
            tps = tp.get("tokens_per_sec") if isinstance(tp, dict) else None
            row.append(f"{float(tps):.1f}" if _is_valid_score(tps) else "–")
        lines.append("| " + " | ".join(row) + " |")

    notes = [
        f"{k}: {settings[k]}"
        for k in ("num_fewshot", "limit", "apply_chat_template")
        if settings[k] is not None and settings[k] is not False
    ]
    if any_raw and any_pct:
        scale = "Percentage metrics in %; perplexity/BLEU/chrF/TER/bits_per_byte in raw units"
    elif any_raw and not any_pct:
        scale = "Raw scores"
    else:
        scale = "Scores in %"
    footer = f"\n{scale}, lm-evaluation-harness" + (f" ({', '.join(notes)})" if notes else "") + ".\n"
    return "\n".join(lines) + "\n" + footer


def _validate_config(settings: Dict[str, Any]) -> None:
    models = settings.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("models must be a non-empty list of {name, model_id} mappings")
    names = []
    for idx, model in enumerate(models):
        if (
            not isinstance(model, dict)
            or not isinstance(model.get("name"), str)
            or not model["name"].strip()
            or not isinstance(model.get("model_id"), str)
            or not model["model_id"].strip()
        ):
            raise ValueError(f"models[{idx}] must be a mapping with non-empty 'name' and 'model_id'")
        names.append(model["name"])
    if len(set(names)) != len(names):
        raise ValueError("The models need different names")

    tasks = settings.get("tasks")
    if not isinstance(tasks, list) or not tasks or not all(isinstance(t, str) and t.strip() for t in tasks):
        raise ValueError("tasks must be a non-empty list of task names")

    if settings.get("profile_throughput"):
        tp_prompt = settings.get("throughput_prompt")
        if not isinstance(tp_prompt, str) or not tp_prompt.strip():
            raise ValueError("throughput_prompt must be a non-empty string when profile_throughput is True")
        tp_tokens = settings.get("throughput_tokens")
        if isinstance(tp_tokens, bool) or not isinstance(tp_tokens, int) or tp_tokens <= 0:
            raise ValueError(
                f"throughput_tokens must be a positive integer when profile_throughput is True, got {tp_tokens!r}"
            )


def run(
    config: Dict[str, Any],
    evaluate: Callable[[str, Dict[str, Any]], Dict[str, Any]] = _evaluate,
    parameters: Callable[[str], Tuple[int, int]] = count_parameters,
    throughput: Callable[..., Dict[str, Any]] = profile_throughput,
) -> str:
    """
    This function evaluates every model of the configuration that is not in the results
    file yet, and writes the results and the Markdown table. It returns the table.

    Parameters
    ----------
    config: dict
        `models` (a list of {name, model_id}), `tasks` (lm-evaluation-harness task names)
        and optionally num_fewshot, batch_size, limit, dtype, device, apply_chat_template,
        include_path (a directory of your own lm-evaluation-harness tasks),
        profile_throughput (bool, adds a `tok/s` column), throughput_prompt,
        throughput_tokens, and output (the Markdown file; the results go next to it as .json).
    """
    if not isinstance(config, dict):
        raise ValueError("benchmark config must be a mapping")
    settings = DEFAULTS | config
    _validate_config(settings)

    output = settings["output"]
    output_parent = os.path.dirname(os.path.abspath(output))
    if output_parent:
        os.makedirs(output_parent, exist_ok=True)
    base, ext = os.path.splitext(output)
    results_file = base + ".results.json" if ext.lower() == ".json" else base + ".json"

    results: Dict[str, Any] = {}
    if os.path.exists(results_file):
        with open(results_file, encoding="utf-8") as f:
            loaded = json.load(f)
        if not isinstance(loaded, dict):
            raise ValueError(f"{results_file}: expected a JSON object of cached benchmark results")
        results = loaded

    want_throughput = bool(settings.get("profile_throughput", False))
    explicit_dtype = config.get("dtype")
    tp_params = py_inspect.signature(throughput).parameters
    tp_accepts_dtype = "dtype" in tp_params or any(
        p.kind == py_inspect.Parameter.VAR_KEYWORD for p in tp_params.values()
    )
    score_settings = {key: settings[key] for key in SCORE_SETTINGS}
    for model in settings["models"]:
        done = results.get(model["name"], {})
        same_context = (
            done.get("model_id") == model["model_id"]
            and done.get("settings") == score_settings
        )
        done_tasks = done.get("tasks", {}) if same_context else {}
        missing_tasks = [t for t in settings["tasks"] if t not in done_tasks]
        existing_tp = done.get("throughput") if same_context else None
        need_throughput = want_throughput and not (
            isinstance(existing_tp, dict) and _is_valid_score(existing_tp.get("tokens_per_sec"))
        )
        if same_context and not missing_tasks and not need_throughput:
            print(f"{model['name']}: already evaluated")
            continue

        total = done.get("parameters") if same_context else None
        active = done.get("active_parameters") if same_context else None
        if total is None or active is None:
            try:
                total, active = parameters(model["model_id"])
            finally:
                _clear_memory()

        merged_tasks = dict(done_tasks) if same_context else {}
        if missing_tasks:
            if same_context and done_tasks:
                print(f"{model['name']}: evaluating {len(missing_tasks)} new task(s) on {model['model_id']}")
                eval_settings = {**settings, "tasks": missing_tasks}
            else:
                print(f"{model['name']}: evaluating {model['model_id']}")
                eval_settings = settings
            try:
                new_tasks = evaluate(model["model_id"], eval_settings)
            finally:
                _clear_memory()
            merged_tasks = {**done_tasks, **(new_tasks or {})} if same_context else (new_tasks or {})

        tp_result = existing_tp
        if need_throughput:
            print(f"{model['name']}: profiling throughput on {model['model_id']}")
            tp_kwargs: Dict[str, Any] = {
                "prompt": settings["throughput_prompt"],
                "num_tokens": settings["throughput_tokens"],
                "device": settings["device"],
            }
            if tp_accepts_dtype and explicit_dtype is not None:
                tp_kwargs["dtype"] = explicit_dtype
            try:
                tp_result = throughput(model["model_id"], **tp_kwargs)
            finally:
                _clear_memory()

        entry: Dict[str, Any] = {
            "model_id": model["model_id"],
            "parameters": total,
            "active_parameters": active,
            "settings": score_settings,
            "tasks": merged_tasks,
        }
        if tp_result is not None:
            entry["throughput"] = tp_result
        results[model["name"]] = entry
        # Saved after every model: a long run can be resumed
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str)

    markdown = table(settings, results)
    with open(output, "w", encoding="utf-8") as f:
        f.write(markdown)
    return markdown
