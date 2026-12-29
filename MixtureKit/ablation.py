"""
Automated multi-variant ablation harness for MixtureKit.

Builds, optionally calibrates, inspects, and profiles multiple Mixture-of-Experts
variants (Traditional MoE, BTX, BTS, different shared-weight merges and router
initializations) from a single YAML file or config dict, writing comparison reports
as ``ablation.json``, ``ablation.csv``, and ``ablation.md``::

    from MixtureKit.ablation import run_ablation

    report = run_ablation("ablation.yaml", output_dir="ablation_out")
    print(report["markdown"])
"""

from __future__ import annotations

import copy
import csv
import gc
import io
import json
import math
import os
import re
import shutil
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import yaml
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING

from ._streaming import _instantiate_on_meta, inspect_model_structure
from .calibrate import calibrate_routers
from .inspect import _human_bytes, _human_params, inspect_checkpoint
from .MoeExperts import _BUILD_DTYPE_MAP, _VALID_METHODS, build_moe
from .routing import RoutingTrace, default_device, load_model, trace_routing
from .upcycle import upcycle_dense_to_moe

_VALID_CALIBRATION_METHODS = ("ridge", "prototype")
_PREFERRED_BTX_LAYERS = (
    "self_attn.q_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
# Keys consumed by the ablation harness rather than passed into build_moe()
_ABLATION_ONLY_VARIANT_KEYS = frozenset(
    {
        "name",
        "upcycle",
        "calibrate",
        "calibration_data",
        "ridge_alpha",
        "force",
        "max_length",
        "eval_max_length",
        "dtype",
        "streaming",
        "dead_threshold",
    }
)
_UPCYCLE_PASS_THROUGH_KEYS = (
    "num_splits",
    "num_experts_per_tok",
    "split_strategy",
    "shared_expert_splits",
    "router_init",
    "router_seed",
    "alpha",
    "router_z_loss_coef",
    "router_bias_update_speed",
    "max_shard_size",
)
_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_]+")


def _clear_memory() -> None:
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if (
            getattr(torch, "mps", None) is not None
            and getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available()
        ):
            torch.mps.empty_cache()
    except Exception:
        pass


def _sync_device(device: str) -> None:
    try:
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


def _md_cell(text: Any) -> str:
    return (
        str(text)
        .replace("|", "\\|")
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("\t", " ")
    )


def _resolve_dtype_name_and_torch(dtype_value: Any) -> Tuple[str, torch.dtype]:
    if dtype_value is None:
        return "bfloat16", torch.bfloat16
    if isinstance(dtype_value, torch.dtype):
        for name, dt in _BUILD_DTYPE_MAP.items():
            if dt == dtype_value:
                return name, dt
        raise ValueError(
            f"Unsupported torch.dtype {dtype_value!r}: expected one of {', '.join(_BUILD_DTYPE_MAP)}"
        )
    if isinstance(dtype_value, str) and dtype_value in _BUILD_DTYPE_MAP:
        return dtype_value, _BUILD_DTYPE_MAP[dtype_value]
    raise ValueError(
        f"Invalid dtype {dtype_value!r}: must be a torch.dtype or one of {', '.join(_BUILD_DTYPE_MAP)}"
    )


def _eval_dtype_for_device(build_dtype: torch.dtype, device: str, explicit_dtype: bool) -> torch.dtype:
    """Choose execution dtype: honor explicit float32; default bfloat16 on CUDA, float32 elsewhere."""
    if build_dtype == torch.float32:
        return torch.float32
    if device.startswith("cuda"):
        return build_dtype
    # On CPU/MPS, fall back to float32 unless user explicitly requested float16/bfloat16
    # and we keep float32 as the reliable default when dtype was not explicitly overridden
    if not explicit_dtype:
        return torch.float32
    return torch.float32 if build_dtype == torch.float16 and device == "cpu" else build_dtype


def _load_ablation_config(
    config_or_path: Union[str, os.PathLike[str], Mapping[str, Any]],
) -> Dict[str, Any]:
    if isinstance(config_or_path, Mapping):
        return copy.deepcopy(dict(config_or_path))
    if isinstance(config_or_path, (str, os.PathLike)):
        path = os.fspath(config_or_path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path}: no such file")
        with open(path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
        if not isinstance(loaded, Mapping):
            raise ValueError(f"{path}: ablation configuration must be a YAML mapping")
        return copy.deepcopy(dict(loaded))
    raise ValueError("config_or_path must be a YAML file path or a dict")


def _non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _expert_source_model_id(
    entry: Mapping[str, Any],
    default_base_model: Optional[str] = None,
) -> Optional[str]:
    """Returns the base/full model path for an expert (supporting LoRA adapter_id + base_model)."""
    for candidate in (entry.get("model_id"), entry.get("base_model"), default_base_model):
        if _non_empty_str(candidate):
            return str(candidate).strip()
    return None


def _validate_experts(
    experts: Any,
    *,
    base_model: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if not isinstance(experts, (list, tuple)) or not experts:
        raise ValueError("config['experts'] must be a non-empty list of expert dicts")
    result: List[Dict[str, Any]] = []
    for idx, entry in enumerate(experts):
        if not isinstance(entry, Mapping):
            raise ValueError(f"config['experts'][{idx}] must be a mapping")
        has_model_id = _non_empty_str(entry.get("model_id"))
        has_base = _non_empty_str(entry.get("base_model")) or _non_empty_str(base_model)
        if not has_model_id and not has_base:
            raise ValueError(
                f"config['experts'][{idx}] must be a dict with a non-empty string 'model_id' "
                "or specify/inherit a non-empty 'base_model'"
            )
        result.append(copy.deepcopy(dict(entry)))
    return result


def _is_upcycle_variant(variant: Mapping[str, Any]) -> bool:
    flag = variant.get("upcycle")
    if flag is not None and not isinstance(flag, bool):
        raise ValueError(
            f"Variant {variant.get('name')!r}: 'upcycle' must be a boolean, got {flag!r}"
        )
    return bool(flag) or variant.get("moe_method") == "upcycle"


def _validate_dead_threshold(value: Any, label: str = "dead_threshold") -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not (0.0 <= float(value) <= 1.0)
    ):
        raise ValueError(f"{label} must be a finite number in [0.0, 1.0], got {value!r}")
    return float(value)


def _validate_positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    return value


def _resolve_prompts(config: Mapping[str, Any], experts: Sequence[Mapping[str, Any]]) -> List[str]:
    raw = config.get("prompts")
    if raw is not None:
        if (
            not isinstance(raw, (list, tuple))
            or not raw
            or not all(isinstance(p, str) and p.strip() for p in raw)
        ):
            raise ValueError("config['prompts'] must be a non-empty list of non-empty strings")
        return [p for p in raw]

    # Fall back to positive_prompts declared on experts, or a single default prompt
    collected: List[str] = []
    for entry in experts:
        pos = entry.get("positive_prompts")
        if isinstance(pos, (list, tuple)):
            for p in pos:
                if isinstance(p, str) and p.strip() and p not in collected:
                    collected.append(p)
    return collected if collected else ["Hello world"]


def _inspect_expert_projections(expert_model_id: str) -> List[str]:
    """Return sorted unique block-relative 2D projection paths from a meta skeleton (zero weight I/O)."""
    try:
        raw_cfg = AutoConfig.from_pretrained(expert_model_id, trust_remote_code=True)
        if hasattr(raw_cfg, "get_text_config") and raw_cfg.get_text_config() is not raw_cfg:
            text_cfg = raw_cfg.get_text_config()
            model_cls: Any = MODEL_FOR_CAUSAL_LM_MAPPING.get(type(text_cfg), AutoModelForCausalLM)
        else:
            text_cfg = raw_cfg
            model_cls = AutoModelForCausalLM
        meta_model = _instantiate_on_meta(model_cls, text_cfg, torch.float32)
        structure = inspect_model_structure(meta_model)
        del meta_model
        all_projs = sorted(
            {
                proj
                for projs in (structure.get("block_projections") or {}).values()
                for proj in projs
            }
        )
        return all_projs
    except Exception:
        return []


def _default_btx_router_layers(all_projs: Sequence[str]) -> List[str]:
    proj_set = set(all_projs)
    preferred = [p for p in _PREFERRED_BTX_LAYERS if p in proj_set]
    if preferred:
        return preferred
    mlp_projs = [p for p in all_projs if p.startswith("mlp.")]
    if mlp_projs:
        return mlp_projs
    if all_projs:
        return list(all_projs)
    return list(_PREFERRED_BTX_LAYERS)


def _normalize_router_layers(
    router_layers: Sequence[str],
    all_projs: Sequence[str],
) -> List[str]:
    """
    Normalize BTX router_layers so both full block-relative names (``mlp.gate_proj``,
    ``self_attn.q_proj``) and short leaf names (``gate_proj``, ``q_proj``) resolve cleanly.
    """
    proj_set = set(all_projs)
    resolved: List[str] = []
    for layer in router_layers:
        if layer in proj_set:
            if layer not in resolved:
                resolved.append(layer)
            continue
        suffix_matches = [p for p in all_projs if p.endswith(f".{layer}")]
        if suffix_matches:
            for match in suffix_matches:
                if match not in resolved:
                    resolved.append(match)
        else:
            if layer not in resolved:
                resolved.append(layer)
    return resolved


def default_variants(
    num_experts: int,
    *,
    btx_router_layers: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Return the default ablation variants: Traditional MoE, BTX, and (when >=2 experts) BTS."""
    top_k = min(2, max(1, num_experts))
    layers = list(btx_router_layers) if btx_router_layers else list(_PREFERRED_BTX_LAYERS)
    variants: List[Dict[str, Any]] = [
        {
            "name": "traditional",
            "moe_method": "traditional",
            "num_experts_per_tok": top_k,
            "shared_weights": "average",
            "router_init": "uniform",
        },
        {
            "name": "btx",
            "moe_method": "btx",
            "router_layers": layers,
            "num_experts_per_tok": top_k,
            "shared_weights": "average",
            "router_init": "uniform",
        },
    ]
    if num_experts >= 2:
        variants.append({"name": "bts", "moe_method": "bts"})
    return variants


def _validate_variant_name(name: Any, idx: int) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"variants[{idx}]['name'] must be a non-empty string")
    cleaned = name.strip()
    if "/" in cleaned or "\\" in cleaned or cleaned in (".", "..") or ".." in cleaned:
        raise ValueError(
            f"variants[{idx}]['name']={name!r} must be a safe single directory name "
            "(no path separators or '..')"
        )
    return cleaned


def _make_model_type(variant_name: str, explicit_model_type: Optional[str], used: set[str]) -> str:
    if explicit_model_type is not None:
        return explicit_model_type
    slug = _SANITIZE_RE.sub("_", variant_name).strip("_") or "variant"
    candidate = f"mk_ablation_{slug}"
    suffix = 1
    while candidate in used or candidate in CONFIG_MAPPING:
        suffix += 1
        candidate = f"mk_ablation_{slug}_{suffix}"
    used.add(candidate)
    return candidate


def _parse_calibration_spec(
    variant: Mapping[str, Any],
) -> Tuple[Optional[str], float, Any]:
    raw = variant.get("calibrate")
    if raw is None or raw is False:
        return None, float(variant.get("ridge_alpha", 1.0)), variant.get("calibration_data")
    if isinstance(raw, str):
        method = raw.strip()
        alpha = float(variant.get("ridge_alpha", 1.0))
        data = variant.get("calibration_data")
    elif isinstance(raw, Mapping):
        method = str(raw.get("method", "ridge")).strip()
        alpha = float(raw.get("ridge_alpha", variant.get("ridge_alpha", 1.0)))
        data = raw.get("data", variant.get("calibration_data"))
    else:
        raise ValueError(
            f"Variant {variant.get('name')!r}: 'calibrate' must be 'ridge', 'prototype', "
            f"a mapping, or null; got {raw!r}"
        )
    if method not in _VALID_CALIBRATION_METHODS:
        raise ValueError(
            f"Variant {variant.get('name')!r}: invalid calibrate method {method!r}; "
            f"must be one of {', '.join(_VALID_CALIBRATION_METHODS)}"
        )
    if variant.get("moe_method") == "bts":
        raise ValueError(
            f"Variant {variant.get('name')!r}: calibration is not supported for moe_method='bts'"
        )
    return method, alpha, data


def _is_checkpoint_built(model_dir: str) -> bool:
    if not os.path.isdir(model_dir):
        return False
    if not os.path.isfile(os.path.join(model_dir, "config.json")):
        return False
    return os.path.isfile(os.path.join(model_dir, "model.safetensors")) or os.path.isfile(
        os.path.join(model_dir, "model.safetensors.index.json")
    )


def _checkpoint_router_init(model_dir: str) -> Optional[str]:
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return None
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            return json.load(f).get("router_init")
    except Exception:
        return None


def _aggregate_routing_traces(
    traces: Sequence[RoutingTrace],
    dead_threshold: float = 0.01,
) -> Dict[str, Any]:
    """
    Aggregate routing health across multiple prompts by concatenating per-layer routing
    weights over all tokens (corpus-level entropy, load imbalance CV, and dead experts).
    """
    if not traces:
        return {
            "mean_entropy": 0.0,
            "load_imbalance_cv": 0.0,
            "dead_experts": [],
            "expert_load": {},
            "expert_share": {},
            "num_tokens": 0,
            "num_layers": 0,
        }
    first = traces[0]
    all_tokens: List[str] = []
    for tr in traces:
        all_tokens.extend(tr.tokens)

    layer_names = list(first.layers.keys())
    combined_layers: Dict[str, torch.Tensor] = {}
    for layer_name in layer_names:
        tensors = [tr.layers[layer_name] for tr in traces if layer_name in tr.layers]
        if tensors:
            combined_layers[layer_name] = torch.cat(tensors, dim=0)

    agg_trace = RoutingTrace(
        tokens=all_tokens,
        experts=list(first.experts),
        layers=combined_layers,
        method=first.method,
    )
    return agg_trace.summary(dead_threshold=dead_threshold)


def _profile_variant(
    model_dir: str,
    prompts: Sequence[str],
    *,
    device: str,
    dtype: torch.dtype,
    dead_threshold: float = 0.01,
    max_length: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Load a variant checkpoint in eval mode, trace routing health across `prompts`, and
    measure hook-free forward latency (`ms_per_token`, `tokens_per_sec`). Always frees
    the model and device cache before returning.
    """
    model = None
    tokenizer = None
    try:
        model, tokenizer = load_model(model_dir, device=device, dtype=dtype)
        model.eval()

        text_cfg = (
            model.config.get_text_config()
            if hasattr(model.config, "get_text_config")
            else model.config
        )
        max_pos = getattr(text_cfg, "max_position_embeddings", None) or getattr(
            text_cfg, "n_positions", None
        )
        effective_max_len: Optional[int] = max_length
        if max_pos is not None:
            effective_max_len = (
                min(int(max_length), int(max_pos)) if max_length is not None else int(max_pos)
            )

        # 1. Routing health across prompts
        traces: List[RoutingTrace] = []
        with torch.no_grad():
            for prompt in prompts:
                traces.append(
                    trace_routing(
                        model,
                        tokenizer,
                        prompt,
                        max_length=effective_max_len,
                    )
                )
        routing_summary = _aggregate_routing_traces(traces, dead_threshold=dead_threshold)

        # 2. Hook-free forward latency profiling over all prompts
        model_device = next(model.parameters()).device
        encoded_batch: List[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []
        for prompt in prompts:
            enc_kwargs: Dict[str, Any] = {"return_tensors": "pt"}
            if effective_max_len is not None:
                enc_kwargs["truncation"] = True
                enc_kwargs["max_length"] = effective_max_len
            encoded = tokenizer(prompt, **enc_kwargs)
            input_ids = encoded["input_ids"].to(model_device)
            if input_ids.numel() == 0:
                continue
            attn_mask = encoded.get("attention_mask")
            if attn_mask is not None:
                attn_mask = attn_mask.to(model_device)
            encoded_batch.append((input_ids, attn_mask))

        total_tokens = 0
        latency_ms = 0.0
        ms_per_token = 0.0
        tokens_per_sec = 0.0
        if encoded_batch:
            with torch.no_grad():
                # Warmup pass so one-time kernel/cache setup does not bias timings
                warm_ids, warm_mask = encoded_batch[0]
                model(input_ids=warm_ids, attention_mask=warm_mask, use_cache=False)
                _sync_device(device)

                t0 = time.perf_counter()
                for input_ids, attn_mask in encoded_batch:
                    model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                    total_tokens += int(input_ids.numel())
                _sync_device(device)
                elapsed_s = max(time.perf_counter() - t0, 1e-9)

            latency_ms = elapsed_s * 1000.0
            ms_per_token = latency_ms / max(total_tokens, 1)
            tokens_per_sec = total_tokens / elapsed_s

        return {
            "mean_entropy": round(float(routing_summary["mean_entropy"]), 6),
            "load_imbalance_cv": round(float(routing_summary["load_imbalance_cv"]), 6),
            "dead_experts": list(routing_summary["dead_experts"]),
            "num_dead_experts": len(routing_summary["dead_experts"]),
            "expert_load": {
                k: round(float(v), 6) for k, v in routing_summary.get("expert_load", {}).items()
            },
            "expert_share": {
                k: round(float(v), 6) for k, v in routing_summary.get("expert_share", {}).items()
            },
            "num_prompts": len(prompts),
            "num_tokens_profiled": int(total_tokens),
            "latency_ms": round(float(latency_ms), 3),
            "ms_per_token": round(float(ms_per_token), 4),
            "tokens_per_sec": round(float(tokens_per_sec), 2),
        }
    finally:
        del model
        del tokenizer
        _clear_memory()


def format_ablation_markdown(
    variants: Sequence[Mapping[str, Any]],
    *,
    num_prompts: int = 0,
    device: Optional[str] = None,
    dtype: Optional[str] = None,
) -> str:
    """Format ablation results as a publication-ready Markdown comparison table."""
    header = [
        "Variant",
        "Method",
        "Config",
        "Params (Active)",
        "Disk",
        "Export",
        "Entropy",
        "Imbalance CV",
        "Dead Experts",
        "ms/tok",
        "tok/s",
    ]
    lines = [
        "# MixtureKit Ablation Study",
        "",
        "| " + " | ".join(header) + " |",
        "|" + " --- |" * len(header),
    ]

    for item in variants:
        cfg_parts: List[str] = []
        if item.get("shared_weights"):
            cfg_parts.append(str(item["shared_weights"]))
        elif item.get("split_strategy"):
            num_splits = item.get("num_splits") or item.get("num_experts")
            top_k = item.get("num_experts_per_tok")
            if num_splits and top_k:
                cfg_parts.append(f"{item['split_strategy']} ({num_splits}x{top_k})")
            else:
                cfg_parts.append(str(item["split_strategy"]))
        if item.get("calibrate"):
            cfg_parts.append(f"cal:{item['calibrate']}")
        elif item.get("router_init"):
            cfg_parts.append(str(item["router_init"]))
        cfg_label = " / ".join(cfg_parts) if cfg_parts else "–"

        total_p = _human_params(int(item["total_parameters"]))
        active_p = _human_params(int(item["active_parameters"]))
        active_pct = float(item["active_percent"])
        params_cell = f"{total_p} ({active_p}, {active_pct:.1f}%)"

        disk_cell = _human_bytes(int(item["disk_bytes"]))
        export_cell = str(item.get("export_target") or "none")
        entropy_cell = f"{float(item['mean_entropy']):.3f}"
        cv_cell = f"{float(item['load_imbalance_cv']):.3f}"
        dead = item.get("dead_experts") or []
        dead_cell = "0" if not dead else f"{len(dead)} ({', '.join(str(d) for d in dead)})"
        ms_cell = f"{float(item['ms_per_token']):.2f}"
        tps_cell = f"{float(item['tokens_per_sec']):.1f}"

        row = [
            _md_cell(item["name"]),
            _md_cell(item["moe_method"]),
            _md_cell(cfg_label),
            _md_cell(params_cell),
            _md_cell(disk_cell),
            _md_cell(export_cell),
            entropy_cell,
            cv_cell,
            _md_cell(dead_cell),
            ms_cell,
            tps_cell,
        ]
        lines.append("| " + " | ".join(row) + " |")

    meta_parts: List[str] = []
    if num_prompts:
        meta_parts.append(f"{num_prompts} prompt{'s' if num_prompts != 1 else ''}")
    if device:
        meta_parts.append(f"device: {_md_cell(device)}")
    if dtype:
        meta_parts.append(f"dtype: {_md_cell(dtype)}")
    footer_prefix = f"Profiled across {', '.join(meta_parts)}. " if meta_parts else ""
    lines.append("")
    lines.append(
        f"*{footer_prefix}Higher Entropy (0–1) and lower Imbalance CV indicate healthier routing.*"
    )
    lines.append("")
    return "\n".join(lines)


def _format_ablation_csv(variants: Sequence[Mapping[str, Any]]) -> str:
    columns = [
        "name",
        "moe_method",
        "shared_weights",
        "router_init",
        "calibrate",
        "total_parameters",
        "active_parameters",
        "active_percent",
        "disk_bytes",
        "export_target",
        "mean_entropy",
        "load_imbalance_cv",
        "dead_experts",
        "ms_per_token",
        "tokens_per_sec",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns)
    writer.writeheader()
    for item in variants:
        dead = item.get("dead_experts") or []
        writer.writerow(
            {
                "name": item["name"],
                "moe_method": item["moe_method"],
                "shared_weights": item.get("shared_weights") or "",
                "router_init": item.get("router_init") or "",
                "calibrate": item.get("calibrate") or "",
                "total_parameters": item["total_parameters"],
                "active_parameters": item["active_parameters"],
                "active_percent": item["active_percent"],
                "disk_bytes": item["disk_bytes"],
                "export_target": item.get("export_target") or "none",
                "mean_entropy": item["mean_entropy"],
                "load_imbalance_cv": item["load_imbalance_cv"],
                "dead_experts": ";".join(str(e) for e in dead),
                "ms_per_token": item["ms_per_token"],
                "tokens_per_sec": item["tokens_per_sec"],
            }
        )
    return buf.getvalue()


def run_ablation(
    config_or_path: Union[str, os.PathLike[str], Mapping[str, Any]],
    *,
    output_dir: Optional[str] = None,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run an automated multi-variant MoE ablation study.

    Builds each configured variant (defaulting to Traditional MoE, BTX, and BTS if
    ``variants`` is omitted), optionally calibrates routers (``ridge`` or ``prototype``),
    inspects checkpoint size and parameter activity, profiles routing health and forward
    latency over ``prompts``, and writes ``ablation.json``, ``ablation.csv``, and
    ``ablation.md`` to ``output_dir``.

    Parameters
    ----------
    config_or_path: str, os.PathLike, or dict
        Path to a YAML ablation config or a config dictionary.
    output_dir: str, optional
        Output directory for built variant checkpoints (``<output_dir>/models/<name>``)
        and report files. Overrides ``config["output_dir"]`` (defaults to ``"ablation_results"``).
    device: str, optional
        Device for calibration, routing tracing, and latency profiling (``"cuda"``,
        ``"mps"``, or ``"cpu"``). Defaults to ``config["device"]`` or ``default_device()``.

    Returns
    -------
    dict
        ``{"output_dir", "variants", "markdown", "json_path", "csv_path", "md_path"}``.
    """
    config = _load_ablation_config(config_or_path)
    top_base_model = config.get("base_model")
    if top_base_model is not None and not _non_empty_str(top_base_model):
        raise ValueError(f"config['base_model'] must be a non-empty string, got {top_base_model!r}")

    raw_variants = config.get("variants")
    raw_experts = config.get("experts")
    if raw_experts is not None:
        experts = _validate_experts(raw_experts, base_model=top_base_model)
    elif raw_variants is not None:
        experts = []
    else:
        experts = _validate_experts(raw_experts, base_model=top_base_model)

    prompts = _resolve_prompts(config, experts)

    explicit_dtype = config.get("dtype") is not None
    dtype_name, build_dtype = _resolve_dtype_name_and_torch(config.get("dtype"))

    resolved_output_dir = os.fspath(
        output_dir if output_dir is not None else (config.get("output_dir") or "ablation_results")
    )
    resolved_device = device or config.get("device") or default_device()
    global_force = bool(config.get("force", False))
    global_streaming = config.get("streaming")
    default_dead_threshold = _validate_dead_threshold(config.get("dead_threshold", 0.01))
    default_eval_max_len = config.get("eval_max_length")
    if default_eval_max_len is not None:
        default_eval_max_len = _validate_positive_int(default_eval_max_len, "eval_max_length")

    # Inspect expert 0's skeleton lazily (zero weight reads) to resolve BTX projection names
    proj_source = (
        _expert_source_model_id(experts[0], top_base_model)
        if experts
        else (top_base_model if _non_empty_str(top_base_model) else None)
    )
    expert_projs = _inspect_expert_projections(proj_source) if proj_source else []
    default_btx_layers = _default_btx_router_layers(expert_projs)

    if raw_variants is None:
        variants_cfg = default_variants(len(experts), btx_router_layers=default_btx_layers)
    else:
        if not isinstance(raw_variants, (list, tuple)) or not raw_variants:
            raise ValueError("config['variants'] must be a non-empty list of variant mappings")
        variants_cfg = [copy.deepcopy(dict(v)) for v in raw_variants if isinstance(v, Mapping)]
        if len(variants_cfg) != len(raw_variants):
            raise ValueError("Every entry in config['variants'] must be a mapping")

    # Upfront validation of all variants before doing heavy builds
    seen_names: set[str] = set()
    used_model_types: set[str] = set()
    prepared_variants: List[Dict[str, Any]] = []
    for idx, variant in enumerate(variants_cfg):
        name = _validate_variant_name(variant.get("name"), idx)
        if name in seen_names:
            raise ValueError(f"Duplicate variant name {name!r}")
        seen_names.add(name)

        is_upcycle = _is_upcycle_variant(variant)
        v_dtype_explicit = variant.get("dtype") is not None or explicit_dtype
        v_dtype_name, v_build_dtype = _resolve_dtype_name_and_torch(
            variant.get("dtype", dtype_name)
        )
        cal_method, cal_alpha, cal_data = _parse_calibration_spec(variant)
        cal_max_length = _validate_positive_int(
            variant.get("max_length", 512), f"variants[{idx}]['max_length']"
        )
        raw_eval_max_len = variant.get("eval_max_length", default_eval_max_len)
        eval_max_length = (
            _validate_positive_int(raw_eval_max_len, f"variants[{idx}]['eval_max_length']")
            if raw_eval_max_len is not None
            else None
        )
        v_dead_threshold = _validate_dead_threshold(
            variant.get("dead_threshold", default_dead_threshold),
            f"variants[{idx}]['dead_threshold']",
        )
        model_type = _make_model_type(name, variant.get("model_type"), used_model_types)

        if is_upcycle:
            raw_method = variant.get("moe_method")
            if raw_method not in (None, "upcycle", "traditional"):
                raise ValueError(
                    f"variants[{idx}] ({name!r}): upcycle variant cannot use moe_method={raw_method!r}; "
                    "omit moe_method or set moe_method='upcycle'"
                )
            src_model_id = (
                variant.get("model_id")
                or config.get("model_id")
                or top_base_model
                or (_expert_source_model_id(experts[0], top_base_model) if experts else None)
            )
            if not _non_empty_str(src_model_id):
                raise ValueError(
                    f"variants[{idx}] ({name!r}): upcycle variant requires a non-empty string 'model_id'"
                )
            upcycle_kwargs: Dict[str, Any] = {}
            for key in _UPCYCLE_PASS_THROUGH_KEYS:
                if key in variant and variant[key] is not None:
                    upcycle_kwargs[key] = copy.deepcopy(variant[key])
            if (
                "shared_expert_splits" not in upcycle_kwargs
                and isinstance(variant.get("shared_expert"), bool)
            ):
                upcycle_kwargs["shared_expert_splits"] = 1 if variant["shared_expert"] else 0
            if "num_splits" in upcycle_kwargs and "num_experts_per_tok" not in upcycle_kwargs:
                raw_splits = upcycle_kwargs["num_splits"]
                if isinstance(raw_splits, int) and not isinstance(raw_splits, bool) and raw_splits >= 1:
                    upcycle_kwargs["num_experts_per_tok"] = min(2, raw_splits)

            prepared_variants.append(
                {
                    "name": name,
                    "moe_method": "upcycle",
                    "is_upcycle": True,
                    "model_type": model_type,
                    "upcycle_model_id": str(src_model_id).strip(),
                    "upcycle_kwargs": upcycle_kwargs,
                    "build_cfg": {},
                    "experts": [],
                    "dtype_name": v_dtype_name,
                    "build_dtype": v_build_dtype,
                    "explicit_dtype": v_dtype_explicit,
                    "streaming": variant.get("streaming", global_streaming),
                    "force": bool(variant.get("force", global_force)),
                    "calibrate_method": cal_method,
                    "ridge_alpha": cal_alpha,
                    "calibration_data": cal_data,
                    "cal_max_length": cal_max_length,
                    "eval_max_length": eval_max_length,
                    "dead_threshold": v_dead_threshold,
                }
            )
            continue

        moe_method = variant.get("moe_method")
        if moe_method not in _VALID_METHODS:
            raise ValueError(
                f"variants[{idx}] ({name!r}): invalid moe_method {moe_method!r}; "
                f"must be one of {', '.join(_VALID_METHODS)}, upcycle"
            )

        v_base_model = variant.get("base_model", top_base_model)
        if v_base_model is not None and not _non_empty_str(v_base_model):
            raise ValueError(
                f"variants[{idx}] ({name!r}): base_model must be a non-empty string, got {v_base_model!r}"
            )
        if "experts" in variant:
            v_experts = _validate_experts(variant["experts"], base_model=v_base_model)
        else:
            if not experts:
                raise ValueError(
                    f"variants[{idx}] ({name!r}): non-upcycle variant requires 'experts' "
                    "(either at top level or on the variant)"
                )
            v_experts = copy.deepcopy(experts)

        build_cfg: Dict[str, Any] = {
            "moe_method": moe_method,
            "model_type": model_type,
            "experts": v_experts,
        }
        if v_base_model is not None:
            build_cfg["base_model"] = str(v_base_model).strip()
        for key, value in variant.items():
            if key in _ABLATION_ONLY_VARIANT_KEYS or key in ("experts", "model_type", "moe_method"):
                continue
            build_cfg[key] = copy.deepcopy(value)

        if moe_method in ("traditional", "btx"):
            build_cfg.setdefault("num_experts_per_tok", min(2, len(v_experts)))
        if moe_method == "btx":
            v_projs = expert_projs
            if not v_projs:
                v_proj_src = _expert_source_model_id(v_experts[0], v_base_model)
                v_projs = _inspect_expert_projections(v_proj_src) if v_proj_src else []
            v_default_btx = _default_btx_router_layers(v_projs)
            raw_rl = build_cfg.get("router_layers")
            if raw_rl is None:
                build_cfg["router_layers"] = list(v_default_btx)
            elif isinstance(raw_rl, (list, tuple)) and all(isinstance(x, str) for x in raw_rl):
                build_cfg["router_layers"] = _normalize_router_layers(raw_rl, v_projs)

        prepared_variants.append(
            {
                "name": name,
                "moe_method": moe_method,
                "is_upcycle": False,
                "model_type": model_type,
                "upcycle_model_id": None,
                "upcycle_kwargs": {},
                "build_cfg": build_cfg,
                "experts": v_experts,
                "dtype_name": v_dtype_name,
                "build_dtype": v_build_dtype,
                "explicit_dtype": v_dtype_explicit,
                "streaming": variant.get("streaming", global_streaming),
                "force": bool(variant.get("force", global_force)),
                "calibrate_method": cal_method,
                "ridge_alpha": cal_alpha,
                "calibration_data": cal_data,
                "cal_max_length": cal_max_length,
                "eval_max_length": eval_max_length,
                "dead_threshold": v_dead_threshold,
            }
        )

    models_root = os.path.join(resolved_output_dir, "models")
    os.makedirs(models_root, exist_ok=True)

    variant_results: List[Dict[str, Any]] = []
    for spec in prepared_variants:
        name = spec["name"]
        variant_dir = os.path.join(models_root, name)
        already_built = _is_checkpoint_built(variant_dir)
        reused_checkpoint = already_built and not spec["force"]

        # 1. Build or upcycle variant checkpoint (skipping rebuild if already present unless force=True)
        if not reused_checkpoint:
            if os.path.isdir(variant_dir):
                shutil.rmtree(variant_dir)
            if spec["is_upcycle"]:
                upcycle_dense_to_moe(
                    spec["upcycle_model_id"],
                    spec["model_type"],
                    torch_dtype=spec["build_dtype"],
                    output_dir=variant_dir,
                    **spec["upcycle_kwargs"],
                )
            else:
                build_moe(
                    spec["build_cfg"],
                    torch_dtype=spec["build_dtype"],
                    streaming=spec["streaming"],
                    output_dir=variant_dir,
                )
            _clear_memory()

        # 2. Optional closed-form router calibration
        cal_method = spec["calibrate_method"]
        cal_summary: Optional[Dict[str, Any]] = None
        if cal_method is not None:
            current_router_init = _checkpoint_router_init(variant_dir)
            already_calibrated = (
                reused_checkpoint and current_router_init == f"calibrated_{cal_method}"
            )
            if not already_calibrated:
                cal_data = spec["calibration_data"]
                if cal_data is None and any(
                    isinstance(e.get("positive_prompts"), (list, tuple)) and e.get("positive_prompts")
                    for e in spec["experts"]
                ):
                    cal_data = {"experts": spec["experts"]}
                cal_exec_dtype = _eval_dtype_for_device(
                    spec["build_dtype"], resolved_device, spec["explicit_dtype"]
                )
                cal_summary = calibrate_routers(
                    variant_dir,
                    data=cal_data,
                    method=cal_method,
                    ridge_alpha=spec["ridge_alpha"],
                    output_dir=None,
                    device=resolved_device,
                    max_length=spec["cal_max_length"],
                    dtype=cal_exec_dtype,
                )
                _clear_memory()

        # 3. Checkpoint metadata inspection (zero tensor reads)
        ckpt_info = inspect_checkpoint(variant_dir)

        # 4. Routing health + forward latency profiling (frees model memory on exit)
        eval_dtype = _eval_dtype_for_device(
            spec["build_dtype"], resolved_device, spec["explicit_dtype"]
        )
        profile = _profile_variant(
            variant_dir,
            prompts,
            device=resolved_device,
            dtype=eval_dtype,
            dead_threshold=spec["dead_threshold"],
            max_length=spec["eval_max_length"],
        )

        record: Dict[str, Any] = {
            "name": name,
            "moe_method": spec["moe_method"],
            "model_dir": variant_dir,
            "reused_checkpoint": reused_checkpoint,
            "dtype": spec["dtype_name"],
            "shared_weights": ckpt_info.get("shared_weights")
            or spec["build_cfg"].get("shared_weights"),
            "router_init": ckpt_info.get("router_init")
            or spec["build_cfg"].get("router_init")
            or spec["upcycle_kwargs"].get("router_init"),
            "calibrate": cal_method,
            "calibration": cal_summary,
            "num_experts": ckpt_info.get("num_experts"),
            "num_experts_per_tok": ckpt_info.get("num_experts_per_tok"),
            "total_parameters": int(ckpt_info["total_parameters"]),
            "active_parameters": int(ckpt_info["active_parameters"]),
            "active_percent": float(ckpt_info["active_percent"]),
            "disk_bytes": int(ckpt_info["disk_bytes"]),
            "export_target": ckpt_info["export_target"],
            **profile,
        }
        if spec["is_upcycle"]:
            record["split_strategy"] = spec["upcycle_kwargs"].get("split_strategy", "importance")
            record["num_splits"] = ckpt_info.get("num_experts")
        variant_results.append(record)

    # 5. Write ablation.json, ablation.csv, and ablation.md
    markdown = format_ablation_markdown(
        variant_results,
        num_prompts=len(prompts),
        device=resolved_device,
        dtype=dtype_name,
    )
    json_path = os.path.join(resolved_output_dir, "ablation.json")
    csv_path = os.path.join(resolved_output_dir, "ablation.csv")
    md_path = os.path.join(resolved_output_dir, "ablation.md")

    serialized_experts: List[Dict[str, Any]] = []
    for e in experts:
        entry_rec: Dict[str, Any] = {"expert_name": e.get("expert_name")}
        if e.get("model_id") is not None:
            entry_rec["model_id"] = e["model_id"]
        if e.get("adapter_id") is not None:
            entry_rec["adapter_id"] = e["adapter_id"]
        if e.get("base_model") is not None:
            entry_rec["base_model"] = e["base_model"]
        serialized_experts.append(entry_rec)

    payload = {
        "output_dir": resolved_output_dir,
        "device": resolved_device,
        "dtype": dtype_name,
        "prompts": list(prompts),
        "experts": serialized_experts,
        "variants": variant_results,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        f.write(_format_ablation_csv(variant_results))
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(markdown)

    return {
        "output_dir": resolved_output_dir,
        "variants": variant_results,
        "markdown": markdown,
        "json_path": json_path,
        "csv_path": csv_path,
        "md_path": md_path,
    }
