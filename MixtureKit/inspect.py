"""
Inspection and environment diagnostics for MixtureKit::

    from MixtureKit.inspect import inspect_config, inspect_checkpoint, doctor_report

    report = inspect_config("examples/configs/btx_gemma3.yaml")
    report = inspect_checkpoint("models_merge/gemmax")
    diag = doctor_report()

Config inspection uses meta-device model skeletons (zero weight downloads/reads),
and checkpoint inspection reads only config.json and safetensors headers (zero tensor reads).
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import transformers
import yaml
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING

from ._streaming import _FROM_SAFETENSORS, _instantiate_on_meta, _parse_size
from .MoeExperts import MoeExperts, _legacy_rope_fields

VALID_METHODS = ("btx", "traditional", "bts")
VALID_DTYPES = ("bfloat16", "float16", "float32")
VALID_SHARED_WEIGHTS = (
    "average",
    "base",
    "slerp",
    "multi_slerp",
    "task_arithmetic",
    "ties",
    "dare_ties",
    "della",
    "activation",
)
VALID_ROUTING_STRATEGIES = ("topk_softmax", "softmax_topk")
_EXPORT_DISPLAY_NAMES = {
    "mixtral": "Mixtral",
    "qwen3_moe": "Qwen3-MoE",
    "qwen2_moe": "Qwen2-MoE",
    "granite_moe": "Granite-MoE",
    "olmoe": "OLMoE",
}
_NATIVE_MOE_ARCHS = frozenset(
    {
        "MixtralForCausalLM",
        "Qwen2MoeForCausalLM",
        "Qwen3MoeForCausalLM",
        "GraniteMoeForCausalLM",
        "OlmoeForCausalLM",
        "OLMoEForCausalLM",
    }
)
_NATIVE_MOE_MODEL_TYPES = frozenset({"mixtral", "qwen2_moe", "qwen3_moe", "granite_moe", "olmoe"})
_VISION_MODULES = frozenset(
    {
        "vision_tower",
        "vision_model",
        "visual",
        "multi_modal_projector",
        "mm_projector",
        "vision_encoder",
        "image_encoder",
        "audio_tower",
    }
)


def _human_params(n: int) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(n)


def _human_bytes(n: int) -> str:
    gb = n / 1e9
    if gb >= 0.1:
        return f"{gb:.2f} GB"
    mb = n / 1e6
    if mb >= 0.1:
        return f"{mb:.1f} MB"
    kb = n / 1e3
    if kb >= 0.1:
        return f"{kb:.1f} KB"
    return f"{n} B"


def _parse_version_tuple(version_str: str) -> Tuple[int, ...]:
    parts: List[int] = []
    for token in version_str.split("."):
        digits = ""
        for ch in token:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits:
            parts.append(int(digits))
        else:
            break
    return tuple(parts)


def _pkg_version(name: str) -> Optional[str]:
    if importlib.util.find_spec(name) is None:
        return None
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "installed"


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


_MLP_EXPERT_WIDTH_RE = re.compile(
    r"\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)


def _has_heterogeneous_widths(sizes: Any) -> bool:
    return isinstance(sizes, (list, tuple)) and len(sizes) > 1 and len(set(sizes)) > 1


def _export_eligibility(
    moe_method: Optional[str],
    base_model_class: Optional[str],
    config_dict: Dict[str, Any],
) -> Tuple[str, Optional[str]]:
    """Determine native transformers MoE export eligibility without loading weights."""
    from .export import TARGETS

    if config_dict.get("expert_compression") == "delta_svd":
        return "none", "Delta-SVD compressed experts require MixtureKit runtime"

    if moe_method != "traditional":
        if moe_method == "btx":
            return "none", "BTX routes individual projections (only traditional MoE exports natively)"
        if moe_method == "bts":
            return "none", "BTS runs all experts in parallel with stitch layers (no native export)"
        return "none", "Not a MixtureKit traditional MoE model"

    if config_dict.get("preserve_vision"):
        return "none", "Multimodal (preserve_vision=True) checkpoints have no native text-only MoE export target"

    raw_widths = config_dict.get("expert_intermediate_sizes")
    if raw_widths is None and isinstance(config_dict.get("text_config"), dict):
        raw_widths = config_dict["text_config"].get("expert_intermediate_sizes")
    if _has_heterogeneous_widths(raw_widths):
        return "none", "heterogeneous expert widths have no native HF MoE format"

    if not base_model_class or base_model_class not in TARGETS:
        supported = ", ".join(sorted(TARGETS))
        return "none", f"Base architecture {base_model_class!r} has no native target (supported: {supported})"

    layout = TARGETS[base_model_class][2]
    friendly = _EXPORT_DISPLAY_NAMES.get(layout, TARGETS[base_model_class][1])
    if config_dict.get("mlp_bias"):
        return "none", f"{friendly} does not support mlp_bias=True"
    if config_dict.get("attention_bias") and layout == "mixtral":
        return "none", "Mixtral does not support attention_bias=True"
    if layout == "qwen3_moe" and config_dict.get("use_sliding_window"):
        return "none", "Qwen3-MoE export does not support use_sliding_window=True"
    return friendly, None


def _estimate_shards(tensor_byte_sizes: List[int], max_shard_size: str = "9GB") -> int:
    limit = _parse_size(max_shard_size)
    if not tensor_byte_sizes:
        return 0
    shards = 1
    current = 0
    for size in tensor_byte_sizes:
        if current and current + size > limit:
            shards += 1
            current = 0
        current += size
    return shards


def _resolve_multimodal_model_class(cfg: Any) -> Any:
    """Resolve the full multimodal model class (e.g. Gemma3ForConditionalGeneration) for a VLM config."""
    for arch in getattr(cfg, "architectures", None) or []:
        cls = getattr(transformers, arch, None)
        if cls is not None:
            return cls
    auto_img2txt = getattr(transformers, "AutoModelForImageTextToText", None)
    if auto_img2txt is not None:
        mapping = getattr(auto_img2txt, "_model_mapping", None)
        if mapping is not None and type(cfg) in mapping:
            return auto_img2txt
    auto_v2s = getattr(transformers, "AutoModelForVision2Seq", None)
    if auto_v2s is not None:
        mapping = getattr(auto_v2s, "_model_mapping", None)
        if mapping is not None and type(cfg) in mapping:
            return auto_v2s
    if auto_img2txt is not None:
        return auto_img2txt
    return AutoModelForCausalLM


def _is_routed_name(
    param_name: str,
    moe_method: str,
    router_layers: List[str],
    router_layers_index: List[Any],
    matched_out: set[str],
) -> bool:
    parts = param_name.split(".")
    if any(seg in _VISION_MODULES for seg in parts):
        return False
    block_ids = [int(part) for part in parts if part.isdigit()]
    if len(block_ids) != 1:
        return False
    if moe_method != "traditional":
        if router_layers_index:
            if router_layers_index[0] is None or block_ids[0] not in router_layers_index:
                return False
    if not any(part in param_name for part in ("mlp", "self_attn", "linear_attn")):
        return False
    matched = [layer for layer in router_layers if f".{layer}." in param_name]
    matched_out.update(matched)
    return bool(matched)


def inspect_config(
    config_or_path: Union[str, os.PathLike[str], Dict[str, Any]],
    dtype: Optional[str] = None,
    max_shard_size: str = "9GB",
) -> Dict[str, Any]:
    """
    Validate a MixtureKit build config and estimate parameters, disk footprint, shards,
    peak streaming RAM, and native export eligibility using meta-device skeletons only.

    Parameters
    ----------
    config_or_path: str, os.PathLike, or dict
        Path to a YAML build config or an already-loaded config dictionary.
    dtype: str, optional
        Override weights dtype ("bfloat16", "float16", "float32").
    max_shard_size: str, default="9GB"
        Shard size used to estimate shard count.
    """
    if isinstance(config_or_path, (str, os.PathLike)):
        path = os.fspath(config_or_path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path}: no such file")
        with open(path, encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
        if not isinstance(loaded, dict):
            raise ValueError(f"{path}: configuration must be a YAML mapping")
        config = dict(loaded)
        source = path
    elif isinstance(config_or_path, dict):
        config = dict(config_or_path)
        source = "<dict>"
    else:
        raise ValueError("config_or_path must be a YAML file path or a dict")

    missing = [key for key in ("moe_method", "model_type", "experts") if not config.get(key)]
    if missing:
        raise ValueError(f"{source}: missing {', '.join(missing)}")

    moe_method = config["moe_method"]
    if moe_method not in VALID_METHODS:
        raise ValueError(f"moe_method must be one of {', '.join(VALID_METHODS)}, got {moe_method!r}")

    model_type = config["model_type"]
    if not isinstance(model_type, str) or not model_type.strip():
        raise ValueError("model_type must be a non-empty string")
    if model_type in CONFIG_MAPPING:
        raise ValueError(
            f"model_type '{model_type}' is already a transformers model type, choose another name"
        )

    base_model = config.get("base_model")
    if base_model is not None:
        if not isinstance(base_model, str) or not base_model.strip():
            raise ValueError(f"base_model must be a non-empty string, got {base_model!r}")

    experts_cfg = config["experts"]
    if not isinstance(experts_cfg, list) or not experts_cfg:
        raise ValueError("experts must be a non-empty list")

    resolved_experts: List[Dict[str, Any]] = []
    for idx, entry in enumerate(experts_cfg):
        if not isinstance(entry, dict):
            raise ValueError(f"experts[{idx}] must be a mapping with a string 'model_id'")
        resolved_entry = dict(entry)
        if not resolved_entry.get("model_id"):
            if base_model:
                resolved_entry["model_id"] = base_model
            else:
                raise ValueError(
                    f"experts[{idx}] must be a mapping with a string 'model_id' "
                    "(or set top-level 'base_model')"
                )
        elif not isinstance(resolved_entry["model_id"], str) or not resolved_entry["model_id"].strip():
            raise ValueError(f"experts[{idx}] must be a mapping with a string 'model_id'")
        adapter_id = resolved_entry.get("adapter_id")
        if adapter_id is not None:
            if not isinstance(adapter_id, str) or not adapter_id.strip():
                raise ValueError(f"experts[{idx}]['adapter_id'] must be a non-empty string")
        resolved_experts.append(resolved_entry)

    has_lora_adapters = any(bool(e.get("adapter_id")) for e in resolved_experts)
    streaming_enabled = config.get("streaming", True)
    if streaming_enabled is None:
        streaming_enabled = True
    streaming_lora_fusion = bool(has_lora_adapters and streaming_enabled)

    num_experts = len(resolved_experts)
    raw_top_k = config.get("num_experts_per_tok")
    top_k = 2 if raw_top_k is None else raw_top_k
    if moe_method in ("btx", "traditional"):
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= num_experts):
            raise ValueError(
                f"num_experts_per_tok must be an integer between 1 and {num_experts}, got {top_k!r}"
            )

    router_top_p = config.get("router_top_p")
    if router_top_p is not None:
        if not _is_finite_number(router_top_p) or not (0.0 < float(router_top_p) <= 1.0):
            raise ValueError(f"router_top_p must be a finite number in (0.0, 1.0], got {router_top_p!r}")
        router_top_p = float(router_top_p)

    expert_capacity_factor = config.get("expert_capacity_factor")
    if expert_capacity_factor is not None:
        if not _is_finite_number(expert_capacity_factor) or float(expert_capacity_factor) <= 0.0:
            raise ValueError(
                f"expert_capacity_factor must be a positive finite number (> 0.0), got {expert_capacity_factor!r}"
            )
        expert_capacity_factor = float(expert_capacity_factor)

    router_bias_update_speed = config.get("router_bias_update_speed")
    if router_bias_update_speed is not None:
        if not _is_finite_number(router_bias_update_speed) or float(router_bias_update_speed) < 0.0:
            raise ValueError(
                "router_bias_update_speed must be a non-negative finite number, "
                f"got {router_bias_update_speed!r}"
            )
        router_bias_update_speed = float(router_bias_update_speed)

    raw_z_loss = config.get("router_z_loss_coef", 0.0)
    if raw_z_loss is None:
        raw_z_loss = 0.0
    if not _is_finite_number(raw_z_loss) or float(raw_z_loss) < 0.0:
        raise ValueError(
            f"router_z_loss_coef must be a non-negative finite number, got {raw_z_loss!r}"
        )
    router_z_loss_coef = float(raw_z_loss)

    shared_weights = config.get("shared_weights")
    if shared_weights is not None:
        if not isinstance(shared_weights, str) or shared_weights not in VALID_SHARED_WEIGHTS:
            raise ValueError(
                f"Invalid shared_weights {shared_weights!r}: must be one of {', '.join(VALID_SHARED_WEIGHTS)}"
            )
        if shared_weights == "slerp" and moe_method != "bts" and num_experts != 2:
            raise ValueError(
                f"shared_weights='slerp' requires exactly 2 experts, got {num_experts}"
            )

    from . import MoeExperts as _moe_mod

    valid_routing_strategies = tuple(
        dict.fromkeys(
            (
                *VALID_ROUTING_STRATEGIES,
                *(
                    getattr(_moe_mod, "VALID_ROUTING_STRATEGIES", None)
                    or getattr(_moe_mod, "_VALID_ROUTING_STRATEGIES", ())
                ),
            )
        )
    )
    routing_strategy = config.get("routing_strategy")
    if routing_strategy is not None:
        if not isinstance(routing_strategy, str) or routing_strategy not in valid_routing_strategies:
            raise ValueError(
                f"Invalid routing_strategy {routing_strategy!r}: must be one of {', '.join(valid_routing_strategies)}"
            )

    raw_align_vocabularies = config.get("align_vocabularies", False)
    if raw_align_vocabularies is None:
        raw_align_vocabularies = False
    if not isinstance(raw_align_vocabularies, bool):
        raise ValueError(
            f"align_vocabularies must be a boolean, got {raw_align_vocabularies!r}"
        )
    align_vocabularies = raw_align_vocabularies

    raw_preserve_vision = config.get("preserve_vision", False)
    if raw_preserve_vision is None:
        raw_preserve_vision = False
    if not isinstance(raw_preserve_vision, bool):
        raise ValueError(f"preserve_vision must be a boolean, got {raw_preserve_vision!r}")
    preserve_vision = raw_preserve_vision

    raw_batched = config.get("use_batched_experts", False)
    if raw_batched is None:
        raw_batched = False
    if not isinstance(raw_batched, bool):
        raise ValueError(f"use_batched_experts must be a boolean, got {raw_batched!r}")
    use_batched_experts = raw_batched

    resolved_dtype = dtype or config.get("dtype") or "bfloat16"
    if resolved_dtype not in VALID_DTYPES:
        raise ValueError(f"dtype must be one of {', '.join(VALID_DTYPES)}, got {resolved_dtype!r}")
    torch_dtype = getattr(torch, resolved_dtype)

    router_layers_cfg = list(dict.fromkeys(config.get("router_layers") or []))
    router_layers_index_cfg = list(config.get("router_layers_index") or [])
    effective_router_layers = ["mlp"] if moe_method == "traditional" else router_layers_cfg
    if moe_method == "btx" and not effective_router_layers:
        raise ValueError("BTX requires a non-empty router_layers list")

    # Cache AutoConfig loads by model_id so LoRA experts sharing base_model only load once
    config_cache: Dict[str, Any] = {}
    raw_configs = []
    for entry in resolved_experts:
        mid = entry["model_id"]
        if mid not in config_cache:
            config_cache[mid] = AutoConfig.from_pretrained(mid, trust_remote_code=True)
        raw_configs.append(config_cache[mid])
    multimodal = any(cfg.get_text_config() is not cfg for cfg in raw_configs)
    if multimodal and preserve_vision:
        if not all(cfg.get_text_config() is not cfg for cfg in raw_configs):
            raise ValueError(
                "preserve_vision=True requires all experts to be multimodal models"
            )
        vlm_types = {type(cfg) for cfg in raw_configs}
        if len(vlm_types) > 1:
            raise ValueError(
                "preserve_vision=True requires experts with the same multimodal architecture: "
                f"{sorted(t.__name__ for t in vlm_types)}"
            )
        model_cls: Any = _resolve_multimodal_model_class(raw_configs[0])
        effective_configs = raw_configs
    elif multimodal:
        text_types = {type(cfg.get_text_config()) for cfg in raw_configs}
        if len(text_types) > 1:
            raise ValueError(
                "The experts have different language model types: "
                f"{sorted(t.__name__ for t in text_types)}"
            )
        text_cfg_cls = next(iter(text_types))
        model_cls = MODEL_FOR_CAUSAL_LM_MAPPING.get(text_cfg_cls, AutoModelForCausalLM)
        effective_configs = [cfg.get_text_config() for cfg in raw_configs]
    else:
        model_cls = AutoModelForCausalLM
        effective_configs = raw_configs

    # Instantiate meta skeletons only (zero weights allocated or downloaded)
    expert_meta: List[Dict[str, Any]] = []
    for entry, cfg in zip(resolved_experts, effective_configs):
        model = _instantiate_on_meta(model_cls, cfg, torch_dtype)
        state = model.state_dict(keep_vars=True)
        # Identify tied parameters (same storage/tensor id in state_dict)
        seen_ids: Dict[int, str] = {}
        tied_copies: set[str] = set()
        tensors: Dict[str, Tuple[Tuple[int, ...], torch.dtype]] = {}
        for name, tensor in state.items():
            tensors[name] = (tuple(tensor.shape), tensor.dtype)
            tid = id(tensor)
            if tid in seen_ids:
                tied_copies.add(name)
            else:
                seen_ids[tid] = name
        adapter_id = entry.get("adapter_id")
        text_cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        vocab_size = getattr(model.config, "vocab_size", None)
        if vocab_size is None:
            vocab_size = getattr(text_cfg, "vocab_size", None)
        inter_size = getattr(model.config, "intermediate_size", None)
        if inter_size is None:
            inter_size = getattr(text_cfg, "intermediate_size", None)
        expert_meta.append(
            {
                "name": entry.get("expert_name") or adapter_id or entry["model_id"],
                "model_id": entry["model_id"],
                "is_local": os.path.isdir(entry["model_id"]),
                "adapter_id": adapter_id,
                "adapter_is_local": os.path.isdir(adapter_id) if adapter_id else False,
                "model_class": type(model).__name__,
                "config_dict": model.config.to_dict(),
                "text_config_dict": text_cfg.to_dict() if text_cfg is not model.config else model.config.to_dict(),
                "vocab_size": vocab_size,
                "intermediate_size": inter_size,
                "tensors": tensors,
                "tied_copies": tied_copies,
            }
        )
        del model, state

    # Validate parameter compatibility across experts
    ref_names = set(expert_meta[0]["tensors"])
    for idx, meta in enumerate(expert_meta[1:], start=1):
        names = set(meta["tensors"])
        if names != ref_names:
            only_here = sorted(names - ref_names)[:3]
            only_first = sorted(ref_names - names)[:3]
            raise ValueError(
                f"Expert {idx} ({meta['model_id']}) does not have the same parameters "
                f"as expert 0: {only_here} only in expert {idx}, "
                f"{only_first} only in expert 0. The experts must share one architecture."
            )

    if moe_method == "bts":
        vocab_sizes = {meta["vocab_size"] for meta in expert_meta}
        if len(vocab_sizes) > 1:
            raise ValueError(
                f"BTS needs experts with the same vocabulary, found vocabulary sizes {sorted(vocab_sizes)}"
            )

    cfg_inter_sizes = config.get("expert_intermediate_sizes")
    detected_inter_sizes = [m["intermediate_size"] for m in expert_meta]
    if cfg_inter_sizes is not None:
        if (
            not isinstance(cfg_inter_sizes, (list, tuple))
            or len(cfg_inter_sizes) != num_experts
            or not all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in cfg_inter_sizes)
        ):
            raise ValueError(
                f"expert_intermediate_sizes must be a list of {num_experts} positive integers, "
                f"got {cfg_inter_sizes!r}"
            )
        expert_intermediate_sizes: Optional[List[int]] = [int(x) for x in cfg_inter_sizes]
    elif all(
        isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in detected_inter_sizes
    ):
        expert_intermediate_sizes = [int(x) for x in detected_inter_sizes]
    else:
        expert_intermediate_sizes = None
    heterogeneous_widths = _has_heterogeneous_widths(expert_intermediate_sizes)
    if heterogeneous_widths and moe_method == "btx":
        raise ValueError(
            f"Experts have differing intermediate_size values ({expert_intermediate_sizes}); "
            "heterogeneous expert widths are only supported when moe_method='traditional'."
        )

    # Select reference config (largest vocab, matching MoeExperts)
    selected_idx = 0
    max_vocab = expert_meta[0]["vocab_size"] or 0
    for idx, meta in enumerate(expert_meta[1:], start=1):
        v = meta["vocab_size"] or 0
        if v > max_vocab:
            max_vocab = v
            selected_idx = idx

    ref_config_dict = expert_meta[selected_idx]["config_dict"]
    ref_text_config_dict = expert_meta[selected_idx]["text_config_dict"]
    base_model_class = expert_meta[selected_idx]["model_class"]
    n_blocks = int(
        ref_config_dict.get("n_layer")
        or ref_config_dict.get("num_hidden_layers")
        or ref_text_config_dict.get("n_layer")
        or ref_text_config_dict.get("num_hidden_layers")
        or 0
    )
    hidden_size = int(
        ref_config_dict.get("hidden_size")
        or ref_text_config_dict.get("hidden_size")
        or 0
    )

    if moe_method == "traditional" or not router_layers_index_cfg:
        resolved_layers_index = list(range(n_blocks))
    elif router_layers_index_cfg[0] is None:
        resolved_layers_index = []
    else:
        resolved_layers_index = sorted(
            i for i in set(router_layers_index_cfg) if isinstance(i, int) and 0 <= i < n_blocks
        )

    warnings_list: List[str] = []
    if multimodal and not preserve_vision:
        warnings_list.append(
            f"Multimodal experts detected: merging language model via {base_model_class} (vision tower dropped)."
        )
    elif preserve_vision and not multimodal:
        warnings_list.append(
            "preserve_vision=True was set, but the experts are text-only (no vision tower detected)."
        )

    matched_router_layers: set[str] = set()
    planned_sizes: List[int] = []
    largest_tensor_bytes = 0

    shared_params = 0
    routed_params = 0
    router_params = 0
    stitch_params = 0

    ordered_names = list(expert_meta[0]["tensors"].keys())
    ref_tied = expert_meta[0]["tied_copies"]

    if moe_method == "bts":
        stitch_freq = config.get("stitch_freq", 5)
        stitch_layers = list(config.get("stitch_layers_index") or []) or [
            i for i in range(n_blocks) if stitch_freq and i % stitch_freq == 0 and i != 0
        ]
        invalid_stitch = [i for i in stitch_layers if not (0 <= i < n_blocks)]
        if invalid_stitch:
            raise ValueError(
                f"stitch_layers_index {invalid_stitch} is out of range, the model has {n_blocks} blocks"
            )
        if n_blocks > 0 and (n_blocks - 1) not in stitch_layers:
            stitch_layers.append(n_blocks - 1)

        for idx, meta in enumerate(expert_meta):
            for name, (shape, t_dtype) in meta["tensors"].items():
                key = name if idx == 0 else MoeExperts._bts_key(name, idx)
                if key is None:
                    continue
                numel = math.prod(shape)
                out_dtype = torch_dtype if t_dtype.is_floating_point else t_dtype
                nbytes = numel * out_dtype.itemsize
                planned_sizes.append(nbytes)
                largest_tensor_bytes = max(largest_tensor_bytes, nbytes)
                if idx == 0 and name in meta["tied_copies"]:
                    continue
                shared_params += numel

        # Stitch layers: (n_experts - 1) w_proj + n_experts w_gate of (hidden_size, hidden_size)
        if hidden_size > 0 and stitch_layers:
            per_matrix = hidden_size * hidden_size
            matrix_bytes = per_matrix * torch_dtype.itemsize
            n_matrices = len(stitch_layers) * ((num_experts - 1) + num_experts)
            stitch_params = n_matrices * per_matrix
            planned_sizes.extend([matrix_bytes] * n_matrices)
            largest_tensor_bytes = max(largest_tensor_bytes, matrix_bytes)
    else:
        routed_module_in_features: Dict[str, int] = {}
        expert_routed_params = [0] * num_experts
        for name in ordered_names:
            first_shape, first_dtype = expert_meta[0]["tensors"][name]
            out_dtype = torch_dtype if first_dtype.is_floating_point else first_dtype

            if _is_routed_name(name, moe_method, effective_router_layers, router_layers_index_cfg, matched_router_layers):
                for idx, meta in enumerate(expert_meta):
                    shape, t_dtype = meta["tensors"][name]
                    e_dtype = torch_dtype if t_dtype.is_floating_point else t_dtype
                    numel = math.prod(shape)
                    nbytes = numel * e_dtype.itemsize
                    planned_sizes.append(nbytes)
                    largest_tensor_bytes = max(largest_tensor_bytes, nbytes)
                    if name not in meta["tied_copies"]:
                        routed_params += numel
                        expert_routed_params[idx] += numel
                if moe_method == "btx" and name.endswith(".weight") and len(first_shape) >= 2:
                    module_prefix = name.rpartition(".")[0]
                    routed_module_in_features.setdefault(module_prefix, first_shape[-1])
            else:
                merged_shape = first_shape
                for idx, meta in enumerate(expert_meta[1:], start=1):
                    incoming_shape, _ = meta["tensors"][name]
                    if incoming_shape != merged_shape:
                        if incoming_shape[1:] != merged_shape[1:]:
                            raise ValueError(
                                f"Cannot average '{name}': expert {idx} has shape {incoming_shape} "
                                f"while previous experts have {merged_shape}. "
                                "Only the first dimension (vocabulary) may differ."
                            )
                        if incoming_shape[0] > merged_shape[0]:
                            merged_shape = incoming_shape
                numel = math.prod(merged_shape)
                nbytes = numel * out_dtype.itemsize
                planned_sizes.append(nbytes)
                largest_tensor_bytes = max(largest_tensor_bytes, nbytes)
                if name not in ref_tied:
                    shared_params += numel

        if moe_method == "btx":
            missing_layers = [layer for layer in router_layers_cfg if layer not in matched_router_layers]
            if len(missing_layers) == len(router_layers_cfg):
                raise ValueError(
                    f"None of the router layers {router_layers_cfg} is in the selected blocks of the "
                    "experts: check router_layers and router_layers_index"
                )
            if missing_layers:
                warnings_list.append(f"Router layers not found in experts (will be ignored): {missing_layers}")
            for in_features in routed_module_in_features.values():
                router_params += num_experts * in_features
        else:
            router_params = len(resolved_layers_index) * num_experts * hidden_size

        # Optional always-active shared expert (if configured)
        shared_expert_spec = config.get("shared_expert")
        has_shared_expert = shared_expert_spec is not None or bool(
            config.get("has_shared_expert", False)
        )
        if has_shared_expert and num_experts > 0:
            if (
                isinstance(shared_expert_spec, int)
                and not isinstance(shared_expert_spec, bool)
                and 0 <= shared_expert_spec < num_experts
            ):
                one_expert_mlp = expert_routed_params[shared_expert_spec]
            else:
                one_expert_mlp = routed_params // num_experts
            shared_params += one_expert_mlp
            planned_sizes.append(one_expert_mlp * torch_dtype.itemsize)

        if heterogeneous_widths and use_batched_experts:
            warnings_list.append(
                "use_batched_experts=True requires uniform expert widths; heterogeneous experts "
                "use per-expert sequential dispatch."
            )

        alpha = float(config.get("alpha", 0.0) or 0.0)
        if top_k == num_experts and alpha > 0:
            warnings_list.append(
                "num_experts_per_tok equals num_experts: all experts run on every token (100% active) "
                "and load-balancing loss (alpha) has zero gradient."
            )

    total_parameters = shared_params + routed_params + router_params + stitch_params
    if moe_method in ("btx", "traditional"):
        active_parameters = int(shared_params + router_params + routed_params * top_k / num_experts)
    else:
        active_parameters = total_parameters
    active_percent = round(100.0 * active_parameters / total_parameters, 2) if total_parameters else 0.0

    estimated_disk_bytes = sum(planned_sizes)
    estimated_shards = _estimate_shards(planned_sizes, max_shard_size=max_shard_size)
    peak_streaming_ram_bytes = largest_tensor_bytes * num_experts

    export_cfg = dict(ref_config_dict)
    if preserve_vision:
        export_cfg["preserve_vision"] = True
    if heterogeneous_widths and expert_intermediate_sizes is not None:
        export_cfg["expert_intermediate_sizes"] = expert_intermediate_sizes
    export_target, export_reason = _export_eligibility(moe_method, base_model_class, export_cfg)

    resolved_router_layers = (
        [layer for layer in router_layers_cfg if layer in matched_router_layers]
        if moe_method == "btx"
        else router_layers_cfg
    )

    return {
        "kind": "config",
        "source": source,
        "moe_method": moe_method,
        "model_type": model_type,
        "base_model": base_model,
        "base_model_class": base_model_class,
        "dtype": resolved_dtype,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k if moe_method != "bts" else num_experts,
        "expert_intermediate_sizes": (
            expert_intermediate_sizes
            if (heterogeneous_widths or cfg_inter_sizes is not None)
            else None
        ),
        "alpha": config.get("alpha", 0.0),
        "router_top_p": router_top_p,
        "expert_capacity_factor": expert_capacity_factor,
        "router_bias_update_speed": router_bias_update_speed,
        "router_z_loss_coef": router_z_loss_coef,
        "routing_strategy": routing_strategy,
        "align_vocabularies": align_vocabularies,
        "multimodal": multimodal,
        "preserve_vision": preserve_vision,
        "use_batched_experts": use_batched_experts,
        "router_layers": resolved_router_layers,
        "router_layers_index": resolved_layers_index,
        "shared_weights": shared_weights,
        "router_init": config.get("router_init"),
        "has_shared_expert": config.get("shared_expert") is not None or bool(config.get("has_shared_expert", False)),
        "has_lora_adapters": has_lora_adapters,
        "streaming_lora_fusion": streaming_lora_fusion,
        "experts": [
            {
                "name": m["name"],
                "model_id": m["model_id"],
                "is_local": m["is_local"],
                "vocab_size": m["vocab_size"],
                "adapter_id": m["adapter_id"],
                **(
                    {"intermediate_size": m["intermediate_size"]}
                    if heterogeneous_widths and m["intermediate_size"] is not None
                    else {}
                ),
                **(
                    {"adapter_is_local": m["adapter_is_local"]}
                    if m["adapter_id"] is not None
                    else {}
                ),
            }
            for m in expert_meta
        ],
        "total_parameters": total_parameters,
        "active_parameters": active_parameters,
        "active_percent": active_percent,
        "estimated_disk_bytes": estimated_disk_bytes,
        "estimated_disk_gb": round(estimated_disk_bytes / 1e9, 3),
        "estimated_shards": estimated_shards,
        "largest_tensor_bytes": largest_tensor_bytes,
        "estimated_peak_streaming_ram_bytes": peak_streaming_ram_bytes,
        "estimated_peak_streaming_ram_gb": round(peak_streaming_ram_bytes / 1e9, 3),
        "export_target": export_target,
        "export_reason": export_reason,
        "warnings": warnings_list,
    }


def _safetensors_files(model_dir: str) -> List[str]:
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index, encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map") or {}
        files = sorted(set(weight_map.values()))
        return [os.path.join(model_dir, name) for name in files if os.path.isfile(os.path.join(model_dir, name))]
    if not os.path.isdir(model_dir):
        return []
    return [
        os.path.join(model_dir, name)
        for name in sorted(os.listdir(model_dir))
        if name.endswith(".safetensors") and os.path.isfile(os.path.join(model_dir, name))
    ]


def inspect_checkpoint(model_dir: str) -> Dict[str, Any]:
    """
    Inspect a merged model directory from config.json and safetensors metadata headers
    only (zero tensor reads).

    Parameters
    ----------
    model_dir: str
        Path to the model directory.
    """
    if not os.path.isdir(model_dir):
        raise ValueError(f"{model_dir}: directory does not exist")
    config_file = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_file):
        if os.path.isfile(os.path.join(model_dir, "adapter_config.json")):
            raise ValueError(
                f"{model_dir} holds LoRA adapters: merge them first, e.g. "
                "PeftModel.from_pretrained(model, dir).merge_and_unload().save_pretrained(out)"
            )
        raise ValueError(f"{model_dir} is not a model directory (no config.json)")

    with open(config_file, encoding="utf-8") as f:
        config = json.load(f)

    build_file = os.path.join(model_dir, "mixturekit_config.json")
    build: Optional[Dict[str, Any]] = None
    if os.path.isfile(build_file):
        with open(build_file, encoding="utf-8") as f:
            build = json.load(f)

    moe_method = config.get("moe_method")
    if moe_method is None and config.get("router_layers") and config.get("num_experts"):
        moe_method = "btx"

    model_type = config.get("model_type")
    base_model_class = config.get("base_model_class")
    architectures = config.get("architectures") or []

    expert_compression = config.get("expert_compression")
    if expert_compression is None and isinstance(config.get("text_config"), dict):
        expert_compression = config["text_config"].get("expert_compression")
    raw_compression_rank = config.get("expert_compression_rank")
    if raw_compression_rank is None and isinstance(config.get("text_config"), dict):
        raw_compression_rank = config["text_config"].get("expert_compression_rank")
    expert_compression_rank: Optional[int] = (
        int(raw_compression_rank)
        if isinstance(raw_compression_rank, int) and not isinstance(raw_compression_rank, bool)
        else None
    )
    is_delta_svd = expert_compression == "delta_svd"

    routing_strategy = config.get("routing_strategy")
    if routing_strategy is None and isinstance(config.get("text_config"), dict):
        routing_strategy = config["text_config"].get("routing_strategy")
    if routing_strategy is None and build:
        routing_strategy = build.get("routing_strategy")

    align_vocabularies = bool(
        config.get("align_vocabularies")
        if "align_vocabularies" in config
        else (build or {}).get("align_vocabularies", False)
    )

    # Read safetensors headers only (zero tensor data loaded)
    weight_files = _safetensors_files(model_dir)
    disk_bytes = sum(os.path.getsize(path) for path in weight_files)
    dtypes_seen: Dict[str, int] = {}
    tensor_count = 0
    stored_parameters = 0
    routed_parameters = 0
    router_count = 0
    stitch_count = 0
    has_vision_weights = False
    inferred_widths: Dict[int, int] = {}

    for path in weight_files:
        with safe_open(path, framework="pt") as handle:
            for key in handle.keys():
                info = handle.get_slice(key)
                shape = info.get_shape()
                code = info.get_dtype()
                t_dtype = _FROM_SAFETENSORS.get(code)
                dtype_label = str(t_dtype).replace("torch.", "") if t_dtype is not None else code
                numel = math.prod(shape) if shape else 1
                tensor_count += 1
                stored_parameters += numel
                dtypes_seen[dtype_label] = dtypes_seen.get(dtype_label, 0) + numel
                if (
                    ".experts." in key
                    or ".expert_deltas." in key
                    or ".deltas." in key
                    or (
                        is_delta_svd
                        and (
                            ".delta_u" in key
                            or ".delta_v" in key
                            or ".lora_a" in key.lower()
                            or ".lora_b" in key.lower()
                        )
                    )
                    or ".block_sparse_moe.input_linear" in key
                    or ".block_sparse_moe.output_linear" in key
                ):
                    routed_parameters += numel
                    width_match = _MLP_EXPERT_WIDTH_RE.search(key)
                    if width_match and len(shape) == 2:
                        e_idx = int(width_match.group(1))
                        proj = width_match.group(2)
                        if e_idx not in inferred_widths:
                            inferred_widths[e_idx] = int(shape[1] if proj == "down_proj" else shape[0])
                if key.endswith(".gate.weight") or key.endswith(".router.layer.weight"):
                    router_count += 1
                if ".stitches." in key:
                    stitch_count += 1
                if not has_vision_weights and any(seg in _VISION_MODULES for seg in key.split(".")):
                    has_vision_weights = True

    primary_dtype = (
        str(config.get("dtype") or config.get("torch_dtype") or "").replace("torch.", "")
        or (max(dtypes_seen, key=dtypes_seen.__getitem__) if dtypes_seen else "unknown")
    )

    base_model = config.get("base_model") or (build or {}).get("base_model")
    model_ids = config.get("expert_model_ids") or [
        e.get("model_id") or base_model for e in (build or {}).get("experts", [])
    ]
    adapter_ids = config.get("expert_adapter_ids")
    if adapter_ids is None and build:
        build_adapters = [
            e.get("adapter_id") if isinstance(e, dict) else None
            for e in build.get("experts", [])
        ]
        if any(build_adapters):
            adapter_ids = build_adapters
    adapter_ids = list(adapter_ids or [])
    has_lora_adapters = any(bool(a) for a in adapter_ids)
    num_experts = (
        config.get("num_experts")
        or config.get("num_local_experts")
        or config.get("n_routed_experts")
        or len(model_ids)
    )
    expert_names = list(config.get("expert_names") or [])
    if not expert_names:
        if model_ids:
            expert_names = list(model_ids)
        elif num_experts:
            expert_names = [f"expert {i}" for i in range(int(num_experts))]
    top_k = config.get("num_experts_per_tok")

    shared_parameters = stored_parameters - routed_parameters
    total_parameters = stored_parameters
    if moe_method == "bts":
        active_parameters = total_parameters
    elif moe_method in ("btx", "traditional") and num_experts and top_k:
        active_parameters = int(shared_parameters + routed_parameters * top_k / num_experts)
    elif moe_method is None and num_experts and top_k and routed_parameters > 0:
        # Native exported MoE checkpoint (e.g. Mixtral, Qwen3-MoE, Qwen2-MoE)
        active_parameters = int(shared_parameters + routed_parameters * top_k / num_experts)
    else:
        active_parameters = total_parameters
    active_percent = round(100.0 * active_parameters / total_parameters, 2) if total_parameters else 0.0

    # Transformers 4/5 portability checks
    legacy_rope_missing = _legacy_rope_fields(config)
    legacy_rope_portable = (
        True
        if "rope_parameters" not in config
        else (bool(config.get("mixturekit_legacy_rope")) or not legacy_rope_missing)
    )

    tokenizer_portable = True
    tok_cfg_path = os.path.join(model_dir, "tokenizer_config.json")
    if os.path.isfile(tok_cfg_path):
        with open(tok_cfg_path, encoding="utf-8") as f:
            tok_cfg = json.load(f)
        if isinstance(tok_cfg.get("extra_special_tokens"), list):
            tokenizer_portable = False

    is_mixturekit = moe_method in VALID_METHODS
    is_native_moe = (not is_mixturekit) and (
        bool(set(architectures) & _NATIVE_MOE_ARCHS)
        or (model_type in _NATIVE_MOE_MODEL_TYPES)
        or (moe_method is None and bool(num_experts) and bool(top_k) and routed_parameters > 0)
    )
    preserve_vision = bool(
        config.get("preserve_vision")
        if "preserve_vision" in config
        else (build or {}).get("preserve_vision", False)
    )
    multimodal = bool(preserve_vision or "vision_config" in config or has_vision_weights)
    use_batched_experts = bool(
        config.get("use_batched_experts")
        if "use_batched_experts" in config
        else (build or {}).get("use_batched_experts", False)
    )
    modeling_files_present = (
        os.path.isfile(os.path.join(model_dir, f"modeling_{model_type}.py"))
        and os.path.isfile(os.path.join(model_dir, f"configuration_{model_type}.py"))
        if (is_mixturekit and model_type)
        else False
    )
    needs_upgrade = is_mixturekit and not bool(base_model_class)

    raw_expert_widths = config.get("expert_intermediate_sizes")
    if raw_expert_widths is None and isinstance(config.get("text_config"), dict):
        raw_expert_widths = config["text_config"].get("expert_intermediate_sizes")
    if raw_expert_widths is None and build:
        raw_expert_widths = build.get("expert_intermediate_sizes")
    expert_intermediate_sizes: Optional[List[int]] = (
        [int(x) for x in raw_expert_widths]
        if isinstance(raw_expert_widths, (list, tuple))
        and len(raw_expert_widths) > 0
        and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in raw_expert_widths)
        else None
    )
    if (
        expert_intermediate_sizes is None
        and moe_method == "traditional"
        and num_experts
        and len(inferred_widths) == int(num_experts)
        and all(i in inferred_widths for i in range(int(num_experts)))
    ):
        candidate_widths = [inferred_widths[i] for i in range(int(num_experts))]
        if _has_heterogeneous_widths(candidate_widths):
            expert_intermediate_sizes = candidate_widths
    heterogeneous_widths = _has_heterogeneous_widths(expert_intermediate_sizes)

    export_cfg = dict(config)
    if preserve_vision:
        export_cfg["preserve_vision"] = True
    if expert_intermediate_sizes is not None:
        export_cfg["expert_intermediate_sizes"] = expert_intermediate_sizes
    if expert_compression is not None:
        export_cfg["expert_compression"] = expert_compression
    export_target, export_reason = _export_eligibility(moe_method, base_model_class, export_cfg)

    warnings_list: List[str] = []
    if needs_upgrade:
        warnings_list.append(
            "Pre-1.1 checkpoint layout detected (no base_model_class). Run `mixturekit upgrade` for transformers 4/5 support."
        )
    if not legacy_rope_portable:
        warnings_list.append("Missing legacy RoPE fields (rope_theta/rope_scaling) for transformers 4 portability.")
    if not tokenizer_portable:
        warnings_list.append("tokenizer_config.json uses transformers 5 list extra_special_tokens (not portable to transformers 4).")
    if is_mixturekit and moe_method in ("btx", "traditional") and router_count == 0:
        warnings_list.append("No router weights stored in safetensors (routers initialize randomly on load until trained).")

    return {
        "kind": "checkpoint",
        "source": model_dir,
        "is_mixturekit": is_mixturekit,
        "is_native_moe": is_native_moe,
        "moe_method": moe_method,
        "model_type": model_type,
        "architectures": architectures,
        "base_model": base_model,
        "base_model_class": base_model_class,
        "multimodal": multimodal,
        "preserve_vision": preserve_vision,
        "use_batched_experts": use_batched_experts,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "expert_intermediate_sizes": expert_intermediate_sizes,
        "alpha": config.get("alpha"),
        "router_top_p": config.get("router_top_p"),
        "expert_capacity_factor": config.get("expert_capacity_factor"),
        "router_bias_update_speed": config.get("router_bias_update_speed"),
        "router_z_loss_coef": config.get("router_z_loss_coef"),
        "routing_strategy": routing_strategy,
        "align_vocabularies": align_vocabularies,
        "expert_compression": expert_compression,
        "expert_compression_rank": expert_compression_rank,
        "router_layers": config.get("router_layers") or [],
        "router_layers_index": config.get("router_layers_index") or [],
        "has_lora_adapters": has_lora_adapters,
        "experts": [
            {
                "name": expert_names[i] if i < len(expert_names) else f"expert {i}",
                "model_id": model_ids[i] if i < len(model_ids) else None,
                **(
                    {"intermediate_size": expert_intermediate_sizes[i]}
                    if heterogeneous_widths
                    and expert_intermediate_sizes is not None
                    and i < len(expert_intermediate_sizes)
                    else {}
                ),
                **(
                    {"adapter_id": adapter_ids[i]}
                    if i < len(adapter_ids) and adapter_ids[i] is not None
                    else {}
                ),
            }
            for i in range(int(num_experts or 0))
        ],
        "dtype": primary_dtype,
        "dtypes": sorted(dtypes_seen),
        "shard_count": len(weight_files),
        "tensor_count": tensor_count,
        "disk_bytes": disk_bytes,
        "disk_gb": round(disk_bytes / 1e9, 3),
        "total_parameters": total_parameters,
        "active_parameters": active_parameters,
        "active_percent": active_percent,
        "has_stored_routers": router_count > 0,
        "router_count": router_count,
        "has_stored_stitches": stitch_count > 0,
        "stitch_count": stitch_count,
        "mixturekit_trained": bool(config.get("mixturekit_trained", False)),
        "router_init": config.get("router_init"),
        "shared_weights": config.get("shared_weights"),
        "has_shared_expert": bool(config.get("has_shared_expert", False)),
        "portability": {
            "legacy_rope": legacy_rope_portable,
            "tokenizer": tokenizer_portable,
            "modeling_files": modeling_files_present,
            "needs_upgrade": needs_upgrade,
        },
        "export_target": export_target,
        "export_reason": export_reason,
        "warnings": warnings_list,
    }


def inspect_target(target: str, dtype: Optional[str] = None) -> Dict[str, Any]:
    """Inspect either a merged model directory or a YAML build configuration file."""
    if os.path.isdir(target):
        return inspect_checkpoint(target)
    if os.path.isfile(target) and target.lower().endswith((".yaml", ".yml")):
        return inspect_config(target, dtype=dtype)
    if os.path.isfile(target):
        raise ValueError(f"{target}: expected a model directory or a .yaml build config")
    raise ValueError(f"{target}: no such file or directory")


def _hf_auth_status() -> Dict[str, Any]:
    offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes")
    if offline:
        return {"status": "offline", "user": None, "reason": "HF_HUB_OFFLINE=1"}
    try:
        from huggingface_hub import HfApi, get_token

        token = get_token()
        if not token:
            return {"status": "not_logged_in", "user": None}
        info = HfApi(token=token).whoami()
        return {"status": "authenticated", "user": info.get("name")}
    except Exception as error:
        err_text = str(error)
        if any(
            marker in err_text
            for marker in ("NameResolutionError", "MaxRetryError", "ConnectionError", "ConnectTimeout", "nodename nor servname")
        ):
            return {"status": "offline", "user": None, "reason": "network unreachable"}
        return {"status": "unavailable", "user": None, "error": type(error).__name__}


def doctor_report() -> Dict[str, Any]:
    """Return environment diagnostics for MixtureKit (offline-safe)."""
    from .routing import default_device

    try:
        mk_version = importlib.metadata.version("MixtureKit")
    except importlib.metadata.PackageNotFoundError:
        mk_version = "unknown"

    tf_version = transformers.__version__
    tf_tuple = _parse_version_tuple(tf_version)
    tf_supported = len(tf_tuple) >= 2 and (4, 52) <= tf_tuple[:2] < (6, 0)

    cuda_avail = torch.cuda.is_available()
    mps_avail = bool(getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available())
    cuda_devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda_avail else []

    extras = {
        "train": {
            "trl": _pkg_version("trl"),
            "peft": _pkg_version("peft"),
            "accelerate": _pkg_version("accelerate"),
            "datasets": _pkg_version("datasets"),
            "deepspeed": _pkg_version("deepspeed"),
        },
        "bench": {
            "lm_eval": _pkg_version("lm_eval"),
        },
        "vis": {
            "streamlit": _pkg_version("streamlit"),
            "pandas": _pkg_version("pandas"),
        },
    }

    issues: List[str] = []
    if not tf_supported:
        issues.append(
            f"transformers {tf_version} is outside the tested range (4.52.4–5.x)."
        )
    st_ver = extras["vis"]["streamlit"]
    if st_ver and st_ver != "installed":
        st_tuple = _parse_version_tuple(st_ver)
        if len(st_tuple) >= 2 and st_tuple[:2] < (1, 46):
            issues.append(
                f"streamlit {st_ver} is below 1.46 (upgrade with `pip install \"streamlit>=1.46\"`)."
            )
    trl_ver = extras["train"]["trl"]
    if trl_ver and trl_ver != "installed" and platform.system() != "Linux":
        trl_tuple = _parse_version_tuple(trl_ver)
        if len(trl_tuple) >= 2 and trl_tuple[:2] >= (1, 15):
            issues.append(
                f"trl {trl_ver} on {platform.system()} may require Linux-only Triton; consider `trl<1.15`."
            )

    return {
        "mixturekit_version": mk_version,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "system": platform.system(),
        "torch_version": torch.__version__,
        "devices": {
            "cuda": cuda_avail,
            "cuda_version": getattr(torch.version, "cuda", None),
            "cuda_devices": cuda_devices,
            "mps": mps_avail,
            "cpu": True,
            "default": default_device(),
        },
        "transformers_version": tf_version,
        "transformers_supported": tf_supported,
        "safetensors_version": _pkg_version("safetensors"),
        "extras": extras,
        "hf_hub": _hf_auth_status(),
        "issues": issues,
    }


def format_inspect_report(report: Dict[str, Any]) -> str:
    """Format an inspect_config() or inspect_checkpoint() report for terminal display."""
    lines: List[str] = []
    kind = report.get("kind")
    if kind == "config":
        lines.append(f"Build config: {report['source']} (dry-run)")
        lines.append(f"  Method:            {report['moe_method']}")
        lines.append(f"  Model type:        {report['model_type']}")
        if report.get("base_model"):
            lines.append(f"  Base model:        {report['base_model']}")
        lines.append(f"  Base architecture: {report['base_model_class']}")
        lines.append(f"  Dtype:             {report['dtype']}")
        lines.append(
            f"  Experts:           {report['num_experts']} (top-{report['num_experts_per_tok']} per token)"
            if report["moe_method"] != "bts"
            else f"  Experts:           {report['num_experts']} (hub + {report['num_experts'] - 1} parallel streams)"
        )
        for i, ex in enumerate(report["experts"]):
            loc = "local" if ex.get("is_local") else "hub"
            vocab = f", vocab={ex['vocab_size']}" if ex.get("vocab_size") else ""
            inter = f", inter={ex['intermediate_size']}" if ex.get("intermediate_size") else ""
            adapter = f", adapter={ex['adapter_id']}" if ex.get("adapter_id") else ""
            lines.append(f"    [{i}] {ex['name']} ({loc}{vocab}{inter}{adapter})")
        if _has_heterogeneous_widths(report.get("expert_intermediate_sizes")):
            lines.append(
                f"  Expert widths:     {report['expert_intermediate_sizes']} (heterogeneous)"
            )
        if report.get("has_lora_adapters"):
            fusion_mode = (
                "streaming (no peft required)"
                if report.get("streaming_lora_fusion")
                else "non-streaming"
            )
            lines.append(f"  LoRA fusion:       {fusion_mode}")
        if report.get("router_layers"):
            lines.append(f"  Router layers:     {', '.join(report['router_layers'])}")
        if report.get("router_top_p") is not None:
            lines.append(f"  Router top-p:      {report['router_top_p']}")
        if report.get("expert_capacity_factor") is not None:
            lines.append(f"  Capacity factor:   {report['expert_capacity_factor']}")
        if report.get("router_bias_update_speed"):
            lines.append(
                f"  Router bias speed: {report['router_bias_update_speed']} (aux-loss-free)"
            )
        if report.get("router_z_loss_coef"):
            lines.append(f"  Router z-loss:     {report['router_z_loss_coef']}")
        if report.get("routing_strategy"):
            lines.append(f"  Routing strategy:  {report['routing_strategy']}")
        if report.get("shared_weights"):
            lines.append(f"  Shared weights:    {report['shared_weights']}")
        if report.get("align_vocabularies"):
            lines.append("  Align vocabularies: enabled")
        if report.get("router_init"):
            lines.append(f"  Router init:       {report['router_init']}")
        if report.get("has_shared_expert"):
            lines.append("  Shared expert:     enabled")
        if report.get("preserve_vision"):
            lines.append("  Preserve vision:   yes (multimodal VLM)")
        if report.get("use_batched_experts"):
            lines.append("  Batched experts:   enabled")
        lines.append(
            f"  Parameters:        {_human_params(report['total_parameters'])} total | "
            f"{_human_params(report['active_parameters'])} active ({report['active_percent']:.1f}%)"
        )
        lines.append(
            f"  Est. checkpoint:   {_human_bytes(report['estimated_disk_bytes'])} "
            f"({report['estimated_shards']} shard{'s' if report['estimated_shards'] != 1 else ''})"
        )
        lines.append(
            f"  Est. peak RAM:     {_human_bytes(report['estimated_peak_streaming_ram_bytes'])} "
            f"(streaming, largest tensor {_human_bytes(report['largest_tensor_bytes'])} x {report['num_experts']})"
        )
        export_line = report["export_target"]
        if report.get("export_reason"):
            export_line += f" ({report['export_reason']})"
        lines.append(f"  Native export:     {export_line}")
    else:
        lines.append(f"Checkpoint: {report['source']}")
        method_label = report["moe_method"] or (
            "native MoE"
            if (report.get("is_native_moe") or report["active_parameters"] < report["total_parameters"])
            else "dense"
        )
        lines.append(f"  Method:            {method_label}")
        if report.get("model_type"):
            lines.append(f"  Model type:        {report['model_type']}")
        if report.get("base_model_class"):
            lines.append(f"  Base architecture: {report['base_model_class']}")
        elif report.get("architectures"):
            lines.append(f"  Architectures:     {', '.join(report['architectures'])}")
        if report.get("num_experts"):
            top_k = report.get("num_experts_per_tok")
            suffix = f" (top-{top_k} per token)" if top_k and report["moe_method"] != "bts" else ""
            lines.append(f"  Experts:           {report['num_experts']}{suffix}")
            for i, ex in enumerate(report.get("experts") or []):
                parts = []
                if ex.get("intermediate_size"):
                    parts.append(f"inter={ex['intermediate_size']}")
                if ex.get("adapter_id"):
                    parts.append(f"adapter={ex['adapter_id']}")
                note = f" ({', '.join(parts)})" if parts else ""
                lines.append(f"    [{i}] {ex['name']}{note}")
            if _has_heterogeneous_widths(report.get("expert_intermediate_sizes")):
                lines.append(
                    f"  Expert widths:     {report['expert_intermediate_sizes']} (heterogeneous)"
                )
        lines.append(
            f"  Parameters:        {_human_params(report['total_parameters'])} total | "
            f"{_human_params(report['active_parameters'])} active ({report['active_percent']:.1f}%)"
        )
        lines.append(
            f"  Weights on disk:   {_human_bytes(report['disk_bytes'])} "
            f"({report['shard_count']} shard{'s' if report['shard_count'] != 1 else ''}, "
            f"{report['tensor_count']} tensors, dtype={report['dtype']})"
        )
        if report.get("is_mixturekit"):
            if report["moe_method"] == "bts":
                stitch_status = f"stored ({report['stitch_count']} tensors)" if report["has_stored_stitches"] else "missing"
                lines.append(f"  Stitch layers:     {stitch_status}")
            else:
                router_status = f"stored ({report['router_count']} gates)" if report["has_stored_routers"] else "not stored (random on load)"
                lines.append(f"  Routers:           {router_status}")
            lines.append(f"  Trained:           {'yes' if report['mixturekit_trained'] else 'no'}")
            if report.get("router_top_p") is not None:
                lines.append(f"  Router top-p:      {report['router_top_p']}")
            if report.get("expert_capacity_factor") is not None:
                lines.append(f"  Capacity factor:   {report['expert_capacity_factor']}")
            if report.get("router_bias_update_speed"):
                lines.append(
                    f"  Router bias speed: {report['router_bias_update_speed']} (aux-loss-free)"
                )
            if report.get("router_z_loss_coef"):
                lines.append(f"  Router z-loss:     {report['router_z_loss_coef']}")
            if report.get("routing_strategy"):
                lines.append(f"  Routing strategy:  {report['routing_strategy']}")
            if report.get("router_init"):
                lines.append(f"  Router init:       {report['router_init']}")
            if report.get("shared_weights"):
                lines.append(f"  Shared weights:    {report['shared_weights']}")
            if report.get("align_vocabularies"):
                lines.append("  Align vocabularies: enabled")
            if report.get("expert_compression"):
                comp_label = str(report["expert_compression"])
                comp_rank = report.get("expert_compression_rank")
                if comp_rank is not None:
                    comp_label += f" (rank={comp_rank})"
                lines.append(f"  Compression:       {comp_label}")
            if report.get("has_shared_expert"):
                lines.append("  Shared expert:     enabled")
            if report.get("preserve_vision"):
                lines.append("  Preserve vision:   yes (multimodal VLM)")
            if report.get("use_batched_experts"):
                lines.append("  Batched experts:   enabled")
            port = report["portability"]
            port_ok = port["legacy_rope"] and port["tokenizer"] and not port["needs_upgrade"]
            port_details = []
            if not port["legacy_rope"]:
                port_details.append("missing legacy RoPE")
            if not port["tokenizer"]:
                port_details.append("v5 tokenizer extra_special_tokens")
            if port["needs_upgrade"]:
                port_details.append("pre-1.1 layout")
            lines.append(
                f"  TF 4/5 portable:   {'yes' if port_ok else 'no (' + ', '.join(port_details) + ')'}"
            )
            export_line = report["export_target"]
            if report.get("export_reason"):
                export_line += f" ({report['export_reason']})"
            lines.append(f"  Native export:     {export_line}")

    if report.get("warnings"):
        lines.append("  Warnings:")
        for warning in report["warnings"]:
            lines.append(f"    - {warning}")
    return "\n".join(lines)


def format_doctor_report(report: Dict[str, Any]) -> str:
    """Format a doctor_report() dictionary as a readable diagnostic table."""
    dev = report["devices"]
    device_parts = []
    if dev["cuda"]:
        names = ", ".join(dev["cuda_devices"][:2])
        cuda_info = f"CUDA {dev['cuda_version']}" if dev.get("cuda_version") else "CUDA"
        device_parts.append(f"{cuda_info} ({names})" if names else cuda_info)
    if dev["mps"]:
        device_parts.append("MPS")
    device_parts.append("CPU")

    tf_flag = "ok (tested 4.52–5.x)" if report["transformers_supported"] else "WARNING: outside 4.52–5.x"

    hf = report["hf_hub"]
    if hf["status"] == "authenticated":
        hf_str = f"authenticated as {hf['user']}"
    elif hf["status"] == "offline":
        reason = hf.get("reason") or "HF_HUB_OFFLINE=1"
        hf_str = f"offline ({reason})"
    elif hf["status"] == "not_logged_in":
        hf_str = "not logged in"
    else:
        hf_str = f"unavailable ({hf.get('error', 'error')})"

    rows = [
        ("MixtureKit", report["mixturekit_version"]),
        ("Python", f"{report['python_version']} ({report['system']})"),
        ("PyTorch", report["torch_version"]),
        ("Devices", f"{', '.join(device_parts)} [default: {dev['default']}]"),
        ("transformers", f"{report['transformers_version']} ({tf_flag})"),
        ("safetensors", report["safetensors_version"] or "not installed"),
        ("HF Hub auth", hf_str),
    ]
    for extra_name, pkgs in report["extras"].items():
        summary = ", ".join(f"{pkg}={ver or 'missing'}" for pkg, ver in pkgs.items())
        rows.append((f"Extra [{extra_name}]", summary))

    width = max(len(label) for label, _ in rows) + 2
    lines = ["MixtureKit environment diagnostics:"]
    for label, value in rows:
        lines.append(f"  {label + ':':<{width}} {value}")

    if report.get("issues"):
        lines.append("Issues:")
        for issue in report["issues"]:
            lines.append(f"  - {issue}")
    return "\n".join(lines)
