"""
Export of a traditional MoE to the native Mixture-of-Experts model of transformers:
Llama and Mistral experts give a Mixtral model, Qwen2 experts a Qwen2-MoE model,
Qwen3 experts a Qwen3-MoE model, Granite experts a Granite-MoE model, and Llama or
Qwen3 experts can explicitly target OLMoE (`target="olmoe"`). The exported model loads
without trust_remote_code and works with the tools that support these architectures
(llama.cpp and GGUF, vLLM, SGLang, MLX, ...).

    from MixtureKit.export import export_native

    export_native("models_merge/llama3moe", "llama3moe-mixtral")
"""

import gc
import json
import math
import os
import re
import shlex
import shutil
import tempfile
import warnings
from typing import Any, Dict, List, Optional, Tuple

import torch
import transformers
from safetensors import safe_open

from ._streaming import _FROM_SAFETENSORS, dtype_kwargs, write_safetensors
from .MoeExperts import (
    _add_legacy_rope_fields,
    _legacy_rope_fields,
    _make_tokenizer_config_portable,
)

# base_model_class -> (target config class, target model class, renaming of the MoE block)
TARGETS = {
    "LlamaForCausalLM": ("MixtralConfig", "MixtralForCausalLM", "mixtral"),
    "MistralForCausalLM": ("MixtralConfig", "MixtralForCausalLM", "mixtral"),
    "Qwen2ForCausalLM": ("Qwen2MoeConfig", "Qwen2MoeForCausalLM", "qwen2_moe"),
    "Qwen3ForCausalLM": ("Qwen3MoeConfig", "Qwen3MoeForCausalLM", "qwen3_moe"),
    "GraniteForCausalLM": ("GraniteMoeConfig", "GraniteMoeForCausalLM", "granite_moe"),
}

# Explicit target name -> (config class, model class, layout, compatible base classes)
_EXPLICIT_TARGETS: Dict[str, Tuple[str, str, str, frozenset[str]]] = {
    "mixtral": (
        "MixtralConfig",
        "MixtralForCausalLM",
        "mixtral",
        frozenset({"LlamaForCausalLM", "MistralForCausalLM"}),
    ),
    "qwen2_moe": (
        "Qwen2MoeConfig",
        "Qwen2MoeForCausalLM",
        "qwen2_moe",
        frozenset({"Qwen2ForCausalLM"}),
    ),
    "qwen3_moe": (
        "Qwen3MoeConfig",
        "Qwen3MoeForCausalLM",
        "qwen3_moe",
        frozenset({"Qwen3ForCausalLM"}),
    ),
    "granite_moe": (
        "GraniteMoeConfig",
        "GraniteMoeForCausalLM",
        "granite_moe",
        frozenset({"GraniteForCausalLM"}),
    ),
    "olmoe": (
        "OlmoeConfig",
        "OlmoeForCausalLM",
        "olmoe",
        frozenset({"LlamaForCausalLM", "Qwen3ForCausalLM"}),
    ),
}

_TARGET_ALIASES: Dict[str, str] = {
    "mixtral": "mixtral",
    "mixtralforcausallm": "mixtral",
    "qwen2_moe": "qwen2_moe",
    "qwen2-moe": "qwen2_moe",
    "qwen2moe": "qwen2_moe",
    "qwen2moeforcausallm": "qwen2_moe",
    "qwen3_moe": "qwen3_moe",
    "qwen3-moe": "qwen3_moe",
    "qwen3moe": "qwen3_moe",
    "qwen3moeforcausallm": "qwen3_moe",
    "granite_moe": "granite_moe",
    "granite-moe": "granite_moe",
    "granitemoe": "granite_moe",
    "granitemoeforcausallm": "granite_moe",
    "olmoe": "olmoe",
    "olmoeforcausallm": "olmoe",
}

# Mixtral checkpoints name the projections of an expert w1 (gate), w3 (up) and w2 (down)
_MIXTRAL_PROJECTIONS = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}

# Keys of a MixtureKit configuration that describe the merge, not the architecture
_MERGE_KEYS = {
    "architectures", "auto_map", "base_model_class", "moe_method", "num_experts",
    "expert_names", "expert_model_ids", "expert_is_local", "num_experts_per_tok", "alpha",
    "router_layers", "router_layers_index", "stitch_freq", "stitch_layers_index",
    "mixturekit_trained", "mixturekit_legacy_rope", "router_z_loss_coef", "router_init",
    "router_bias_update_speed", "use_router_bias", "router_top_p", "expert_capacity_factor",
    "has_shared_expert", "shared_expert", "shared_weights", "norm_topk_prob",
    "expert_intermediate_sizes",
    "upcycle_source_model_id", "upcycle_split_strategy", "upcycle_source_intermediate_size",
    "upcycle_shared_expert_splits", "_attn_implementation_autoset",
    "model_type", "transformers_version", "_name_or_path",
}
_ALWAYS_KEPT = {
    "rope_theta", "rope_scaling", "rope_parameters", "torch_dtype", "dtype", "head_dim",
    "tie_word_embeddings", "bos_token_id", "eos_token_id", "pad_token_id",
}
_COPIED_FILES = (
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model",
    "tokenizer.model.v3", "tekken.json", "sentencepiece.bpe.model", "tiktoken.model",
    "spiece.model", "vocab.json", "merges.txt", "added_tokens.json",
    "chat_template.jinja", "chat_template.json", "generation_config.json",
)

_GRANITE_EXPERT_KEY = re.compile(
    r"^(.*\.layers\.(\d+))\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)
_GRANITE_ROUTER_KEY = re.compile(r"^(.*\.layers\.(\d+))\.mlp\.gate\.weight$")
_EXPERT_KEY = _GRANITE_EXPERT_KEY
_ROUTER_KEY = _GRANITE_ROUTER_KEY

_MIXTRAL_PORTABLE_GATE_UP = re.compile(r"^(.*)\.block_sparse_moe\.experts\.\d+\.(w1|w3)\.weight$")
_MIXTRAL_PORTABLE_DOWN = re.compile(r"^(.*)\.block_sparse_moe\.experts\.\d+\.w2\.weight$")
_QWEN_PORTABLE_GATE_UP = re.compile(r"^(.*)\.mlp\.experts\.\d+\.(gate_proj|up_proj)\.weight$")
_QWEN_PORTABLE_DOWN = re.compile(r"^(.*)\.mlp\.experts\.\d+\.down_proj\.weight$")

_NATIVE_MOE_ARCHS = frozenset(
    {target[1] for target in TARGETS.values()}
    | {spec[1] for spec in _EXPLICIT_TARGETS.values()}
    | {"OLMoEForCausalLM"}
)


def _check_export_eligibility(
    config: Dict[str, Any], target: Optional[str] = None
) -> Tuple[str, str, str]:
    """Validate that a MixtureKit config can be exported to a native transformers MoE."""
    base = config.get("base_model_class")
    if config.get("moe_method") != "traditional":
        raise ValueError(
            f"Only traditional MoE models have a native transformers equivalent, not "
            f"{config.get('moe_method')!r}: BTX routes each projection on its own and BTS "
            "runs every expert"
        )
    expert_widths = config.get("expert_intermediate_sizes")
    if expert_widths is None and isinstance(config.get("text_config"), dict):
        expert_widths = config["text_config"].get("expert_intermediate_sizes")
    if isinstance(expert_widths, (list, tuple)) and len(set(expert_widths)) > 1:
        raise ValueError(
            f"Heterogeneous expert widths (expert_intermediate_sizes={list(expert_widths)}) "
            "have no native HF MoE format: Mixtral, Qwen2-MoE, Qwen3-MoE, Granite-MoE, and "
            "OLMoE require uniform expert intermediate_size."
        )
    if target is None:
        if base not in TARGETS:
            raise ValueError(
                f"No native MoE architecture for {base} experts; supported: {', '.join(TARGETS)}"
            )
        config_class_name, target_arch, layout = TARGETS[base]
    else:
        if not isinstance(target, str) or not target.strip():
            raise ValueError(
                f"Unknown export target {target!r}; supported targets: "
                f"{', '.join(_EXPLICIT_TARGETS)}"
            )
        canonical = _TARGET_ALIASES.get(target.strip().lower())
        if canonical is None:
            raise ValueError(
                f"Unknown export target {target!r}; supported targets: "
                f"{', '.join(_EXPLICIT_TARGETS)}"
            )
        config_class_name, target_arch, layout, compatible_bases = _EXPLICIT_TARGETS[canonical]
        if base not in compatible_bases:
            raise ValueError(
                f"Export target {canonical!r} ({target_arch}) is incompatible with base "
                f"architecture {base!r}; compatible base architectures for {canonical!r}: "
                f"{', '.join(sorted(compatible_bases))}"
            )
    if config.get("mlp_bias") or (config.get("attention_bias") and layout == "mixtral"):
        raise ValueError(
            f"{target_arch} has no bias in its projections: these experts cannot be exported"
        )
    if layout == "qwen3_moe" and (
        config.get("use_sliding_window")
        or "sliding_attention" in (config.get("layer_types") or [])
    ):
        # Qwen3 slides the window on some layers only, Qwen3-MoE (transformers 5) on all
        raise ValueError("Qwen3 experts with use_sliding_window cannot be exported to Qwen3-MoE")
    if layout == "olmoe":
        if config.get("use_sliding_window") or "sliding_attention" in (
            config.get("layer_types") or []
        ):
            raise ValueError(
                f"{base} experts with use_sliding_window cannot be exported to {target_arch}"
            )
        hidden_size = config.get("hidden_size")
        num_heads = config.get("num_attention_heads")
        head_dim = config.get("head_dim")
        if isinstance(hidden_size, int) and isinstance(num_heads, int) and num_heads > 0:
            if hidden_size % num_heads != 0:
                raise ValueError(
                    f"{target_arch} requires hidden_size ({hidden_size}) to be divisible by "
                    f"num_attention_heads ({num_heads})"
                )
            if head_dim is not None and head_dim * num_heads != hidden_size:
                raise ValueError(
                    f"{target_arch} requires head_dim * num_attention_heads == hidden_size "
                    f"(got head_dim={head_dim}, num_attention_heads={num_heads}, "
                    f"hidden_size={hidden_size})"
                )
    if config.get("has_shared_expert") and layout != "qwen2_moe":
        raise ValueError(
            f"{target_arch} does not support a shared expert (only Qwen2MoeForCausalLM does)"
        )
    return config_class_name, target_arch, layout


def _native_key(name: str, layout: str) -> str:
    """The name of a weight of the merged model in the native checkpoint."""
    if layout != "mixtral" or ".mlp." not in name:
        return name  # Qwen2-MoE, Qwen3-MoE, and OLMoE use MixtureKit's layout: mlp.gate, mlp.experts.N.*
    before, after = name.split(".mlp.", 1)
    parts = after.split(".")
    if len(parts) > 2 and parts[0] == "experts" and parts[2] in _MIXTRAL_PROJECTIONS:
        parts[2] = _MIXTRAL_PROJECTIONS[parts[2]]
    return f"{before}.block_sparse_moe.{'.'.join(parts)}"


def _fix_strict_hf_config_class(config_class) -> None:
    """Repairs upstream transformers strict-dataclass field typos (e.g. OlmoeConfig 5.4.0
    declaring ``tie_word_embeddings: int = False`` which fails huggingface_hub @strict)."""
    fields = getattr(config_class, "__dataclass_fields__", None)
    if not isinstance(fields, dict):
        return
    anns = getattr(config_class, "__annotations__", None)
    for name, field_obj in fields.items():
        if field_obj.type is int and isinstance(field_obj.default, bool):
            field_obj.type = bool
            if isinstance(anns, dict) and anns.get(name) is int:
                anns[name] = bool


def native_config(config: Dict[str, Any], target: Optional[str] = None):
    """
    This function returns the configuration of the native MoE model for the configuration
    (dict) of a traditional MoE merged with MixtureKit.
    """
    config_class_name, target_arch, layout = _check_export_eligibility(config, target=target)

    config_class = getattr(transformers, config_class_name, None)
    if config_class is None and layout == "olmoe":
        config_class = getattr(transformers, "OLMoEConfig", None)
    if config_class is None:
        raise ValueError(
            f"{config_class_name} is not available in transformers {transformers.__version__}"
        )

    _fix_strict_hf_config_class(config_class)
    allowed = set(config_class().to_dict()) | _ALWAYS_KEPT
    values = {k: v for k, v in config.items() if k in allowed and k not in _MERGE_KEYS}

    # Extract legacy RoPE fields (rope_theta, rope_scaling) from transformers-5 rope_parameters
    # BEFORE constructing config_class so transformers-4 does not default rope_theta to 1e6.
    for key, value in _legacy_rope_fields(config).items():
        if key in allowed and key not in values:
            values[key] = value

    # Normalize transformers-5 `dtype` <-> transformers-4 `torch_dtype`
    if "dtype" in values and "torch_dtype" not in values:
        values["torch_dtype"] = values["dtype"]

    top_k = config["num_experts_per_tok"]
    norm_topk_prob = config.get("norm_topk_prob")
    if norm_topk_prob is None:
        norm_topk_prob = top_k > 1
    norm_topk_prob = bool(norm_topk_prob)

    if layout in ("mixtral", "granite_moe") and not norm_topk_prob:
        warnings.warn(
            f"{target_arch} always renormalizes top-k routing weights (top_k=1 weights become "
            "1.0), whereas this MixtureKit model uses unnormalized routing probabilities "
            "(norm_topk_prob=False); exported outputs will differ from MixtureKit."
        )
    if layout == "olmoe":
        base = config.get("base_model_class")
        if base == "LlamaForCausalLM":
            warnings.warn(
                f"{target_arch} applies full-projection QK-norm (q_norm/k_norm), which "
                "LlamaForCausalLM does not have; unit q_norm/k_norm weights are synthesized "
                "during export, so attention outputs will differ from MixtureKit."
            )
        elif base == "Qwen3ForCausalLM" and (config.get("num_attention_heads") or 1) > 1:
            warnings.warn(
                f"{target_arch} applies full-projection QK-norm rather than Qwen3's per-head "
                "QK-norm; q_norm/k_norm weights are tiled across heads during export, so "
                "attention outputs may differ from MixtureKit."
            )
    if config.get("router_top_p") is not None:
        warnings.warn(
            f"{target_arch} does not support adaptive top-p routing "
            f"(router_top_p={config.get('router_top_p')!r}); exported model uses fixed top-k routing."
        )
    if config.get("expert_capacity_factor") is not None:
        warnings.warn(
            f"{target_arch} does not support expert capacity clipping "
            f"(expert_capacity_factor={config.get('expert_capacity_factor')!r}); "
            "exported model runs with unlimited expert capacity."
        )

    if layout == "mixtral":
        values.update(
            num_local_experts=config["num_experts"],
            sliding_window=config.get("sliding_window"),
        )
    elif layout == "granite_moe":
        values.update(num_local_experts=config["num_experts"])
    elif layout == "qwen2_moe":
        has_shared = bool(config.get("has_shared_expert", False))
        values.update(
            num_experts=config["num_experts"],
            moe_intermediate_size=config["intermediate_size"],
            shared_expert_intermediate_size=config["intermediate_size"] if has_shared else 1,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            norm_topk_prob=norm_topk_prob,
            qkv_bias=True,
        )
    elif layout == "olmoe":
        values.update(
            num_experts=config["num_experts"],
            intermediate_size=config["intermediate_size"],
            norm_topk_prob=norm_topk_prob,
        )
    else:  # qwen3_moe
        values.update(
            num_experts=config["num_experts"],
            moe_intermediate_size=config["intermediate_size"],
            decoder_sparse_step=1,
            mlp_only_layers=[],
            norm_topk_prob=norm_topk_prob,
        )

    alpha = config.get("alpha") or 0.0
    values.update(
        num_experts_per_tok=top_k,
        # The load balancing loss of MixtureKit is the one of transformers divided by top-k
        router_aux_loss_coef=alpha / top_k,
        output_router_logits=False,
        architectures=[target_arch],
    )
    return config_class.from_dict(values)


def _olmoe_qk_norm_dims(config: Dict[str, Any]) -> Tuple[int, int, int, int, int]:
    """Returns (hidden_size, num_heads, num_kv_heads, head_dim, kv_dim) for OLMoE QK-norm."""
    hidden_size = int(config["hidden_size"])
    num_heads = int(config["num_attention_heads"])
    num_kv_heads = int(config.get("num_key_value_heads") or num_heads)
    head_dim = hidden_size // num_heads
    kv_dim = head_dim * num_kv_heads
    return hidden_size, num_heads, num_kv_heads, head_dim, kv_dim


def _adapt_olmoe_qk_norm(
    name: str,
    shape: Tuple[int, ...],
    path: str,
    dims: Tuple[int, int, int, int, int],
):
    """Tiles Qwen3 per-head q_norm/k_norm weights (head_dim,) to OLMoE full-projection shapes."""
    hidden_size, num_heads, num_kv_heads, head_dim, kv_dim = dims
    if name.endswith(".self_attn.q_norm.weight") and shape == (head_dim,) and hidden_size != head_dim:
        return (
            (hidden_size,),
            lambda path=path, name=name, reps=num_heads: _read(path, name).repeat(reps),
        )
    if name.endswith(".self_attn.k_norm.weight") and shape == (head_dim,) and kv_dim != head_dim:
        return (
            (kv_dim,),
            lambda path=path, name=name, reps=num_kv_heads: _read(path, name).repeat(reps),
        )
    return shape, lambda path=path, name=name: _read(path, name)


def _append_missing_olmoe_qk_norms(
    entries: list,
    seen_keys: set,
    config: Dict[str, Any],
    layer_dtypes: Dict[str, torch.dtype],
    fallback_dtype: torch.dtype,
    dims: Tuple[int, int, int, int, int],
) -> None:
    """Synthesizes unit q_norm/k_norm weights when exporting Llama experts to OLMoE."""
    hidden_size, _, _, _, kv_dim = dims
    for i in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{i}"
        dtype = layer_dtypes.get(prefix, fallback_dtype)
        for name, shape in (
            (f"{prefix}.self_attn.q_norm.weight", (hidden_size,)),
            (f"{prefix}.self_attn.k_norm.weight", (kv_dim,)),
        ):
            if name not in seen_keys:
                seen_keys.add(name)
                entries.append((
                    name,
                    shape,
                    dtype,
                    lambda shape=shape, dtype=dtype: torch.ones(shape, dtype=dtype),
                ))


def _build_entries(
    model_dir: str,
    files,
    config: Dict[str, Any],
    layout: str,
    fused_experts: bool = False,
):
    """Builds streaming (name, shape, dtype, compute) entries for the target layout."""
    if fused_experts:
        return _build_fused_entries(model_dir, files, config, layout)
    if layout == "granite_moe":
        return _build_granite_entries(model_dir, files, config)

    entries = []
    seen_keys = set()
    layer_dtypes = {}
    fallback_dtype = torch.float32
    dropped_nonzero_bias = False
    olmoe_dims = _olmoe_qk_norm_dims(config) if layout == "olmoe" else None
    for file in files:
        path = os.path.join(model_dir, file)
        with safe_open(path, framework="pt") as handle:
            for name in handle.keys():
                if name.endswith(".e_score_correction_bias"):
                    if torch.count_nonzero(handle.get_tensor(name)).item() > 0:
                        dropped_nonzero_bias = True
                    continue
                info = handle.get_slice(name)
                shape = tuple(info.get_shape())
                dtype = _FROM_SAFETENSORS[info.get_dtype()]
                if dtype.is_floating_point:
                    fallback_dtype = dtype
                if name.endswith(".mlp.gate.weight"):
                    layer_dtypes[name.split(".mlp.gate.weight", 1)[0]] = dtype
                native_name = _native_key(name, layout)
                seen_keys.add(native_name)
                if olmoe_dims is not None:
                    out_shape, compute = _adapt_olmoe_qk_norm(name, shape, path, olmoe_dims)
                else:
                    out_shape, compute = shape, lambda path=path, name=name: _read(path, name)
                entries.append((
                    native_name,
                    out_shape,
                    dtype,
                    compute,
                ))
    if dropped_nonzero_bias:
        warnings.warn(
            "Dropped non-zero MixtureKit `e_score_correction_bias` buffers during native export: "
            "native transformers MoE architectures do not support DeepSeek-V3 score-correction "
            "biases, so exported routing outputs may differ from MixtureKit."
        )

    if olmoe_dims is not None:
        _append_missing_olmoe_qk_norms(
            entries, seen_keys, config, layer_dtypes, fallback_dtype, olmoe_dims
        )

    # For Qwen2-MoE without a trained shared expert, synthesize minimal zeroed shared_expert
    # weights (shared_expert_intermediate_size=1) so outputs are mathematically identical.
    if olmoe_dims is not None:
        _append_missing_olmoe_qk_norms(
            entries, seen_keys, config, layer_dtypes, fallback_dtype, olmoe_dims
        )

    if layout == "qwen2_moe" and not config.get("has_shared_expert", False):
        hidden_size = config["hidden_size"]
        for i in range(config["num_hidden_layers"]):
            prefix = f"model.layers.{i}"
            dtype = layer_dtypes.get(prefix, fallback_dtype)
            synthetic = [
                (f"{prefix}.mlp.shared_expert.gate_proj.weight", (1, hidden_size)),
                (f"{prefix}.mlp.shared_expert.up_proj.weight", (1, hidden_size)),
                (f"{prefix}.mlp.shared_expert.down_proj.weight", (hidden_size, 1)),
                (f"{prefix}.mlp.shared_expert_gate.weight", (1, hidden_size)),
            ]
            for name, shape in synthetic:
                if name not in seen_keys:
                    entries.append((
                        name,
                        shape,
                        dtype,
                        lambda shape=shape, dtype=dtype: torch.zeros(shape, dtype=dtype),
                    ))
    return entries


def _build_granite_entries(model_dir: str, files, config: Dict[str, Any]):
    """
    Streams Granite traditional MoE weights to GraniteMoeForCausalLM layout one layer at a time:
    - mlp.gate.weight -> block_sparse_moe.router.layer.weight
    - experts.{e}.{gate_proj,up_proj}.weight -> stacked block_sparse_moe.input_linear.weight [E, 2*I, H]
    - experts.{e}.down_proj.weight -> stacked block_sparse_moe.output_linear.weight [E, H, I]
    """
    entries = []
    # prefix -> {expert_idx: {proj: (path, key, shape, dtype)}}
    expert_sources: Dict[str, Dict[int, Dict[str, tuple]]] = {}
    num_experts = config["num_experts"]
    dropped_nonzero_bias = False

    for file in files:
        path = os.path.join(model_dir, file)
        with safe_open(path, framework="pt") as handle:
            for name in handle.keys():
                if name.endswith(".e_score_correction_bias"):
                    if torch.count_nonzero(handle.get_tensor(name)).item() > 0:
                        dropped_nonzero_bias = True
                    continue
                info = handle.get_slice(name)
                shape = tuple(info.get_shape())
                dtype = _FROM_SAFETENSORS[info.get_dtype()]

                router_match = _GRANITE_ROUTER_KEY.match(name)
                if router_match:
                    target_name = f"{router_match.group(1)}.block_sparse_moe.router.layer.weight"
                    entries.append((
                        target_name,
                        shape,
                        dtype,
                        lambda path=path, name=name: _read(path, name),
                    ))
                    continue

                expert_match = _GRANITE_EXPERT_KEY.match(name)
                if expert_match:
                    prefix, _, expert_idx, proj = expert_match.groups()
                    expert_sources.setdefault(prefix, {}).setdefault(int(expert_idx), {})[proj] = (
                        path,
                        name,
                        shape,
                        dtype,
                    )
                    continue

                entries.append((
                    name,
                    shape,
                    dtype,
                    lambda path=path, name=name: _read(path, name),
                ))

    if dropped_nonzero_bias:
        warnings.warn(
            "Dropped non-zero MixtureKit `e_score_correction_bias` buffers during native "
            "GraniteMoe export: GraniteMoeForCausalLM does not support DeepSeek-V3 "
            "score-correction biases, so exported routing outputs may differ from MixtureKit."
        )

    for prefix, by_expert in sorted(expert_sources.items()):
        if len(by_expert) != num_experts:
            raise ValueError(
                f"Expected {num_experts} experts under {prefix}.mlp.experts, found {len(by_expert)}"
            )
        for e in range(num_experts):
            if e not in by_expert or not {"gate_proj", "up_proj", "down_proj"} <= set(by_expert[e]):
                raise ValueError(
                    f"Incomplete expert {e} under {prefix}.mlp.experts: "
                    f"found {sorted(by_expert.get(e, {}))}"
                )
        sample_gate = by_expert[0]["gate_proj"]
        sample_down = by_expert[0]["down_proj"]
        intermediate_size, hidden_size = sample_gate[2]
        in_dtype = sample_gate[3]
        out_dtype = sample_down[3]

        def make_input_linear(by_expert=by_expert, num_experts=num_experts, in_dtype=in_dtype):
            stacked = []
            for e in range(num_experts):
                g_path, g_key, _, _ = by_expert[e]["gate_proj"]
                u_path, u_key, _, _ = by_expert[e]["up_proj"]
                stacked.append(
                    torch.cat([_read(g_path, g_key), _read(u_path, u_key)], dim=0).to(in_dtype)
                )
            return torch.stack(stacked, dim=0)

        def make_output_linear(by_expert=by_expert, num_experts=num_experts, out_dtype=out_dtype):
            stacked = []
            for e in range(num_experts):
                d_path, d_key, _, _ = by_expert[e]["down_proj"]
                stacked.append(_read(d_path, d_key).to(out_dtype))
            return torch.stack(stacked, dim=0)

        entries.append((
            f"{prefix}.block_sparse_moe.input_linear.weight",
            (num_experts, 2 * intermediate_size, hidden_size),
            in_dtype,
            make_input_linear,
        ))
        entries.append((
            f"{prefix}.block_sparse_moe.output_linear.weight",
            (num_experts, hidden_size, intermediate_size),
            out_dtype,
            make_output_linear,
        ))

    return entries


def _build_fused_entries(model_dir: str, files, config: Dict[str, Any], layout: str):
    """
    Streams traditional MoE weights directly into transformers 5.x native fused 3D format:
    - experts.{e}.{gate_proj,up_proj}.weight -> *.experts.gate_up_proj [E, 2*I, H]
    - experts.{e}.down_proj.weight           -> *.experts.down_proj    [E, H, I]
    - mlp.gate.weight -> mlp.gate.weight (Mixtral, Qwen2-MoE, Qwen3-MoE)
                      or block_sparse_moe.router.weight (Granite-MoE)
    """
    entries = []
    seen_keys = set()
    layer_dtypes: Dict[str, torch.dtype] = {}
    fallback_dtype = torch.float32
    # (layer_idx, prefix) -> {expert_idx: {proj: (path, key, shape, dtype)}}
    expert_sources: Dict[Tuple[int, str], Dict[int, Dict[str, tuple]]] = {}
    num_experts = config["num_experts"]
    dropped_nonzero_bias = False
    olmoe_dims = _olmoe_qk_norm_dims(config) if layout == "olmoe" else None

    for file in files:
        path = os.path.join(model_dir, file)
        with safe_open(path, framework="pt") as handle:
            for name in handle.keys():
                if name.endswith(".e_score_correction_bias"):
                    if torch.count_nonzero(handle.get_tensor(name)).item() > 0:
                        dropped_nonzero_bias = True
                    continue
                info = handle.get_slice(name)
                shape = tuple(info.get_shape())
                dtype = _FROM_SAFETENSORS[info.get_dtype()]
                if dtype.is_floating_point:
                    fallback_dtype = dtype

                router_match = _ROUTER_KEY.match(name)
                if router_match:
                    prefix = router_match.group(1)
                    layer_dtypes[prefix] = dtype
                    if layout == "granite_moe":
                        target_name = f"{prefix}.block_sparse_moe.router.weight"
                    else:
                        target_name = f"{prefix}.mlp.gate.weight"
                    seen_keys.add(target_name)
                    entries.append((
                        target_name,
                        shape,
                        dtype,
                        lambda path=path, name=name: _read(path, name),
                    ))
                    continue

                expert_match = _EXPERT_KEY.match(name)
                if expert_match:
                    prefix, layer_idx_str, expert_idx_str, proj = expert_match.groups()
                    expert_sources.setdefault((int(layer_idx_str), prefix), {}).setdefault(
                        int(expert_idx_str), {}
                    )[proj] = (path, name, shape, dtype)
                    continue

                seen_keys.add(name)
                if olmoe_dims is not None:
                    out_shape, compute = _adapt_olmoe_qk_norm(name, shape, path, olmoe_dims)
                else:
                    out_shape, compute = shape, lambda path=path, name=name: _read(path, name)
                entries.append((
                    name,
                    out_shape,
                    dtype,
                    compute,
                ))

    if dropped_nonzero_bias:
        warnings.warn(
            "Dropped non-zero MixtureKit `e_score_correction_bias` buffers during fused native "
            "export: native transformers MoE architectures do not support DeepSeek-V3 "
            "score-correction biases, so exported routing outputs may differ from MixtureKit."
        )

    block_attr = "block_sparse_moe" if layout == "granite_moe" else "mlp"
    for (_, prefix), by_expert in sorted(expert_sources.items()):
        if len(by_expert) != num_experts:
            raise ValueError(
                f"Expected {num_experts} experts under {prefix}.mlp.experts, found {len(by_expert)}"
            )
        for e in range(num_experts):
            if e not in by_expert or not {"gate_proj", "up_proj", "down_proj"} <= set(by_expert[e]):
                raise ValueError(
                    f"Incomplete expert {e} under {prefix}.mlp.experts: "
                    f"found {sorted(by_expert.get(e, {}))}"
                )
        sample_gate = by_expert[0]["gate_proj"]
        sample_down = by_expert[0]["down_proj"]
        intermediate_size, hidden_size = sample_gate[2]
        in_dtype = sample_gate[3]
        out_dtype = sample_down[3]

        def make_gate_up(by_expert=by_expert, num_experts=num_experts, in_dtype=in_dtype):
            stacked = []
            for e in range(num_experts):
                g_path, g_key, _, _ = by_expert[e]["gate_proj"]
                u_path, u_key, _, _ = by_expert[e]["up_proj"]
                stacked.append(
                    torch.cat([_read(g_path, g_key), _read(u_path, u_key)], dim=0).to(in_dtype)
                )
            return torch.stack(stacked, dim=0)

        def make_down(by_expert=by_expert, num_experts=num_experts, out_dtype=out_dtype):
            stacked = []
            for e in range(num_experts):
                d_path, d_key, _, _ = by_expert[e]["down_proj"]
                stacked.append(_read(d_path, d_key).to(out_dtype))
            return torch.stack(stacked, dim=0)

        gate_up_name = f"{prefix}.{block_attr}.experts.gate_up_proj"
        down_name = f"{prefix}.{block_attr}.experts.down_proj"
        seen_keys.add(gate_up_name)
        seen_keys.add(down_name)
        entries.append((
            gate_up_name,
            (num_experts, 2 * intermediate_size, hidden_size),
            in_dtype,
            make_gate_up,
        ))
        entries.append((
            down_name,
            (num_experts, hidden_size, intermediate_size),
            out_dtype,
            make_down,
        ))

    if olmoe_dims is not None:
        _append_missing_olmoe_qk_norms(
            entries, seen_keys, config, layer_dtypes, fallback_dtype, olmoe_dims
        )

    if layout == "qwen2_moe" and not config.get("has_shared_expert", False):
        hidden_size = config["hidden_size"]
        for i in range(config["num_hidden_layers"]):
            prefix = f"model.layers.{i}"
            dtype = layer_dtypes.get(prefix, fallback_dtype)
            synthetic = [
                (f"{prefix}.mlp.shared_expert.gate_proj.weight", (1, hidden_size)),
                (f"{prefix}.mlp.shared_expert.up_proj.weight", (1, hidden_size)),
                (f"{prefix}.mlp.shared_expert.down_proj.weight", (hidden_size, 1)),
                (f"{prefix}.mlp.shared_expert_gate.weight", (1, hidden_size)),
            ]
            for name, shape in synthetic:
                if name not in seen_keys:
                    entries.append((
                        name,
                        shape,
                        dtype,
                        lambda shape=shape, dtype=dtype: torch.zeros(shape, dtype=dtype),
                    ))

    return entries


def _expected_fused_keys(
    meta_model: transformers.PreTrainedModel,
    auto_config: transformers.PretrainedConfig,
    target_arch: str,
) -> set[str]:
    """
    Returns the transformers 5.x fused 3D checkpoint keys expected by `target_arch`.

    On transformers 5.x, `meta_model.state_dict()` already uses fused 3D keys; on
    transformers 4.x, fold portable per-expert / Granite linear keys into their 5.x fused
    equivalents so `verify=True` works cleanly across both transformers 4.52 and 5.27+.
    """
    raw_expected = set(meta_model.state_dict())
    expected: set[str] = set()
    for key in raw_expected:
        if target_arch == "MixtralForCausalLM":
            if key.endswith(".block_sparse_moe.gate.weight"):
                expected.add(key.replace(".block_sparse_moe.gate.weight", ".mlp.gate.weight"))
                continue
            m_gu = _MIXTRAL_PORTABLE_GATE_UP.match(key)
            if m_gu:
                expected.add(f"{m_gu.group(1)}.mlp.experts.gate_up_proj")
                continue
            m_dn = _MIXTRAL_PORTABLE_DOWN.match(key)
            if m_dn:
                expected.add(f"{m_dn.group(1)}.mlp.experts.down_proj")
                continue
        elif target_arch in ("Qwen2MoeForCausalLM", "Qwen3MoeForCausalLM", "OlmoeForCausalLM"):
            m_gu = _QWEN_PORTABLE_GATE_UP.match(key)
            if m_gu:
                expected.add(f"{m_gu.group(1)}.mlp.experts.gate_up_proj")
                continue
            m_dn = _QWEN_PORTABLE_DOWN.match(key)
            if m_dn:
                expected.add(f"{m_dn.group(1)}.mlp.experts.down_proj")
                continue
        elif target_arch == "GraniteMoeForCausalLM":
            if key.endswith(".block_sparse_moe.router.layer.weight"):
                expected.add(
                    key.replace(
                        ".block_sparse_moe.router.layer.weight",
                        ".block_sparse_moe.router.weight",
                    )
                )
                continue
            if key.endswith(".block_sparse_moe.input_linear.weight"):
                expected.add(
                    key.replace(
                        ".block_sparse_moe.input_linear.weight",
                        ".block_sparse_moe.experts.gate_up_proj",
                    )
                )
                continue
            if key.endswith(".block_sparse_moe.output_linear.weight"):
                expected.add(
                    key.replace(
                        ".block_sparse_moe.output_linear.weight",
                        ".block_sparse_moe.experts.down_proj",
                    )
                )
                continue
        expected.add(key)
    return expected


def _expected_portable_keys(
    meta_model: transformers.PreTrainedModel,
    auto_config: transformers.PretrainedConfig,
    target_arch: str,
) -> set[str]:
    """
    Returns the portable checkpoint keys expected by `target_arch`.

    In transformers 5.x, native MoE classes (`Mixtral`, `Qwen2Moe`, `Qwen3Moe`, `GraniteMoe`)
    instantiate fused 3D expert tensors (`*.experts.gate_up_proj`, `*.experts.down_proj`) in
    `state_dict()` and convert portable safetensors checkpoints on load via
    `get_model_conversion_mapping`. Expand any fused 3D keys back to their portable on-disk
    counterparts so `--verify` works identically across transformers 4.52 and 5.x.
    """
    raw_expected = set(meta_model.state_dict())
    num_experts = int(
        getattr(auto_config, "num_local_experts", None)
        or getattr(auto_config, "num_experts", None)
        or 0
    )
    expected: set[str] = set()
    for key in raw_expected:
        if target_arch == "MixtralForCausalLM":
            if key.endswith(".mlp.gate.weight"):
                expected.add(key.replace(".mlp.gate.weight", ".block_sparse_moe.gate.weight"))
                continue
            if key.endswith(".mlp.experts.gate_up_proj"):
                prefix = key[: -len(".mlp.experts.gate_up_proj")]
                for i in range(num_experts):
                    expected.add(f"{prefix}.block_sparse_moe.experts.{i}.w1.weight")
                    expected.add(f"{prefix}.block_sparse_moe.experts.{i}.w3.weight")
                continue
            if key.endswith(".mlp.experts.down_proj"):
                prefix = key[: -len(".mlp.experts.down_proj")]
                for i in range(num_experts):
                    expected.add(f"{prefix}.block_sparse_moe.experts.{i}.w2.weight")
                continue
        elif target_arch in ("Qwen2MoeForCausalLM", "Qwen3MoeForCausalLM", "OlmoeForCausalLM"):
            if key.endswith(".mlp.experts.gate_up_proj"):
                prefix = key[: -len(".mlp.experts.gate_up_proj")]
                for i in range(num_experts):
                    expected.add(f"{prefix}.mlp.experts.{i}.gate_proj.weight")
                    expected.add(f"{prefix}.mlp.experts.{i}.up_proj.weight")
                continue
            if key.endswith(".mlp.experts.down_proj"):
                prefix = key[: -len(".mlp.experts.down_proj")]
                for i in range(num_experts):
                    expected.add(f"{prefix}.mlp.experts.{i}.down_proj.weight")
                continue
        elif target_arch == "GraniteMoeForCausalLM":
            if key.endswith(".block_sparse_moe.router.weight"):
                expected.add(
                    key.replace(".block_sparse_moe.router.weight", ".block_sparse_moe.router.layer.weight")
                )
                continue
            if key.endswith(".block_sparse_moe.experts.gate_up_proj"):
                expected.add(
                    key.replace(
                        ".block_sparse_moe.experts.gate_up_proj", ".block_sparse_moe.input_linear.weight"
                    )
                )
                continue
            if key.endswith(".block_sparse_moe.experts.down_proj"):
                expected.add(
                    key.replace(
                        ".block_sparse_moe.experts.down_proj", ".block_sparse_moe.output_linear.weight"
                    )
                )
                continue
        expected.add(key)
    return expected


def _verify_export(directory: str, target_arch: str, fused_experts: bool = False) -> None:
    """Validates that the exported checkpoint loads natively with 0 missing/unexpected keys."""
    auto_config = transformers.AutoConfig.from_pretrained(directory)
    with torch.device("meta"):
        meta_model = transformers.AutoModelForCausalLM.from_config(auto_config)
    if type(meta_model).__name__ != target_arch:
        raise RuntimeError(
            f"Export verification failed: AutoModelForCausalLM resolved to "
            f"{type(meta_model).__name__}, expected {target_arch}"
        )
    if fused_experts:
        expected = _expected_fused_keys(meta_model, auto_config, target_arch)
    else:
        expected = _expected_portable_keys(meta_model, auto_config, target_arch)
    ties_embeddings = getattr(auto_config.get_text_config(), "tie_word_embeddings", False)
    if ties_embeddings:
        raw_tied = (
            getattr(meta_model, "all_tied_weights_keys", None)
            or getattr(meta_model, "_tied_weights_keys", None)
            or []
        )
        tied = set(raw_tied)
    else:
        tied = set()

    stored = set()
    stored_shapes: Dict[str, Tuple[int, ...]] = {}
    for file in _weight_files(directory):
        with safe_open(os.path.join(directory, file), framework="pt") as handle:
            for key in handle.keys():
                stored.add(key)
                stored_shapes[key] = tuple(handle.get_slice(key).get_shape())

    missing = sorted(expected - stored - tied)
    unexpected = sorted(stored - expected)
    if missing or unexpected:
        raise RuntimeError(
            f"Export verification failed for {target_arch} "
            f"(fused_experts={fused_experts}): "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}"
        )

    meta_shapes = {k: tuple(v.shape) for k, v in meta_model.state_dict().items()}
    bad_meta_shapes = [
        f"{key}: got {shape}, expected {meta_shapes[key]}"
        for key, shape in stored_shapes.items()
        if key in meta_shapes and shape != meta_shapes[key]
    ]
    if bad_meta_shapes:
        raise RuntimeError(
            f"Shape verification failed for {target_arch}: {bad_meta_shapes[:5]}"
        )

    if fused_experts:
        num_experts = int(
            getattr(auto_config, "num_local_experts", None)
            or getattr(auto_config, "num_experts", None)
            or 0
        )
        hidden_size = int(getattr(auto_config, "hidden_size", 0) or 0)
        expert_inter = int(
            getattr(auto_config, "moe_intermediate_size", None)
            or getattr(auto_config, "intermediate_size", None)
            or 0
        )
        bad_shapes = []
        for key, shape in stored_shapes.items():
            if key.endswith(".experts.gate_up_proj"):
                want = (num_experts, 2 * expert_inter, hidden_size)
                if shape != want:
                    bad_shapes.append(f"{key}: got {shape}, expected {want}")
            elif key.endswith(".experts.down_proj"):
                want = (num_experts, hidden_size, expert_inter)
                if shape != want:
                    bad_shapes.append(f"{key}: got {shape}, expected {want}")
        if bad_shapes:
            raise RuntimeError(
                f"Fused expert shape verification failed for {target_arch}: {bad_shapes[:5]}"
            )
        print(
            f"Verified fused 3D {target_arch} export ({len(stored)} tensors, "
            "0 missing, 0 unexpected). Ready for zero-conversion loading in transformers 5.x."
        )
    else:
        print(
            f"Verified native {target_arch} export ({len(stored)} tensors, "
            "0 missing, 0 unexpected). Compatible with transformers (without trust_remote_code), "
            "vLLM, SGLang, and llama.cpp / GGUF conversion."
        )


def _has_fused_expert_tensors(model_dir: str) -> bool:
    """Returns True if any safetensors shard in `model_dir` contains fused 3D expert keys."""
    try:
        files = _weight_files(model_dir)
    except ValueError:
        return False
    for file in files:
        path = os.path.join(model_dir, file)
        if not os.path.isfile(path):
            continue
        with safe_open(path, framework="pt") as handle:
            for key in handle.keys():
                if key.endswith(".experts.gate_up_proj") or key.endswith(".experts.down_proj"):
                    return True
    return False


def _build_gguf_plan(
    model_dir: str,
    config: Dict[str, Any],
    quant: str = "Q4_K_M",
    output_prefix: Optional[str] = None,
    calibration_file: str = "calibration.txt",
    *,
    has_fused_tensors: bool = False,
) -> Dict[str, Any]:
    """Internal builder for router-safe 2-stage imatrix GGUF, Ollama, and MLX plans."""
    if not isinstance(quant, str) or not quant.strip():
        raise ValueError("quant must be a non-empty quantization type (e.g. 'Q4_K_M')")
    if calibration_file is not None and (
        not isinstance(calibration_file, str) or not calibration_file.strip()
    ):
        raise ValueError("calibration_file must be a non-empty path string (e.g. 'calibration.txt')")
    cal_file = (
        calibration_file.strip()
        if isinstance(calibration_file, str) and calibration_file.strip()
        else "calibration.txt"
    )

    moe_method = config.get("moe_method")
    architectures = config.get("architectures") or []
    needs_export = False
    export_command: Optional[str] = None
    architecture: Optional[str] = None

    if moe_method == "traditional":
        _, target_arch, _ = _check_export_eligibility(config)
        needs_export = True
        architecture = target_arch
        export_dir = f"{os.path.normpath(model_dir)}-native"
        source_dir = export_dir
        export_command = (
            f"mixturekit export {shlex.quote(model_dir)} {shlex.quote(export_dir)} --verify"
        )
    elif moe_method in ("btx", "bts"):
        raise ValueError(
            f"GGUF / llama.cpp conversion is not supported for {moe_method.upper()} models: "
            "only native MoE checkpoints or export-eligible traditional MoE models can be "
            "converted to GGUF."
        )
    elif set(architectures) & _NATIVE_MOE_ARCHS:
        architecture = next(arch for arch in architectures if arch in _NATIVE_MOE_ARCHS)
        source_dir = model_dir
    elif "auto_map" in config:
        raise ValueError(
            f"{model_dir} uses custom modeling code (auto_map) and cannot be converted directly "
            "to GGUF."
        )
    else:
        architecture = architectures[0] if architectures else None
        source_dir = model_dir

    base_name = os.path.basename(os.path.normpath(model_dir)) or "model"
    prefix = output_prefix.strip() if isinstance(output_prefix, str) and output_prefix.strip() else base_name
    quant_upper = quant.strip().upper()
    quant_slug = quant_upper.lower()

    f16_gguf = f"{prefix}-f16.gguf"
    imatrix_file = f"{prefix}-imatrix.dat"
    quantized_gguf = f"{prefix}-{quant_slug}.gguf"
    mlx_dir = f"{prefix}-mlx-4bit"
    router_tensor_flag = "--tensor-type ffn_gate_inp=f32"

    convert_command = (
        f"python3 convert_hf_to_gguf.py {shlex.quote(source_dir)} "
        f"--outfile {shlex.quote(f16_gguf)} --outtype f16"
    )
    quantize_command = (
        f"llama-quantize {router_tensor_flag} "
        f"{shlex.quote(f16_gguf)} {shlex.quote(quantized_gguf)} {shlex.quote(quant_upper)}"
    )
    imatrix_command = (
        f"llama-imatrix -m {shlex.quote(f16_gguf)} "
        f"-f {shlex.quote(cal_file)} -o {shlex.quote(imatrix_file)}"
    )
    imatrix_quantize_command = (
        f"llama-quantize --imatrix {shlex.quote(imatrix_file)} {router_tensor_flag} "
        f"{shlex.quote(f16_gguf)} {shlex.quote(quantized_gguf)} {shlex.quote(quant_upper)}"
    )
    mlx_command = (
        f"python3 -m mlx_lm convert --hf-path {shlex.quote(source_dir)} "
        f"--mlx-path {shlex.quote(mlx_dir)} -q --q-bits 4"
    )

    gguf_basename = os.path.basename(quantized_gguf)
    transformers_gguf_snippet = (
        "from transformers import AutoModelForCausalLM, AutoTokenizer\n\n"
        f"model_id = {source_dir!r}  # directory or HF repo containing the quantized GGUF\n"
        f"gguf_file = {gguf_basename!r}\n\n"
        "tokenizer = AutoTokenizer.from_pretrained(model_id, gguf_file=gguf_file)\n"
        "model = AutoModelForCausalLM.from_pretrained(\n"
        "    model_id,\n"
        "    gguf_file=gguf_file,\n"
        '    device_map="auto",\n'
        ")\n"
    )

    commands: List[str] = []
    if export_command:
        commands.append(export_command)
    commands.extend([convert_command, quantize_command])

    max_pos = config.get("max_position_embeddings")
    num_ctx = min(int(max_pos), 8192) if isinstance(max_pos, int) and max_pos > 0 else 4096
    ollama_name = re.sub(r"[^a-zA-Z0-9._-]+", "-", os.path.basename(prefix)).strip("-").lower()
    if not ollama_name:
        ollama_name = "mixturekit-moe"

    modelfile_lines = [
        "# Ollama Modelfile generated by MixtureKit",
        f"# Architecture: {architecture or 'unknown'} | Quantization: {quant_upper} (FP32 routers)",
        "# Usage:",
        f"#   ollama create {ollama_name} -f Modelfile",
        f"#   ollama run {ollama_name}",
        f"FROM ./{gguf_basename}",
        "",
        "PARAMETER temperature 0.7",
        "PARAMETER top_p 0.9",
        f"PARAMETER num_ctx {num_ctx}",
        "",
    ]
    modelfile = "\n".join(modelfile_lines)

    notes: List[str] = [
        "Router gates are kept in FP32 via `--tensor-type ffn_gate_inp=f32` to prevent "
        "quantization noise from collapsing MoE expert routing.",
        "For higher accuracy at 4-bit or sub-4-bit (e.g. IQ4_NL, IQ4_XS, Q4_K_M), run 2-stage "
        f"importance-matrix quantization with `CALIBRATION_FILE={cal_file}` (`llama-imatrix` + "
        "`llama-quantize --imatrix ... --tensor-type ffn_gate_inp=f32`).",
        "Transformers 5.x supports loading packed GGUF checkpoints directly via "
        f"`AutoModelForCausalLM.from_pretrained(..., gguf_file={gguf_basename!r})`.",
    ]
    if needs_export:
        notes.append(
            f"Run `mixturekit export` first to convert the traditional MixtureKit checkpoint "
            f"into a native {architecture} checkpoint before calling llama.cpp."
        )
    if has_fused_tensors:
        notes.append(
            "This checkpoint uses fused 3D expert tensors (transformers 5.x layout). If your "
            "llama.cpp version requires per-expert tensors, re-export with fused_experts=False."
        )

    script_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "# Router-safe 2-stage GGUF conversion generated by MixtureKit.",
        "# Preserves MoE router gates in FP32 (--tensor-type ffn_gate_inp=f32) so quantization",
        "# never collapses expert routing. Provide CALIBRATION_FILE to run 2-stage llama-imatrix",
        f"# importance-matrix quantization (e.g. CALIBRATION_FILE={cal_file} ./convert_to_gguf.sh).",
        'CONVERT_HF_TO_GGUF="${CONVERT_HF_TO_GGUF:-convert_hf_to_gguf.py}"',
        'LLAMA_IMATRIX="${LLAMA_IMATRIX:-llama-imatrix}"',
        'LLAMA_QUANTIZE="${LLAMA_QUANTIZE:-llama-quantize}"',
        'CALIBRATION_FILE="${CALIBRATION_FILE:-}"',
        f'IMATRIX_OUT="${{IMATRIX_OUT:-{imatrix_file}}}"',
        f'QUANT_TYPE="${{QUANT_TYPE:-{quant_upper}}}"',
        "",
    ]
    if has_fused_tensors:
        script_lines.append(
            "# Note: Checkpoint uses fused 3D expert tensors; if your llama.cpp expects "
            "per-expert keys, re-export with fused_experts=False."
        )
        script_lines.append("")
    if export_command:
        script_lines.append("# 1. Export MixtureKit traditional MoE to native HuggingFace format")
        script_lines.append(export_command)
        script_lines.append("")
    script_lines.extend([
        "# Convert HuggingFace safetensors to F16 GGUF",
        f'python3 "$CONVERT_HF_TO_GGUF" {shlex.quote(source_dir)} '
        f"--outfile {shlex.quote(f16_gguf)} --outtype f16",
        "",
        f"# Quantize to $QUANT_TYPE while ALWAYS keeping MoE router gates in FP32 ({router_tensor_flag})",
        'if [ -n "$CALIBRATION_FILE" ]; then',
        '  echo "Stage 1/2: Computing importance matrix via llama-imatrix ($CALIBRATION_FILE)"',
        f'  "$LLAMA_IMATRIX" -m {shlex.quote(f16_gguf)} '
        '-f "$CALIBRATION_FILE" -o "$IMATRIX_OUT"',
        '  echo "Stage 2/2: Quantizing with importance matrix and FP32 router gates"',
        f'  "$LLAMA_QUANTIZE" --imatrix "$IMATRIX_OUT" {router_tensor_flag} '
        f'{shlex.quote(f16_gguf)} {shlex.quote(quantized_gguf)} "$QUANT_TYPE"',
        "else",
        f'  "$LLAMA_QUANTIZE" {router_tensor_flag} '
        f'{shlex.quote(f16_gguf)} {shlex.quote(quantized_gguf)} "$QUANT_TYPE"',
        "fi",
        "",
        f'echo {shlex.quote(f"Wrote router-safe GGUF: {quantized_gguf}")}',
        f"# Next (Ollama): ollama create {ollama_name} -f Modelfile && ollama run {ollama_name}",
        f"# Next (Transformers 5.x packed GGUF): AutoModelForCausalLM.from_pretrained({source_dir!r}, gguf_file={gguf_basename!r})",
        f"# Next (Apple Silicon MLX): {mlx_command}",
        "",
    ])

    return {
        "model_dir": model_dir,
        "source_dir": source_dir,
        "architecture": architecture,
        "needs_export": needs_export,
        "export_command": export_command,
        "quant": quant_upper,
        "output_prefix": prefix,
        "calibration_file": cal_file,
        "f16_gguf": f16_gguf,
        "imatrix_file": imatrix_file,
        "quantized_gguf": quantized_gguf,
        "router_tensor_flag": router_tensor_flag,
        "convert_command": convert_command,
        "quantize_command": quantize_command,
        "imatrix_command": imatrix_command,
        "imatrix_quantize_command": imatrix_quantize_command,
        "transformers_gguf_snippet": transformers_gguf_snippet,
        "commands": commands,
        "script": "\n".join(script_lines),
        "modelfile": modelfile,
        "ollama_commands": [
            f"ollama create {ollama_name} -f Modelfile",
            f"ollama run {ollama_name}",
        ],
        "mlx_command": mlx_command,
        "notes": notes,
    }


def gguf_quantization_plan(
    model_dir: str,
    quant: str = "Q4_K_M",
    output_prefix: Optional[str] = None,
    calibration_file: str = "calibration.txt",
) -> Dict[str, Any]:
    """
    Build a router-safe 2-stage (`llama-imatrix` + `llama-quantize`) llama.cpp GGUF
    quantization plan, Transformers 5.x packed GGUF loader snippet, Ollama Modelfile,
    and MLX conversion command for a native MoE or export-eligible traditional MixtureKit
    model.

    Router gates are pinned to FP32 (`--tensor-type ffn_gate_inp=f32`) so quantization
    never degrades or collapses MoE expert routing.

    Parameters
    ----------
    model_dir: str
        Path to a native exported MoE checkpoint or an export-eligible traditional MoE.
    quant: str, default="Q4_K_M"
        Target llama.cpp quantization type (e.g. "Q4_K_M", "IQ4_NL", "Q5_K_M", "Q6_K", "Q8_0").
    output_prefix: str, optional
        Output filename prefix for generated GGUF / MLX artifacts (defaults to the
        directory basename of `model_dir`).
    calibration_file: str, default="calibration.txt"
        Calibration text file path used in the 2-stage `llama-imatrix` command.
    """
    config_file = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_file):
        raise ValueError(f"{model_dir} is not a model directory (no config.json)")
    with open(config_file, encoding="utf-8") as f:
        config = json.load(f)
    has_fused = _has_fused_expert_tensors(model_dir)
    return _build_gguf_plan(
        model_dir,
        config,
        quant=quant,
        output_prefix=output_prefix,
        calibration_file=calibration_file,
        has_fused_tensors=has_fused,
    )


def _verify_logits(
    model_dir: str,
    staging_dir: str,
    config: Dict[str, Any],
    target_arch: str,
    fused_experts: bool = False,
) -> float:
    """
    Verifies mathematical logit parity between the MixtureKit model in `model_dir`
    and the native exported checkpoint in `staging_dir` (`trust_remote_code=False`)
    using a deterministic 4-token CPU forward pass.
    """
    vocab_size = int(config.get("vocab_size") or 5)
    max_token_id = max(vocab_size - 1, 0)
    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long).clamp(max=max_token_id)

    merged_model = None
    native_model = None
    merged_logits = None
    native_logits = None
    try:
        try:
            merged_model = transformers.AutoModelForCausalLM.from_pretrained(
                model_dir,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                **dtype_kwargs(torch.float32),
            )
        except Exception:
            merged_model = transformers.AutoModelForCausalLM.from_pretrained(
                model_dir,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
        merged_model = merged_model.to("cpu").eval()
        with torch.no_grad():
            merged_out = merged_model(input_ids=input_ids, use_cache=False)
        merged_logits = merged_out.logits.detach().cpu()
        merged_dtype = merged_logits.dtype
        del merged_out, merged_model
        merged_model = None
        gc.collect()

        try:
            native_loaded = transformers.AutoModelForCausalLM.from_pretrained(
                staging_dir,
                trust_remote_code=False,
                low_cpu_mem_usage=True,
                output_loading_info=True,
                **dtype_kwargs(torch.float32),
            )
        except Exception:
            native_loaded = transformers.AutoModelForCausalLM.from_pretrained(
                staging_dir,
                trust_remote_code=False,
                low_cpu_mem_usage=True,
                output_loading_info=True,
            )
        if isinstance(native_loaded, tuple):
            native_model, loading_info = native_loaded
        else:
            native_model, loading_info = native_loaded, {}
        missing_keys = loading_info.get("missing_keys") or []
        unexpected_keys = loading_info.get("unexpected_keys") or []
        if missing_keys or unexpected_keys:
            extra_hint = ""
            if fused_experts and int(transformers.__version__.split(".")[0]) < 5:
                extra_hint = (
                    " (fused_experts=True checkpoints require transformers >= 5.0 "
                    "to load natively for logit verification)"
                )
            raise RuntimeError(
                f"Logit verification failed while loading native {target_arch}: "
                f"missing_keys={missing_keys[:5]}, unexpected_keys={unexpected_keys[:5]}"
                f"{extra_hint}"
            )
        native_model = native_model.to("cpu").eval()
        with torch.no_grad():
            native_out = native_model(input_ids=input_ids, use_cache=False)
        native_logits = native_out.logits.detach().cpu()
        native_dtype = native_logits.dtype
        del native_out, native_model
        native_model = None
        gc.collect()

        if merged_logits.shape != native_logits.shape:
            raise RuntimeError(
                f"Logit parity verification failed for {target_arch}: shape mismatch "
                f"{tuple(native_logits.shape)} != {tuple(merged_logits.shape)}"
            )
        if not torch.isfinite(merged_logits).all() or not torch.isfinite(native_logits).all():
            raise RuntimeError(
                f"Logit parity verification failed for {target_arch}: "
                "non-finite (NaN/Inf) logits detected"
            )

        max_abs_diff = float(
            (native_logits.float() - merged_logits.float()).abs().max().item()
        )
        tol = (
            1e-4
            if (merged_dtype == torch.float32 and native_dtype == torch.float32)
            else 1e-2
        )
        if not math.isfinite(max_abs_diff) or max_abs_diff > tol:
            raise RuntimeError(
                f"Logit parity verification failed for {target_arch}: "
                f"max_abs_diff={max_abs_diff:.6e} exceeds tolerance {tol:.0e}"
            )
        print(f"Verified logit parity: max_abs_diff={max_abs_diff:.6e}")
        return max_abs_diff
    finally:
        del merged_model, native_model, merged_logits, native_logits
        gc.collect()


def export_native(
    model_dir: str,
    output_dir: str,
    verify: bool = False,
    fused_experts: bool = False,
    write_gguf_script: bool = False,
    target: Optional[str] = None,
    verify_logits: bool = False,
) -> str:
    """
    This function writes a traditional MoE merged with MixtureKit as the native MoE model
    of transformers (Mixtral for Llama/Mistral, Qwen2-MoE for Qwen2, Qwen3-MoE for Qwen3,
    Granite-MoE for Granite, or explicit OLMoE via `target="olmoe"` for Llama/Qwen3),
    tensor by tensor, and returns the output directory.

    Parameters
    ----------
    model_dir: str
        The directory of the merged model, with its routers trained (or initialized & saved).
    output_dir: str
        Where to write the native model: a new or empty directory, or a previous export.
    verify: bool, default=False
        If True, validates the exported checkpoint against the native transformers model on
        meta device (0 missing/unexpected keys) and prints deployment compatibility notes.
    fused_experts: bool, default=False
        If False (default), writes the portable per-expert safetensors layout compatible
        with transformers 4.x, 5.x, llama.cpp, vLLM, and MLX. If True, stream-stacks expert
        tensors per layer into transformers 5.x native fused 3D format
        (`*.experts.gate_up_proj` [E, 2*I, H] and `*.experts.down_proj` [E, H, I]).
    write_gguf_script: bool, default=False
        If True, writes router-safe `convert_to_gguf.sh` and `Modelfile` into `output_dir`.
    target: str, optional
        Optional explicit native export target (`"mixtral"`, `"qwen2_moe"`, `"qwen3_moe"`,
        `"granite_moe"`, or `"olmoe"`). Defaults to automatic selection from
        `base_model_class`.
    verify_logits: bool, default=False
        If True, loads both the MixtureKit checkpoint and the staged native checkpoint
        (`trust_remote_code=False`) on CPU and verifies mathematical logit parity before
        committing `output_dir`.
    """
    config_file = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_file):
        raise ValueError(f"{model_dir} is not a model directory (no config.json)")
    with open(config_file, encoding="utf-8") as f:
        config = json.load(f)
    config_class_name, target_arch, layout = _check_export_eligibility(config, target=target)
    target_config = native_config(config, target=target)
    files = _weight_files(model_dir)
    _check_routers(model_dir, files, config)
    if not config.get("mixturekit_trained") and config.get("router_init") not in (
        "cheap_embed",
        "hidden",
    ):
        print("Warning: the routers of this model are not marked as trained (mixturekit train)")
    _validate_output_dir(model_dir, output_dir)

    output_abs = os.path.abspath(output_dir)
    parent_dir = os.path.dirname(output_abs)
    os.makedirs(parent_dir, exist_ok=True)
    staging_dir = tempfile.mkdtemp(prefix=".mixturekit-export-", dir=parent_dir)
    try:
        entries = _build_entries(
            model_dir, files, config, layout, fused_experts=fused_experts
        )
        write_safetensors(staging_dir, entries)
        target_config.save_pretrained(staging_dir)

        # Readable by transformers 4 and by the tools that read config.json themselves
        saved_config_path = os.path.join(staging_dir, "config.json")
        with open(saved_config_path, encoding="utf-8") as f:
            saved = json.load(f)
        _add_legacy_rope_fields(saved, config_class_name)
        saved.pop("mixturekit_legacy_rope", None)
        if "dtype" in saved and "torch_dtype" not in saved:
            saved["torch_dtype"] = saved["dtype"]
        elif "torch_dtype" not in saved and (config.get("torch_dtype") or config.get("dtype")):
            saved["torch_dtype"] = config.get("torch_dtype") or config.get("dtype")
        if layout in ("qwen3_moe", "qwen2_moe", "olmoe"):
            saved.setdefault("num_experts", config["num_experts"])
        with open(saved_config_path, "w", encoding="utf-8") as f:
            json.dump(saved, f, indent=2)

        for file in _COPIED_FILES:
            src = os.path.join(model_dir, file)
            if os.path.isfile(src):
                shutil.copy(src, os.path.join(staging_dir, file))
        _make_tokenizer_config_portable(staging_dir)

        if verify:
            _verify_export(staging_dir, target_arch, fused_experts=fused_experts)

        if verify_logits:
            _verify_logits(
                model_dir,
                staging_dir,
                saved,
                target_arch,
                fused_experts=fused_experts,
            )

        if write_gguf_script:
            plan = _build_gguf_plan(
                output_dir,
                saved,
                output_prefix=os.path.basename(output_abs) or "model",
                has_fused_tensors=fused_experts,
            )
            script_path = os.path.join(staging_dir, "convert_to_gguf.sh")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(plan["script"])
            os.chmod(script_path, 0o755)
            modelfile_path = os.path.join(staging_dir, "Modelfile")
            with open(modelfile_path, "w", encoding="utf-8") as f:
                f.write(plan["modelfile"])

        _commit_staged_dir(staging_dir, output_abs)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return output_dir


def _weight_files(model_dir: str):
    """The safetensors files of the model: the ones of its index, or its single file."""
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index, encoding="utf-8") as f:
            return sorted(set(json.load(f)["weight_map"].values()))
    if os.path.exists(os.path.join(model_dir, "model.safetensors")):
        return ["model.safetensors"]
    raise ValueError(f"{model_dir} has no safetensors weights")


def _check_routers(model_dir: str, files, config: Dict[str, Any]) -> None:
    """A fresh merge does not store its routers (random at every load): nothing to export."""
    keys = set()
    for file in files:
        with safe_open(os.path.join(model_dir, file), framework="pt") as handle:
            keys.update(handle.keys())
    missing = [
        i for i in range(config["num_hidden_layers"]) if f"model.layers.{i}.mlp.gate.weight" not in keys
    ]
    if missing:
        raise ValueError(
            f"{model_dir} has no trained routers (layers {missing[:5]}...): train them first "
            "(mixturekit train), the routers of a fresh merge are random"
        )


def _validate_output_dir(model_dir: str, output_dir: str) -> None:
    if os.path.exists(output_dir) and not os.path.isdir(output_dir):
        raise ValueError(f"{output_dir} exists and is not a directory")
    real_model = os.path.realpath(model_dir)
    real_out = os.path.realpath(output_dir)
    try:
        is_ancestor = os.path.commonpath([real_out, real_model]) == real_out
    except ValueError:
        is_ancestor = False
    if real_out == real_model or is_ancestor:
        raise ValueError("Export to another directory than the merged model")
    if os.path.isdir(output_dir) and os.listdir(output_dir):
        previous = os.path.join(output_dir, "config.json")
        architectures = []
        if os.path.isfile(previous):
            try:
                with open(previous, encoding="utf-8") as f:
                    architectures = json.load(f).get("architectures") or []
            except (OSError, json.JSONDecodeError):
                architectures = []
        if not set(architectures) & _NATIVE_MOE_ARCHS:
            raise ValueError(f"{output_dir} is not empty: export to a new directory")


def _commit_staged_dir(staging_dir: str, output_abs: str) -> None:
    """Atomically swaps `staging_dir` into `output_abs`, preserving any previous export on error."""
    if not os.path.exists(output_abs):
        os.replace(staging_dir, output_abs)
        return
    parent_dir = os.path.dirname(output_abs)
    backup_dir = tempfile.mktemp(prefix=".mixturekit-backup-", dir=parent_dir)
    os.replace(output_abs, backup_dir)
    try:
        os.replace(staging_dir, output_abs)
    except BaseException:
        os.replace(backup_dir, output_abs)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)


def _read(path: str, name: str):
    with safe_open(path, framework="pt") as handle:
        return handle.get_tensor(name)
