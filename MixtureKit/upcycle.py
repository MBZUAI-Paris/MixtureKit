"""
DeepSeek-MoE / Qwen3-MoE style Fine-Grained Expert Segmentation & Sparse Upcycling.

Converts a single dense causal LM checkpoint into a MixtureKit ``traditional`` MoE
checkpoint by partitioning every transformer block's MLP intermediate neurons into
fine-grained routed experts (plus an optional always-active shared expert), streaming
tensor-by-tensor so peak memory stays bounded by a single layer's MLP weights.

    from MixtureKit.upcycle import upcycle_dense_to_moe

    out_dir = upcycle_dense_to_moe(
        "Qwen/Qwen3-0.6B",
        "qwen3_upcycled",
        num_splits=4,
        num_experts_per_tok=2,
        split_strategy="importance",
        shared_expert_splits=1,
    )
"""

from __future__ import annotations

import copy
from functools import partial
import gc
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import torch
import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
)
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING

from .MoeExperts import (
    _VALID_ROUTING_STRATEGIES,
    _add_legacy_rope_fields,
    _is_number,
    _make_random_gate,
    _make_tokenizer_config_portable,
    _resolve_build_dtype,
    _validate_model_type,
    write_modeling_files,
)
from ._streaming import (
    ExpertCheckpoint,
    NotStreamable,
    _has_quantization_config,
    _parse_size,
    dtype_kwargs,
    inspect_model_structure,
    write_safetensors,
)

_VALID_SPLIT_STRATEGIES = ("contiguous", "importance")
_VALID_UPCYCLE_ROUTER_INITS = ("none", "uniform", "random")
_DTYPE_STRING_ALIASES = {
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float16": "float16",
    "fp16": "float16",
    "float32": "float32",
    "fp32": "float32",
}


def _suggest_num_splits(intermediate_size: int, shared_expert_splits: int, target: int) -> List[int]:
    """Finds nearby valid ``num_splits`` values such that ``intermediate_size`` is divisible."""
    divisors = set()
    limit = math.isqrt(intermediate_size)
    for d in range(1, limit + 1):
        if intermediate_size % d == 0:
            divisors.add(d)
            divisors.add(intermediate_size // d)
    candidates = [
        d - shared_expert_splits
        for d in divisors
        if d - shared_expert_splits >= 2
    ]
    candidates.sort(key=lambda s: (abs(s - target), s))
    return candidates[:8]


def _extract_config_dtype(config: Any) -> Optional[torch.dtype]:
    """Extracts a floating-point ``torch.dtype`` from a transformers config if present."""
    for attr in ("dtype", "torch_dtype"):
        val = getattr(config, attr, None)
        if isinstance(val, torch.dtype) and val.is_floating_point:
            return val
        if isinstance(val, str):
            cleaned = val.strip().removeprefix("torch.")
            candidate = getattr(torch, cleaned, None)
            if isinstance(candidate, torch.dtype) and candidate.is_floating_point:
                return candidate
    return None


def _resolve_upcycle_dtype(
    torch_dtype: Optional[Union[torch.dtype, str]],
    pre_config: Any,
    text_config: Any,
) -> Tuple[torch.dtype, bool]:
    """
    Returns ``(resolved_dtype, infer_from_weights)``.
    When ``torch_dtype`` is omitted and the config specifies no dtype, returns
    ``(torch.bfloat16, True)`` so the caller can adopt the checkpoint's stored fp dtype.
    """
    if torch_dtype is not None:
        normalized: Union[torch.dtype, str] = torch_dtype
        if isinstance(torch_dtype, str):
            cleaned = torch_dtype.strip().removeprefix("torch.").lower()
            normalized = _DTYPE_STRING_ALIASES.get(cleaned, cleaned)
        resolved = _resolve_build_dtype(normalized)
        if not resolved.is_floating_point:
            raise ValueError(f"torch_dtype must be a floating-point dtype, got {resolved!r}")
        return resolved, False

    for cfg in (text_config, pre_config):
        found = _extract_config_dtype(cfg)
        if found is not None:
            return found, False
    return torch.bfloat16, True


def _resolve_text_model_cls(pre_config: Any, text_config: Any) -> Type[Any]:
    """Selects the text-only causal LM class when upcycling a multimodal checkpoint."""
    if text_config is pre_config:
        return AutoModelForCausalLM
    return MODEL_FOR_CAUSAL_LM_MAPPING.get(type(text_config), AutoModelForCausalLM)


class _InMemoryCheckpoint:
    """
    Fallback checkpoint adapter with the same read interface as ``ExpertCheckpoint``
    for checkpoints that cannot be streamed directly (e.g. ``.bin`` files or models
    defining ``_keep_in_fp32_modules``).
    """

    def __init__(self, model_id: str, model_cls: Type[Any], torch_dtype: torch.dtype):
        self.model_id = model_id
        self.torch_dtype = torch_dtype
        model = model_cls.from_pretrained(
            model_id,
            **dtype_kwargs(torch_dtype),
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        self.model_class_name = type(model).__name__
        self.config = model.config
        self.config.torch_dtype = torch_dtype
        try:
            self.generation_config = GenerationConfig.from_pretrained(model_id).to_dict()
        except OSError:
            self.generation_config = model.generation_config.to_dict()
        self.structure = inspect_model_structure(model)
        self._state_dict: Dict[str, torch.Tensor] = {
            k: v.detach().cpu() for k, v in model.state_dict().items()
        }
        self._shapes = {k: tuple(v.shape) for k, v in self._state_dict.items()}
        self._stored_dtypes = {k: v.dtype for k, v in self._state_dict.items()}
        del model
        gc.collect()

    def __contains__(self, name: str) -> bool:
        return name in self._state_dict

    def names(self) -> List[str]:
        return list(self._state_dict)

    def shape(self, name: str) -> Tuple[int, ...]:
        return self._shapes[name]

    def dtype(self, name: str) -> torch.dtype:
        stored = self._stored_dtypes[name]
        return self.torch_dtype if stored.is_floating_point else stored

    def tensor(self, name: str) -> torch.Tensor:
        t = self._state_dict[name]
        if t.is_floating_point() and t.dtype != self.torch_dtype:
            return t.to(self.torch_dtype)
        return t

    def close(self) -> None:
        self._state_dict.clear()


class _SingleTensorCache:
    """
    1-slot tensor cache so consecutive slices of the same source MLP tensor
    read from safetensors only once while keeping peak RAM at a single tensor.
    """

    def __init__(self, ckpt: Any):
        self._ckpt = ckpt
        self._key: Optional[str] = None
        self._tensor: Optional[torch.Tensor] = None

    def get(self, name: str) -> torch.Tensor:
        if self._key != name:
            self._tensor = None
            self._key = name
            self._tensor = self._ckpt.tensor(name)
        return self._tensor  # type: ignore[return-value]

    def clear(self) -> None:
        self._key = None
        self._tensor = None


def _score_mlp_neurons(
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> torch.Tensor:
    """
    Computes the combined float32 L2 norm of ``(gate_proj[j], up_proj[j], down_proj[:, j])``
    for every intermediate neuron ``j in [0..I)``.
    """
    gate_sq = gate_weight.detach().float().pow(2).sum(dim=1)
    up_sq = up_weight.detach().float().pow(2).sum(dim=1)
    down_sq = down_weight.detach().float().pow(2).sum(dim=0)
    return torch.sqrt(gate_sq + up_sq + down_sq)


def _partition_neurons(
    intermediate_size: int,
    num_splits: int,
    shared_expert_splits: int,
    split_strategy: str,
    importance_scores: Optional[torch.Tensor] = None,
) -> Tuple[Optional[torch.Tensor], List[torch.Tensor]]:
    """
    Partitions neuron indices ``[0..intermediate_size)`` into an optional shared expert
    index tensor and ``num_splits`` disjoint routed expert index tensors of size ``sub_I``.
    """
    total_partitions = num_splits + shared_expert_splits
    if intermediate_size % total_partitions != 0:
        raise ValueError(
            f"intermediate_size ({intermediate_size}) is not divisible by "
            f"total_partitions ({total_partitions})"
        )
    sub_i = intermediate_size // total_partitions

    if split_strategy == "contiguous":
        chunks = [
            torch.arange(k * sub_i, (k + 1) * sub_i, dtype=torch.long)
            for k in range(total_partitions)
        ]
        if shared_expert_splits == 1:
            return chunks[0], chunks[1:]
        return None, chunks

    if split_strategy == "importance":
        if importance_scores is None or importance_scores.shape != (intermediate_size,):
            raise ValueError(
                f"importance_scores must have shape ({intermediate_size},), "
                f"got {None if importance_scores is None else tuple(importance_scores.shape)}"
            )
        order = torch.argsort(importance_scores, descending=True, stable=True)
        if shared_expert_splits == 1:
            shared_idx: Optional[torch.Tensor] = torch.sort(order[:sub_i]).values.contiguous()
            remaining = order[sub_i:]
        else:
            shared_idx = None
            remaining = order

        # Snake interleaving over descending-importance neurons so every routed expert
        # receives balanced cumulative neuron norm.
        grid = remaining.reshape(sub_i, num_splits).clone()
        grid[1::2] = grid[1::2].flip(dims=(1,))
        routed = [torch.sort(grid[:, e]).values.contiguous() for e in range(num_splits)]
        return shared_idx, routed

    raise ValueError(
        f"Invalid split_strategy {split_strategy!r}: must be one of {', '.join(_VALID_SPLIT_STRATEGIES)}"
    )


def _slice_rows(cache: _SingleTensorCache, name: str, idx: torch.Tensor) -> torch.Tensor:
    return cache.get(name).index_select(0, idx).contiguous()


def _slice_cols(cache: _SingleTensorCache, name: str, idx: torch.Tensor) -> torch.Tensor:
    return cache.get(name).index_select(1, idx).contiguous()


def _scale_down_bias(
    cache: _SingleTensorCache,
    name: str,
    scale_denom: float,
    dtype: torch.dtype,
) -> torch.Tensor:
    return (cache.get(name).float() / scale_denom).to(dtype).contiguous()


def _detect_layer_mlp_layout(
    ckpt: Any,
    layers_prefix: str,
    block_id: int,
    intermediate_size: int,
    hidden_size: int,
) -> Tuple[str, Dict[str, str]]:
    """
    Validates and identifies the MLP layout of block ``block_id``.
    Returns ``(layout_kind, rel_to_full_key)`` where ``layout_kind`` is either
    ``"swiglu"`` (``gate_proj`` / ``up_proj`` / ``down_proj``) or ``"fused_swiglu"``
    (``gate_up_proj`` / ``down_proj``).
    """
    mlp_prefix = f"{layers_prefix}.{block_id}.mlp."
    rel_map: Dict[str, str] = {}
    for name in ckpt.names():
        if name.startswith(mlp_prefix):
            rel_map[name[len(mlp_prefix) :]] = name

    if not rel_map:
        raise ValueError(
            f"Block {block_id} has no parameters under '{mlp_prefix}': "
            "sparse upcycling requires standard decoder blocks with an '.mlp' submodule."
        )

    if {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}.issubset(rel_map):
        allowed = {
            "gate_proj.weight",
            "gate_proj.bias",
            "up_proj.weight",
            "up_proj.bias",
            "down_proj.weight",
            "down_proj.bias",
        }
        unknown = sorted(set(rel_map) - allowed)
        if unknown:
            raise ValueError(
                f"Block {block_id} MLP contains unsupported parameters for upcycling: {unknown}"
            )
        for proj in ("gate_proj.weight", "up_proj.weight"):
            shape = ckpt.shape(rel_map[proj])
            if shape != (intermediate_size, hidden_size):
                raise ValueError(
                    f"Expected '{rel_map[proj]}' to have shape ({intermediate_size}, {hidden_size}), "
                    f"got {shape}"
                )
        down_shape = ckpt.shape(rel_map["down_proj.weight"])
        if down_shape != (hidden_size, intermediate_size):
            raise ValueError(
                f"Expected '{rel_map['down_proj.weight']}' to have shape "
                f"({hidden_size}, {intermediate_size}), got {down_shape}"
            )
        for proj_bias in ("gate_proj.bias", "up_proj.bias"):
            if proj_bias in rel_map and ckpt.shape(rel_map[proj_bias]) != (intermediate_size,):
                raise ValueError(
                    f"Expected '{rel_map[proj_bias]}' to have shape ({intermediate_size},), "
                    f"got {ckpt.shape(rel_map[proj_bias])}"
                )
        if "down_proj.bias" in rel_map and ckpt.shape(rel_map["down_proj.bias"]) != (hidden_size,):
            raise ValueError(
                f"Expected '{rel_map['down_proj.bias']}' to have shape ({hidden_size},), "
                f"got {ckpt.shape(rel_map['down_proj.bias'])}"
            )
        return "swiglu", rel_map

    if {"gate_up_proj.weight", "down_proj.weight"}.issubset(rel_map):
        allowed = {
            "gate_up_proj.weight",
            "gate_up_proj.bias",
            "down_proj.weight",
            "down_proj.bias",
        }
        unknown = sorted(set(rel_map) - allowed)
        if unknown:
            raise ValueError(
                f"Block {block_id} MLP contains unsupported parameters for upcycling: {unknown}"
            )
        gu_shape = ckpt.shape(rel_map["gate_up_proj.weight"])
        if gu_shape != (2 * intermediate_size, hidden_size):
            raise ValueError(
                f"Expected '{rel_map['gate_up_proj.weight']}' to have shape "
                f"({2 * intermediate_size}, {hidden_size}), got {gu_shape}"
            )
        down_shape = ckpt.shape(rel_map["down_proj.weight"])
        if down_shape != (hidden_size, intermediate_size):
            raise ValueError(
                f"Expected '{rel_map['down_proj.weight']}' to have shape "
                f"({hidden_size}, {intermediate_size}), got {down_shape}"
            )
        if "gate_up_proj.bias" in rel_map and ckpt.shape(rel_map["gate_up_proj.bias"]) != (
            2 * intermediate_size,
        ):
            raise ValueError(
                f"Expected '{rel_map['gate_up_proj.bias']}' to have shape "
                f"({2 * intermediate_size},), got {ckpt.shape(rel_map['gate_up_proj.bias'])}"
            )
        if "down_proj.bias" in rel_map and ckpt.shape(rel_map["down_proj.bias"]) != (hidden_size,):
            raise ValueError(
                f"Expected '{rel_map['down_proj.bias']}' to have shape ({hidden_size},), "
                f"got {ckpt.shape(rel_map['down_proj.bias'])}"
            )
        return "fused_swiglu", rel_map

    raise ValueError(
        f"Unsupported MLP structure in block {block_id}: found parameters {sorted(rel_map)}. "
        "Expected SwiGLU/GeGLU (gate_proj, up_proj, down_proj) or fused (gate_up_proj, down_proj)."
    )


def upcycle_dense_to_moe(
    model_id: str,
    model_type: str,
    *,
    num_splits: int = 4,
    num_experts_per_tok: int = 2,
    split_strategy: str = "importance",
    shared_expert_splits: int = 0,
    router_init: str = "random",
    router_seed: int = 42,
    routing_strategy: str = "topk_softmax",
    alpha: float = 0.01,
    router_z_loss_coef: float = 0.0,
    router_bias_update_speed: float = 0.0,
    torch_dtype: Optional[Union[torch.dtype, str]] = None,
    dtype: Optional[Union[torch.dtype, str]] = None,
    output_dir: Optional[str] = None,
    max_shard_size: Union[int, str] = 5 * 1024**3,
) -> str:
    """
    Upcycles a dense causal LM into a fine-grained ``traditional`` MixtureKit MoE model
    by segmenting each transformer block's MLP intermediate neurons into ``num_splits``
    routed experts (plus an optional always-active shared expert).

    Parameters
    ----------
    model_id: str
        Hugging Face Hub repo ID or local directory of the source dense model.
    model_type: str
        Safe Python identifier for the upcycled MoE model type (must not collide with
        existing transformers model types).
    num_splits: int, default=4
        Number of routed experts per layer (``>= 2``).
    num_experts_per_tok: int, default=2
        Active routed experts per token (``1 <= num_experts_per_tok <= num_splits``).
    split_strategy: str, default="importance"
        ``"contiguous"`` splits ``[0..I)`` into contiguous blocks; ``"importance"`` scores
        neurons by float32 L2 norm across ``(gate_proj, up_proj, down_proj)``, assigns the
        highest-importance neurons to ``shared_expert`` (when enabled), and distributes the
        remaining neurons via snake interleaving for balanced expert norms.
    shared_expert_splits: int, default=0
        ``0`` disables the shared expert; ``1`` reserves one split of size ``sub_I`` for
        an always-active ``mlp.shared_expert`` (matching ``TraditionalMoE``).
    router_init: str, default="random"
        Router gate initialization: ``"none"`` (omit ``gate.weight``), ``"uniform"``
        (zeros), or ``"random"`` (seeded normal with ``initializer_range``).
    router_seed: int, default=42
        Random seed used when ``router_init="random"``.
    routing_strategy: str, default="topk_softmax"
        Router gating normalization order: ``"topk_softmax"`` or ``"softmax_topk"``.
    alpha: float, default=0.01
        Switch load-balancing auxiliary loss coefficient.
    router_z_loss_coef: float, default=0.0
        ST-MoE router z-loss coefficient.
    router_bias_update_speed: float, default=0.0
        DeepSeek-V3 auxiliary-loss-free load-balancing bias update speed (gamma).
    torch_dtype: torch.dtype, optional
        Output weight dtype; when ``None``, preserves the source model's dtype.
    output_dir: str, optional
        Output checkpoint directory (defaults to ``models_merge/<model_type>``).
    max_shard_size: int or str, default=5 GiB
        Maximum size of each safetensors shard.

    Returns
    -------
    str
        Path to the written MixtureKit MoE checkpoint directory.
    """
    # ------------------------------------------------------------------
    # 1. Validate inputs
    # ------------------------------------------------------------------
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError(f"model_id must be a non-empty string, got {model_id!r}")

    _validate_model_type(model_type, check_collision=True)

    if isinstance(num_splits, bool) or not isinstance(num_splits, int) or num_splits < 2:
        raise ValueError(f"num_splits must be an integer >= 2, got {num_splits!r}")

    if (
        isinstance(num_experts_per_tok, bool)
        or not isinstance(num_experts_per_tok, int)
        or not (1 <= num_experts_per_tok <= num_splits)
    ):
        raise ValueError(
            f"num_experts_per_tok ({num_experts_per_tok!r}) must be an integer between 1 and {num_splits}"
        )

    if split_strategy not in _VALID_SPLIT_STRATEGIES:
        raise ValueError(
            f"Invalid split_strategy {split_strategy!r}: "
            f"must be one of {', '.join(_VALID_SPLIT_STRATEGIES)}"
        )

    if (
        isinstance(shared_expert_splits, bool)
        or not isinstance(shared_expert_splits, int)
        or shared_expert_splits not in (0, 1)
    ):
        raise ValueError(
            f"shared_expert_splits must be 0 or 1 to match TraditionalMoE "
            f"(where shared_expert shares intermediate_size = sub_I with each routed expert), "
            f"got {shared_expert_splits!r}"
        )

    if router_init not in _VALID_UPCYCLE_ROUTER_INITS:
        raise ValueError(
            f"Invalid router_init {router_init!r}: "
            f"must be one of {', '.join(_VALID_UPCYCLE_ROUTER_INITS)}"
        )

    if isinstance(router_seed, bool) or not isinstance(router_seed, int):
        raise ValueError(f"router_seed must be an integer, got {router_seed!r}")

    if routing_strategy not in _VALID_ROUTING_STRATEGIES:
        raise ValueError(
            f"Invalid routing_strategy {routing_strategy!r}: "
            f"must be one of {', '.join(_VALID_ROUTING_STRATEGIES)}"
        )

    if not _is_number(alpha) or alpha < 0:
        raise ValueError(f"alpha must be a non-negative finite number, got {alpha!r}")

    if not _is_number(router_z_loss_coef) or router_z_loss_coef < 0:
        raise ValueError(
            f"router_z_loss_coef must be a non-negative finite number, got {router_z_loss_coef!r}"
        )

    if not _is_number(router_bias_update_speed) or router_bias_update_speed < 0:
        raise ValueError(
            f"router_bias_update_speed must be a non-negative finite number, "
            f"got {router_bias_update_speed!r}"
        )

    _parse_size(max_shard_size)

    if output_dir is not None:
        if not isinstance(output_dir, str) or not output_dir.strip():
            raise ValueError(f"output_dir must be a non-empty string, got {output_dir!r}")
        resolved_output_dir = output_dir
    else:
        resolved_output_dir = os.path.join("models_merge", model_type)

    if os.path.exists(resolved_output_dir) and not os.path.isdir(resolved_output_dir):
        raise ValueError(f"output_dir ({resolved_output_dir!r}) exists and is not a directory")

    if os.path.isdir(model_id):
        real_src = os.path.realpath(model_id)
        real_out = os.path.realpath(resolved_output_dir)
        try:
            is_ancestor = os.path.commonpath([real_out, real_src]) == real_out
        except ValueError:
            is_ancestor = False
        if real_out == real_src or is_ancestor:
            raise ValueError(
                f"output_dir ({resolved_output_dir!r}) must be different from source model_id ({model_id!r})"
            )

    if torch_dtype is not None and dtype is not None:
        dt_a, _ = _resolve_upcycle_dtype(torch_dtype, None, None)
        dt_b, _ = _resolve_upcycle_dtype(dtype, None, None)
        if dt_a != dt_b:
            raise ValueError(
                f"Conflicting torch_dtype ({torch_dtype!r}) and dtype ({dtype!r}) arguments"
            )
    requested_dtype = torch_dtype if torch_dtype is not None else dtype

    # Load and validate model config
    pre_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if _has_quantization_config(pre_config):
        raise ValueError(
            f"{model_id} is a quantized checkpoint (quantization_config is set): "
            "upcycling quantized checkpoints is not supported; dequantize the model first."
        )

    text_config = (
        pre_config.get_text_config() if hasattr(pre_config, "get_text_config") else pre_config
    )
    if getattr(pre_config, "moe_method", None) or getattr(text_config, "moe_method", None):
        raise ValueError(
            f"{model_id} is already a MixtureKit MoE model; upcycle_dense_to_moe expects a dense model."
        )

    intermediate_size = getattr(text_config, "intermediate_size", None)
    if (
        isinstance(intermediate_size, bool)
        or not isinstance(intermediate_size, int)
        or intermediate_size <= 0
    ):
        raise ValueError(
            f"{model_id} config does not define a valid positive integer 'intermediate_size' "
            f"(got {intermediate_size!r})."
        )

    total_partitions = num_splits + shared_expert_splits
    if intermediate_size % total_partitions != 0:
        suggestions = _suggest_num_splits(intermediate_size, shared_expert_splits, num_splits)
        suggestion_text = (
            f" Suggested num_splits values for shared_expert_splits={shared_expert_splits}: {suggestions}."
            if suggestions
            else ""
        )
        raise ValueError(
            f"intermediate_size ({intermediate_size}) is not divisible by "
            f"total_partitions = num_splits ({num_splits}) + shared_expert_splits ({shared_expert_splits}) "
            f"= {total_partitions} (remainder {intermediate_size % total_partitions}).{suggestion_text}"
        )
    sub_i = intermediate_size // total_partitions

    resolved_dtype, infer_from_weights = _resolve_upcycle_dtype(
        requested_dtype, pre_config, text_config
    )
    model_cls = _resolve_text_model_cls(pre_config, text_config)

    # ------------------------------------------------------------------
    # 2. Open checkpoint (streaming preferred, clean fallback if needed)
    # ------------------------------------------------------------------
    ckpt: Any = None
    cache: Optional[_SingleTensorCache] = None
    try:
        try:
            ckpt = ExpertCheckpoint(model_id, model_cls, resolved_dtype)
        except NotStreamable as reason:
            reason_str = str(reason).lower()
            if "quantized" in reason_str or "fp8" in reason_str:
                raise ValueError(str(reason)) from reason
            ckpt = _InMemoryCheckpoint(model_id, model_cls, resolved_dtype)

        if infer_from_weights:
            stored_fp = next(
                (dt for dt in ckpt._stored_dtypes.values() if dt.is_floating_point),
                None,
            )
            if stored_fp is not None:
                resolved_dtype = stored_fp
                ckpt.torch_dtype = resolved_dtype
                ckpt.config.torch_dtype = resolved_dtype

        model_class_name = ckpt.model_class_name
        config_class_name = type(ckpt.config).__name__
        for cls_name in (model_class_name, config_class_name):
            if not hasattr(transformers, cls_name):
                raise ValueError(
                    f"{cls_name} is not a transformers class: models with custom (remote) "
                    "code are not supported."
                )

        ckpt_config_dict = ckpt.config.to_dict()
        text_cfg_dict = ckpt_config_dict.get("text_config") or ckpt_config_dict
        hidden_size = int(text_cfg_dict["hidden_size"])
        n_blocks = int(text_cfg_dict.get("n_layer", text_cfg_dict["num_hidden_layers"]))
        init_std = float(text_cfg_dict.get("initializer_range", 0.02))
        layers_prefix = ckpt.structure.get("layers_prefix") or "model.layers"

        # ------------------------------------------------------------------
        # 3. Detect MLP layout and compute per-layer neuron partition indices
        # ------------------------------------------------------------------
        layer_layouts: Dict[int, Tuple[str, Dict[str, str]]] = {}
        layer_partitions: Dict[int, Tuple[Optional[torch.Tensor], List[torch.Tensor]]] = {}
        mlp_param_to_layer: Dict[str, Tuple[int, str]] = {}

        for block_id in range(n_blocks):
            layout_kind, rel_map = _detect_layer_mlp_layout(
                ckpt, layers_prefix, block_id, intermediate_size, hidden_size
            )
            layer_layouts[block_id] = (layout_kind, rel_map)
            for rel_name, full_name in rel_map.items():
                mlp_param_to_layer[full_name] = (block_id, rel_name)

            if split_strategy == "importance":
                if layout_kind == "swiglu":
                    gate_w = ckpt.tensor(rel_map["gate_proj.weight"])
                    up_w = ckpt.tensor(rel_map["up_proj.weight"])
                    down_w = ckpt.tensor(rel_map["down_proj.weight"])
                    scores = _score_mlp_neurons(gate_w, up_w, down_w)
                    del gate_w, up_w, down_w
                else:
                    gu_w = ckpt.tensor(rel_map["gate_up_proj.weight"])
                    down_w = ckpt.tensor(rel_map["down_proj.weight"])
                    scores = _score_mlp_neurons(
                        gu_w[:intermediate_size],
                        gu_w[intermediate_size:],
                        down_w,
                    )
                    del gu_w, down_w
            else:
                scores = None

            layer_partitions[block_id] = _partition_neurons(
                intermediate_size=intermediate_size,
                num_splits=num_splits,
                shared_expert_splits=shared_expert_splits,
                split_strategy=split_strategy,
                importance_scores=scores,
            )
            del scores

        # ------------------------------------------------------------------
        # 4. Build streaming write plan (non-MLP + sliced MLP + gates/biases)
        # ------------------------------------------------------------------
        cache = _SingleTensorCache(ckpt)
        plan: List[Tuple[str, Tuple[int, ...], torch.dtype, Any]] = []
        has_shared_expert = shared_expert_splits == 1

        def _append_mlp_slice_entries(
            src_name: str,
            rel_name: str,
            block_id: int,
            out_prefix_for_expert: Any,
            shared_prefix: str,
        ) -> None:
            shared_idx, routed_indices = layer_partitions[block_id]
            out_dtype = ckpt.dtype(src_name)
            targets: List[Tuple[str, torch.Tensor]] = [
                (out_prefix_for_expert(e), routed_indices[e]) for e in range(num_splits)
            ]
            if has_shared_expert and shared_idx is not None:
                targets.append((shared_prefix, shared_idx))

            if rel_name in ("gate_proj.weight", "up_proj.weight"):
                out_shape = (sub_i, hidden_size)
                for prefix, idx in targets:
                    plan.append(
                        (
                            f"{prefix}.{rel_name}",
                            out_shape,
                            out_dtype,
                            partial(_slice_rows, cache, src_name, idx),
                        )
                    )
            elif rel_name in ("gate_proj.bias", "up_proj.bias"):
                out_shape = (sub_i,)
                for prefix, idx in targets:
                    plan.append(
                        (
                            f"{prefix}.{rel_name}",
                            out_shape,
                            out_dtype,
                            partial(_slice_rows, cache, src_name, idx),
                        )
                    )
            elif rel_name == "gate_up_proj.weight":
                out_shape = (2 * sub_i, hidden_size)
                for prefix, idx in targets:
                    fused_idx = torch.cat([idx, idx + intermediate_size], dim=0).contiguous()
                    plan.append(
                        (
                            f"{prefix}.{rel_name}",
                            out_shape,
                            out_dtype,
                            partial(_slice_rows, cache, src_name, fused_idx),
                        )
                    )
            elif rel_name == "gate_up_proj.bias":
                out_shape = (2 * sub_i,)
                for prefix, idx in targets:
                    fused_idx = torch.cat([idx, idx + intermediate_size], dim=0).contiguous()
                    plan.append(
                        (
                            f"{prefix}.{rel_name}",
                            out_shape,
                            out_dtype,
                            partial(_slice_rows, cache, src_name, fused_idx),
                        )
                    )
            elif rel_name == "down_proj.weight":
                out_shape = (hidden_size, sub_i)
                for prefix, idx in targets:
                    plan.append(
                        (
                            f"{prefix}.{rel_name}",
                            out_shape,
                            out_dtype,
                            partial(_slice_cols, cache, src_name, idx),
                        )
                    )
            elif rel_name == "down_proj.bias":
                out_shape = (hidden_size,)
                denom = float(num_experts_per_tok)
                for prefix, _ in targets:
                    plan.append(
                        (
                            f"{prefix}.{rel_name}",
                            out_shape,
                            out_dtype,
                            partial(_scale_down_bias, cache, src_name, denom, out_dtype),
                        )
                    )
            else:
                raise ValueError(f"Unhandled MLP parameter '{src_name}'")

        for name in ckpt.names():
            if name in mlp_param_to_layer:
                block_id, rel_name = mlp_param_to_layer[name]
                mlp_base = f"{layers_prefix}.{block_id}.mlp"
                _append_mlp_slice_entries(
                    src_name=name,
                    rel_name=rel_name,
                    block_id=block_id,
                    out_prefix_for_expert=lambda e, b=mlp_base: f"{b}.experts.{e}",
                    shared_prefix=f"{mlp_base}.shared_expert",
                )
            else:
                plan.append(
                    (name, ckpt.shape(name), ckpt.dtype(name), partial(ckpt.tensor, name))
                )

        # Shared expert gate weights (zero-initialized -> sigmoid(0) = 0.5)
        if has_shared_expert:
            shared_gate_shape = (1, hidden_size)
            zero_shared_gate = lambda s=shared_gate_shape, d=resolved_dtype: torch.zeros(
                s, dtype=d
            )
            for block_id in range(n_blocks):
                plan.append(
                    (
                        f"{layers_prefix}.{block_id}.mlp.shared_expert_gate.weight",
                        shared_gate_shape,
                        resolved_dtype,
                        zero_shared_gate,
                    )
                )

        # Router gate weights
        if router_init == "uniform":
            gate_shape = (num_splits, hidden_size)
            zero_gate = lambda s=gate_shape, d=resolved_dtype: torch.zeros(s, dtype=d)
            for block_id in range(n_blocks):
                plan.append(
                    (
                        f"{layers_prefix}.{block_id}.mlp.gate.weight",
                        gate_shape,
                        resolved_dtype,
                        zero_gate,
                    )
                )
        elif router_init == "random":
            gate_shape = (num_splits, hidden_size)
            for block_id in range(n_blocks):
                plan.append(
                    (
                        f"{layers_prefix}.{block_id}.mlp.gate.weight",
                        gate_shape,
                        resolved_dtype,
                        partial(
                            _make_random_gate,
                            num_splits,
                            hidden_size,
                            init_std,
                            router_seed + block_id,
                            resolved_dtype,
                        ),
                    )
                )

        # Auxiliary-loss-free load-balancing router bias buffers
        bias_speed = float(router_bias_update_speed)
        if bias_speed > 0.0:
            bias_shape = (num_splits,)
            zero_bias = lambda s=bias_shape: torch.zeros(s, dtype=torch.float32)
            for block_id in range(n_blocks):
                plan.append(
                    (
                        f"{layers_prefix}.{block_id}.mlp.e_score_correction_bias",
                        bias_shape,
                        torch.float32,
                        zero_bias,
                    )
                )

        # ------------------------------------------------------------------
        # 5. Build config.json and write checkpoint atomically
        # ------------------------------------------------------------------
        moe_config = copy.deepcopy(ckpt_config_dict)
        moe_config.pop("_attn_implementation_autoset", None)
        moe_config.pop("quantization_config", None)
        if isinstance(moe_config.get("text_config"), dict):
            moe_config["text_config"].pop("_attn_implementation_autoset", None)
            moe_config["text_config"].pop("quantization_config", None)
            moe_config["text_config"]["intermediate_size"] = sub_i

        dtype_str = str(resolved_dtype).removeprefix("torch.")
        moe_config["torch_dtype"] = dtype_str
        if "dtype" in moe_config:
            moe_config["dtype"] = dtype_str

        # Preserve tie_word_embeddings from the text config when unwrapping multimodal models
        tie_emb = getattr(text_config, "tie_word_embeddings", None)
        if tie_emb is not None:
            moe_config["tie_word_embeddings"] = bool(tie_emb)
            if isinstance(moe_config.get("text_config"), dict):
                moe_config["text_config"]["tie_word_embeddings"] = bool(tie_emb)

        expert_names = [f"split_{i}" for i in range(num_splits)]
        moe_config.update(
            {
                "intermediate_size": sub_i,
                "model_type": model_type,
                "architectures": ["MixtureKitForCausalLM"],
                "auto_map": {
                    "AutoConfig": f"configuration_{model_type}.MixtureKitConfig",
                    "AutoModelForCausalLM": f"modeling_{model_type}.MixtureKitForCausalLM",
                },
                "base_model_class": model_class_name,
                "moe_method": "traditional",
                "num_experts": num_splits,
                "num_experts_per_tok": num_experts_per_tok,
                "has_shared_expert": has_shared_expert,
                "expert_names": expert_names,
                "expert_model_ids": [model_id] * num_splits,
                "expert_is_local": [os.path.isdir(model_id)] * num_splits,
                "alpha": float(alpha),
                "router_z_loss_coef": float(router_z_loss_coef),
                "router_bias_update_speed": bias_speed,
                "router_init": router_init,
                "routing_strategy": routing_strategy,
                "router_layers": ["mlp"],
                "router_layers_index": list(range(n_blocks)),
                "upcycle_source_model_id": model_id,
                "upcycle_split_strategy": split_strategy,
                "upcycle_source_intermediate_size": intermediate_size,
                "upcycle_shared_expert_splits": shared_expert_splits,
                "_name_or_path": "",
            }
        )
        if bias_speed > 0.0:
            moe_config["use_router_bias"] = True
        _add_legacy_rope_fields(moe_config, config_class_name)

        generation_config = {
            k: v for k, v in ckpt.generation_config.items() if v is not None
        }

        os.makedirs(resolved_output_dir, exist_ok=True)
        write_safetensors(resolved_output_dir, plan, max_shard_size=max_shard_size)
    finally:
        if cache is not None:
            cache.clear()
        if ckpt is not None:
            ckpt.close()
        gc.collect()

    # Copy tokenizer & make config portable across transformers 4/5.
    # For local checkpoints, copy tokenizer files directly so custom/fast tokenizers are
    # preserved byte-for-byte without re-instantiation side effects across transformers versions.
    _tokenizer_files = (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.model",
        "tokenizer.model.v3",
        "tekken.json",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
        "chat_template.jinja",
        "chat_template.json",
    )
    copied_tokenizer = False
    if os.path.isdir(model_id):
        import shutil

        for fname in _tokenizer_files:
            src_tok = os.path.join(model_id, fname)
            if os.path.isfile(src_tok):
                shutil.copy2(src_tok, os.path.join(resolved_output_dir, fname))
                copied_tokenizer = True
    if not copied_tokenizer:
        AutoTokenizer.from_pretrained(model_id, trust_remote_code=True).save_pretrained(
            resolved_output_dir
        )
    _make_tokenizer_config_portable(resolved_output_dir)

    # Write modeling_<model_type>.py and configuration_<model_type>.py
    write_modeling_files(resolved_output_dir, model_type, model_class_name, config_class_name)

    with open(os.path.join(resolved_output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(moe_config, f, indent=1)

    with open(
        os.path.join(resolved_output_dir, "generation_config.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(generation_config, f, indent=1)

    mixturekit_config = {
        "upcycled_from": model_id,
        "model_id": model_id,
        "model_type": model_type,
        "moe_method": "traditional",
        "num_splits": num_splits,
        "num_experts": num_splits,
        "num_experts_per_tok": num_experts_per_tok,
        "split_strategy": split_strategy,
        "shared_expert_splits": shared_expert_splits,
        "has_shared_expert": has_shared_expert,
        "source_intermediate_size": intermediate_size,
        "intermediate_size": sub_i,
        "router_init": router_init,
        "router_seed": router_seed,
        "routing_strategy": routing_strategy,
        "alpha": float(alpha),
        "router_z_loss_coef": float(router_z_loss_coef),
        "router_bias_update_speed": bias_speed,
        "experts": [
            {"expert_name": f"split_{i}", "model_id": model_id} for i in range(num_splits)
        ],
    }
    with open(
        os.path.join(resolved_output_dir, "mixturekit_config.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(mixturekit_config, f, indent=2)

    return resolved_output_dir
