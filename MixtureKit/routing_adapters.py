"""
Universal Routing Adapter architecture and global registry for MixtureKit.

Provides a clean, extensible :class:`RoutingAdapter` abstraction so MixtureKit's routing
tracer, visualizer, Studio, and SteerMoE test-time expert steering work seamlessly across:

- MixtureKit merged models (``traditional``, ``btx``, ``bts``) and exported checkpoints
- Native Hugging Face MoE architectures across Transformers 4.x and 5.x
  (Mixtral, Qwen2-MoE, Qwen3-MoE, OLMoE, DeepSeek-V2/V3, Granite-MoE, Phi-3.5-MoE,
  DBRX, Switch Transformers, JetMoE, Gemma-4 MoE, Llama-4 MoE, and more)
- Arbitrary custom PyTorch ``nn.Module`` MoE models without a Hugging Face config

Custom model families can plug in via :func:`register_routing_adapter`::

    from MixtureKit.routing_adapters import RoutingAdapter, register_routing_adapter

    class MyMoeAdapter(RoutingAdapter):
        name = "my_moe"
        def can_handle(self, model) -> bool: ...
        def find_router_modules(self, model): ...

    register_routing_adapter(MyMoeAdapter(), priority=80)
"""

from __future__ import annotations

import inspect
import math
import re
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "RoutingAdapter",
    "MixtureKitBTXTraditionalAdapter",
    "MixtureKitBTSAdapter",
    "NativeHFMoeAdapter",
    "GenericPyTorchMoeAdapter",
    "register_routing_adapter",
    "unregister_routing_adapter",
    "list_routing_adapters",
    "detect_routing_adapter",
    "compute_routing_weights",
]

_VALID_STRATEGIES = frozenset({"topk_softmax", "softmax_topk", "sigmoid_topk"})

_KNOWN_HF_MOE_MODEL_TYPES = frozenset(
    {
        "mixtral",
        "qwen2_moe",
        "qwen3_moe",
        "qwen3_next",
        "qwen3_5_moe",
        "olmoe",
        "flex_olmo",
        "deepseek_v2",
        "deepseek_v3",
        "granitemoe",
        "granitemoeshared",
        "granitemoehybrid",
        "phimoe",
        "dbrx",
        "switch_transformers",
        "jetmoe",
        "gemma4",
        "gemma4_text",
        "llama4",
        "llama4_text",
        "arctic",
        "jamba",
        "bamba",
        "minimax",
        "ernie4_5_moe",
        "glm4_moe",
        "gpt_oss",
        "nemotron_h",
        "hunyuan_v1_moe",
        "dots1",
        "bailing_moe",
        "afmoe",
        "lfm2_moe",
    }
)

_SOFTMAX_TOPK_MODEL_TYPES = frozenset(
    {
        "qwen2_moe",
        "qwen3_moe",
        "qwen3_next",
        "qwen3_5_moe",
        "olmoe",
        "flex_olmo",
        "mixtral",
        "granitemoe",
        "granitemoeshared",
        "granitemoehybrid",
        "phimoe",
        "dbrx",
        "deepseek_v2",
        "switch_transformers",
    }
)

_SIGMOID_TOPK_MODEL_TYPES = frozenset(
    {
        "deepseek_v3",
        "llama4",
        "llama4_text",
    }
)

_NUM_EXPERTS_ATTRS = (
    "num_experts",
    "num_local_experts",
    "n_routed_experts",
    "num_routed_experts",
    "moe_num_experts",
)

_TOP_K_ATTRS = (
    "num_experts_per_tok",
    "top_k",
    "num_selected_experts",
    "moe_top_k",
)

# Path segments that indicate attention or non-MoE components to skip when discovering native HF routers.
_SKIP_PATH_SEGMENTS = frozenset(
    {
        "self_attn",
        "self_attention",
        "attn",
        "attention",
        "cross_attn",
        "cross_attention",
        "linear_attn",
        "mha",
        "shared_expert",
        "shared_experts",
        "shared_expert_gate",
        "vision_tower",
        "vision_model",
        "visual",
        "multi_modal_projector",
    }
)

_SKIP_LEAF_NAMES = frozenset(
    {
        "shared_expert_gate",
        "gate_proj",
        "up_proj",
        "down_proj",
        "lm_head",
        "embed_tokens",
    }
)

_LAYER_INDEX_RE = re.compile(
    r"(?:^|\.)(?:layers|layer|h|blocks|block|decoder_layers|encoder_layers)\.(\d+)(?:\.|$)"
)


# ---------------------------------------------------------------------------
# Routing math
# ---------------------------------------------------------------------------


def _validate_top_p(top_p: Optional[float]) -> Optional[float]:
    if top_p is None:
        return None
    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or top_p <= 0.0
        or top_p > 1.0
    ):
        raise ValueError(
            f"top_p must be None or a finite number in (0.0, 1.0], got {top_p!r}"
        )
    return float(top_p)


def _apply_top_p_mask(
    top_ids: torch.Tensor,
    top_weights: torch.Tensor,
    cum_probs: torch.Tensor,
    top_p: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Keeps the smallest sorted prefix whose cumulative probability >= top_p (at least 1)."""
    if top_weights.shape[-1] <= 1:
        return top_ids, top_weights
    order = cum_probs.argsort(dim=-1, descending=True, stable=True)
    top_ids = top_ids.gather(-1, order)
    top_weights = top_weights.gather(-1, order)
    sorted_probs = cum_probs.gather(-1, order)
    cumsum = sorted_probs.cumsum(dim=-1)
    keep_mask = torch.ones_like(top_weights, dtype=torch.bool)
    keep_mask[..., 1:] = cumsum[..., :-1] < top_p
    top_weights = top_weights.masked_fill(~keep_mask, 0.0)
    return top_ids, top_weights


def _safe_row_normalize(weights: torch.Tensor) -> torch.Tensor:
    total = weights.sum(dim=-1, keepdim=True)
    return torch.where(
        total > 0,
        weights / total.clamp(min=1e-20),
        torch.zeros_like(weights),
    )


def compute_routing_weights(
    logits: torch.Tensor,
    *,
    top_k: int,
    strategy: str = "topk_softmax",
    top_p: Optional[float] = None,
    score_bias: Optional[torch.Tensor] = None,
    renorm_topk: bool = True,
) -> torch.Tensor:
    """
    Computes dense float32 expert routing weights of shape ``logits.shape`` from raw router logits.

    Parameters
    ----------
    logits: torch.Tensor
        Raw router logits of shape ``(..., num_experts)``.
    top_k: int
        Number of active experts selected per token (clamped to ``[1, num_experts]``).
    strategy: str, default="topk_softmax"
        One of:

        - ``"topk_softmax"``: select top-k (optionally using ``logits + score_bias``),
          apply softmax over the selected top-k logits, and scatter to ``(..., E)``.
        - ``"softmax_topk"``: softmax over all experts first, select top-k (optionally
          using ``probs + score_bias`` or nucleus ``top_p``), and optionally renormalize
          top-k weights (``renorm_topk=True``).
        - ``"sigmoid_topk"``: sigmoid over all logits, select top-k using
          ``scores + score_bias`` (DeepSeek-V3 / Llama-4 style), scatter unbiased
          ``scores``, and renormalize top-k weights so rows sum to 1.
    top_p: float, optional
        Adaptive nucleus routing threshold in ``(0, 1]``. Keeps the smallest descending
        probability prefix whose cumulative probability is at least ``top_p`` (at least
        1 expert, at most ``top_k``).
    score_bias: torch.Tensor, optional
        Additive selection bias of shape ``(num_experts,)`` (e.g., DeepSeek-V3
        ``e_score_correction_bias``). Used only for expert selection, never for weights.
    renorm_topk: bool, default=True
        Whether to renormalize selected top-k weights so each non-degenerate row sums to 1.0.

    Returns
    -------
    torch.Tensor
        Float32 tensor of shape ``logits.shape``.
    """
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"logits must be a torch.Tensor, got {type(logits).__name__}")
    if logits.ndim < 1 or logits.shape[-1] < 1:
        raise ValueError(f"logits must have shape (..., num_experts) with num_experts >= 1, got {tuple(logits.shape)}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k must be a positive integer, got {top_k!r}")
    if strategy not in _VALID_STRATEGIES:
        raise ValueError(
            f"strategy must be one of {sorted(_VALID_STRATEGIES)}, got {strategy!r}"
        )
    top_p = _validate_top_p(top_p)

    logits_f = logits.float()
    num_experts = logits_f.shape[-1]
    k = min(int(top_k), num_experts)
    neg_inf = torch.isneginf(logits_f)
    bias = (
        score_bias.to(device=logits_f.device, dtype=logits_f.dtype)
        if score_bias is not None
        else None
    )

    if strategy == "topk_softmax":
        selection_scores = logits_f + bias if bias is not None else logits_f
        if neg_inf.any():
            selection_scores = selection_scores.masked_fill(neg_inf, float("-inf"))
        top_ids = selection_scores.topk(k, dim=-1).indices
        if top_p is None:
            if renorm_topk:
                top_logits = logits_f.gather(-1, top_ids)
                top_weights = torch.nan_to_num(F.softmax(top_logits, dim=-1), nan=0.0)
                top_weights = _safe_row_normalize(top_weights)
            else:
                full_probs = torch.nan_to_num(F.softmax(logits_f, dim=-1), nan=0.0)
                top_weights = full_probs.gather(-1, top_ids)
        else:
            full_probs = torch.nan_to_num(F.softmax(logits_f, dim=-1), nan=0.0)
            top_weights = full_probs.gather(-1, top_ids)
            top_ids, top_weights = _apply_top_p_mask(top_ids, top_weights, top_weights, top_p)
            if renorm_topk:
                top_weights = _safe_row_normalize(top_weights)

    elif strategy == "softmax_topk":
        probs = torch.nan_to_num(F.softmax(logits_f, dim=-1), nan=0.0)
        selection_scores = probs + bias if bias is not None else probs
        if neg_inf.any():
            selection_scores = selection_scores.masked_fill(neg_inf, float("-inf"))
        top_ids = selection_scores.topk(k, dim=-1).indices
        top_weights = probs.gather(-1, top_ids)
        if top_p is not None:
            top_ids, top_weights = _apply_top_p_mask(top_ids, top_weights, top_weights, top_p)
        if renorm_topk:
            top_weights = _safe_row_normalize(top_weights)

    else:  # "sigmoid_topk"
        scores = torch.sigmoid(logits_f)
        if neg_inf.any():
            scores = scores.masked_fill(neg_inf, 0.0)
        selection_scores = scores + bias if bias is not None else scores
        if neg_inf.any():
            selection_scores = selection_scores.masked_fill(neg_inf, float("-inf"))
        top_ids = selection_scores.topk(k, dim=-1).indices
        top_weights = scores.gather(-1, top_ids)
        if top_p is not None:
            rel_probs = _safe_row_normalize(scores).gather(-1, top_ids)
            top_ids, top_weights = _apply_top_p_mask(top_ids, top_weights, rel_probs, top_p)
        if renorm_topk:
            top_weights = _safe_row_normalize(top_weights)

    dense = torch.zeros_like(logits_f, dtype=torch.float32)
    return dense.scatter(-1, top_ids, top_weights.to(dtype=torch.float32))


# ---------------------------------------------------------------------------
# Internal config & module introspection helpers
# ---------------------------------------------------------------------------


def _config_candidates(model: Any) -> List[Any]:
    """Returns config objects to inspect in priority order (root, text_config, ffn_config)."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return []
    candidates: List[Any] = [cfg]
    if hasattr(cfg, "get_text_config"):
        try:
            text_cfg = cfg.get_text_config()
            if text_cfg is not None and text_cfg is not cfg:
                candidates.append(text_cfg)
        except Exception:
            pass
    text_sub = getattr(cfg, "text_config", None)
    if text_sub is not None and text_sub not in candidates:
        candidates.append(text_sub)
    for item in list(candidates):
        ffn_cfg = getattr(item, "ffn_config", None)
        if ffn_cfg is not None and ffn_cfg not in candidates:
            candidates.append(ffn_cfg)
    return candidates


def _get_first_config_attr(model: Any, attr_names: Sequence[str], default: Any = None) -> Any:
    for cfg in _config_candidates(model):
        for attr in attr_names:
            val = getattr(cfg, attr, None)
            if val is not None:
                return val
    return default


def _get_model_type(model: Any) -> Optional[str]:
    for cfg in _config_candidates(model):
        mt = getattr(cfg, "model_type", None)
        if isinstance(mt, str) and mt.strip():
            return mt.strip().lower()
    return None


def _is_int_tensor(t: Any) -> bool:
    return isinstance(t, torch.Tensor) and not t.is_floating_point() and t.dtype != torch.bool


def _is_float_tensor(t: Any) -> bool:
    return isinstance(t, torch.Tensor) and t.is_floating_point()


def _infer_router_out_dim(module: nn.Module) -> Optional[int]:
    """Statically infers the expert count emitted by a router module when available."""
    out_features = getattr(module, "out_features", None)
    if isinstance(out_features, int) and out_features > 0:
        return out_features
    for attr in ("num_experts", "n_routed_experts", "num_local_experts"):
        val = getattr(module, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    weight = getattr(module, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.ndim == 2 and weight.shape[0] > 0:
        return int(weight.shape[0])
    return None


def _unwrap_router_linear(module: nn.Module, expected_experts: Optional[int] = None) -> nn.Module:
    """
    For wrapper routers that delegate projection to an inner ``nn.Linear`` named ``layer``
    (GraniteMoeTopKGating, DbrxRouter, JetMoeTopKGating) or ``classifier``
    (SwitchTransformersTop1Router), returns that inner linear module so both tracing and
    steering operate directly on raw logits before top-k / sorting.
    """
    if isinstance(module, nn.Linear):
        return module
    for attr in ("layer", "classifier"):
        inner = getattr(module, attr, None)
        if isinstance(inner, nn.Linear):
            if expected_experts is None:
                if inner.out_features >= 2:
                    return inner
            elif inner.out_features == expected_experts:
                return inner
    return module


def _should_skip_path(name: str) -> bool:
    if not name:
        return False
    parts = name.split(".")
    if parts[-1] in _SKIP_LEAF_NAMES:
        return True
    return any(part in _SKIP_PATH_SEGMENTS for part in parts)


def _parse_layer_index_from_name(name: str, fallback: int) -> int:
    match = _LAYER_INDEX_RE.search(name)
    if match:
        return int(match.group(1))
    return fallback


def _scatter_sparse_weights(
    weights: torch.Tensor,
    indices: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """Scatters ``(..., K)`` weights at ``(..., K)`` indices into dense ``(T, E)`` float32 weights."""
    w_flat = weights.detach().float().reshape(-1, weights.shape[-1])
    idx_flat = indices.detach().long().reshape(-1, indices.shape[-1])
    dense = torch.zeros((w_flat.shape[0], num_experts), dtype=torch.float32, device=w_flat.device)
    valid = (idx_flat >= 0) & (idx_flat < num_experts)
    if not valid.all():
        idx_safe = idx_flat.clamp(0, num_experts - 1)
        w_safe = torch.where(valid, w_flat, torch.zeros_like(w_flat))
        dense.scatter_add_(-1, idx_safe, w_safe)
    else:
        dense.scatter_add_(-1, idx_flat, w_flat)
    return _safe_row_normalize(dense)


def _extract_traced_weights(
    output: Any,
    *,
    num_experts: int,
    top_k: int,
    strategy: str,
    top_p: Optional[float],
    score_bias: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """
    Normalizes any router module output (raw Tensor logits, Transformers 5.x 3-tuple
    ``(logits, weights, indices)``, DeepSeek-V3 / 5.x 2-tuple ``(weights, indices)`` or
    ``(indices, weights)``, or general tuples) into a dense 2D ``(T, E)`` float32 tensor.
    """
    if isinstance(output, torch.Tensor):
        if output.ndim < 1 or output.shape[-1] != num_experts:
            return None
        w = compute_routing_weights(
            output.detach(),
            top_k=top_k,
            strategy=strategy,
            top_p=top_p,
            score_bias=score_bias,
            renorm_topk=True,
        )
        return w.reshape(-1, num_experts)

    if isinstance(output, (tuple, list)) and len(output) >= 2:
        # 3-tuple: Transformers 5.x TopKRouter in any permutation:
        # (router_logits, routing_weights, selected_experts),
        # (router_logits, selected_experts, routing_weights),
        # (selected_experts, routing_weights, router_logits) [GraniteMoe 5.19+],
        # (routing_weights, selected_experts, router_logits)
        if len(output) == 3:
            a, b, c = output
            if (
                _is_float_tensor(b)
                and _is_int_tensor(c)
                and b.shape == c.shape
                and b.ndim >= 2
            ):
                return _scatter_sparse_weights(b, c, num_experts)
            if (
                _is_int_tensor(b)
                and _is_float_tensor(c)
                and b.shape == c.shape
                and b.ndim >= 2
            ):
                return _scatter_sparse_weights(c, b, num_experts)
            if (
                _is_int_tensor(a)
                and _is_float_tensor(b)
                and a.shape == b.shape
                and a.ndim >= 2
            ):
                return _scatter_sparse_weights(b, a, num_experts)
            if (
                _is_float_tensor(a)
                and _is_int_tensor(b)
                and a.shape == b.shape
                and a.ndim >= 2
            ):
                return _scatter_sparse_weights(a, b, num_experts)
            if _is_float_tensor(a) and a.shape[-1] == num_experts:
                w = compute_routing_weights(
                    a.detach(),
                    top_k=top_k,
                    strategy=strategy,
                    top_p=top_p,
                    score_bias=score_bias,
                    renorm_topk=True,
                )
                return w.reshape(-1, num_experts)

        # 2-tuple: (routing_weights, selected_experts) or (selected_experts, routing_weights)
        # or (router_logits, routing_weights)
        if len(output) == 2:
            a, b = output
            if _is_float_tensor(a) and _is_int_tensor(b) and a.shape == b.shape and a.ndim >= 2:
                return _scatter_sparse_weights(a, b, num_experts)
            if _is_int_tensor(a) and _is_float_tensor(b) and a.shape == b.shape and a.ndim >= 2:
                return _scatter_sparse_weights(b, a, num_experts)
            if _is_float_tensor(a) and a.shape[-1] == num_experts:
                w = compute_routing_weights(
                    a.detach(),
                    top_k=top_k,
                    strategy=strategy,
                    top_p=top_p,
                    score_bias=score_bias,
                    renorm_topk=True,
                )
                return w.reshape(-1, num_experts)

        # Generic tuple fallback (e.g. GraniteMoeTopKGating 5-tuple where logits is last):
        for item in output:
            if _is_float_tensor(item) and item.ndim >= 2 and item.shape[-1] == num_experts:
                w = compute_routing_weights(
                    item.detach(),
                    top_k=top_k,
                    strategy=strategy,
                    top_p=top_p,
                    score_bias=score_bias,
                    renorm_topk=True,
                )
                return w.reshape(-1, num_experts)

    return None


def _recompute_topk_tuple(
    steered_logits: torch.Tensor,
    *,
    top_k: int,
    strategy: str,
    score_bias: Optional[torch.Tensor] = None,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Recomputes ``(routing_weights, selected_experts)`` from steered logits."""
    logits_f = steered_logits.float()
    k = min(int(top_k), logits_f.shape[-1])
    neg_inf = torch.isneginf(logits_f)
    bias = (
        score_bias.to(device=logits_f.device, dtype=logits_f.dtype)
        if score_bias is not None
        else None
    )

    if strategy == "sigmoid_topk":
        scores = torch.sigmoid(logits_f)
        if neg_inf.any():
            scores = scores.masked_fill(neg_inf, 0.0)
        selection = scores + bias if bias is not None else scores
        if neg_inf.any():
            selection = selection.masked_fill(neg_inf, float("-inf"))
        selected = selection.topk(k, dim=-1).indices
        weights = scores.gather(-1, selected)
        if norm_topk_prob:
            weights = _safe_row_normalize(weights)
    elif strategy == "softmax_topk":
        probs = torch.nan_to_num(F.softmax(logits_f, dim=-1), nan=0.0)
        selection = probs + bias if bias is not None else probs
        if neg_inf.any():
            selection = selection.masked_fill(neg_inf, float("-inf"))
        selected = selection.topk(k, dim=-1).indices
        weights = probs.gather(-1, selected)
        if norm_topk_prob:
            weights = _safe_row_normalize(weights)
    else:  # "topk_softmax"
        selection = logits_f + bias if bias is not None else logits_f
        if neg_inf.any():
            selection = selection.masked_fill(neg_inf, float("-inf"))
        selected = selection.topk(k, dim=-1).indices
        if norm_topk_prob:
            top_logits = logits_f.gather(-1, selected)
            weights = torch.nan_to_num(F.softmax(top_logits, dim=-1), nan=0.0)
            weights = _safe_row_normalize(weights)
        else:
            probs = torch.nan_to_num(F.softmax(logits_f, dim=-1), nan=0.0)
            weights = probs.gather(-1, selected)

    if routed_scaling_factor != 1.0:
        weights = weights * float(routed_scaling_factor)
    return weights, selected


def _compute_raw_logits_from_router_input(
    module: nn.Module,
    inputs: Tuple[Any, ...],
    num_experts: int,
) -> Optional[torch.Tensor]:
    """Recovers raw linear logits ``x @ W.T (+ b)`` for tuple-only routers like DeepseekV3TopkRouter."""
    if not inputs or not isinstance(inputs[0], torch.Tensor):
        return None
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.shape[0] != num_experts:
        return None
    x = inputs[0]
    if x.shape[-1] != weight.shape[1]:
        return None
    bias = getattr(module, "bias", None)
    bias_f = bias.float() if isinstance(bias, torch.Tensor) and bias.shape == (num_experts,) else None
    return F.linear(x.reshape(-1, x.shape[-1]).float(), weight.float(), bias_f)


# ---------------------------------------------------------------------------
# Base RoutingAdapter
# ---------------------------------------------------------------------------


class RoutingAdapter(ABC):
    """
    Base interface for adapting any Mixture-of-Experts model family to MixtureKit's
    routing tracer, visualizer, Studio, and SteerMoE test-time expert steering.
    """

    name: str = "base"

    @abstractmethod
    def can_handle(self, model: Any) -> bool:
        """Returns ``True`` if this adapter can inspect and hook ``model``."""

    def method_label(self, model: Any) -> str:
        """Human-readable architecture/method label (e.g. ``'btx'``, ``'mixtral'``, ``'custom_moe'``)."""
        cfg = getattr(model, "config", None)
        moe_method = getattr(cfg, "moe_method", None)
        if isinstance(moe_method, str) and moe_method.strip():
            return moe_method.strip()
        model_type = _get_model_type(model)
        if model_type:
            return model_type
        return "custom_moe"

    def num_experts(self, model: Any) -> int:
        """Total number of routed experts (or streams for BTS)."""
        val = _get_first_config_attr(model, _NUM_EXPERTS_ATTRS)
        if isinstance(val, int) and val > 0:
            return val
        for _, router in self.find_router_modules(model):
            inferred = _infer_router_out_dim(router)
            if inferred is not None and inferred > 0:
                return inferred
        raise ValueError(f"Could not determine num_experts for model using adapter {self.name!r}")

    def top_k(self, model: Any) -> int:
        """Number of experts activated per token, clamped to ``[1, num_experts]``."""
        n_experts = self.num_experts(model)
        val = _get_first_config_attr(model, _TOP_K_ATTRS)
        if not (isinstance(val, int) and not isinstance(val, bool) and val > 0):
            # Fall back to model or router module attributes
            val = None
            for attr in _TOP_K_ATTRS + ("k",):
                cand = getattr(model, attr, None)
                if isinstance(cand, int) and not isinstance(cand, bool) and cand > 0:
                    val = cand
                    break
            if val is None:
                for _, router in self.find_router_modules(model):
                    for attr in _TOP_K_ATTRS + ("k",):
                        cand = getattr(router, attr, None)
                        if isinstance(cand, int) and not isinstance(cand, bool) and cand > 0:
                            val = cand
                            break
                    if val is not None:
                        break
        if val is None:
            val = 1
        return max(1, min(int(val), max(1, n_experts)))

    def expert_names(self, model: Any) -> List[str]:
        """Ordered expert labels from ``config.expert_names`` (deduplicated with ``#i``) or defaults."""
        n_experts = self.num_experts(model)
        raw = _get_first_config_attr(model, ("expert_names",))
        names = [str(n) for n in (list(raw) if raw else [])[:n_experts]]
        names += [f"expert {i}" for i in range(len(names), n_experts)]
        is_bts = self.method_label(model) == "bts"
        if is_bts and names and not names[0].endswith("(hub)"):
            names[0] = f"{names[0]} (hub)"
        return [
            f"{name} #{i}" if names.count(name) > 1 else name
            for i, name in enumerate(names)
        ]

    def routing_strategy(self, model: Any) -> str:
        """
        Infers the routing normalization strategy: ``'topk_softmax'``, ``'softmax_topk'``,
        or ``'sigmoid_topk'``.
        """
        explicit = _get_first_config_attr(model, ("routing_strategy",))
        if explicit in _VALID_STRATEGIES:
            return str(explicit)
        scoring_func = _get_first_config_attr(model, ("scoring_func",))
        if isinstance(scoring_func, str) and scoring_func.lower() == "sigmoid":
            return "sigmoid_topk"
        model_type = _get_model_type(model)
        if model_type in _SIGMOID_TOPK_MODEL_TYPES:
            return "sigmoid_topk"
        if model_type in _SOFTMAX_TOPK_MODEL_TYPES:
            return "softmax_topk"
        return "topk_softmax"

    def router_top_p(self, model: Any) -> Optional[float]:
        """Optional adaptive top-p threshold configured on ``model``."""
        val = _get_first_config_attr(model, ("router_top_p",))
        return _validate_top_p(val)

    @abstractmethod
    def find_router_modules(self, model: Any) -> List[Tuple[str, nn.Module]]:
        """Returns ``[(module_label, router_module), ...]`` for all routed layers in ``model``."""

    def _find_parent_module(self, model: Any, name: str) -> Optional[nn.Module]:
        if not name or not hasattr(model, "get_submodule"):
            return None
        try:
            return model.get_submodule(name)
        except AttributeError:
            return None

    def install_trace_hooks(
        self,
        model: Any,
        recorded: Dict[str, Any],
        *,
        append_steps: bool = False,
    ) -> List[Any]:
        """
        Installs forward hooks on every discovered router to record per-token routing weights.

        When ``append_steps=False``, ``recorded[label]`` is overwritten with a float32 tensor
        of shape ``(seq_len, num_experts)``. When ``append_steps=True``, each forward step
        appends a ``(step_seq_len, num_experts)`` tensor to ``recorded[label]`` (a list),
        capturing both prefill and every autoregressive decode step.
        """
        routers = self.find_router_modules(model)
        if not routers:
            return []

        n_experts = self.num_experts(model)
        default_k = self.top_k(model)
        default_strategy = self.routing_strategy(model)
        default_top_p = self.router_top_p(model)

        hooks: List[Any] = []
        for label, router_mod in routers:
            parent_mod = self._find_parent_module(model, label)

            def _make_hook(
                _label: str,
                _parent: Optional[nn.Module],
            ):
                def _record(module: nn.Module, _inputs: Tuple[Any, ...], output: Any) -> None:
                    score_bias = getattr(module, "e_score_correction_bias", None)
                    if score_bias is None and _parent is not None:
                        score_bias = getattr(_parent, "e_score_correction_bias", None)

                    strat = getattr(_parent, "routing_strategy", None) if _parent is not None else None
                    if strat not in _VALID_STRATEGIES:
                        strat = default_strategy

                    mod_top_p = getattr(_parent, "router_top_p", None) if _parent is not None else None
                    eff_top_p = mod_top_p if mod_top_p is not None else default_top_p

                    mod_k = getattr(_parent, "num_experts_per_tok", None) if _parent is not None else None
                    if not (isinstance(mod_k, int) and not isinstance(mod_k, bool) and mod_k > 0):
                        mod_k = getattr(module, "top_k", None)
                    eff_k = min(int(mod_k), n_experts) if isinstance(mod_k, int) and not isinstance(mod_k, bool) and mod_k > 0 else default_k

                    weights = _extract_traced_weights(
                        output,
                        num_experts=n_experts,
                        top_k=eff_k,
                        strategy=strat,
                        top_p=eff_top_p,
                        score_bias=score_bias,
                    )
                    if weights is None:
                        return
                    if append_steps:
                        recorded.setdefault(_label, []).append(weights)
                    else:
                        recorded[_label] = weights

                return _record

            hooks.append(router_mod.register_forward_hook(_make_hook(label, parent_mod)))
        return hooks

    def trace_via_model_outputs(
        self,
        model: Any,
        input_ids: torch.Tensor,
        **kwargs: Any,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """
        Fallback tracer for HF MoE models where no router modules could be hooked directly:
        invokes ``model(input_ids=input_ids, output_router_logits=True, **kwargs)`` and
        converts ``outputs.router_logits`` into dense routing weight tensors.
        """
        forward_fn = getattr(model, "forward", None)
        if forward_fn is not None:
            try:
                sig = inspect.signature(forward_fn)
                has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                if "output_router_logits" not in sig.parameters and not has_var_kw:
                    return None
            except (TypeError, ValueError):
                pass

        call_kwargs = dict(kwargs)
        call_kwargs["output_router_logits"] = True
        try:
            with torch.no_grad():
                outputs = model(input_ids=input_ids, **call_kwargs)
        except TypeError:
            return None

        router_logits = getattr(outputs, "router_logits", None)
        if router_logits is None and isinstance(outputs, Mapping):
            router_logits = outputs.get("router_logits")
        if not router_logits:
            return None

        strategy = self.routing_strategy(model)
        top_p = self.router_top_p(model)
        try:
            k = self.top_k(model)
        except ValueError:
            k = 1

        recorded: Dict[str, torch.Tensor] = {}
        for layer_idx, item in enumerate(router_logits):
            if item is None:
                continue
            tensor = item
            if isinstance(item, (tuple, list)):
                tensor = next((x for x in item if _is_float_tensor(x) and x.ndim >= 2), None)
            if not _is_float_tensor(tensor) or tensor.ndim < 2:
                continue
            eff_k = min(k, tensor.shape[-1])
            weights = compute_routing_weights(
                tensor.detach(),
                top_k=eff_k,
                strategy=strategy,
                top_p=top_p,
                renorm_topk=True,
            )
            recorded[f"layer {layer_idx}"] = weights.reshape(-1, tensor.shape[-1])
        return recorded or None

    def install_steering_hooks(
        self,
        model: Any,
        *,
        steering: Optional[Mapping[int, float]] = None,
        layer_steering: Optional[Mapping[int, Mapping[int, float]]] = None,
        disabled_experts: Optional[Sequence[int]] = None,
    ) -> List[Any]:
        """
        Installs universal test-time SteerMoE forward hooks across all routers in ``model``.

        Supports raw logit Tensor routers, Transformers 5.x 3-tuple routers
        ``(router_logits, router_weights, selected_experts)``, and 2-tuple routers
        ``(router_weights, selected_experts)`` / ``(selected_experts, router_weights)`` /
        ``(router_logits, router_weights)``.

        Returns the list of PyTorch hook handles (call ``h.remove()`` to restore).
        """
        routers = self.find_router_modules(model)
        has_request = bool(steering) or bool(layer_steering) or bool(disabled_experts)
        if not routers:
            if has_request:
                raise ValueError(
                    f"No router modules found in model for expert steering (adapter={self.name!r})."
                )
            return []

        n_experts = self.num_experts(model)
        if n_experts <= 0:
            raise ValueError(f"Invalid num_experts={n_experts}")

        def _validate_bias_map(mapping: Optional[Mapping[int, float]], label: str) -> Dict[int, float]:
            if mapping is None:
                return {}
            if not isinstance(mapping, Mapping):
                raise TypeError(
                    f"{label} must be a mapping of {{expert_idx: float}}, got {type(mapping).__name__}"
                )
            out: Dict[int, float] = {}
            for raw_idx, raw_val in mapping.items():
                if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                    raise ValueError(
                        f"{label} expert index must be an int in [0, {n_experts}), got {raw_idx!r}"
                    )
                if not 0 <= raw_idx < n_experts:
                    raise ValueError(
                        f"{label} expert index {raw_idx} out of range [0, {n_experts})"
                    )
                if (
                    isinstance(raw_val, bool)
                    or not isinstance(raw_val, (int, float))
                    or not math.isfinite(raw_val)
                ):
                    raise ValueError(
                        f"{label}[{raw_idx}] bias must be a finite number, got {raw_val!r}"
                    )
                out[int(raw_idx)] = float(raw_val)
            return out

        global_bias = _validate_bias_map(steering, "steering")

        validated_layer_steering: Dict[int, Dict[int, float]] = {}
        if layer_steering is not None:
            if not isinstance(layer_steering, Mapping):
                raise TypeError(
                    f"layer_steering must be a mapping of {{layer_idx: {{expert_idx: float}}}}, "
                    f"got {type(layer_steering).__name__}"
                )
            for raw_layer, raw_map in layer_steering.items():
                if isinstance(raw_layer, bool) or not isinstance(raw_layer, int):
                    raise ValueError(f"layer_steering key must be an int, got {raw_layer!r}")
                if raw_layer < 0:
                    raise ValueError(f"layer_steering layer index must be >= 0, got {raw_layer}")
                validated_layer_steering[int(raw_layer)] = _validate_bias_map(
                    raw_map, f"layer_steering[{raw_layer}]"
                )

        disabled_set: Optional[FrozenSet[int]] = None
        if disabled_experts is not None:
            if isinstance(disabled_experts, (str, bytes)) or not isinstance(disabled_experts, Iterable):
                raise TypeError("disabled_experts must be an iterable of int expert indices")
            disabled_list: List[int] = []
            for raw_idx in disabled_experts:
                if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                    raise ValueError(
                        f"disabled_experts entry must be an int in [0, {n_experts}), got {raw_idx!r}"
                    )
                if not 0 <= raw_idx < n_experts:
                    raise ValueError(
                        f"disabled_experts index {raw_idx} out of range [0, {n_experts})"
                    )
                disabled_list.append(int(raw_idx))
            if disabled_list:
                disabled_set = frozenset(disabled_list)
                if n_experts - len(disabled_set) < 1:
                    raise ValueError(
                        f"Cannot disable all {n_experts} experts; at least 1 expert must remain enabled."
                    )

        if not global_bias and not validated_layer_steering and not disabled_set:
            return []

        default_k = self.top_k(model)
        default_strategy = self.routing_strategy(model)
        cfg_norm_topk = _get_first_config_attr(model, ("norm_topk_prob",))
        cfg_scaling = _get_first_config_attr(model, ("routed_scaling_factor",), 1.0)
        disabled_indices = sorted(disabled_set) if disabled_set else []

        hooks: List[Any] = []
        for seq_idx, (label, router_mod) in enumerate(routers):
            parent_mod = self._find_parent_module(model, label)
            parent_layer_idx = getattr(parent_mod, "_layer_idx", None) if parent_mod is not None else None
            if isinstance(parent_layer_idx, int) and not isinstance(parent_layer_idx, bool):
                layer_idx = parent_layer_idx
            else:
                layer_idx = _parse_layer_index_from_name(label, seq_idx)

            merged = dict(global_bias)
            if layer_idx in validated_layer_steering:
                merged.update(validated_layer_steering[layer_idx])

            if merged and any(v != 0.0 for v in merged.values()):
                bias_vec: Optional[torch.Tensor] = torch.zeros(n_experts, dtype=torch.float32)
                for e_idx, val in merged.items():
                    bias_vec[e_idx] = val
            else:
                bias_vec = None

            if bias_vec is None and not disabled_indices:
                continue

            def _make_steer_hook(
                _bias_vec: Optional[torch.Tensor],
                _parent: Optional[nn.Module],
            ):
                def _apply_bias_and_mask(logits: torch.Tensor) -> torch.Tensor:
                    steered = logits.float()
                    if _bias_vec is not None:
                        steered = steered + _bias_vec.to(device=steered.device, dtype=steered.dtype)
                    if disabled_indices:
                        if _bias_vec is None:
                            steered = steered.clone()
                        steered[..., disabled_indices] = float("-inf")
                    return steered.to(dtype=logits.dtype)

                def _hook(module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> Any:
                    if isinstance(output, torch.Tensor):
                        return _apply_bias_and_mask(output)

                    if not isinstance(output, (tuple, list)) or len(output) < 2:
                        return output

                    is_list = isinstance(output, list)
                    score_bias = getattr(module, "e_score_correction_bias", None)
                    if score_bias is None and _parent is not None:
                        score_bias = getattr(_parent, "e_score_correction_bias", None)

                    strat = getattr(_parent, "routing_strategy", None) if _parent is not None else None
                    if strat not in _VALID_STRATEGIES:
                        strat = default_strategy

                    norm_flag = getattr(module, "norm_topk_prob", None)
                    if norm_flag is None and _parent is not None:
                        norm_flag = getattr(_parent, "norm_topk_prob", None)
                    if norm_flag is None:
                        norm_flag = True if cfg_norm_topk is None else bool(cfg_norm_topk)

                    scaling = getattr(module, "routed_scaling_factor", None)
                    if scaling is None and _parent is not None:
                        scaling = getattr(_parent, "routed_scaling_factor", None)
                    if scaling is None:
                        scaling = float(cfg_scaling) if cfg_scaling is not None else 1.0

                    # 3-tuple: Transformers 5.x router outputs in any permutation:
                    #   (router_logits, router_weights, selected_experts)
                    #   (router_logits, selected_experts, router_weights)
                    #   (selected_experts, router_weights, router_logits)  # GraniteMoeTopKRouter 5.19+
                    #   (router_weights, selected_experts, router_logits)
                    if len(output) == 3:
                        a, b, c = output
                        if _is_float_tensor(a) and a.shape[-1] == n_experts:
                            steered_logits = _apply_bias_and_mask(a)
                            if _is_float_tensor(b) and _is_int_tensor(c) and b.shape == c.shape:
                                new_w, new_idx = _recompute_topk_tuple(
                                    steered_logits,
                                    top_k=c.shape[-1],
                                    strategy=strat,
                                    score_bias=score_bias,
                                    norm_topk_prob=bool(norm_flag),
                                    routed_scaling_factor=float(scaling),
                                )
                                res = (
                                    steered_logits,
                                    new_w.reshape(b.shape).to(dtype=b.dtype),
                                    new_idx.reshape(c.shape).to(dtype=c.dtype),
                                )
                                return list(res) if is_list else res
                            if _is_int_tensor(b) and _is_float_tensor(c) and b.shape == c.shape:
                                new_w, new_idx = _recompute_topk_tuple(
                                    steered_logits,
                                    top_k=b.shape[-1],
                                    strategy=strat,
                                    score_bias=score_bias,
                                    norm_topk_prob=bool(norm_flag),
                                    routed_scaling_factor=float(scaling),
                                )
                                res = (
                                    steered_logits,
                                    new_idx.reshape(b.shape).to(dtype=b.dtype),
                                    new_w.reshape(c.shape).to(dtype=c.dtype),
                                )
                                return list(res) if is_list else res
                        if _is_float_tensor(c) and c.shape[-1] == n_experts:
                            steered_logits = _apply_bias_and_mask(c)
                            if _is_int_tensor(a) and _is_float_tensor(b) and a.shape == b.shape:
                                new_w, new_idx = _recompute_topk_tuple(
                                    steered_logits,
                                    top_k=a.shape[-1],
                                    strategy=strat,
                                    score_bias=score_bias,
                                    norm_topk_prob=bool(norm_flag),
                                    routed_scaling_factor=float(scaling),
                                )
                                res = (
                                    new_idx.reshape(a.shape).to(dtype=a.dtype),
                                    new_w.reshape(b.shape).to(dtype=b.dtype),
                                    steered_logits,
                                )
                                return list(res) if is_list else res
                            if _is_float_tensor(a) and _is_int_tensor(b) and a.shape == b.shape:
                                new_w, new_idx = _recompute_topk_tuple(
                                    steered_logits,
                                    top_k=b.shape[-1],
                                    strategy=strat,
                                    score_bias=score_bias,
                                    norm_topk_prob=bool(norm_flag),
                                    routed_scaling_factor=float(scaling),
                                )
                                res = (
                                    new_w.reshape(a.shape).to(dtype=a.dtype),
                                    new_idx.reshape(b.shape).to(dtype=b.dtype),
                                    steered_logits,
                                )
                                return list(res) if is_list else res

                    # 2-tuple cases
                    if len(output) == 2:
                        a, b = output
                        # (router_logits, router_weights)
                        if (
                            _is_float_tensor(a)
                            and _is_float_tensor(b)
                            and a.shape[-1] == n_experts
                        ):
                            steered_logits = _apply_bias_and_mask(a)
                            if b.shape == a.shape:
                                new_dense = compute_routing_weights(
                                    steered_logits,
                                    top_k=default_k,
                                    strategy=strat,
                                    score_bias=score_bias,
                                    renorm_topk=bool(norm_flag),
                                )
                                res = (steered_logits, new_dense.to(dtype=b.dtype))
                            else:
                                new_w, _ = _recompute_topk_tuple(
                                    steered_logits,
                                    top_k=b.shape[-1],
                                    strategy=strat,
                                    score_bias=score_bias,
                                    norm_topk_prob=bool(norm_flag),
                                    routed_scaling_factor=float(scaling),
                                )
                                res = (steered_logits, new_w.reshape(b.shape).to(dtype=b.dtype))
                            return list(res) if is_list else res

                        # (router_weights, selected_experts) or (selected_experts, router_weights)
                        weights_first = _is_float_tensor(a) and _is_int_tensor(b) and a.shape == b.shape
                        indices_first = _is_int_tensor(a) and _is_float_tensor(b) and a.shape == b.shape
                        if weights_first or indices_first:
                            orig_w, orig_idx = (a, b) if weights_first else (b, a)
                            raw_logits = _compute_raw_logits_from_router_input(module, inputs, n_experts)
                            if raw_logits is None:
                                # Opaque 2-tuple router fallback: reconstruct log-weight logits
                                dense = _scatter_sparse_weights(orig_w, orig_idx, n_experts)
                                raw_logits = torch.where(
                                    dense > 0,
                                    dense.clamp(min=1e-12).log(),
                                    torch.full_like(dense, -20.0),
                                )
                            steered_logits = _apply_bias_and_mask(raw_logits)
                            new_w, new_idx = _recompute_topk_tuple(
                                steered_logits,
                                top_k=orig_idx.shape[-1],
                                strategy=strat,
                                score_bias=score_bias,
                                norm_topk_prob=bool(norm_flag),
                                routed_scaling_factor=float(scaling),
                            )
                            new_w_cast = new_w.reshape(orig_w.shape).to(dtype=orig_w.dtype)
                            new_idx_cast = new_idx.reshape(orig_idx.shape).to(dtype=orig_idx.dtype)
                            res = (new_w_cast, new_idx_cast) if weights_first else (new_idx_cast, new_w_cast)
                            return list(res) if is_list else res

                    return output

                return _hook

            hooks.append(router_mod.register_forward_hook(_make_steer_hook(bias_vec, parent_mod)))
        return hooks


# ---------------------------------------------------------------------------
# Concrete built-in adapters
# ---------------------------------------------------------------------------


class MixtureKitBTSAdapter(RoutingAdapter):
    """Routing adapter for MixtureKit Branch-Train-Stitch (BTS) models."""

    name: str = "mixturekit_bts"

    def can_handle(self, model: Any) -> bool:
        cfg = getattr(model, "config", None)
        if getattr(cfg, "moe_method", None) == "bts":
            return True
        if isinstance(model, nn.Module):
            for name, mod in model.named_modules():
                if (
                    name.endswith(".stitches")
                    and getattr(mod, "merge_into_hub", False)
                    and hasattr(mod, "w_gate")
                    and hasattr(mod, "w_proj")
                ):
                    return True
        return False

    def method_label(self, model: Any) -> str:
        return "bts"

    def num_experts(self, model: Any) -> int:
        val = _get_first_config_attr(model, _NUM_EXPERTS_ATTRS)
        if isinstance(val, int) and val > 0:
            return val
        for _, stitch in self.find_router_modules(model):
            w_gate = getattr(stitch, "w_gate", None)
            if w_gate is not None:
                return len(w_gate)
        raise ValueError("Could not determine num_experts for BTS model")

    def find_router_modules(self, model: Any) -> List[Tuple[str, nn.Module]]:
        if not isinstance(model, nn.Module):
            return []
        found: List[Tuple[str, nn.Module]] = []
        for name, mod in model.named_modules():
            if name.endswith(".stitches") and getattr(mod, "merge_into_hub", False):
                found.append((name, mod))
        return found

    def install_trace_hooks(
        self,
        model: Any,
        recorded: Dict[str, Any],
        *,
        append_steps: bool = False,
    ) -> List[Any]:
        stitches = self.find_router_modules(model)
        hooks: List[Any] = []
        for name, stitch_mod in stitches:
            label = name.rsplit(".stitches", 1)[0]

            def _make_bts_hook(_label: str):
                def _record(module: nn.Module, inputs: Tuple[Any, ...], _output: Any) -> None:
                    x_hub, x_experts = inputs[0][0], inputs[0][1:]
                    gates = (
                        torch.stack([gate(x_hub) for gate in module.w_gate], dim=-1)
                        .float()
                        .softmax(dim=-1)
                    )
                    streams = [x_hub] + [proj(x) for proj, x in zip(module.w_proj, x_experts)]
                    contribution = (gates * torch.stack(streams, dim=-1).float()).norm(dim=-2)
                    weights = (
                        contribution / contribution.sum(-1, keepdim=True).clamp(min=1e-12)
                    ).detach()
                    weights = weights.reshape(-1, weights.shape[-1])
                    if append_steps:
                        recorded.setdefault(_label, []).append(weights)
                    else:
                        recorded[_label] = weights

                return _record

            hooks.append(stitch_mod.register_forward_hook(_make_bts_hook(label)))
        return hooks

    def install_steering_hooks(
        self,
        model: Any,
        *,
        steering: Optional[Mapping[int, float]] = None,
        layer_steering: Optional[Mapping[int, Mapping[int, float]]] = None,
        disabled_experts: Optional[Sequence[int]] = None,
    ) -> List[Any]:
        if steering or layer_steering or disabled_experts:
            raise ValueError(
                "Expert steering requires a routed MoE model with gate routers (not BTS)."
            )
        return []


class MixtureKitBTXTraditionalAdapter(RoutingAdapter):
    """Routing adapter for MixtureKit ``btx`` and ``traditional`` MoE models."""

    name: str = "mixturekit_btx_traditional"

    def can_handle(self, model: Any) -> bool:
        cfg = getattr(model, "config", None)
        method = getattr(cfg, "moe_method", None)
        if method in ("btx", "traditional"):
            return True
        routed = getattr(model, "__dict__", {}).get("_routed_modules")
        if routed and any(hasattr(m, "gate") and hasattr(m, "experts") for m in routed):
            return True
        return False

    def method_label(self, model: Any) -> str:
        cfg = getattr(model, "config", None)
        method = getattr(cfg, "moe_method", None)
        if method in ("btx", "traditional"):
            return str(method)
        routed = getattr(model, "__dict__", {}).get("_routed_modules") or []
        if routed and any("Traditional" in type(m).__name__ for m in routed):
            return "traditional"
        return "btx"

    def routing_strategy(self, model: Any) -> str:
        explicit = _get_first_config_attr(model, ("routing_strategy",))
        if explicit in _VALID_STRATEGIES:
            return str(explicit)
        routed = getattr(model, "__dict__", {}).get("_routed_modules") or []
        for mod in routed:
            strat = getattr(mod, "routing_strategy", None)
            if strat in _VALID_STRATEGIES:
                return str(strat)
        return "topk_softmax"

    def find_router_modules(self, model: Any) -> List[Tuple[str, nn.Module]]:
        if not isinstance(model, nn.Module):
            return []
        names = {id(mod): name for name, mod in model.named_modules()}
        routed = model.__dict__.get("_routed_modules") or [
            m for m in model.modules() if hasattr(m, "gate") and hasattr(m, "experts")
        ]
        found: List[Tuple[str, nn.Module]] = []
        seen_gates: set[int] = set()
        for mod in routed:
            gate = getattr(mod, "gate", None)
            if isinstance(gate, nn.Module) and id(gate) not in seen_gates:
                seen_gates.add(id(gate))
                parent_name = names.get(id(mod), "router") or "router"
                found.append((parent_name, gate))
        return found


class NativeHFMoeAdapter(RoutingAdapter):
    """
    Routing adapter for all native Hugging Face MoE architectures across Transformers 4.x
    and 5.x (Mixtral, Qwen2-MoE, Qwen3-MoE, OLMoE, DeepSeek-V2/V3, Granite-MoE,
    Phi-3.5-MoE, DBRX, Switch Transformers, JetMoE, Gemma-4 MoE, Llama-4 MoE, etc.).
    """

    name: str = "native_hf_moe"

    def can_handle(self, model: Any) -> bool:
        if not isinstance(model, nn.Module):
            return False
        cfg = getattr(model, "config", None)
        if cfg is None:
            return False
        if getattr(cfg, "moe_method", None) in ("btx", "traditional", "bts"):
            return False

        model_type = _get_model_type(model)
        cfg_experts = _get_first_config_attr(model, _NUM_EXPERTS_ATTRS)
        has_cfg_experts = isinstance(cfg_experts, int) and not isinstance(cfg_experts, bool) and cfg_experts >= 2

        if model_type in _KNOWN_HF_MOE_MODEL_TYPES:
            if has_cfg_experts or bool(self.find_router_modules(model)):
                return True
        if has_cfg_experts:
            if bool(self.find_router_modules(model)):
                return True
            if _get_first_config_attr(model, ("output_router_logits",)) is not None:
                return True
        return False

    def find_router_modules(self, model: Any) -> List[Tuple[str, nn.Module]]:
        if not isinstance(model, nn.Module):
            return []

        expected_e = _get_first_config_attr(model, _NUM_EXPERTS_ATTRS)
        if not (isinstance(expected_e, int) and not isinstance(expected_e, bool) and expected_e >= 2):
            expected_e = None

        found: List[Tuple[str, nn.Module]] = []
        seen_routers: set[int] = set()

        def _accept_router(candidate: nn.Module) -> Optional[nn.Module]:
            target = _unwrap_router_linear(candidate, expected_e)
            dim = _infer_router_out_dim(target)
            if isinstance(target, nn.Linear) and target.out_features <= 1:
                return None
            if dim is not None:
                if dim <= 1:
                    return None
                if expected_e is not None and dim != expected_e:
                    return None
            return target

        # Pass 1: MoE block containers pairing a gate/router with experts (or Granite/JetMoE parallel experts)
        for name, mod in model.named_modules():
            if _should_skip_path(name):
                continue
            has_experts = (
                hasattr(mod, "experts")
                or (hasattr(mod, "input_linear") and hasattr(mod, "output_linear"))
            )
            if not has_experts:
                continue
            for attr in ("gate", "router"):
                cand = getattr(mod, attr, None)
                if not isinstance(cand, nn.Module):
                    continue
                child_path = f"{name}.{attr}" if name else attr
                if _should_skip_path(child_path):
                    continue
                target = _accept_router(cand)
                if target is not None and id(target) not in seen_routers:
                    seen_routers.add(id(target))
                    found.append((name or attr, target))

        if found:
            return found

        # Pass 2: Named router/gate modules matching expected expert count (e.g. non-standard container attrs)
        for name, mod in model.named_modules():
            if not name or _should_skip_path(name):
                continue
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in ("gate", "router"):
                continue
            target = _accept_router(mod)
            if target is None:
                continue
            # Without an adjacent experts attribute, require a statically verified expert dim >= 2
            dim = _infer_router_out_dim(target)
            if dim is None or dim < 2:
                continue
            if id(target) not in seen_routers:
                seen_routers.add(id(target))
                parent_name = name.rsplit(".", 1)[0] if "." in name else name
                found.append((parent_name, target))

        return found


class GenericPyTorchMoeAdapter(RoutingAdapter):
    """
    Fallback routing adapter for arbitrary custom PyTorch ``nn.Module`` MoE architectures
    (with or without a Hugging Face ``config``).
    """

    name: str = "generic_pytorch_moe"

    def can_handle(self, model: Any) -> bool:
        if not isinstance(model, nn.Module):
            return False
        return len(self.find_router_modules(model)) > 0

    def method_label(self, model: Any) -> str:
        model_type = _get_model_type(model)
        return model_type if model_type else "custom_moe"

    def num_experts(self, model: Any) -> int:
        val = _get_first_config_attr(model, _NUM_EXPERTS_ATTRS)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
        for label, router in self.find_router_modules(model):
            dim = _infer_router_out_dim(router)
            if dim is not None and dim > 0:
                return dim
            parent = self._find_parent_module(model, label) or (model if label == "moe" else None)
            experts = getattr(parent, "experts", None) if parent is not None else None
            if experts is not None and hasattr(experts, "__len__"):
                n = len(experts)
                if n > 0:
                    return n
        raise ValueError("Could not determine num_experts for custom PyTorch MoE model")

    def top_k(self, model: Any) -> int:
        n_experts = self.num_experts(model)
        val = _get_first_config_attr(model, _TOP_K_ATTRS)
        if not (isinstance(val, int) and not isinstance(val, bool) and val > 0):
            val = None
            candidates = [model]
            for label, router in self.find_router_modules(model):
                candidates.append(router)
                parent = self._find_parent_module(model, label)
                if parent is not None:
                    candidates.append(parent)
            for obj in candidates:
                for attr in _TOP_K_ATTRS + ("k",):
                    cand = getattr(obj, attr, None)
                    if isinstance(cand, int) and not isinstance(cand, bool) and cand > 0:
                        val = cand
                        break
                if val is not None:
                    break
        if val is None:
            val = 1
        return max(1, min(int(val), max(1, n_experts)))

    def find_router_modules(self, model: Any) -> List[Tuple[str, nn.Module]]:
        if not isinstance(model, nn.Module):
            return []
        found: List[Tuple[str, nn.Module]] = []
        seen_routers: set[int] = set()

        for name, mod in model.named_modules():
            if _should_skip_path(name):
                continue
            experts = getattr(mod, "experts", None)
            if not isinstance(experts, (list, tuple, nn.ModuleList, nn.ModuleDict, nn.Module)):
                continue
            for attr in ("gate", "router"):
                cand = getattr(mod, attr, None)
                if not isinstance(cand, nn.Module):
                    continue
                child_path = f"{name}.{attr}" if name else attr
                if _should_skip_path(child_path):
                    continue
                target = _unwrap_router_linear(cand)
                if isinstance(target, nn.Linear) and target.out_features < 2:
                    continue
                if id(target) not in seen_routers:
                    seen_routers.add(id(target))
                    found.append((name or "moe", target))
        return found


# ---------------------------------------------------------------------------
# Global extensible adapter registry
# ---------------------------------------------------------------------------


@dataclass
class _RegistryEntry:
    adapter: RoutingAdapter
    priority: int
    order: int


_REGISTRY_LOCK = threading.RLock()
_REGISTRY: Dict[str, _RegistryEntry] = {}
_REGISTRY_COUNTER = 0


def register_routing_adapter(adapter: RoutingAdapter, *, priority: int = 50) -> None:
    """
    Registers a :class:`RoutingAdapter` in the global registry.

    Higher ``priority`` adapters are checked first during :func:`detect_routing_adapter`.
    Built-in priorities:
    - ``MixtureKitBTSAdapter``: 100
    - ``MixtureKitBTXTraditionalAdapter``: 90
    - ``NativeHFMoeAdapter``: 70
    - ``GenericPyTorchMoeAdapter``: 10
    """
    global _REGISTRY_COUNTER
    if not isinstance(adapter, RoutingAdapter):
        raise TypeError(
            f"adapter must be a RoutingAdapter instance, got {type(adapter).__name__}"
        )
    if not isinstance(adapter.name, str) or not adapter.name.strip():
        raise ValueError("adapter.name must be a non-empty string")
    if isinstance(priority, bool) or not isinstance(priority, int):
        raise ValueError(f"priority must be an int, got {priority!r}")

    with _REGISTRY_LOCK:
        _REGISTRY_COUNTER += 1
        _REGISTRY[adapter.name] = _RegistryEntry(
            adapter=adapter,
            priority=priority,
            order=_REGISTRY_COUNTER,
        )


def unregister_routing_adapter(name: str) -> bool:
    """Unregisters a routing adapter by ``name``. Returns ``True`` if it existed."""
    if not isinstance(name, str):
        return False
    with _REGISTRY_LOCK:
        return _REGISTRY.pop(name, None) is not None


def _ordered_entries() -> List[_RegistryEntry]:
    with _REGISTRY_LOCK:
        return sorted(
            _REGISTRY.values(),
            key=lambda entry: (-entry.priority, entry.order),
        )


def list_routing_adapters() -> List[str]:
    """Returns registered routing adapter names ordered from highest to lowest priority."""
    return [entry.adapter.name for entry in _ordered_entries()]


def detect_routing_adapter(model: Any) -> RoutingAdapter:
    """
    Returns the highest-priority registered :class:`RoutingAdapter` that can handle ``model``.

    Raises :class:`ValueError` with a descriptive message if no registered adapter matches.
    """
    entries = _ordered_entries()
    for entry in entries:
        if entry.adapter.can_handle(model):
            return entry.adapter
    model_cls = type(model).__name__
    model_type = _get_model_type(model)
    checked = ", ".join(entry.adapter.name for entry in entries) or "(none)"
    extra = f" (model_type={model_type!r})" if model_type else ""
    raise ValueError(
        f"No routing adapter matched model {model_cls}{extra}. "
        f"Checked adapters: [{checked}]. "
        "Ensure the model is a Mixture-of-Experts model with router modules, or register "
        "a custom RoutingAdapter via register_routing_adapter()."
    )


# Register built-in adapters in priority order
register_routing_adapter(MixtureKitBTSAdapter(), priority=100)
register_routing_adapter(MixtureKitBTXTraditionalAdapter(), priority=90)
register_routing_adapter(NativeHFMoeAdapter(), priority=70)
register_routing_adapter(GenericPyTorchMoeAdapter(), priority=10)
