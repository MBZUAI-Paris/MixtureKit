"""
Modeling file of a Mixture-of-Experts model built with MixtureKit.

The model is the unmodified transformers causal LM of the experts, converted to a
Mixture-of-Experts when it is created:
- btx: the listed projections become routed experts, each with its own router
- traditional: the feed-forward block of every layer becomes routed expert MLPs
- bts: the experts run as parallel streams next to the hub, exchanging
  information through stitch layers

This file only depends on torch and transformers. MixtureKit writes it next to the
merged weights, with the name of the base class filled in.
"""

import copy
import functools
import inspect
import math
import warnings
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
import transformers
from torch import nn

from .__CONFIG_MODULE__ import MixtureKitConfig

BASE_MODEL_CLASS = "__BASE_MODEL_CLASS__"


# ----------------------------------------------------------------------------------------
# Load balancing and router z-loss
# ----------------------------------------------------------------------------------------


def switch_load_balancing_loss(router_logits, top_ids, num_experts: int, token_mask=None):
    """
    The load balancing loss of Switch Transformers and Mixtral:
    num_experts * sum_i(f_i * P_i), with f_i the fraction of the routing slots sent
    to expert i and P_i the mean router probability of expert i over the tokens.
    The fraction of slots is normalized by top_k, so the loss equals 1 when the load is
    perfectly balanced and grows up to num_experts / top_k when every token is sent to
    the same experts (it is the transformers `load_balancing_loss_func` divided by top_k).
    token_mask (one value per token, e.g. the attention mask) leaves out the padding tokens.
    """
    probs = router_logits.reshape(-1, num_experts).softmax(dim=-1, dtype=torch.float)
    top_ids = top_ids.reshape(-1, top_ids.shape[-1])
    slots = torch.nn.functional.one_hot(top_ids, num_experts).float().mean(dim=1)
    if token_mask is None:
        weights = probs.new_ones(probs.shape[0])
    else:
        # Binarize so packed-sequence document IDs (e.g. [1, 1, 2, 2, 0]) are weighted equally
        weights = (token_mask.reshape(-1) != 0).to(probs.device, torch.float)
    total = weights.sum().clamp(min=1)
    tokens_per_expert = (slots * weights[:, None]).sum(dim=0) / total
    prob_per_expert = (probs * weights[:, None]).sum(dim=0) / total
    return num_experts * (tokens_per_expert * prob_per_expert).sum()


def router_z_loss(router_logits, token_mask=None):
    """
    The ST-MoE router z-loss: mean(logsumexp(router_logits)^2), penalizing large
    router logits for numerical stability. token_mask leaves out padding tokens.
    """
    logits = router_logits.reshape(-1, router_logits.shape[-1]).float()
    if logits.shape[0] == 0:
        return logits.sum() * 0.0
    z = torch.logsumexp(logits, dim=-1).square()
    if token_mask is None:
        return z.mean()
    weights = (token_mask.reshape(-1) != 0).to(z.device, torch.float)
    return (z * weights).sum() / weights.sum().clamp(min=1)


def _active_module_weight(module: nn.Module) -> torch.Tensor:
    """Returns the active weight tensor, unwrapping PEFT ModulesToSaveWrapper if present."""
    modules_to_save = getattr(module, "modules_to_save", None)
    if modules_to_save is not None:
        active_adapter = getattr(module, "active_adapter", None)
        if isinstance(active_adapter, str) and active_adapter in modules_to_save:
            return modules_to_save[active_adapter].weight
        if isinstance(active_adapter, (list, tuple)):
            for adapter in active_adapter:
                if adapter in modules_to_save:
                    return modules_to_save[adapter].weight
        orig = getattr(module, "original_module", None)
        if orig is not None and hasattr(orig, "weight"):
            return orig.weight
    return module.weight


class _BiasRecomputeCleanup:
    """Drops cached pre-update router biases if a checkpointed forward never runs backward."""

    def __init__(self, pending):
        self.pending = list(pending)

    def __call__(self, grad):
        return grad

    def __del__(self):
        for cache_list, token in self.pending:
            for idx in range(len(cache_list) - 1, -1, -1):
                if cache_list[idx][0] == token:
                    cache_list.pop(idx)
                    break


class RoutedModule(nn.Module):
    """
    Base of the routed layers: keeps the router choices of the forward pass during
    training. MixtureKitForCausalLM computes the load balancing loss and optional router
    z-loss from them, with the attention mask, and adds them to the training loss inside
    the autograd graph, so they follow loss scaling (gradient accumulation, fp16 scaling).
    """

    # (router logits, chosen experts) of the forward pass
    router_choices = None
    # Weight of this router's load balancing loss: alpha averaged over all routers
    loss_scale: float = 0.0
    # Weight of this router's z-loss: router_z_loss_coef averaged over all routers
    z_loss_scale: float = 0.0
    # Set by MixtureKitForCausalLM during its forward pass only: the recomputations of the
    # backward pass (gradient checkpointing) are not kept
    collect_aux_loss: bool = False
    # DeepSeek-V3 auxiliary-loss-free load balancing bias update speed (gamma)
    router_bias_update_speed: float = 0.0
    # Adaptive top-p dynamic routing threshold in (0.0, 1.0], or None to disable
    router_top_p: Optional[float] = None
    # Per-expert capacity factor (> 0), or None for unlimited capacity
    expert_capacity_factor: Optional[float] = None
    # Fraction of routed token-slot assignments dropped by capacity clipping on the last forward
    last_overflow_rate: float = 0.0
    # Vectorized stacked-weight batched expert execution during eval mode
    use_batched_experts: bool = False
    # True when experts differ in intermediate width (disables stacked-weight batched fast path)
    is_heterogeneous: bool = False
    # True when experts use Delta-SVD low-rank residual factors (disables stacked-weight batched fast path)
    is_delta_svd: bool = False
    # Routing probability normalization order: "topk_softmax" (default) or "softmax_topk"
    routing_strategy: str = "topk_softmax"
    # Test-time expert steering (SteerMoE): additive logit bias of shape (num_experts,), float32
    _steering_bias: Optional[torch.Tensor] = None
    # Test-time disabled expert indices (masked to -inf before routing)
    _disabled_experts: Optional[FrozenSet[int]] = None
    # Transformer block index assigned during convert_to_moe (for per-layer steering)
    _layer_idx: Optional[int] = None
    # Active forward hook handle on self.gate when steering is enabled (so tracing hooks see steered logits)
    _steering_gate_hook = None
    _steering_applied_in_gate: bool = False
    # Set by MixtureKitForCausalLM during its forward pass so bias updates exclude padding
    _active_token_mask = None
    _cache_bias_for_recompute: bool = False
    _in_forward: bool = False
    _last_forward_checkpointed: bool = False
    _did_forward: bool = False

    def _invalidate_batched_cache(self) -> None:
        pass

    def _apply_steering(self, logits: torch.Tensor) -> torch.Tensor:
        """Applies optional test-time SteerMoE logit biases and disabled-expert masks."""
        if self._steering_bias is None and not self._disabled_experts:
            return logits
        steered = logits.float()
        if self._steering_bias is not None:
            steered = steered + self._steering_bias.to(
                device=steered.device, dtype=steered.dtype
            )
        if self._disabled_experts:
            if self._steering_bias is None:
                steered = steered.clone()
            steered[..., list(self._disabled_experts)] = float("-inf")
        return steered.to(dtype=logits.dtype)

    def _steering_gate_hook_fn(self, gate, inputs, output):
        if self._steering_bias is None and not self._disabled_experts:
            return output
        self._steering_applied_in_gate = True
        return self._apply_steering(output)

    def _set_steering_state(
        self,
        bias: Optional[torch.Tensor],
        disabled: Optional[FrozenSet[int]],
    ) -> None:
        self._steering_bias = bias
        self._disabled_experts = disabled if disabled else None
        is_active = self._steering_bias is not None or bool(self._disabled_experts)
        if is_active:
            if self._steering_gate_hook is None and hasattr(self, "gate"):
                self._steering_gate_hook = self.gate.register_forward_hook(
                    self._steering_gate_hook_fn
                )
        else:
            if self._steering_gate_hook is not None:
                self._steering_gate_hook.remove()
                self._steering_gate_hook = None
            self._steering_applied_in_gate = False

    def train(self, mode: bool = True):
        if mode:
            self._invalidate_batched_cache()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self._invalidate_batched_cache()
        return super()._load_from_state_dict(*args, **kwargs)

    def load_state_dict(self, *args, **kwargs):
        self._invalidate_batched_cache()
        return super().load_state_dict(*args, **kwargs)

    def _apply(self, fn, recurse=True):
        self._invalidate_batched_cache()
        has_bias = "e_score_correction_bias" in self._buffers
        result = super()._apply(fn, recurse=recurse)
        if has_bias:
            bias = self._buffers.get("e_score_correction_bias")
            if isinstance(bias, torch.Tensor) and not bias.is_meta:
                if bias.dtype in (torch.float16, torch.bfloat16):
                    bias = bias.float()
                    self._buffers["e_score_correction_bias"] = bias
                if bias.requires_grad:
                    bias.requires_grad_(False)
        return result

    def _init_router_bias(
        self,
        num_experts: int,
        router_bias_update_speed: float = 0.0,
        use_router_bias: bool = False,
        device=None,
    ) -> None:
        self.router_bias_update_speed = float(router_bias_update_speed or 0.0)
        if self.router_bias_update_speed > 0.0 or use_router_bias:
            buf_device = None if (device is not None and device.type == "meta") else device
            self.register_buffer(
                "e_score_correction_bias",
                torch.zeros(num_experts, device=buf_device, dtype=torch.float32),
            )

    def _select_router_bias(self):
        """
        Returns `(bias_for_dispatch, is_recomputing)` for the current forward pass.
        Under gradient checkpointing, backward recomputation reuses the pre-update bias
        from the forward pass so expert routing matches, the bias is not updated twice,
        and `last_overflow_rate` is not overwritten by backward recomputation.
        """
        recompute_cache = self.__dict__.get("_recompute_biases")
        is_recomputing = (
            not self._in_forward
            and self.training
            and torch.is_grad_enabled()
            and (
                self._last_forward_checkpointed
                or (bool(recompute_cache) and not self.collect_aux_loss)
            )
        )
        bias = getattr(self, "e_score_correction_bias", None)
        if bias is None:
            return None, is_recomputing
        if bias.is_meta:
            gate_w = _active_module_weight(self.gate)
            device = None if gate_w.is_meta else gate_w.device
            bias = torch.zeros(self.num_experts, device=device, dtype=torch.float32)
            self._buffers["e_score_correction_bias"] = bias
        if is_recomputing and recompute_cache:
            _, cached_bias = recompute_cache.pop()
            return cached_bias, True
        return bias, is_recomputing

    @torch.no_grad()
    def _update_router_bias(
        self, top_ids: torch.Tensor, dispatched_mask: Optional[torch.Tensor] = None
    ) -> None:
        """
        Updates `e_score_correction_bias` using DeepSeek-V3 sign-based load balancing.
        When `dispatched_mask` is provided (from `router_top_p` or `expert_capacity_factor`),
        only actually dispatched non-padding slots contribute to expert load.
        """
        bias = getattr(self, "e_score_correction_bias", None)
        if not self.training or self.router_bias_update_speed <= 0.0 or bias is None:
            return
        n_tokens = top_ids.shape[0]
        if n_tokens == 0:
            return
        one_hot = F.one_hot(top_ids, self.num_experts).float()
        if dispatched_mask is not None:
            one_hot = one_hot * dispatched_mask.to(
                device=one_hot.device, dtype=torch.float32
            ).unsqueeze(-1)
        slots = one_hot.sum(dim=1)
        mask = self._active_token_mask
        if mask is not None and mask.dim() in (1, 2) and mask.numel() == n_tokens:
            weights = (mask.reshape(-1) != 0).to(slots.device, dtype=torch.float32)
            expert_counts = (slots * weights[:, None]).sum(dim=0)
        else:
            expert_counts = slots.sum(dim=0)
        total = expert_counts.sum()
        if total.item() == 0:
            return
        actual_load = expert_counts / total
        target_load = 1.0 / self.num_experts
        delta = self.router_bias_update_speed * torch.sign(target_load - actual_load)
        bias.add_(delta.to(device=bias.device, dtype=bias.dtype))

    def _run_dispatch(self, flat, logits, experts, out_features: int):
        bias, is_recomputing = self._select_router_bias()
        router_top_p = self.router_top_p
        cap_factor = self.expert_capacity_factor

        # Fast default path: no bias, no top-p, no capacity clipping
        if bias is None and router_top_p is None and cap_factor is None:
            output, top_ids = _dispatch(
                flat,
                logits,
                self.num_experts_per_tok,
                experts,
                out_features=out_features,
                norm_topk_prob=self.norm_topk_prob,
                routing_strategy=self.routing_strategy,
            )
            if not is_recomputing:
                self.last_overflow_rate = 0.0
                self._did_forward = True
            return output, top_ids

        will_update_bias = (
            not is_recomputing
            and self.training
            and self.router_bias_update_speed > 0.0
            and bias is not None
        )
        bias_snapshot = (
            bias.detach().clone()
            if (will_update_bias and self._cache_bias_for_recompute)
            else None
        )
        need_overflow = cap_factor is not None
        need_dispatched_mask = will_update_bias and (
            router_top_p is not None or cap_factor is not None
        )

        dispatched = _dispatch(
            flat,
            logits,
            self.num_experts_per_tok,
            experts,
            out_features=out_features,
            norm_topk_prob=self.norm_topk_prob,
            e_score_correction_bias=bias_snapshot if bias_snapshot is not None else bias,
            router_top_p=router_top_p,
            expert_capacity_factor=cap_factor,
            return_overflow_rate=need_overflow,
            return_dispatched_mask=need_dispatched_mask,
            routing_strategy=self.routing_strategy,
        )
        if need_overflow and need_dispatched_mask:
            output, top_ids, overflow_rate, dispatched_mask = dispatched
        elif need_overflow:
            output, top_ids, overflow_rate = dispatched
            dispatched_mask = None
        elif need_dispatched_mask:
            output, top_ids, dispatched_mask = dispatched
            overflow_rate = 0.0
        else:
            output, top_ids = dispatched
            overflow_rate = 0.0
            dispatched_mask = None

        if not is_recomputing:
            self.last_overflow_rate = overflow_rate
            self._did_forward = True
        if will_update_bias:
            if bias_snapshot is not None:
                cache = self.__dict__.setdefault("_recompute_biases", [])
                token = object()
                cache.append((token, bias_snapshot))
                self.__dict__.setdefault("_pending_recompute_tokens", []).append((cache, token))
            self._update_router_bias(top_ids, dispatched_mask=dispatched_mask)
        return output, top_ids

    def _add_load_balancing_loss(self, output, logits, top_ids):
        if self.training and (self.loss_scale or self.z_loss_scale) and self.collect_aux_loss:
            self.router_choices = (logits, top_ids)  # no operation: recomputations match
        return output


_GROUPED_MM_FN = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)


def _get_grouped_mm_fn():
    """Returns the native PyTorch grouped-GEMM kernel if available."""
    return getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)


def has_grouped_gemm() -> bool:
    """Returns True when PyTorch exposes a native grouped-GEMM kernel (`grouped_mm`)."""
    return _get_grouped_mm_fn() is not None


def _validate_routing_strategy(strategy: Optional[str]) -> str:
    if strategy is None:
        return "topk_softmax"
    if strategy not in ("topk_softmax", "softmax_topk"):
        raise ValueError(
            f"routing_strategy must be 'topk_softmax' or 'softmax_topk', got {strategy!r}"
        )
    return strategy


def _compute_topk_routing(
    logits: torch.Tensor,
    top_k: int,
    out_dtype: torch.dtype,
    norm_topk_prob: bool,
    e_score_correction_bias: Optional[torch.Tensor] = None,
    router_top_p: Optional[float] = None,
    routing_strategy: str = "topk_softmax",
):
    """Computes `(top_ids, top_weights, keep_mask)` identically for loop and batched dispatch."""
    keep_mask = None
    if routing_strategy == "softmax_topk":
        probs = F.softmax(logits.float(), dim=-1)
        if e_score_correction_bias is None:
            top_weights, top_ids = torch.topk(probs, top_k, dim=-1)
        else:
            selection_scores = probs + e_score_correction_bias.to(
                device=probs.device, dtype=probs.dtype
            )
            neg_inf = torch.isneginf(logits)
            if neg_inf.any():
                selection_scores = selection_scores.masked_fill(neg_inf, float("-inf"))
            top_ids = torch.topk(selection_scores, top_k, dim=-1).indices
            top_weights = probs.gather(-1, top_ids)
        if router_top_p is not None and top_k > 1:
            cumsum = top_weights.cumsum(dim=-1)
            keep_mask = torch.ones_like(top_weights, dtype=torch.bool)
            keep_mask[:, 1:] = cumsum[:, :-1] < router_top_p
            top_weights = top_weights.masked_fill(~keep_mask, 0.0)
        if norm_topk_prob:
            top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True).clamp(min=1e-20)
        top_weights = top_weights.to(out_dtype)
        return top_ids, top_weights, keep_mask

    if e_score_correction_bias is None:
        top_logits, top_ids = logits.topk(top_k, dim=-1)
        if router_top_p is None:
            if norm_topk_prob:
                top_weights = top_logits.softmax(dim=-1, dtype=torch.float).to(out_dtype)
            else:
                probs = logits.softmax(dim=-1, dtype=torch.float)
                top_weights = probs.gather(-1, top_ids).to(out_dtype)
        else:
            probs = logits.softmax(dim=-1, dtype=torch.float)
            top_weights = probs.gather(-1, top_ids)
            if top_k > 1:
                cumsum = top_weights.cumsum(dim=-1)
                keep_mask = torch.ones_like(top_weights, dtype=torch.bool)
                keep_mask[:, 1:] = cumsum[:, :-1] < router_top_p
                top_weights = top_weights.masked_fill(~keep_mask, 0.0)
            if norm_topk_prob:
                top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True).clamp(min=1e-20)
            top_weights = top_weights.to(out_dtype)
    else:
        probs = F.softmax(logits.float(), dim=-1)
        selection_scores = probs + e_score_correction_bias.to(
            device=probs.device, dtype=probs.dtype
        )
        neg_inf = torch.isneginf(logits)
        if neg_inf.any():
            selection_scores = selection_scores.masked_fill(neg_inf, float("-inf"))
        top_ids = torch.topk(selection_scores, top_k, dim=-1).indices
        top_weights = probs.gather(-1, top_ids)
        if router_top_p is not None and top_k > 1:
            cumsum = top_weights.cumsum(dim=-1)
            keep_mask = torch.ones_like(top_weights, dtype=torch.bool)
            keep_mask[:, 1:] = cumsum[:, :-1] < router_top_p
            top_weights = top_weights.masked_fill(~keep_mask, 0.0)
        if norm_topk_prob:
            top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True).clamp(min=1e-20)
        top_weights = top_weights.to(out_dtype)
    return top_ids, top_weights, keep_mask


def _prepare_batched_assignments(
    n_tokens: int,
    num_experts: int,
    top_k: int,
    top_ids: torch.Tensor,
    top_weights: torch.Tensor,
    keep_mask: Optional[torch.Tensor] = None,
    expert_capacity_factor: Optional[float] = None,
):
    """
    Groups active token-expert assignments by expert ID without any Python loop over experts.
    Returns `(unique_experts, counts, sorted_tokens, sorted_weights, compact_e, pos_in_expert, max_c, overflow_rate)`.
    """
    flat_ids = top_ids.reshape(-1)
    flat_weights = top_weights.reshape(-1)
    if keep_mask is not None:
        active_pos = torch.nonzero(keep_mask.reshape(-1), as_tuple=False).squeeze(-1)
        flat_ids = flat_ids[active_pos]
        flat_weights = flat_weights[active_pos]
        flat_tokens = active_pos.div(top_k, rounding_mode="trunc")
        total_assignments = flat_ids.numel()
    else:
        total_assignments = n_tokens * top_k
        if top_k == 1:
            flat_tokens = torch.arange(n_tokens, device=top_ids.device)
        else:
            flat_tokens = torch.arange(n_tokens, device=top_ids.device).repeat_interleave(top_k)

    if total_assignments == 0:
        empty = top_ids.new_empty(0)
        return empty, empty, empty, flat_weights[:0], empty, empty, 0, 0.0

    if expert_capacity_factor is not None:
        # Two-pass stable sort: group by expert_id, highest weight first, ties in token order
        w_order = flat_weights.argsort(descending=True, stable=True)
        e_order = flat_ids[w_order].argsort(stable=True)
        order = w_order[e_order]
    else:
        order = flat_ids.argsort()

    sorted_experts = flat_ids[order]
    sorted_tokens = flat_tokens[order]
    sorted_weights = flat_weights[order]

    unique_experts, counts = torch.unique_consecutive(sorted_experts, return_counts=True)
    n_active = unique_experts.shape[0]
    ends = counts.cumsum(0)
    starts = ends - counts
    compact_e = torch.repeat_interleave(
        torch.arange(n_active, device=sorted_experts.device), counts
    )
    pos_in_expert = (
        torch.arange(total_assignments, device=sorted_experts.device)
        - torch.repeat_interleave(starts, counts)
    )
    max_c = int(counts.max().item())

    overflow_rate = 0.0
    if expert_capacity_factor is not None:
        cap = max(1, math.ceil(expert_capacity_factor * n_tokens * top_k / num_experts))
        if max_c > cap:
            keep = pos_in_expert < cap
            dropped = total_assignments - int(keep.sum().item())
            overflow_rate = float(dropped) / float(total_assignments)
            sorted_tokens = sorted_tokens[keep]
            sorted_weights = sorted_weights[keep]
            compact_e = compact_e[keep]
            pos_in_expert = pos_in_expert[keep]
            counts = counts.clamp(max=cap)
            max_c = cap

    return (
        unique_experts,
        counts,
        sorted_tokens,
        sorted_weights,
        compact_e,
        pos_in_expert,
        max_c,
        overflow_rate,
    )


def _validate_router_top_p(top_p: Optional[float]) -> Optional[float]:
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
            f"router_top_p must be None or a finite number in (0.0, 1.0], got {top_p!r}"
        )
    return float(top_p)


def _validate_expert_capacity_factor(factor: Optional[float]) -> Optional[float]:
    if factor is None:
        return None
    if (
        isinstance(factor, bool)
        or not isinstance(factor, (int, float))
        or not math.isfinite(factor)
        or factor <= 0.0
    ):
        raise ValueError(
            f"expert_capacity_factor must be None or a positive finite number, got {factor!r}"
        )
    return float(factor)


def _try_grouped_linear_dispatch(
    inputs, expert_list, token_indices, sorted_weights, counts, output
):
    """
    Optional CUDA grouped-GEMM fast path for pure bias-free `nn.Linear` experts during
    inference (e.g. BTX). Zero-copy on empty experts; returns `None` to fall back cleanly
    whenever hardware, dtype, alignment, hooks, or custom modules are incompatible.
    """
    if (
        _GROUPED_MM_FN is None
        or not inputs.is_cuda
        or inputs.dtype not in (torch.bfloat16, torch.float16)
    ):
        return None
    active_experts = []
    active_counts = []
    for expert, count in zip(expert_list, counts):
        if count == 0:
            continue
        if (
            type(expert) is not nn.Linear
            or expert.bias is not None
            or expert._forward_hooks
            or expert._forward_pre_hooks
            or expert.weight.device != inputs.device
            or expert.weight.dtype != inputs.dtype
        ):
            return None
        active_experts.append(expert)
        active_counts.append(count)
    if len(active_experts) < 2:
        return None
    in_features = inputs.shape[-1]
    out_features = active_experts[0].out_features
    if in_features % 16 != 0 or out_features % 16 != 0:
        return None
    if any(e.out_features != out_features for e in active_experts):
        return None
    try:
        gathered = inputs.index_select(0, token_indices).contiguous()
        weights_3d = torch.stack([e.weight for e in active_experts], dim=0).transpose(-2, -1)
        offs = torch.tensor(active_counts, device=inputs.device, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        projected = _GROUPED_MM_FN(gathered, weights_3d, offs=offs)
    except (RuntimeError, NotImplementedError, TypeError):
        return None
    contribution = projected * sorted_weights[:, None]
    if output is None:
        output = inputs.new_zeros(inputs.shape[0], out_features)
    output.index_add_(0, token_indices, contribution.to(device=output.device, dtype=output.dtype))
    return output


def _dispatch(
    inputs,
    logits,
    top_k: int,
    experts,
    out_features: Optional[int] = None,
    norm_topk_prob: Optional[bool] = None,
    skip_empty: bool = True,
    e_score_correction_bias: Optional[torch.Tensor] = None,
    router_top_p: Optional[float] = None,
    expert_capacity_factor: Optional[float] = None,
    return_overflow_rate: bool = False,
    return_dispatched_mask: bool = False,
    routing_strategy: str = "topk_softmax",
):
    """Sends every token to its top-k experts and sums their weighted outputs."""
    if routing_strategy != "topk_softmax":
        routing_strategy = _validate_routing_strategy(routing_strategy)
    if norm_topk_prob is None:
        if routing_strategy == "softmax_topk":
            norm_topk_prob = False
        else:
            # Top-1 uses Switch Transformer probabilities over all experts so LM loss yields
            # non-zero gradients to routers; top-k > 1 renormalizes over the selected top-k.
            norm_topk_prob = top_k > 1
    if logits.device != inputs.device:
        logits = logits.to(inputs.device)

    fast_default = router_top_p is None and expert_capacity_factor is None
    if not fast_default:
        if router_top_p is not None:
            router_top_p = _validate_router_top_p(router_top_p)
        if expert_capacity_factor is not None:
            expert_capacity_factor = _validate_expert_capacity_factor(expert_capacity_factor)

    top_ids, top_weights, keep_mask = _compute_topk_routing(
        logits,
        top_k,
        inputs.dtype,
        norm_topk_prob,
        e_score_correction_bias=e_score_correction_bias,
        router_top_p=router_top_p,
        routing_strategy=routing_strategy,
    )

    expert_list = (
        experts if isinstance(experts, (list, tuple, nn.ModuleList)) else list(experts)
    )
    num_experts = len(expert_list)
    n_tokens = inputs.shape[0]
    output = inputs.new_zeros(n_tokens, out_features) if out_features is not None else None

    # Single vectorized token-grouping pass: 1 host sync (bincount.tolist) instead of E
    flat_ids = top_ids.reshape(-1)
    flat_weights = top_weights.reshape(-1)
    if fast_default:
        order = flat_ids.argsort()
        token_indices = order if top_k == 1 else order.div(top_k, rounding_mode="trunc")
        sorted_weights = flat_weights[order]
        total_assignments = n_tokens * top_k
        counts = torch.bincount(flat_ids, minlength=num_experts).tolist()
        cap = None
        any_overflow = False
        sorted_pos = None
    else:
        use_stable_sort = expert_capacity_factor is not None
        if keep_mask is not None:
            active_pos = torch.nonzero(keep_mask.reshape(-1), as_tuple=False).squeeze(-1)
            flat_ids = flat_ids[active_pos]
            flat_weights = flat_weights[active_pos]
            order = flat_ids.argsort(stable=use_stable_sort)
            sorted_pos = active_pos[order]
            token_indices = sorted_pos.div(top_k, rounding_mode="trunc")
            sorted_weights = flat_weights[order]
            total_assignments = flat_ids.numel()
        else:
            order = flat_ids.argsort(stable=use_stable_sort)
            sorted_pos = order
            token_indices = order if top_k == 1 else order.div(top_k, rounding_mode="trunc")
            sorted_weights = flat_weights[order]
            total_assignments = n_tokens * top_k
        counts = torch.bincount(flat_ids, minlength=num_experts).tolist()
        cap = (
            max(1, math.ceil(expert_capacity_factor * n_tokens * top_k / num_experts))
            if expert_capacity_factor is not None
            else None
        )
        any_overflow = cap is not None and any(c > cap for c in counts)

    grad_enabled = torch.is_grad_enabled()

    if (
        not any_overflow
        and not grad_enabled
        and _GROUPED_MM_FN is not None
        and total_assignments > 0
    ):
        grouped_out = _try_grouped_linear_dispatch(
            inputs, expert_list, token_indices, sorted_weights, counts, output
        )
        if grouped_out is not None:
            if return_overflow_rate and return_dispatched_mask:
                return grouped_out, top_ids, 0.0, keep_mask
            if return_overflow_rate:
                return grouped_out, top_ids, 0.0
            if return_dispatched_mask:
                return grouped_out, top_ids, keep_mask
            return grouped_out, top_ids

    index_chunks = token_indices.split(counts)
    weight_chunks = sorted_weights.split(counts)
    dropped = 0
    track_dispatched = return_dispatched_mask and any_overflow
    pos_chunks = sorted_pos.split(counts) if track_dispatched else None
    kept_pos_list = [] if track_dispatched else None

    for idx, (expert, rows, weights, count) in enumerate(
        zip(expert_list, index_chunks, weight_chunks, counts)
    ):
        if count == 0 and skip_empty:
            # Skip empty experts during inference/eval or when experts are frozen (default
            # router training). Keep graph attachment only for trainable experts under grad
            # so DDP/ZeRO-3 backward never hangs.
            if not grad_enabled or not any(p.requires_grad for p in expert.parameters()):
                continue
        if cap is not None and count > cap:
            keep = torch.argsort(weights, descending=True, stable=True)[:cap]
            rows = rows[keep]
            weights = weights[keep]
            dropped += count - cap
            if track_dispatched:
                kept_pos_list.append(pos_chunks[idx][keep])
        elif track_dispatched and count > 0:
            kept_pos_list.append(pos_chunks[idx])
        ex_out = expert(inputs.index_select(0, rows))
        w = weights[:, None]
        if w.device != ex_out.device or w.dtype != ex_out.dtype:
            w = w.to(device=ex_out.device, dtype=ex_out.dtype)
        contribution = ex_out * w
        if output is None:
            output = inputs.new_zeros(n_tokens, contribution.shape[-1])
        if contribution.device != output.device or contribution.dtype != output.dtype:
            contribution = contribution.to(device=output.device, dtype=output.dtype)
        output.index_add_(0, rows, contribution)

    if output is None:
        sample = expert_list[0](inputs[:0])
        output = inputs.new_zeros(n_tokens, sample.shape[-1])

    dispatched_mask = None
    if return_dispatched_mask:
        if track_dispatched:
            dispatched_mask = torch.zeros(
                n_tokens * top_k, dtype=torch.bool, device=top_ids.device
            )
            if kept_pos_list:
                dispatched_mask[torch.cat(kept_pos_list)] = True
            dispatched_mask = dispatched_mask.view(n_tokens, top_k)
        else:
            dispatched_mask = keep_mask

    overflow_rate = (
        float(dropped) / float(total_assignments)
        if (cap is not None and total_assignments > 0)
        else 0.0
    )
    if return_overflow_rate and return_dispatched_mask:
        return output, top_ids, overflow_rate, dispatched_mask
    if return_overflow_rate:
        return output, top_ids, overflow_rate
    if return_dispatched_mask:
        return output, top_ids, dispatched_mask
    return output, top_ids


# ----------------------------------------------------------------------------------------
# BTX: routed projections
# ----------------------------------------------------------------------------------------


class RoutedExperts(RoutedModule):
    """A projection replicated across experts, with a learned top-k router."""

    def __init__(
        self,
        projection: nn.Module,
        num_experts: int,
        top_k: int,
        norm_topk_prob: Optional[bool] = None,
        router_bias_update_speed: float = 0.0,
        use_router_bias: bool = False,
        router_top_p: Optional[float] = None,
        expert_capacity_factor: Optional[float] = None,
        use_batched_experts: bool = False,
        routing_strategy: str = "topk_softmax",
    ):
        super().__init__()
        weight = projection.weight
        if isinstance(projection, nn.Linear):
            self.in_features, self.out_features = projection.in_features, projection.out_features
        else:  # transformers Conv1D stores (in_features, out_features)
            self.in_features, self.out_features = weight.shape
        self.num_experts = num_experts
        self.num_experts_per_tok = top_k
        self.routing_strategy = _validate_routing_strategy(routing_strategy)
        if norm_topk_prob is None:
            self.norm_topk_prob = (
                False if self.routing_strategy == "softmax_topk" else (top_k > 1)
            )
        else:
            self.norm_topk_prob = bool(norm_topk_prob)
        self.router_top_p = _validate_router_top_p(router_top_p)
        self.expert_capacity_factor = _validate_expert_capacity_factor(expert_capacity_factor)
        self.last_overflow_rate = 0.0
        self.use_batched_experts = bool(use_batched_experts)
        self._stacked_weight: Optional[torch.Tensor] = None
        self._stacked_bias: Optional[torch.Tensor] = None
        # The parameter names (gate, experts.expert_i) define the checkpoint layout
        self.gate = nn.Linear(
            self.in_features, num_experts, bias=False, device=weight.device, dtype=weight.dtype
        )
        self.experts = nn.ModuleDict(
            {f"expert_{i}": copy.deepcopy(projection) for i in range(num_experts)}
        )
        self._init_router_bias(
            num_experts,
            router_bias_update_speed=router_bias_update_speed,
            use_router_bias=use_router_bias,
            device=weight.device,
        )

    def _invalidate_batched_cache(self) -> None:
        self._stacked_weight = None
        self._stacked_bias = None

    def _get_stacked_weights(self):
        experts = list(self.experts.values())
        if not experts:
            return None, None
        ref = experts[0]
        if (
            type(ref) is not nn.Linear
            or ref.weight.is_meta
            or ref._forward_hooks
            or ref._forward_pre_hooks
        ):
            return None, None
        ref_device = ref.weight.device
        ref_dtype = ref.weight.dtype
        ref_in = ref.in_features
        ref_out = ref.out_features

        has_any_bias = False
        for e in experts:
            if (
                type(e) is not nn.Linear
                or e._forward_hooks
                or e._forward_pre_hooks
                or e.weight.is_meta
                or e.weight.device != ref_device
                or e.weight.dtype != ref_dtype
                or e.in_features != ref_in
                or e.out_features != ref_out
            ):
                return None, None
            if e.bias is not None:
                if e.bias.is_meta or e.bias.device != ref_device or e.bias.dtype != ref_dtype:
                    return None, None
                has_any_bias = True

        stacked_w = self._stacked_weight
        stacked_b = self._stacked_bias
        if (
            stacked_w is None
            or stacked_w.device != ref_device
            or stacked_w.dtype != ref_dtype
            or stacked_w.shape != (len(experts), ref_out, ref_in)
            or (
                has_any_bias
                and (
                    stacked_b is None
                    or stacked_b.device != ref_device
                    or stacked_b.dtype != ref_dtype
                    or stacked_b.shape != (len(experts), ref_out)
                )
            )
            or (not has_any_bias and stacked_b is not None)
        ):
            with torch.no_grad():
                stacked_w = torch.stack([e.weight.detach() for e in experts], dim=0).contiguous()
                if has_any_bias:
                    stacked_b = torch.stack(
                        [
                            e.bias.detach()
                            if e.bias is not None
                            else torch.zeros(ref_out, device=ref_device, dtype=ref_dtype)
                            for e in experts
                        ],
                        dim=0,
                    ).contiguous()
                else:
                    stacked_b = None
            self._stacked_weight = stacked_w
            self._stacked_bias = stacked_b
        return stacked_w, stacked_b

    def _run_batched_dispatch(self, flat, logits):
        stacked_w, stacked_b = self._get_stacked_weights()
        if stacked_w is None:
            return None

        bias, _ = self._select_router_bias()
        router_top_p = _validate_router_top_p(self.router_top_p)
        cap_factor = _validate_expert_capacity_factor(self.expert_capacity_factor)
        if logits.device != flat.device:
            logits = logits.to(flat.device)

        top_ids, top_weights, keep_mask = _compute_topk_routing(
            logits,
            self.num_experts_per_tok,
            flat.dtype,
            self.norm_topk_prob,
            e_score_correction_bias=bias,
            router_top_p=router_top_p,
            routing_strategy=self.routing_strategy,
        )

        n_tokens = flat.shape[0]
        if n_tokens == 0:
            self.last_overflow_rate = 0.0
            self._did_forward = True
            return flat.new_zeros(0, self.out_features), top_ids

        (
            unique_experts,
            counts,
            sorted_tokens,
            sorted_weights,
            compact_e,
            pos_in_expert,
            max_c,
            overflow_rate,
        ) = _prepare_batched_assignments(
            n_tokens,
            self.num_experts,
            self.num_experts_per_tok,
            top_ids,
            top_weights,
            keep_mask=keep_mask,
            expert_capacity_factor=cap_factor,
        )

        if sorted_tokens.numel() == 0:
            self.last_overflow_rate = overflow_rate
            self._did_forward = True
            return flat.new_zeros(n_tokens, self.out_features), top_ids

        w_device, w_dtype = stacked_w.device, stacked_w.dtype
        x = (
            flat
            if (flat.device == w_device and flat.dtype == w_dtype)
            else flat.to(device=w_device, dtype=w_dtype)
        )
        idx_unique = unique_experts if unique_experts.device == w_device else unique_experts.to(w_device)
        idx_tokens = sorted_tokens if sorted_tokens.device == w_device else sorted_tokens.to(w_device)
        n_active = idx_unique.shape[0]
        w_act = stacked_w if n_active == self.num_experts else stacked_w.index_select(0, idx_unique)
        b_act = (
            None
            if stacked_b is None
            else (stacked_b if n_active == self.num_experts else stacked_b.index_select(0, idx_unique))
        )

        y_flat = None
        grouped_mm_fn = _get_grouped_mm_fn()
        if (
            grouped_mm_fn is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and n_active >= 2
            and self.in_features % 16 == 0
            and self.out_features % 16 == 0
        ):
            try:
                gathered = x.index_select(0, idx_tokens).contiguous()
                offs = counts.to(w_device).cumsum(0, dtype=torch.int32)
                y_flat = grouped_mm_fn(gathered, w_act.transpose(-2, -1), offs=offs)
                if b_act is not None:
                    idx_compact = compact_e if compact_e.device == w_device else compact_e.to(w_device)
                    y_flat = y_flat + b_act.index_select(0, idx_compact)
            except (RuntimeError, NotImplementedError, TypeError):
                y_flat = None

        if y_flat is None:
            if max_c == 1:
                x_batched = x.index_select(0, idx_tokens).unsqueeze(1)
                y_batched = torch.bmm(x_batched, w_act.transpose(-2, -1))
                if b_act is not None:
                    y_batched = y_batched + b_act.unsqueeze(1)
                y_flat = y_batched.squeeze(1)
            else:
                idx_compact = compact_e if compact_e.device == w_device else compact_e.to(w_device)
                idx_pos = pos_in_expert if pos_in_expert.device == w_device else pos_in_expert.to(w_device)
                x_batched = x.new_zeros(n_active, max_c, self.in_features)
                x_batched[idx_compact, idx_pos] = x.index_select(0, idx_tokens)
                y_batched = torch.bmm(x_batched, w_act.transpose(-2, -1))
                if b_act is not None:
                    y_batched = y_batched + b_act.unsqueeze(1)
                y_flat = y_batched[idx_compact, idx_pos]

        w_mul = sorted_weights.to(device=y_flat.device, dtype=y_flat.dtype).unsqueeze(-1)
        contribution = y_flat * w_mul
        output = flat.new_zeros(n_tokens, self.out_features)
        if contribution.device != output.device or contribution.dtype != output.dtype:
            contribution = contribution.to(device=output.device, dtype=output.dtype)
        output.index_add_(0, sorted_tokens, contribution)
        self.last_overflow_rate = overflow_rate
        self._did_forward = True
        return output, top_ids

    def forward(self, inputs):
        flat = inputs.reshape(-1, inputs.shape[-1])
        gate_w = _active_module_weight(self.gate)
        gate_in = (
            flat
            if (flat.device == gate_w.device and flat.dtype == gate_w.dtype)
            else flat.to(device=gate_w.device, dtype=gate_w.dtype)
        )
        self._steering_applied_in_gate = False
        logits = self.gate(gate_in)
        if not self._steering_applied_in_gate:
            logits = self._apply_steering(logits)
        self._steering_applied_in_gate = False
        batched = (
            self._run_batched_dispatch(flat, logits)
            if (not self.training and self.use_batched_experts)
            else None
        )
        if batched is not None:
            output, top_ids = batched
        else:
            output, top_ids = self._run_dispatch(
                flat, logits, self.experts.values(), out_features=self.out_features
            )
        output = self._add_load_balancing_loss(output, logits, top_ids)
        return output.reshape(*inputs.shape[:-1], self.out_features)


# ----------------------------------------------------------------------------------------
# Traditional: routed expert MLPs
# ----------------------------------------------------------------------------------------


def _validate_expert_intermediate_sizes(
    sizes: Optional[Sequence[int]], num_experts: int
) -> Optional[List[int]]:
    if sizes is None:
        return None
    if not isinstance(sizes, (list, tuple)) or len(sizes) != num_experts:
        raise ValueError(
            f"expert_intermediate_sizes must be a sequence of length {num_experts}, got {sizes!r}"
        )
    validated: List[int] = []
    for size in sizes:
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(
                f"expert_intermediate_sizes entries must be positive integers, got {size!r}"
            )
        validated.append(int(size))
    return validated


def _build_mlp_with_width(
    mlp: nn.Module,
    intermediate_size: int,
    base_cfg,
    device: torch.device,
    dtype: torch.dtype,
) -> nn.Module:
    if base_cfg is None:
        raise ValueError(
            f"Cannot instantiate {type(mlp).__name__} with intermediate_size={intermediate_size}: "
            "base MLP has no config attribute."
        )
    expert_cfg = copy.copy(base_cfg)
    expert_cfg.intermediate_size = int(intermediate_size)
    mlp_cls = type(mlp)
    init_params = inspect.signature(mlp_cls.__init__).parameters
    kwargs = {}
    if "layer_idx" in init_params and hasattr(mlp, "layer_idx"):
        kwargs["layer_idx"] = mlp.layer_idx
    with torch.device(device):
        module = mlp_cls(expert_cfg, **kwargs)
    param = next(module.parameters(), None)
    if param is not None and (param.device != device or param.dtype != dtype):
        module = module.to(device=device, dtype=dtype)
    return module


class DeltaSVDLinear(nn.Module):
    """Low-rank Delta-SVD linear factor computing F.linear(F.linear(x, v), u)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
            raise ValueError(f"DeltaSVDLinear rank must be a positive integer, got {rank!r}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        factory_kwargs = {"device": device, "dtype": dtype}
        self.u = nn.Parameter(torch.zeros((self.out_features, self.rank), **factory_kwargs))
        self.v = nn.Parameter(torch.zeros((self.rank, self.in_features), **factory_kwargs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device != self.v.device or x.dtype != self.v.dtype:
            x = x.to(device=self.v.device, dtype=self.v.dtype)
        mid = F.linear(x, self.v)
        if mid.device != self.u.device or mid.dtype != self.u.dtype:
            mid = mid.to(device=self.u.device, dtype=self.u.dtype)
        return F.linear(mid, self.u)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}"
        )


class DeltaSVDMLP(nn.Module):
    """
    SwiGLU expert parameterized as low-rank Delta-SVD factors (`gate_proj`, `up_proj`,
    `down_proj`) added on top of a shared `base_mlp`. The shared `base_mlp` is stored in
    `self.__dict__["_base_mlp"]` so it is not double-registered in `state_dict()`.
    """

    def __init__(
        self,
        base_mlp: nn.Module,
        rank: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
            raise ValueError(f"DeltaSVDMLP rank must be a positive integer, got {rank!r}")
        for attr in ("gate_proj", "up_proj", "down_proj"):
            if not hasattr(base_mlp, attr):
                raise ValueError(
                    f"Delta-SVD expert compression requires base MLP to have {attr!r}."
                )
        if not callable(getattr(base_mlp, "act_fn", None)):
            raise ValueError("Delta-SVD expert compression requires base MLP to have a callable 'act_fn'.")
        # Keep non-submodule reference so state_dict() stores base_mlp weights once on TraditionalMoE
        self.__dict__["_base_mlp"] = base_mlp
        self.rank = int(rank)

        def _make_factor(proj: nn.Module) -> DeltaSVDLinear:
            if isinstance(proj, nn.Linear):
                in_f, out_f = proj.in_features, proj.out_features
            else:
                out_f, in_f = proj.weight.shape
            eff_rank = min(self.rank, in_f, out_f)
            return DeltaSVDLinear(in_f, out_f, eff_rank, device=device, dtype=dtype)

        self.gate_proj = _make_factor(base_mlp.gate_proj)
        self.up_proj = _make_factor(base_mlp.up_proj)
        self.down_proj = _make_factor(base_mlp.down_proj)

    def forward(self, x: torch.Tensor, base_mlp: Optional[nn.Module] = None) -> torch.Tensor:
        base = self.__dict__["_base_mlp"] if base_mlp is None else base_mlp
        base_gate = base.gate_proj(x)
        delta_gate = self.gate_proj(x)
        if delta_gate.device != base_gate.device or delta_gate.dtype != base_gate.dtype:
            delta_gate = delta_gate.to(device=base_gate.device, dtype=base_gate.dtype)
        gate = base_gate + delta_gate

        base_up = base.up_proj(x)
        delta_up = self.up_proj(x)
        if delta_up.device != base_up.device or delta_up.dtype != base_up.dtype:
            delta_up = delta_up.to(device=base_up.device, dtype=base_up.dtype)
        up = base_up + delta_up

        act = base.act_fn(gate) * up

        base_down = base.down_proj(act)
        delta_down = self.down_proj(act)
        if delta_down.device != base_down.device or delta_down.dtype != base_down.dtype:
            delta_down = delta_down.to(device=base_down.device, dtype=base_down.dtype)
        return base_down + delta_down


class TraditionalMoE(RoutedModule):
    """The feed-forward block replicated across experts, with one top-k router."""

    def __init__(
        self,
        mlp: nn.Module,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        norm_topk_prob: Optional[bool] = None,
        has_shared_expert: bool = False,
        router_bias_update_speed: float = 0.0,
        use_router_bias: bool = False,
        router_top_p: Optional[float] = None,
        expert_capacity_factor: Optional[float] = None,
        use_batched_experts: bool = False,
        expert_intermediate_sizes: Optional[Sequence[int]] = None,
        shared_expert_intermediate_size: Optional[int] = None,
        mlp_config=None,
        routing_strategy: str = "topk_softmax",
        expert_compression: Optional[str] = None,
        expert_compression_rank: int = 0,
    ):
        super().__init__()
        weight = next(mlp.parameters())
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.num_experts_per_tok = top_k
        self.routing_strategy = _validate_routing_strategy(routing_strategy)
        if norm_topk_prob is None:
            self.norm_topk_prob = (
                False if self.routing_strategy == "softmax_topk" else (top_k > 1)
            )
        else:
            self.norm_topk_prob = bool(norm_topk_prob)
        self.router_top_p = _validate_router_top_p(router_top_p)
        self.expert_capacity_factor = _validate_expert_capacity_factor(expert_capacity_factor)
        self.last_overflow_rate = 0.0
        validated_sizes = _validate_expert_intermediate_sizes(
            expert_intermediate_sizes, num_experts
        )
        self.expert_intermediate_sizes = validated_sizes
        self.is_heterogeneous = (
            validated_sizes is not None and len(set(validated_sizes)) > 1
        )
        if shared_expert_intermediate_size is not None:
            if (
                isinstance(shared_expert_intermediate_size, bool)
                or not isinstance(shared_expert_intermediate_size, int)
                or shared_expert_intermediate_size <= 0
            ):
                raise ValueError(
                    "shared_expert_intermediate_size must be None or a positive integer, "
                    f"got {shared_expert_intermediate_size!r}"
                )
            shared_expert_intermediate_size = int(shared_expert_intermediate_size)
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        base_cfg = getattr(mlp, "config", None)
        if base_cfg is None:
            base_cfg = mlp_config
        if expert_compression is None and mlp_config is not None:
            expert_compression = getattr(mlp_config, "expert_compression", None)
        if not expert_compression_rank and mlp_config is not None:
            expert_compression_rank = int(getattr(mlp_config, "expert_compression_rank", 0) or 0)
        self.expert_compression = expert_compression
        self.expert_compression_rank = int(expert_compression_rank or 0)
        self.is_delta_svd = (
            self.expert_compression == "delta_svd" and self.expert_compression_rank > 0
        )
        if self.is_delta_svd and self.is_heterogeneous:
            raise ValueError(
                "Delta-SVD expert compression cannot be combined with heterogeneous expert_intermediate_sizes."
            )
        # Batched stacked-weight execution requires homogeneous dense SwiGLU experts
        self.use_batched_experts = (
            False if (self.is_heterogeneous or self.is_delta_svd) else bool(use_batched_experts)
        )
        self._stacked_gate_up: Optional[torch.Tensor] = None
        self._stacked_down: Optional[torch.Tensor] = None
        self.gate = nn.Linear(
            hidden_size, num_experts, bias=False, device=weight.device, dtype=weight.dtype
        )
        if self.is_delta_svd:
            self.base_mlp = copy.deepcopy(mlp)
            self.experts = nn.ModuleList(
                DeltaSVDMLP(
                    self.base_mlp,
                    self.expert_compression_rank,
                    device=weight.device,
                    dtype=weight.dtype,
                )
                for _ in range(num_experts)
            )
        elif self.is_heterogeneous:
            self.experts = nn.ModuleList(
                _build_mlp_with_width(mlp, size, base_cfg, weight.device, weight.dtype)
                for size in validated_sizes
            )
        else:
            self.experts = nn.ModuleList(copy.deepcopy(mlp) for _ in range(num_experts))
        if has_shared_expert:
            # Parameter names match Qwen2MoeSparseMoeBlock (mlp.shared_expert.*, mlp.shared_expert_gate.weight)
            if shared_expert_intermediate_size is not None:
                self.shared_expert = _build_mlp_with_width(
                    mlp, shared_expert_intermediate_size, base_cfg, weight.device, weight.dtype
                )
            else:
                self.shared_expert = copy.deepcopy(mlp)
            self.shared_expert_gate = nn.Linear(
                hidden_size, 1, bias=False, device=weight.device, dtype=weight.dtype
            )
        self._init_router_bias(
            num_experts,
            router_bias_update_speed=router_bias_update_speed,
            use_router_bias=use_router_bias,
            device=weight.device,
        )

    def _invalidate_batched_cache(self) -> None:
        self._stacked_gate_up = None
        self._stacked_down = None

    def _get_stacked_swiglu_weights(self):
        if self.is_heterogeneous or self.is_delta_svd:
            return None, None, None
        experts = self.experts
        if not experts:
            return None, None, None
        ref = experts[0]
        ref_cls = type(ref)
        ref_modules = set(ref._modules.keys())
        if not (
            {"gate_proj", "up_proj", "down_proj"}
            <= ref_modules
            <= {"gate_proj", "up_proj", "down_proj", "act_fn"}
        ):
            return None, None, None
        ref_act = getattr(ref, "act_fn", None)
        if not callable(ref_act):
            return None, None, None
        if isinstance(ref_act, nn.Module):
            if (
                ref_act._forward_hooks
                or ref_act._forward_pre_hooks
                or any(True for _ in ref_act.parameters())
                or any(True for _ in ref_act.buffers())
            ):
                return None, None, None
        if (
            type(ref.gate_proj) is not nn.Linear
            or type(ref.up_proj) is not nn.Linear
            or type(ref.down_proj) is not nn.Linear
            or ref.gate_proj.weight.is_meta
            or ref.up_proj.weight.is_meta
            or ref.down_proj.weight.is_meta
        ):
            return None, None, None
        ref_device = ref.gate_proj.weight.device
        ref_dtype = ref.gate_proj.weight.dtype
        hidden = ref.gate_proj.in_features
        inter = ref.gate_proj.out_features
        if (
            hidden != self.hidden_size
            or ref.up_proj.in_features != hidden
            or ref.up_proj.out_features != inter
            or ref.down_proj.in_features != inter
            or ref.down_proj.out_features != hidden
        ):
            return None, None, None

        for e in experts:
            if (
                type(e) is not ref_cls
                or set(e._modules.keys()) != ref_modules
                or e._parameters
                or e._forward_hooks
                or e._forward_pre_hooks
            ):
                return None, None, None
            e_act = getattr(e, "act_fn", None)
            if isinstance(ref_act, nn.Module):
                if (
                    type(e_act) is not type(ref_act)
                    or getattr(e_act, "approximate", None)
                    != getattr(ref_act, "approximate", None)
                    or e_act._forward_hooks
                    or e_act._forward_pre_hooks
                    or any(True for _ in e_act.parameters())
                    or any(True for _ in e_act.buffers())
                ):
                    return None, None, None
            elif e_act is not ref_act:
                return None, None, None
            for proj, in_f, out_f in (
                (e.gate_proj, hidden, inter),
                (e.up_proj, hidden, inter),
                (e.down_proj, inter, hidden),
            ):
                if (
                    type(proj) is not nn.Linear
                    or proj.bias is not None
                    or proj._forward_hooks
                    or proj._forward_pre_hooks
                    or proj.weight.is_meta
                    or proj.weight.device != ref_device
                    or proj.weight.dtype != ref_dtype
                    or proj.in_features != in_f
                    or proj.out_features != out_f
                ):
                    return None, None, None

        stacked_gu = self._stacked_gate_up
        stacked_down = self._stacked_down
        n_experts = len(experts)
        if (
            stacked_gu is None
            or stacked_down is None
            or stacked_gu.device != ref_device
            or stacked_gu.dtype != ref_dtype
            or stacked_gu.shape != (n_experts, 2 * inter, hidden)
            or stacked_down.device != ref_device
            or stacked_down.dtype != ref_dtype
            or stacked_down.shape != (n_experts, hidden, inter)
        ):
            with torch.no_grad():
                stacked_gu = torch.stack(
                    [
                        torch.cat(
                            [e.gate_proj.weight.detach(), e.up_proj.weight.detach()], dim=0
                        )
                        for e in experts
                    ],
                    dim=0,
                ).contiguous()
                stacked_down = torch.stack(
                    [e.down_proj.weight.detach() for e in experts], dim=0
                ).contiguous()
            self._stacked_gate_up = stacked_gu
            self._stacked_down = stacked_down
        return stacked_gu, stacked_down, ref_act

    def _run_batched_dispatch(self, flat, logits):
        stacked_gu, stacked_down, act_fn = self._get_stacked_swiglu_weights()
        if stacked_gu is None:
            return None

        bias, _ = self._select_router_bias()
        router_top_p = _validate_router_top_p(self.router_top_p)
        cap_factor = _validate_expert_capacity_factor(self.expert_capacity_factor)
        if logits.device != flat.device:
            logits = logits.to(flat.device)

        top_ids, top_weights, keep_mask = _compute_topk_routing(
            logits,
            self.num_experts_per_tok,
            flat.dtype,
            self.norm_topk_prob,
            e_score_correction_bias=bias,
            router_top_p=router_top_p,
            routing_strategy=self.routing_strategy,
        )

        n_tokens = flat.shape[0]
        if n_tokens == 0:
            self.last_overflow_rate = 0.0
            self._did_forward = True
            return flat.new_zeros(0, self.hidden_size), top_ids

        (
            unique_experts,
            counts,
            sorted_tokens,
            sorted_weights,
            compact_e,
            pos_in_expert,
            max_c,
            overflow_rate,
        ) = _prepare_batched_assignments(
            n_tokens,
            self.num_experts,
            self.num_experts_per_tok,
            top_ids,
            top_weights,
            keep_mask=keep_mask,
            expert_capacity_factor=cap_factor,
        )

        if sorted_tokens.numel() == 0:
            self.last_overflow_rate = overflow_rate
            self._did_forward = True
            return flat.new_zeros(n_tokens, self.hidden_size), top_ids

        w_device, w_dtype = stacked_gu.device, stacked_gu.dtype
        x = (
            flat
            if (flat.device == w_device and flat.dtype == w_dtype)
            else flat.to(device=w_device, dtype=w_dtype)
        )
        idx_unique = unique_experts if unique_experts.device == w_device else unique_experts.to(w_device)
        idx_tokens = sorted_tokens if sorted_tokens.device == w_device else sorted_tokens.to(w_device)
        n_active = idx_unique.shape[0]
        inter_size = stacked_down.shape[-1]
        w_gu = stacked_gu if n_active == self.num_experts else stacked_gu.index_select(0, idx_unique)
        w_down = (
            stacked_down
            if n_active == self.num_experts
            else stacked_down.index_select(0, idx_unique)
        )

        y_flat = None
        grouped_mm_fn = _get_grouped_mm_fn()
        if (
            grouped_mm_fn is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and n_active >= 2
            and self.hidden_size % 16 == 0
            and inter_size % 16 == 0
        ):
            try:
                gathered = x.index_select(0, idx_tokens).contiguous()
                offs = counts.to(w_device).cumsum(0, dtype=torch.int32)
                gate_up = grouped_mm_fn(gathered, w_gu.transpose(-2, -1), offs=offs)
                gate_out, up_out = gate_up.chunk(2, dim=-1)
                mid = (act_fn(gate_out) * up_out).contiguous()
                y_flat = grouped_mm_fn(mid, w_down.transpose(-2, -1), offs=offs)
            except (RuntimeError, NotImplementedError, TypeError):
                y_flat = None

        if y_flat is None:
            if max_c == 1:
                x_batched = x.index_select(0, idx_tokens).unsqueeze(1)
                gate_up = torch.bmm(x_batched, w_gu.transpose(-2, -1))
                gate_out, up_out = gate_up.chunk(2, dim=-1)
                mid = act_fn(gate_out) * up_out
                y_flat = torch.bmm(mid, w_down.transpose(-2, -1)).squeeze(1)
            else:
                idx_compact = compact_e if compact_e.device == w_device else compact_e.to(w_device)
                idx_pos = pos_in_expert if pos_in_expert.device == w_device else pos_in_expert.to(w_device)
                x_batched = x.new_zeros(n_active, max_c, self.hidden_size)
                x_batched[idx_compact, idx_pos] = x.index_select(0, idx_tokens)
                gate_up = torch.bmm(x_batched, w_gu.transpose(-2, -1))
                gate_out, up_out = gate_up.chunk(2, dim=-1)
                mid = act_fn(gate_out) * up_out
                y_batched = torch.bmm(mid, w_down.transpose(-2, -1))
                y_flat = y_batched[idx_compact, idx_pos]

        w_mul = sorted_weights.to(device=y_flat.device, dtype=y_flat.dtype).unsqueeze(-1)
        contribution = y_flat * w_mul
        output = flat.new_zeros(n_tokens, self.hidden_size)
        if contribution.device != output.device or contribution.dtype != output.dtype:
            contribution = contribution.to(device=output.device, dtype=output.dtype)
        output.index_add_(0, sorted_tokens, contribution)
        self.last_overflow_rate = overflow_rate
        self._did_forward = True
        return output, top_ids

    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        gate_w = _active_module_weight(self.gate)
        gate_in = (
            flat
            if (flat.device == gate_w.device and flat.dtype == gate_w.dtype)
            else flat.to(device=gate_w.device, dtype=gate_w.dtype)
        )
        self._steering_applied_in_gate = False
        logits = self.gate(gate_in)
        if not self._steering_applied_in_gate:
            logits = self._apply_steering(logits)
        self._steering_applied_in_gate = False
        batched = (
            self._run_batched_dispatch(flat, logits)
            if (
                not self.training
                and self.use_batched_experts
                and not self.is_heterogeneous
                and not self.is_delta_svd
            )
            else None
        )
        if batched is not None:
            output, top_ids = batched
        else:
            output, top_ids = self._run_dispatch(
                flat, logits, self.experts, out_features=self.hidden_size
            )
        if hasattr(self, "shared_expert"):
            shared_out = self.shared_expert(flat)
            sg_w = _active_module_weight(self.shared_expert_gate)
            sg_in = (
                flat
                if (flat.device == sg_w.device and flat.dtype == sg_w.dtype)
                else flat.to(device=sg_w.device, dtype=sg_w.dtype)
            )
            shared_gate = torch.sigmoid(self.shared_expert_gate(sg_in))
            if shared_gate.device != shared_out.device:
                shared_gate = shared_gate.to(shared_out.device)
            shared_term = shared_gate * shared_out
            if shared_term.device != output.device or shared_term.dtype != output.dtype:
                shared_term = shared_term.to(device=output.device, dtype=output.dtype)
            output = output + shared_term
        output = self._add_load_balancing_loss(output, logits, top_ids)
        return output.reshape(hidden_states.shape)


# ----------------------------------------------------------------------------------------
# BTS: hub, expert streams and stitch layers
# ----------------------------------------------------------------------------------------


class StitchLayer(nn.Module):
    """This class implements the BTS stitch layer (eq. 3 & eq. 4 in the paper)."""

    def __init__(self, hidden_size: int, n_experts: int, merge_into_hub: bool, device=None, dtype=None):
        """
        Parameters
        ----------
        hidden_size: int
            The dimensionality of all hidden states.
        n_experts: int
            The total number of pretrained models including the hub.
        merge_into_hub: bool
            if True, merging from Experts to Hub (eq. 3),
            else merging from Hub to Experts (eq. 4).
        """
        super().__init__()
        self.merge_into_hub = merge_into_hub
        self.n_experts = n_experts
        self.hidden_size = hidden_size
        linear = lambda: nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)
        # W_proj[i] projects Expert-space into Hub-space
        self.w_proj = nn.ModuleList(linear() for _ in range(self.n_experts - 1))
        # Kept at length n_experts for checkpoint compatibility; on Hub-to-Expert layers,
        # w_gate[0] is unused so we freeze it and skip computing it in forward().
        self.w_gate = nn.ModuleList(linear() for _ in range(self.n_experts))
        if not merge_into_hub:
            self.w_gate[0].weight.requires_grad_(False)
        self.dropout = nn.Dropout(0.1)

    def forward(self, xs: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        assert len(xs) == self.n_experts
        x_hub, x_ex = xs[0], xs[1:]

        if self.merge_into_hub:  # Experts to Hub (eq. 3)
            g = torch.stack(
                [
                    gate(x_hub.to(device=gate.weight.device, dtype=gate.weight.dtype))
                    for gate in self.w_gate
                ],
                dim=-1,
            )  # (B, S, D, 1+N)
            g = self.dropout(
                torch.softmax(g, dim=-1, dtype=torch.float).to(
                    device=x_hub.device, dtype=x_hub.dtype
                )
            )
            h_ex = [
                p(x_ex[i].to(device=p.weight.device, dtype=p.weight.dtype)).to(
                    device=x_hub.device, dtype=x_hub.dtype
                )
                for i, p in enumerate(self.w_proj)
            ]
            stacked_result = torch.stack([x_hub] + h_ex, dim=-1)  # (B, S, D, 1+N)
            h_hub = (g * stacked_result).sum(-1)
            return [h_hub] + h_ex

        # Hub to Experts (eq. 4): skip unused w_gate[0]
        g = torch.stack(
            [
                gate(x_hub.to(device=gate.weight.device, dtype=gate.weight.dtype))
                for gate in self.w_gate[1:]
            ],
            dim=-1,
        )  # (B, S, D, N)
        g = self.dropout(
            torch.sigmoid(g.float()).to(device=x_hub.device, dtype=x_hub.dtype)
        )
        h_ex = [
            (1 - g[..., i]) * x_ex[i]
            + g[..., i]
            * self.w_proj[i](
                x_hub.to(device=self.w_proj[i].weight.device, dtype=self.w_proj[i].weight.dtype)
            ).to(device=x_ex[i].device, dtype=x_ex[i].dtype)
            for i in range(self.n_experts - 1)
        ]
        return [x_hub] + h_ex


_CACHE_EDITS = (
    "reorder_cache",
    "crop",
    "batch_repeat_interleave",
    "batch_select_indices",
    "reset",
    "offload",
    "prefetch",
)
_BTS_CACHE_CLASSES = {}


def _reconstruct_bts_cache(base_cls, state, expert_caches):
    """Top-level pickle/deepcopy reconstructor for dynamically subclassed BTS caches."""
    obj = base_cls.__new__(base_cls)
    if isinstance(state, dict):
        obj.__dict__.update(state)
    obj.bts_expert_caches = expert_caches
    try:
        obj.__class__ = _bts_cache_class(base_cls)
    except TypeError:
        pass
    return obj


def _bts_cache_class(base):
    """A subclass of the cache class forwarding the edits to `bts_expert_caches`."""
    if base not in _BTS_CACHE_CLASSES:

        def forward_edit(method):
            def edit_all(self, *args, **kwargs):
                result = getattr(base, method)(self, *args, **kwargs)
                for expert_cache in self.bts_expert_caches:
                    getattr(expert_cache, method)(*args, **kwargs)
                return result

            return edit_all

        methods = {m: forward_edit(m) for m in _CACHE_EDITS if hasattr(base, m)}

        if hasattr(base, "batch_split"):

            def batch_split(self, *args, **kwargs):
                hub_splits = base.batch_split(self, *args, **kwargs)
                expert_splits = [ec.batch_split(*args, **kwargs) for ec in self.bts_expert_caches]
                for i, hub_split in enumerate(hub_splits):
                    hub_split.bts_expert_caches = [es[i] for es in expert_splits]
                    try:
                        hub_split.__class__ = _bts_cache_class(type(hub_split))
                    except TypeError:
                        pass
                return hub_splits

            methods["batch_split"] = batch_split

        if hasattr(base, "from_batch_splits"):

            @classmethod
            def from_batch_splits(cls, splits, *args, **kwargs):
                hub_cache = base.from_batch_splits(splits, *args, **kwargs)
                if splits and all(hasattr(s, "bts_expert_caches") for s in splits):
                    n_streams = len(splits[0].bts_expert_caches)
                    hub_cache.bts_expert_caches = [
                        type(splits[0].bts_expert_caches[i]).from_batch_splits(
                            [s.bts_expert_caches[i] for s in splits], *args, **kwargs
                        )
                        for i in range(n_streams)
                    ]
                    try:
                        hub_cache.__class__ = _bts_cache_class(type(hub_cache))
                    except TypeError:
                        pass
                return hub_cache

            methods["from_batch_splits"] = from_batch_splits

        def __reduce__(self):
            expert_caches = self.bts_expert_caches
            state = {k: v for k, v in self.__dict__.items() if k != "bts_expert_caches"}
            return (_reconstruct_bts_cache, (base, state, expert_caches))

        methods["__reduce__"] = __reduce__
        _BTS_CACHE_CLASSES[base] = type(f"Bts{base.__name__}", (base,), methods)
    return _BTS_CACHE_CLASSES[base]


def bts_expert_caches(cache, n_streams: int):
    """
    One key/value cache per expert stream. The hub keeps the cache handled by
    transformers, the experts get copies of it attached to that cache, so they persist
    across the generation steps and follow its edits (beam search, assisted decoding).
    """
    if cache is None:
        return [None] * n_streams
    if not hasattr(cache, "bts_expert_caches"):
        if hasattr(cache, "get_seq_length") and cache.get_seq_length() > 0:
            raise ValueError(
                "Cannot attach BTS expert caches to a non-empty cache not created by a BTS "
                "model (expert streams would silently clone the hub's KV history)."
            )
        # Copied while still empty, before the first layer of the first forward pass
        cache.bts_expert_caches = [copy.deepcopy(cache) for _ in range(n_streams)]
        try:
            cache.__class__ = _bts_cache_class(type(cache))
        except TypeError:
            pass  # Cache subclass defining incompatible __slots__
    return cache.bts_expert_caches


class _BtsSharedStateCleanup:
    """Frees expert shared-KV dicts once the autograd graph of a forward pass is released."""

    def __init__(self, stores, keys):
        self.stores = stores
        self.keys = list(keys)

    def __call__(self, grad):
        return grad

    def __del__(self):
        for key in self.keys:
            self.stores.pop(key, None)


def bts_expert_shared_states(decoder, shared_kv_states, n_streams: int):
    """
    One store of shared keys and values per expert stream (Gemma 4's KV sharing: later
    layers reuse the keys and values of earlier ones), so that the layers of a stream read
    the keys and values of that stream. Kept alive through backward recomputation when
    gradient checkpointing is enabled, and freed when the forward pass or its graph ends.
    """
    if shared_kv_states is None:
        return [None] * n_streams
    stores = decoder.__dict__.setdefault("_bts_shared_states", {})
    key = id(shared_kv_states)
    if key not in stores:
        stores[key] = (shared_kv_states, [type(shared_kv_states)() for _ in range(n_streams)])
        decoder.__dict__.setdefault("_bts_active_shared_ids", []).append(key)
    return stores[key][1]


def _module_device(module: nn.Module) -> Optional[torch.device]:
    param = next(module.parameters(), None)
    if param is not None:
        return param.device
    buf = next(module.buffers(), None)
    if buf is not None:
        return buf.device
    return None


def _move_tensors(obj, device: torch.device):
    """Moves nested tensors to `device` while leaving Cache objects and shared-KV dicts intact."""
    if isinstance(obj, torch.Tensor):
        return obj if obj.device == device else obj.to(device)
    if isinstance(obj, tuple):
        return tuple(_move_tensors(item, device) for item in obj)
    if isinstance(obj, list):
        return [_move_tensors(item, device) for item in obj]
    return obj


_BTS_LAYER_CLASSES = {}
_CACHE_ARGUMENTS = ("past_key_values", "past_key_value", "cache")


def _bts_layer_class(base):
    """
    A subclass of the decoder layer running the hub layer, the expert layers of the same
    depth and the stitch layer. The streams travel packed on the last dimension of the
    hidden states, so the layer keeps the interface (and the gradient checkpointing)
    of the original decoder layer.
    """
    if base not in _BTS_LAYER_CLASSES:
        # Parameter names after (self, hidden_states) so positional args (e.g. under
        # gradient checkpointing) are matched alongside kwargs.
        layer_params = list(inspect.signature(base.forward).parameters)[2:]

        def forward(self, hidden_states, *args, **kwargs):
            experts = self.__dict__["_bts_experts"]
            hidden_size = self.__dict__["_bts_hidden_size"]
            decoder = self.__dict__["_bts_decoder"]
            if hidden_states.shape[-1] == hidden_size:  # the first layer: start the streams
                hidden_states = _start_expert_streams(decoder, hidden_states)
            streams = hidden_states.split(hidden_size, dim=-1)

            cache_arg_name, cache_pos, cache_obj = None, None, None
            for name in _CACHE_ARGUMENTS:
                if name in kwargs:
                    cache_arg_name = name
                    cache_obj = kwargs[name]
                    break
                if name in layer_params:
                    idx = layer_params.index(name)
                    if idx < len(args):
                        cache_pos = idx
                        cache_obj = args[idx]
                        break

            shared_in_kwargs = "shared_kv_states" in kwargs
            shared_pos, shared_obj = None, None
            if shared_in_kwargs:
                shared_obj = kwargs["shared_kv_states"]
            elif "shared_kv_states" in layer_params:
                idx = layer_params.index("shared_kv_states")
                if idx < len(args):
                    shared_pos = idx
                    shared_obj = args[idx]

            # Created before the hub layer writes into the shared cache
            caches = bts_expert_caches(cache_obj, len(experts))
            shared_states = bts_expert_shared_states(decoder, shared_obj, len(experts))

            hub_output = base.forward(self, streams[0], *args, **kwargs)
            hub = hub_output[0] if isinstance(hub_output, tuple) else hub_output
            expert_states = []
            for expert_layer, stream, cache, shared in zip(experts, streams[1:], caches, shared_states):
                expert_args = list(args)
                expert_kwargs = dict(kwargs)
                if cache_arg_name is not None:
                    expert_kwargs[cache_arg_name] = cache
                elif cache_pos is not None:
                    expert_args[cache_pos] = cache
                if shared is not None:
                    if shared_in_kwargs:
                        expert_kwargs["shared_kv_states"] = shared
                    elif shared_pos is not None:
                        expert_args[shared_pos] = shared

                # Support multi-GPU device_map="auto" where expert layers reside on another GPU
                expert_device = _module_device(expert_layer)
                if expert_device is not None and expert_device.type != "meta" and expert_device != stream.device:
                    ex_stream = stream.to(expert_device)
                    expert_args = [
                        item if idx in (cache_pos, shared_pos) else _move_tensors(item, expert_device)
                        for idx, item in enumerate(expert_args)
                    ]
                    expert_kwargs = {
                        k: (
                            v
                            if k in (cache_arg_name, "shared_kv_states")
                            else _move_tensors(v, expert_device)
                        )
                        for k, v in expert_kwargs.items()
                    }
                else:
                    ex_stream = stream

                output = expert_layer(ex_stream, *expert_args, **expert_kwargs)
                ex_state = output[0] if isinstance(output, tuple) else output
                if ex_state.device != hub.device or ex_state.dtype != hub.dtype:
                    ex_state = ex_state.to(device=hub.device, dtype=hub.dtype)
                expert_states.append(ex_state)

            if hasattr(self, "stitches"):
                hub, *expert_states = self.stitches([hub] + expert_states)
            packed = torch.cat([hub] + list(expert_states), dim=-1)
            if isinstance(hub_output, tuple):
                return (packed,) + tuple(hub_output[1:])
            return packed

        _BTS_LAYER_CLASSES[base] = type(f"Bts{base.__name__}", (base,), {"forward": forward})
    return _BTS_LAYER_CLASSES[base]


def bts_stitch_layers(config):
    """The blocks followed by a stitch layer: every stitch_freq blocks and the last one."""
    n_blocks = _text_config(config).num_hidden_layers
    raw_index = getattr(config, "stitch_layers_index", None)
    if raw_index:
        invalid = [i for i in raw_index if not isinstance(i, int) or not 0 <= i < n_blocks]
        if invalid:
            raise ValueError(
                f"stitch_layers_index {invalid} is out of range, the model has {n_blocks} blocks"
            )
        stitch_layers = sorted(set(raw_index))
    else:
        stitch_freq = getattr(config, "stitch_freq", 5)
        if stitch_freq is None or stitch_freq <= 0:
            raise ValueError(f"stitch_freq must be a positive integer, got {stitch_freq!r}")
        stitch_layers = [i for i in range(n_blocks) if i % stitch_freq == 0 and i != 0]
    if n_blocks - 1 not in stitch_layers:
        stitch_layers.append(n_blocks - 1)
    return stitch_layers


def convert_to_bts(decoder, config):
    n_streams = config.num_experts
    if n_streams < 2:
        raise ValueError(f"BTS requires at least 2 experts, got num_experts={n_streams}")
    hidden_size = _text_config(config).hidden_size
    layers = decoder.layers
    weight = decoder.embed_tokens.weight

    # The experts start as copies of the hub, their own weights are loaded from the checkpoint
    decoder.expert_embed_tokens = nn.ModuleList(
        copy.deepcopy(decoder.embed_tokens) for _ in range(n_streams - 1)
    )
    decoder.expert_layers = nn.ModuleList(
        nn.ModuleList(copy.deepcopy(layer) for _ in range(n_streams - 1)) for layer in layers
    )

    merge_into_hub = False  # The first stitch goes from the hub to the experts
    for block_id in bts_stitch_layers(config):
        # The last stitch layer merges the experts into the hub
        if block_id == len(layers) - 1:
            merge_into_hub = True
        layers[block_id].stitches = StitchLayer(
            hidden_size, n_streams, merge_into_hub, device=weight.device, dtype=weight.dtype
        )
        merge_into_hub = not merge_into_hub

    for block_id, layer in enumerate(layers):
        # Not registered as submodules: they are stored in decoder.expert_layers
        layer.__dict__["_bts_experts"] = list(decoder.expert_layers[block_id])
        layer.__dict__["_bts_hidden_size"] = hidden_size
        layer.__dict__["_bts_decoder"] = decoder
        layer.__class__ = _bts_layer_class(type(layer))

    # The expert streams start at the first decoder layer: what the model computes from the
    # embeddings before the layers (e.g. Gemma 4's per-layer inputs) sees the hub only. The
    # experts embed the tokens when the decoder is called, outside the checkpointed layers.
    # Hooks taking the decoder as argument: a deep copy of the model gets hooks on its own modules
    decoder.register_forward_pre_hook(_embed_with_experts, with_kwargs=True)
    decoder.register_forward_hook(_end_of_forward, always_call=True)
    decoder.norm.register_forward_pre_hook(functools.partial(_keep_hub_stream, hidden_size))


def _copy_unsaved_buffers(decoder):
    """
    Buffers that are not saved (e.g. the embedding scale of Gemma 3/4) are restored by
    transformers for the hub only: the experts take them from the hub.
    """
    if not hasattr(decoder, "expert_embed_tokens"):
        return
    pairs = [(decoder.embed_tokens, copy_) for copy_ in decoder.expert_embed_tokens]
    pairs += [
        (layer, copy_) for layer, copies in zip(decoder.layers, decoder.expert_layers) for copy_ in copies
    ]
    any_meta = False
    for hub_module, copy_module in pairs:
        hub_buffers = dict(hub_module.named_buffers())
        target_device = _module_device(copy_module)
        for name, buffer in list(copy_module.named_buffers()):
            if buffer.is_meta:
                if name in hub_buffers and not hub_buffers[name].is_meta:
                    owner, _, attribute = name.rpartition(".")
                    target = copy_module.get_submodule(owner) if owner else copy_module
                    cloned = hub_buffers[name].clone()
                    if target_device is not None and target_device.type != "meta":
                        cloned = cloned.to(target_device)
                    target._buffers[attribute] = cloned
                else:
                    any_meta = True
    if not any_meta:
        decoder.__dict__["_bts_buffers_ready"] = True


def _post_embed_transform(decoder, embeds):
    """Applies post-embedding transforms performed by the hub decoder before layer 0."""
    # Gemma 1 & 2 scale embeddings by sqrt(hidden_size) inside decoder.forward
    # (Gemma 3 & 4 scale inside ScaledWordEmbedding, which expert_embed_tokens already copies).
    if BASE_MODEL_CLASS in ("GemmaForCausalLM", "Gemma2ForCausalLM") and not hasattr(
        decoder.embed_tokens, "embed_scale"
    ):
        normalizer = torch.tensor(
            _text_config(decoder.config).hidden_size**0.5,
            dtype=embeds.dtype,
            device=embeds.device,
        )
        embeds = embeds * normalizer
    if hasattr(decoder, "embedding_multiplier"):
        embeds = embeds * decoder.embedding_multiplier
    if hasattr(decoder, "embed_dropout") and isinstance(decoder.embed_dropout, nn.Module):
        embeds = decoder.embed_dropout(embeds)
    return embeds


def _embed_with_experts(decoder, args, kwargs):
    """The embedding of the tokens by every expert, for the forward pass of the decoder."""
    input_ids = kwargs.get("input_ids", args[0] if args else None)
    if not isinstance(input_ids, torch.Tensor):
        decoder.__dict__.pop("_bts_expert_embeds", None)
        return
    if not decoder.__dict__.get("_bts_buffers_ready"):
        _copy_unsaved_buffers(decoder)
    embeds = []
    for embed in decoder.expert_embed_tokens:
        embed_device = embed.weight.device
        ids = input_ids if input_ids.device == embed_device else input_ids.to(embed_device)
        embeds.append(_post_embed_transform(decoder, embed(ids)))
    decoder.__dict__["_bts_expert_embeds"] = embeds


def _end_of_forward(decoder, args, output):
    decoder.__dict__.pop("_bts_expert_embeds", None)
    active = decoder.__dict__.pop("_bts_active_shared_ids", None)
    if not active:
        return
    stores = decoder.__dict__.get("_bts_shared_states")
    if not stores:
        return
    out_tensor = output[0] if isinstance(output, tuple) else getattr(output, "last_hidden_state", output)
    if isinstance(out_tensor, torch.Tensor) and out_tensor.requires_grad:
        # Keep expert shared-KV dicts alive through gradient-checkpointed backward recomputation,
        # and automatically free them when the autograd graph is released.
        out_tensor.register_hook(_BtsSharedStateCleanup(stores, active))
    else:
        for key in active:
            stores.pop(key, None)


def _start_expert_streams(decoder, hub):
    """The hub stream and the embedding of the tokens by every expert, packed on the last dimension."""
    # Recomputed by gradient checkpointing: the embeddings of the forward pass that made `hub`
    experts = getattr(hub, "_bts_expert_embeds", None)
    if experts is None:
        experts = decoder.__dict__.pop("_bts_expert_embeds", None)
        if experts is None or experts[0].shape[:-1] != hub.shape[:-1]:
            raise ValueError("A BTS model needs input_ids (inputs_embeds alone are not supported)")
        experts = [embeds.to(device=hub.device, dtype=hub.dtype) for embeds in experts]
        hub._bts_expert_embeds = experts
    else:
        experts = [
            embeds if (embeds.device == hub.device and embeds.dtype == hub.dtype) else embeds.to(device=hub.device, dtype=hub.dtype)
            for embeds in experts
        ]
    return torch.cat([hub] + experts, dim=-1)


def _keep_hub_stream(hidden_size, module, args):
    """The final norm and the LM head only see the hub stream."""
    return (args[0][..., :hidden_size],) + tuple(args[1:])


# ----------------------------------------------------------------------------------------
# Conversion
# ----------------------------------------------------------------------------------------


def _text_config(config):
    """Returns the text sub-config for multimodal configs, or `config` itself for text LMs."""
    return config.get_text_config() if hasattr(config, "get_text_config") else config


def _resolve_moe_decoder(model):
    """
    Resolves the text transformer decoder (with `.layers`, `.embed_tokens`, `.norm`)
    for both text-only CausalLMs and multimodal VLMs across Transformers 4.51–5.x.
    """
    lm = None
    if hasattr(model, "language_model") and model.language_model is not None:
        lm = model.language_model
    elif (
        hasattr(model, "model")
        and hasattr(model.model, "language_model")
        and model.model.language_model is not None
    ):
        lm = model.model.language_model
    if lm is not None:
        if hasattr(lm, "layers"):
            return lm
        if hasattr(lm, "get_decoder"):
            return lm.get_decoder()
        return getattr(lm, "model", lm)
    return model.get_decoder()


def _is_multimodal_base_class(base_cls) -> bool:
    """Returns True when `base_cls` is a vision-language ConditionalGeneration model class."""
    name = getattr(base_cls, "__name__", "")
    auto_itt = getattr(transformers, "AutoModelForImageTextToText", None)
    if auto_itt is not None:
        mapping = getattr(auto_itt, "_model_mapping", None)
        raw_map = getattr(mapping, "_model_mapping", None)
        if isinstance(raw_map, dict):
            return any(
                v == name or (isinstance(v, (list, tuple)) and name in v)
                for v in raw_map.values()
            )
    return "ConditionalGeneration" in name


def convert_to_moe(model, config):
    """Converts the dense causal LM (or multimodal VLM text decoder) into an MoE."""
    decoder = _resolve_moe_decoder(model)
    text_cfg = _text_config(config)
    layers = decoder.layers
    routed = []
    norm_topk_prob = getattr(config, "norm_topk_prob", None)
    router_bias_update_speed = float(getattr(config, "router_bias_update_speed", 0.0) or 0.0)
    use_router_bias = bool(getattr(config, "use_router_bias", False))
    router_top_p = _validate_router_top_p(getattr(config, "router_top_p", None))
    expert_capacity_factor = _validate_expert_capacity_factor(
        getattr(config, "expert_capacity_factor", None)
    )
    use_batched_experts = bool(getattr(config, "use_batched_experts", False))
    routing_strategy = _validate_routing_strategy(
        getattr(config, "routing_strategy", "topk_softmax") or "topk_softmax"
    )

    if config.moe_method == "btx":
        for block_id in config.router_layers_index:
            for name in config.router_layers:
                parent_name, _, attribute = name.rpartition(".")
                try:
                    parent = layers[block_id].get_submodule(parent_name)
                except AttributeError:
                    continue  # e.g. linear-attention blocks have no self_attn (Qwen3.5)
                if not hasattr(parent, attribute):
                    continue
                experts = RoutedExperts(
                    getattr(parent, attribute),
                    config.num_experts,
                    config.num_experts_per_tok,
                    norm_topk_prob=norm_topk_prob,
                    router_bias_update_speed=router_bias_update_speed,
                    use_router_bias=use_router_bias,
                    router_top_p=router_top_p,
                    expert_capacity_factor=expert_capacity_factor,
                    use_batched_experts=use_batched_experts,
                    routing_strategy=routing_strategy,
                )
                experts._layer_idx = block_id
                setattr(parent, attribute, experts)
                routed.append(experts)
    elif config.moe_method == "traditional":
        has_shared_expert = bool(getattr(config, "has_shared_expert", False))
        expert_intermediate_sizes = getattr(config, "expert_intermediate_sizes", None)
        shared_expert_intermediate_size = getattr(
            config, "shared_expert_intermediate_size", None
        )
        expert_compression = getattr(config, "expert_compression", None)
        expert_compression_rank = int(getattr(config, "expert_compression_rank", 0) or 0)
        for block_id, layer in enumerate(layers):
            layer.mlp = TraditionalMoE(
                layer.mlp,
                text_cfg.hidden_size,
                config.num_experts,
                config.num_experts_per_tok,
                norm_topk_prob=norm_topk_prob,
                has_shared_expert=has_shared_expert,
                router_bias_update_speed=router_bias_update_speed,
                use_router_bias=use_router_bias,
                router_top_p=router_top_p,
                expert_capacity_factor=expert_capacity_factor,
                use_batched_experts=use_batched_experts,
                expert_intermediate_sizes=expert_intermediate_sizes,
                shared_expert_intermediate_size=shared_expert_intermediate_size,
                mlp_config=text_cfg,
                routing_strategy=routing_strategy,
                expert_compression=expert_compression,
                expert_compression_rank=expert_compression_rank,
            )
            layer.mlp._layer_idx = block_id
            routed.append(layer.mlp)
    elif config.moe_method == "bts":
        convert_to_bts(decoder, config)
    else:
        raise ValueError(f"Unknown moe_method: {config.moe_method}")

    # alpha and router_z_loss_coef weight the auxiliary losses averaged over all routers
    if routed:
        alpha = getattr(config, "alpha", None) or 0.0
        z_coef = getattr(config, "router_z_loss_coef", None) or 0.0
        for module in routed:
            module.loss_scale = alpha / len(routed)
            module.z_loss_scale = z_coef / len(routed)
        if router_bias_update_speed > 0.0 or use_router_bias:
            config.use_router_bias = True
    return routed


_Base = getattr(transformers, BASE_MODEL_CLASS)
_FORWARD_PARAMETERS = list(inspect.signature(_Base.forward).parameters)[1:]
_TRANSFORMERS_MAJOR = int(transformers.__version__.split(".")[0])


def _forward_argument(args, kwargs, name):
    """An argument of the forward, passed by name or by position."""
    if name in kwargs:
        return kwargs[name]
    if name in _FORWARD_PARAMETERS and _FORWARD_PARAMETERS.index(name) < len(args):
        return args[_FORWARD_PARAMETERS.index(name)]
    return None


def load_balancing_weight(labels, num_items_in_batch=None):
    """
    The weight of the load balancing loss of a batch. With gradient accumulation (or
    several devices), transformers divides the language modeling loss of each batch by
    the number of target tokens of all the accumulated batches (`num_items_in_batch`):
    the load balancing loss gets the share of the tokens of its batch, so that it is
    averaged over the accumulated batches instead of summed.
    """
    if num_items_in_batch is None:
        return 1.0
    # Counted like transformers counts num_items_in_batch: shifted labels from version 5
    targets = labels[..., 1:] if _TRANSFORMERS_MAJOR >= 5 else labels
    n_tokens = (targets != -100).sum()
    if isinstance(num_items_in_batch, torch.Tensor):
        num_items_in_batch = num_items_in_batch.to(n_tokens.device)
    else:
        num_items_in_batch = torch.tensor(num_items_in_batch, device=n_tokens.device)
    # No target token in the accumulated batches: no loss, and no 0 / 0
    return n_tokens / num_items_in_batch.clamp(min=1)


class MixtureKitForCausalLM(_Base):
    config_class = MixtureKitConfig

    def __init__(self, config):
        # Older checkpoints serialized `_attn_implementation_autoset: true` in config.json without
        # setting `_attn_implementation_internal`, which causes transformers 4.x to skip SDPA
        # auto-selection and silently fall back to eager attention.
        if (
            getattr(config, "_attn_implementation_autoset", False)
            and getattr(config, "_attn_implementation_internal", None) is None
            and hasattr(type(self), "_autoset_attn_implementation")
        ):
            config = type(self)._autoset_attn_implementation(config)
        super().__init__(config)
        self.__dict__["_routed_modules"] = convert_to_moe(self, config)
        # Initialize newly added router / stitch weights consistently with post_init()
        for module in self._routed_modules:
            if not module.gate.weight.is_meta:
                self._init_weights(module.gate)
            if hasattr(module, "shared_expert_gate") and not module.shared_expert_gate.weight.is_meta:
                nn.init.zeros_(module.shared_expert_gate.weight)
        if config.moe_method == "bts":
            decoder = _resolve_moe_decoder(self)
            for layer in decoder.layers:
                if hasattr(layer, "stitches"):
                    for proj in layer.stitches.w_proj:
                        if not proj.weight.is_meta:
                            nn.init.eye_(proj.weight)
                    for gate in layer.stitches.w_gate:
                        if not gate.weight.is_meta:
                            nn.init.zeros_(gate.weight)
            # A hub layer runs its expert layers and stitch layer: keep them on one device
            swapped = {type(layer).__name__ for layer in decoder.layers}
            self._no_split_modules = list(getattr(self, "_no_split_modules", None) or []) + sorted(swapped)

    def tie_weights(self, *args, **kwargs):
        result = super().tie_weights(*args, **kwargs)
        if getattr(self.config, "moe_method", None) == "bts":
            _copy_unsaved_buffers(_resolve_moe_decoder(self))
        return result

    def _apply(self, fn, recurse=True):
        if getattr(self.config, "moe_method", None) == "bts":
            _copy_unsaved_buffers(_resolve_moe_decoder(self))
        return super()._apply(fn, recurse=recurse)

    def save_pretrained(self, *args, **kwargs):
        if (
            _is_multimodal_base_class(_Base)
            or getattr(self.config, "vision_config", None) is not None
            or getattr(self.config, "preserve_vision", False)
        ) and self.__class__.__module__ != "__main__":
            last_module = self.__class__.__module__.split(".")[-1]
            full_name = f"{last_module}.{self.__class__.__name__}"
            auto_map = dict(getattr(self.config, "auto_map", None) or {})
            auto_map["AutoModelForImageTextToText"] = full_name
            auto_map["AutoModelForCausalLM"] = full_name
            self.config.auto_map = auto_map
        return super().save_pretrained(*args, **kwargs)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, **kwargs):
        """
        Non-reentrant checkpointing keeps the autograd graph of the load balancing loss,
        computed from router logits made inside the checkpointed layers (reentrant
        checkpointing drops it).
        """
        gradient_checkpointing_kwargs = dict(gradient_checkpointing_kwargs or {})
        if gradient_checkpointing_kwargs.get("use_reentrant") and self._routed_modules:
            warnings.warn(
                "use_reentrant=True would stop the load balancing loss from training the "
                "routers, non-reentrant checkpointing is used instead."
            )
        gradient_checkpointing_kwargs["use_reentrant"] = False
        return super().gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs, **kwargs
        )

    def set_load_balancing_alpha(self, alpha: float):
        """Changes the weight of the load balancing loss after loading."""
        if alpha is None:
            alpha = 0.0
        elif (
            isinstance(alpha, bool)
            or not isinstance(alpha, (int, float))
            or not math.isfinite(alpha)
            or alpha < 0
        ):
            raise ValueError(f"alpha must be a non-negative finite number, got {alpha!r}")
        alpha = float(alpha)
        self.config.alpha = alpha
        if self._routed_modules:
            scale = alpha / len(self._routed_modules)
            for module in self._routed_modules:
                module.loss_scale = scale

    def set_router_z_loss_coef(self, coef: float):
        """Changes the weight of the ST-MoE router z-loss after loading."""
        if coef is None:
            coef = 0.0
        elif (
            isinstance(coef, bool)
            or not isinstance(coef, (int, float))
            or not math.isfinite(coef)
            or coef < 0
        ):
            raise ValueError(
                f"router_z_loss_coef must be a non-negative finite number, got {coef!r}"
            )
        coef = float(coef)
        self.config.router_z_loss_coef = coef
        if self._routed_modules:
            scale = coef / len(self._routed_modules)
            for module in self._routed_modules:
                module.z_loss_scale = scale

    def set_router_bias_update_speed(self, speed: float):
        """
        Changes the DeepSeek-V3 auxiliary-loss-free router bias update speed (gamma)
        after loading, registering `e_score_correction_bias` buffers on each routed
        module's gate device if needed.
        """
        if speed is None:
            speed = 0.0
        elif (
            isinstance(speed, bool)
            or not isinstance(speed, (int, float))
            or not math.isfinite(speed)
            or speed < 0
        ):
            raise ValueError(
                f"router_bias_update_speed must be a non-negative finite number, got {speed!r}"
            )
        speed = float(speed)
        self.config.router_bias_update_speed = speed
        has_any_bias = any(
            getattr(m, "e_score_correction_bias", None) is not None for m in self._routed_modules
        )
        if (speed > 0.0 and self._routed_modules) or has_any_bias:
            self.config.use_router_bias = True
        for module in self._routed_modules:
            module.router_bias_update_speed = speed
            if speed > 0.0 and getattr(module, "e_score_correction_bias", None) is None:
                gate_w = _active_module_weight(module.gate)
                device = None if gate_w.is_meta else gate_w.device
                module.register_buffer(
                    "e_score_correction_bias",
                    torch.zeros(module.num_experts, device=device, dtype=torch.float32),
                )

    def set_router_top_p(self, top_p: Optional[float]):
        """
        Changes the adaptive top-p dynamic routing threshold after loading.
        Pass `None` to disable dynamic top-p routing and restore fixed top-k.
        """
        top_p = _validate_router_top_p(top_p)
        self.config.router_top_p = top_p
        for module in self._routed_modules:
            module.router_top_p = top_p

    def set_expert_capacity_factor(self, factor: Optional[float]):
        """
        Changes the per-expert capacity factor after loading.
        Pass `None` to disable capacity clipping and overflow tracking.
        """
        factor = _validate_expert_capacity_factor(factor)
        self.config.expert_capacity_factor = factor
        for module in self._routed_modules:
            module.expert_capacity_factor = factor
            if factor is None:
                module.last_overflow_rate = 0.0

    def set_use_batched_experts(self, enabled: bool):
        """
        Enables or disables the vectorized stacked-weight batched expert fast path
        during eval-mode inference on RoutedExperts and TraditionalMoE layers.
        """
        if not isinstance(enabled, bool):
            raise ValueError(f"use_batched_experts must be a bool, got {enabled!r}")
        self.config.use_batched_experts = enabled
        for module in self._routed_modules:
            if getattr(module, "is_heterogeneous", False) or getattr(module, "is_delta_svd", False):
                module.use_batched_experts = False
                module._invalidate_batched_cache()
                continue
            module.use_batched_experts = enabled
            if not enabled:
                module._invalidate_batched_cache()

    def set_expert_steering(
        self,
        steering: Optional[Mapping[int, float]] = None,
        *,
        layer_steering: Optional[Mapping[int, Mapping[int, float]]] = None,
        disabled_experts: Optional[Sequence[int]] = None,
    ):
        """
        Sets test-time expert steering (SteerMoE) across all routed modules.

        Parameters
        ----------
        steering: Mapping[int, float], optional
            Global additive router-logit bias per expert index `{expert_idx: bias}`.
        layer_steering: Mapping[int, Mapping[int, float]], optional
            Per-layer additive logit bias overrides `{layer_idx: {expert_idx: bias}}`.
            Entries override `steering` for matching `(layer_idx, expert_idx)` pairs.
        disabled_experts: Sequence[int] or set[int], optional
            Expert indices masked to `-inf` before routing. At least 1 expert must
            remain enabled.
        """
        routed = self._routed_modules
        if not routed:
            if steering or layer_steering or disabled_experts:
                raise ValueError(
                    "Expert steering requires a routed MoE model with gate routers (not BTS)."
                )
            return

        num_experts = int(getattr(self.config, "num_experts", routed[0].num_experts))
        if num_experts <= 0:
            raise ValueError(f"Invalid num_experts={num_experts}")

        def _validate_bias_map(mapping, label: str) -> Dict[int, float]:
            if mapping is None:
                return {}
            if not isinstance(mapping, Mapping):
                raise TypeError(f"{label} must be a mapping of {{expert_idx: float}}, got {type(mapping).__name__}")
            validated: Dict[int, float] = {}
            for raw_idx, raw_val in mapping.items():
                if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                    raise ValueError(
                        f"{label} expert index must be an int in [0, {num_experts}), got {raw_idx!r}"
                    )
                if not 0 <= raw_idx < num_experts:
                    raise ValueError(
                        f"{label} expert index {raw_idx} out of range [0, {num_experts})"
                    )
                if (
                    isinstance(raw_val, bool)
                    or not isinstance(raw_val, (int, float))
                    or not math.isfinite(raw_val)
                ):
                    raise ValueError(
                        f"{label}[{raw_idx}] bias must be a finite number, got {raw_val!r}"
                    )
                validated[int(raw_idx)] = float(raw_val)
            return validated

        global_bias = _validate_bias_map(steering, "steering")

        module_layer_indices: List[int] = [
            m._layer_idx if m._layer_idx is not None else i for i, m in enumerate(routed)
        ]
        num_layers = int(
            getattr(_text_config(self.config), "num_hidden_layers", len(routed))
        )
        known_layers = set(module_layer_indices)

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
                if not (0 <= raw_layer < num_layers or raw_layer in known_layers):
                    raise ValueError(
                        f"layer_steering layer index {raw_layer} out of range [0, {num_layers})"
                    )
                validated_layer_steering[int(raw_layer)] = _validate_bias_map(
                    raw_map, f"layer_steering[{raw_layer}]"
                )

        disabled_set: Optional[FrozenSet[int]] = None
        if disabled_experts is not None:
            if isinstance(disabled_experts, (str, bytes)):
                raise TypeError("disabled_experts must be an iterable of int expert indices")
            disabled_list: List[int] = []
            for raw_idx in disabled_experts:
                if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                    raise ValueError(
                        f"disabled_experts entry must be an int in [0, {num_experts}), got {raw_idx!r}"
                    )
                if not 0 <= raw_idx < num_experts:
                    raise ValueError(
                        f"disabled_experts index {raw_idx} out of range [0, {num_experts})"
                    )
                disabled_list.append(int(raw_idx))
            if disabled_list:
                disabled_set = frozenset(disabled_list)
                if num_experts - len(disabled_set) < 1:
                    raise ValueError(
                        f"Cannot disable all {num_experts} experts; at least 1 expert must remain enabled."
                    )

        for module, layer_idx in zip(routed, module_layer_indices):
            merged = dict(global_bias)
            if layer_idx in validated_layer_steering:
                merged.update(validated_layer_steering[layer_idx])
            if merged and any(v != 0.0 for v in merged.values()):
                bias_tensor = torch.zeros(module.num_experts, dtype=torch.float32)
                for idx, val in merged.items():
                    bias_tensor[idx] = val
            else:
                bias_tensor = None
            module._set_steering_state(bias_tensor, disabled_set)

    def clear_expert_steering(self):
        """Clears all test-time expert steering biases and disabled-expert masks."""
        for module in self._routed_modules:
            module._set_steering_state(None, None)

    def _snapshot_expert_steering(self):
        return [
            (
                module,
                module._steering_bias.clone() if module._steering_bias is not None else None,
                module._disabled_experts,
            )
            for module in self._routed_modules
        ]

    def _restore_expert_steering(self, snapshot) -> None:
        for module, bias, disabled in snapshot:
            module._set_steering_state(bias, disabled)

    def _slice_bts_hidden_states(self, outputs):
        """Slices intermediate packed BTS hidden states back to the hub's hidden_size."""
        hidden_size = _text_config(self.config).hidden_size
        packed_size = self.config.num_experts * hidden_size
        if isinstance(outputs, tuple):
            return tuple(
                tuple(
                    h[..., :hidden_size] if isinstance(h, torch.Tensor) and h.shape[-1] == packed_size else h
                    for h in item
                )
                if (
                    isinstance(item, tuple)
                    and item
                    and all(isinstance(h, torch.Tensor) for h in item)
                    and any(h.shape[-1] == packed_size for h in item)
                )
                else item
                for item in outputs
            )
        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is not None:
            outputs["hidden_states"] = tuple(
                h[..., :hidden_size] if (h is not None and h.shape[-1] != hidden_size) else h
                for h in hidden_states
            )
        return outputs

    # Same signature as the base forward: generate() and Trainer inspect it
    @functools.wraps(_Base.forward)
    def forward(self, *args, **kwargs):
        routed = self._routed_modules
        attention_mask = _forward_argument(args, kwargs, "attention_mask")
        is_checkpointing = bool(getattr(self, "is_gradient_checkpointing", False)) and self.training
        for module in routed:
            module.collect_aux_loss = True
            module._in_forward = True
            module._last_forward_checkpointed = is_checkpointing
            module._active_token_mask = attention_mask
            module._cache_bias_for_recompute = is_checkpointing
            module.last_overflow_rate = 0.0
            module._did_forward = False
        pending_recompute = []
        succeeded = False
        try:
            outputs = super().forward(*args, **kwargs)
            succeeded = True
        finally:
            # The router choices of this pass. They are not kept on the modules: the model
            # stays copyable and keeps no graph between steps
            choices = [(m, m.router_choices) for m in routed if m.router_choices is not None]
            for module in routed:
                module.collect_aux_loss = False
                module._in_forward = False
                module._active_token_mask = None
                module._cache_bias_for_recompute = False
                module.router_choices = None
                tokens = module.__dict__.pop("_pending_recompute_tokens", None)
                if tokens:
                    pending_recompute.extend(tokens)
                if not succeeded:
                    module.last_overflow_rate = 0.0
                    module._did_forward = False
            if not succeeded and pending_recompute:
                for cache_list, token in pending_recompute:
                    for idx in range(len(cache_list) - 1, -1, -1):
                        if cache_list[idx][0] == token:
                            cache_list.pop(idx)
                            break

        if pending_recompute:
            hook_target = None
            if isinstance(outputs, tuple):
                for item in outputs:
                    if isinstance(item, torch.Tensor) and item.requires_grad:
                        hook_target = item
                        break
            else:
                for attr in ("logits", "loss"):
                    candidate = getattr(outputs, attr, None)
                    if isinstance(candidate, torch.Tensor) and candidate.requires_grad:
                        hook_target = candidate
                        break
            if hook_target is not None:
                hook_target.register_hook(_BiasRecomputeCleanup(pending_recompute))
            else:
                for cache_list, token in pending_recompute:
                    for idx in range(len(cache_list) - 1, -1, -1):
                        if cache_list[idx][0] == token:
                            cache_list.pop(idx)
                            break

        if self.config.moe_method == "bts":
            outputs = self._slice_bts_hidden_states(outputs)

        overflow_rate = None
        if (
            routed
            and (
                getattr(self.config, "expert_capacity_factor", None) is not None
                or any(m.expert_capacity_factor is not None for m in routed)
            )
        ):
            active_routed = [m for m in routed if m._did_forward]
            overflow_rate = (
                sum(m.last_overflow_rate for m in active_routed) / len(active_routed)
                if active_routed
                else 0.0
            )
            if not isinstance(outputs, tuple):
                outputs["router_overflow_rate"] = overflow_rate

        if not choices:
            if self.training and overflow_rate is not None:
                self._last_router_metrics = {"router_overflow_rate": float(overflow_rate)}
                self._router_metrics_seq = getattr(self, "_router_metrics_seq", 0) + 1
            return outputs

        # Determine a single target device so multi-GPU (device_map="auto") aggregation never crashes
        if not isinstance(outputs, tuple) and getattr(outputs, "loss", None) is not None:
            target_device = outputs.loss.device
        elif isinstance(outputs, tuple) and outputs and isinstance(outputs[0], torch.Tensor):
            target_device = outputs[0].device
        else:
            target_device = choices[0][1][0].device

        # Load balancing loss and ST-MoE router z-loss over the tokens of the attention mask
        z_coef = float(getattr(self.config, "router_z_loss_coef", None) or 0.0)
        aux = []
        z_losses = []
        for module, (logits, top_ids) in choices:
            n_tokens = logits.reshape(-1, logits.shape[-1]).shape[0]
            mask = attention_mask
            if mask is not None and (mask.dim() not in (1, 2) or mask.numel() != n_tokens):
                mask = None  # not one value per token (e.g. a 4D mask): every token counts
            if module.loss_scale:
                lb = module.loss_scale * switch_load_balancing_loss(
                    logits, top_ids, module.num_experts, mask
                )
                aux.append(lb.to(device=target_device, dtype=torch.float))
            if z_coef > 0.0:
                z = router_z_loss(logits, mask)
            else:
                with torch.no_grad():
                    z = router_z_loss(logits, mask)
            z_losses.append(z.to(device=target_device, dtype=torch.float))

        aux_loss = torch.stack(aux).sum() if aux else None
        z_loss = torch.stack(z_losses).mean() if z_losses else None

        if self.training:
            metrics = {}
            if aux_loss is not None:
                metrics["aux_loss"] = float(aux_loss.detach().float().item())
            if z_loss is not None:
                metrics["z_loss"] = float(z_loss.detach().float().item())
            if overflow_rate is not None:
                metrics["router_overflow_rate"] = float(overflow_rate)
            self._last_router_metrics = metrics
            self._router_metrics_seq = getattr(self, "_router_metrics_seq", 0) + 1

        labels = _forward_argument(args, kwargs, "labels")
        extra = None
        if labels is not None:
            batch_weight = load_balancing_weight(labels, kwargs.get("num_items_in_batch"))
            if isinstance(batch_weight, torch.Tensor):
                batch_weight = batch_weight.to(device=target_device, dtype=torch.float)
            if aux_loss is not None:
                extra = aux_loss * batch_weight
            if z_loss is not None and z_coef > 0.0:
                z_term = (z_coef * z_loss) * batch_weight
                extra = z_term if extra is None else (extra + z_term)

        if isinstance(outputs, tuple):  # return_dict=False: (loss, logits, ...) with labels
            if extra is not None:
                loss_0 = outputs[0]
                outputs = (loss_0 + extra.to(device=loss_0.device, dtype=loss_0.dtype),) + tuple(
                    outputs[1:]
                )
            return outputs
        # Keys (not attributes): mixed precision rebuilds the outputs from their keys
        if aux_loss is not None:
            outputs["aux_loss"] = aux_loss
        if z_loss is not None:
            outputs["z_loss"] = z_loss
        if outputs.loss is not None and extra is not None:
            outputs["loss"] = outputs.loss + extra.to(
                device=outputs.loss.device, dtype=outputs.loss.dtype
            )
        return outputs


# save_pretrained copies this file and the configuration file next to the weights
if _is_multimodal_base_class(_Base) and hasattr(transformers, "AutoModelForImageTextToText"):
    MixtureKitForCausalLM.register_for_auto_class("AutoModelForImageTextToText")
else:
    MixtureKitForCausalLM.register_for_auto_class("AutoModelForCausalLM")
