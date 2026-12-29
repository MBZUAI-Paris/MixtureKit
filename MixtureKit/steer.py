"""
SteerMoE (ICLR 2026) — Test-time expert steering for MixtureKit MoE models.

Provides zero-overhead test-time routing intervention via additive router-logit biases
and expert masking, behavioral expert discovery from contrasting prompt pairs, and
before/after steered generation with routing diffs::

    from MixtureKit.steer import (
        expert_steering,
        discover_behavioral_experts,
        steered_generate,
    )

    with expert_steering(model, steering={0: 2.5}, disabled_experts=[2]):
        outputs = model.generate(...)
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
import weakref

import torch

from MixtureKit.routing import _layer_order, _model_device, trace_routing
from MixtureKit.routing_adapters import detect_routing_adapter

__all__ = [
    "expert_steering",
    "discover_behavioral_experts",
    "steered_generate",
]

_HOOK_STEERING_STATE: "weakref.WeakKeyDictionary[Any, Tuple[Any, List[Any], Tuple[Any, Any, Any]]]" = (
    weakref.WeakKeyDictionary()
)


def _snapshot_steering(model) -> Optional[List[Any]]:
    if hasattr(model, "_snapshot_expert_steering"):
        return model._snapshot_expert_steering()
    routed = model.__dict__.get("_routed_modules")
    if routed is not None:
        return [
            (
                module,
                module._steering_bias.clone()
                if getattr(module, "_steering_bias", None) is not None
                else None,
                getattr(module, "_disabled_experts", None),
            )
            for module in routed
        ]
    return None


def _restore_steering(model, snapshot: Optional[List[Any]]) -> None:
    if snapshot is not None:
        if hasattr(model, "_restore_expert_steering"):
            model._restore_expert_steering(snapshot)
            return
        for module, bias, disabled in snapshot:
            if hasattr(module, "_set_steering_state"):
                module._set_steering_state(bias, disabled)
            else:
                module._steering_bias = bias
                module._disabled_experts = disabled
        return
    if hasattr(model, "clear_expert_steering"):
        model.clear_expert_steering()


@contextmanager
def expert_steering(
    model,
    *,
    steering: Optional[Mapping[int, float]] = None,
    layer_steering: Optional[Mapping[int, Mapping[int, float]]] = None,
    disabled_experts: Optional[Sequence[int]] = None,
) -> Iterator[Any]:
    """
    Context manager that applies test-time expert steering (SteerMoE) to ``model`` and
    restores the exact previous steering state on exit (supporting nested contexts).

    Parameters
    ----------
    model: PreTrainedModel or nn.Module
        Any MoE model supporting ``set_expert_steering`` (MixtureKit native fast path)
        or handled by a registered :class:`~MixtureKit.routing_adapters.RoutingAdapter`
        (native HF MoEs such as Mixtral, Qwen2/3-MoE, OLMoE, or custom PyTorch MoEs).
    steering: Mapping[int, float], optional
        Global additive logit bias ``{expert_idx: bias}``.
    layer_steering: Mapping[int, Mapping[int, float]], optional
        Per-layer additive logit bias overrides ``{layer_idx: {expert_idx: bias}}``.
    disabled_experts: Sequence[int] or set[int], optional
        Expert indices masked to ``-inf`` before routing.
    """
    if hasattr(model, "set_expert_steering"):
        previous = _snapshot_steering(model)
        try:
            model.set_expert_steering(
                steering,
                layer_steering=layer_steering,
                disabled_experts=disabled_experts,
            )
            yield model
        finally:
            _restore_steering(model, previous)
        return

    adapter = detect_routing_adapter(model)
    previous_hook_state = _HOOK_STEERING_STATE.pop(model, None)
    if previous_hook_state is not None:
        for old_hook in previous_hook_state[1]:
            old_hook.remove()

    hooks: List[Any] = []
    try:
        hooks = adapter.install_steering_hooks(
            model,
            steering=steering,
            layer_steering=layer_steering,
            disabled_experts=disabled_experts,
        )
        if hooks:
            _HOOK_STEERING_STATE[model] = (
                adapter,
                hooks,
                (steering, layer_steering, disabled_experts),
            )
        yield model
    finally:
        active = _HOOK_STEERING_STATE.pop(model, None)
        for h in hooks:
            h.remove()
        if active is not None and active[1] is not hooks:
            for h in active[1]:
                h.remove()
        if previous_hook_state is not None:
            prev_adapter, _old_hooks, (prev_steer, prev_layer_steer, prev_disabled) = (
                previous_hook_state
            )
            restored = prev_adapter.install_steering_hooks(
                model,
                steering=prev_steer,
                layer_steering=prev_layer_steer,
                disabled_experts=prev_disabled,
            )
            if restored:
                _HOOK_STEERING_STATE[model] = (
                    prev_adapter,
                    restored,
                    (prev_steer, prev_layer_steer, prev_disabled),
                )


def _validate_prompt_list(prompts: Sequence[str], name: str) -> List[str]:
    if isinstance(prompts, (str, bytes)) or not isinstance(prompts, Iterable):
        raise TypeError(f"{name} must be a sequence of non-empty strings")
    items = list(prompts)
    if not items:
        raise ValueError(f"{name} must contain at least one prompt")
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"Every entry in {name} must be a string, got {type(item).__name__}")
        if not item.strip():
            raise ValueError(f"Every entry in {name} must be a non-empty string")
    return items


def _parse_layer_index(layer_name: str, fallback: int) -> int:
    order_idx, _ = _layer_order(layer_name)
    return order_idx if order_idx >= 0 else fallback


def discover_behavioral_experts(
    model,
    tokenizer,
    positive_prompts: Sequence[str],
    negative_prompts: Sequence[str],
    *,
    top_n: int = 5,
    max_length: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Identifies behavior-associated experts by comparing routing activations on
    ``positive_prompts`` against ``negative_prompts`` (SteerMoE discovery step).

    Parameters
    ----------
    model: PreTrainedModel
        A MixtureKit MoE model.
    tokenizer: PreTrainedTokenizer
        Its tokenizer.
    positive_prompts: Sequence[str]
        Prompts exhibiting the target behavior.
    negative_prompts: Sequence[str]
        Contrasting / baseline prompts without the target behavior.
    top_n: int, default=5
        Number of top positive and top negative ``(layer, expert)`` pairs to return.
    max_length: int, optional
        Maximum sequence length passed to :func:`MixtureKit.routing.trace_routing`.

    Returns
    -------
    dict
        Keys: ``experts``, ``num_layers``, ``num_positive``, ``num_negative``,
        ``top_positive_experts``, ``top_negative_experts``, ``global_disparity``,
        and ``suggested_steering``.
    """
    pos_list = _validate_prompt_list(positive_prompts, "positive_prompts")
    neg_list = _validate_prompt_list(negative_prompts, "negative_prompts")
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0:
        raise ValueError(f"top_n must be a positive integer, got {top_n!r}")

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            pos_traces = [
                trace_routing(model, tokenizer, p, max_length=max_length) for p in pos_list
            ]
            neg_traces = [
                trace_routing(model, tokenizer, p, max_length=max_length) for p in neg_list
            ]
    finally:
        model.train(was_training)

    experts = list(pos_traces[0].experts)
    layer_names = list(pos_traces[0].layers.keys())
    num_experts = len(experts)
    num_layers = len(layer_names)

    records: List[Dict[str, Any]] = []
    expert_delta_sums = [0.0] * num_experts
    expert_layer_counts = [0] * num_experts

    for fallback_idx, layer_name in enumerate(layer_names):
        layer_idx = _parse_layer_index(layer_name, fallback_idx)
        pos_tensors = [
            t.layers[layer_name].detach().cpu().float()
            for t in pos_traces
            if layer_name in t.layers and t.layers[layer_name].shape[0] > 0
        ]
        neg_tensors = [
            t.layers[layer_name].detach().cpu().float()
            for t in neg_traces
            if layer_name in t.layers and t.layers[layer_name].shape[0] > 0
        ]
        if not pos_tensors or not neg_tensors:
            continue
        pos_mat = torch.cat(pos_tensors, dim=0)
        neg_mat = torch.cat(neg_tensors, dim=0)
        all_mat = torch.cat([pos_mat, neg_mat], dim=0)

        pos_means = pos_mat.mean(dim=0)
        neg_means = neg_mat.mean(dim=0)
        deltas = pos_means - neg_means
        stds = all_mat.std(dim=0, unbiased=False)

        for e in range(num_experts):
            pos_mean = float(pos_means[e].item())
            neg_mean = float(neg_means[e].item())
            delta = float(deltas[e].item())
            std = float(stds[e].item())
            z_score = float(delta / std) if std > 1e-12 else 0.0
            records.append(
                {
                    "layer": layer_name,
                    "layer_index": layer_idx,
                    "expert_index": e,
                    "expert": experts[e],
                    "positive_mean": pos_mean,
                    "negative_mean": neg_mean,
                    "delta": delta,
                    "z_score": z_score,
                }
            )
            expert_delta_sums[e] += delta
            expert_layer_counts[e] += 1

    top_positive = sorted(
        records,
        key=lambda r: (r["delta"], r["z_score"], -r["layer_index"], -r["expert_index"]),
        reverse=True,
    )[:top_n]
    top_negative = sorted(
        records,
        key=lambda r: (r["delta"], r["z_score"], r["layer_index"], r["expert_index"]),
    )[:top_n]

    global_deltas = [
        (expert_delta_sums[e] / expert_layer_counts[e]) if expert_layer_counts[e] > 0 else 0.0
        for e in range(num_experts)
    ]
    global_disparity = {experts[e]: float(global_deltas[e]) for e in range(num_experts)}

    max_abs = max((abs(d) for d in global_deltas), default=0.0)
    if max_abs > 1e-12:
        suggested_steering = {
            e: round(2.0 * global_deltas[e] / max_abs, 4) for e in range(num_experts)
        }
    else:
        suggested_steering = {e: 0.0 for e in range(num_experts)}

    return {
        "experts": experts,
        "num_layers": num_layers,
        "num_positive": len(pos_list),
        "num_negative": len(neg_list),
        "top_positive_experts": top_positive,
        "top_negative_experts": top_negative,
        "global_disparity": global_disparity,
        "suggested_steering": suggested_steering,
    }


def _decode_tokens(tokenizer, token_ids: torch.Tensor) -> str:
    try:
        return tokenizer.decode(token_ids, skip_special_tokens=True)
    except TypeError:
        return tokenizer.decode(token_ids)


def steered_generate(
    model,
    tokenizer,
    prompt: str,
    *,
    steering: Optional[Mapping[int, float]] = None,
    layer_steering: Optional[Mapping[int, Mapping[int, float]]] = None,
    disabled_experts: Optional[Sequence[int]] = None,
    max_new_tokens: int = 32,
    do_sample: bool = False,
    **gen_kwargs,
) -> Dict[str, Any]:
    """
    Runs baseline generation + routing trace, then runs steered generation + routing trace
    inside :func:`expert_steering`, returning both texts and the routing diff.

    Parameters
    ----------
    model: PreTrainedModel
        A MixtureKit routed MoE model.
    tokenizer: PreTrainedTokenizer
        Its tokenizer.
    prompt: str
        Input text prompt.
    steering: Mapping[int, float], optional
        Global additive logit bias ``{expert_idx: bias}``.
    layer_steering: Mapping[int, Mapping[int, float]], optional
        Per-layer additive logit bias overrides ``{layer_idx: {expert_idx: bias}}``.
    disabled_experts: Sequence[int] or set[int], optional
        Expert indices masked to ``-inf`` before routing.
    max_new_tokens: int, default=32
        Maximum number of new tokens to generate.
    do_sample: bool, default=False
        Whether to use sampling during generation (greedy by default).
    **gen_kwargs:
        Additional keyword arguments forwarded to ``model.generate``.

    Returns
    -------
    dict
        Keys: ``prompt``, ``baseline_text``, ``steered_text``, ``routing_diff``,
        ``baseline_share``, ``steered_share``.
    """
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    if not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    device = _model_device(model)
    encoded = tokenizer(prompt, return_tensors="pt")
    gen_inputs: Dict[str, torch.Tensor] = {
        "input_ids": encoded["input_ids"].to(device)
    }
    if "attention_mask" in encoded:
        gen_inputs["attention_mask"] = encoded["attention_mask"].to(device)

    call_kwargs: Dict[str, Any] = dict(gen_kwargs)
    if "pad_token_id" not in call_kwargs:
        pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
        if pad_id is not None:
            call_kwargs["pad_token_id"] = pad_id

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            # Guarantee baseline is unsteered even if caller had active steering set
            with expert_steering(model):
                base_out = model.generate(
                    **gen_inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    **call_kwargs,
                )
                baseline_text = _decode_tokens(tokenizer, base_out[0])
                base_trace = trace_routing(model, tokenizer, prompt)

            with expert_steering(
                model,
                steering=steering,
                layer_steering=layer_steering,
                disabled_experts=disabled_experts,
            ):
                steered_out = model.generate(
                    **gen_inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    **call_kwargs,
                )
                steered_text = _decode_tokens(tokenizer, steered_out[0])
                steered_trace = trace_routing(model, tokenizer, prompt)
    finally:
        model.train(was_training)

    return {
        "prompt": prompt,
        "baseline_text": baseline_text,
        "steered_text": steered_text,
        "routing_diff": base_trace.compare(steered_trace),
        "baseline_share": base_trace.expert_share(),
        "steered_share": steered_trace.expert_share(),
    }
