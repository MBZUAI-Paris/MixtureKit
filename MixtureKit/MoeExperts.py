import copy
from functools import partial
import gc
import hashlib
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, Union

from huggingface_hub import save_torch_state_dict
from tqdm import tqdm
import torch
import torch.nn.functional as F
import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
)
from transformers.models.auto import modeling_auto as _modeling_auto
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING

from ._activation import (
    collect_activation_energies,
    collect_activation_energies_from_model,
    merge_activation_weighted,
)
from ._lora import LoraAdapter
from ._streaming import (
    ExpertCheckpoint,
    NotStreamable,
    _find_decoder_and_layers,
    _has_quantization_config,
    clean_safetensors_shards,
    dtype_kwargs,
    get_text_hidden_size,
    get_text_intermediate_size,
    get_text_vocab_size,
    inspect_model_structure,
    validate_traditional_mlp_tensor_shape,
    write_safetensors,
)

_VALID_METHODS = ("btx", "traditional", "bts")
_VALID_SHARED_WEIGHTS = (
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
VALID_SHARED_WEIGHTS = _VALID_SHARED_WEIGHTS
_VALID_ROUTING_STRATEGIES = ("topk_softmax", "softmax_topk")
VALID_ROUTING_STRATEGIES = _VALID_ROUTING_STRATEGIES
_VALID_ROUTER_INITS = ("none", "uniform", "random", "cheap_embed", "hidden")
_BUILD_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
_VALID_MODEL_TYPE_RE = re.compile(r"^[A-Za-z0-9_]+$")
_FALLBACK_LAYER_RE = re.compile(r"^(?:.+\.)?(?:layers|h|blocks)\.(\d+)\.(.+)$")


def _validate_model_type(model_type: Any, check_collision: bool = True) -> None:
    """Validates `model_type` as a safe Python module suffix and filename component."""
    if not isinstance(model_type, str) or not _VALID_MODEL_TYPE_RE.fullmatch(model_type):
        raise ValueError(
            f"Invalid model_type {model_type!r}: must be a non-empty string containing "
            "only ASCII letters, digits, and underscores (no hyphens, dots, spaces, or slashes)."
        )
    if check_collision and model_type in CONFIG_MAPPING:
        raise ValueError(
            f"model_type '{model_type}' is already a transformers model type, choose another name"
        )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _resolve_expert_ref(ref: Any, experts: Sequence[Dict[str, Any]], field_name: str) -> int:
    if isinstance(ref, bool):
        raise ValueError(f"{field_name} cannot be a boolean: {ref!r}")
    if isinstance(ref, int):
        if not (0 <= ref < len(experts)):
            raise ValueError(f"{field_name}={ref} is out of range for {len(experts)} experts")
        return ref
    if isinstance(ref, str):
        for idx, expert in enumerate(experts):
            if (
                expert.get("expert_name") == ref
                or expert["model_id"] == ref
                or expert.get("adapter_id") == ref
            ):
                return idx
        raise ValueError(
            f"{field_name}={ref!r} does not match any expert's expert_name or model_id"
        )
    raise ValueError(f"Invalid {field_name}: {ref!r}")


def _pad_rows_to(tensor: torch.Tensor, target_rows: int) -> torch.Tensor:
    if tensor.shape[0] == target_rows:
        return tensor
    padded = tensor.new_zeros((target_rows, *tensor.shape[1:]))
    padded[: tensor.shape[0]] = tensor
    return padded


def _merge_average_fp32(
    tensors_and_weights: Sequence[Tuple[torch.Tensor, float]],
    target_shape: Tuple[int, ...],
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """Weighted average accumulated in float32, normalizing extended vocab rows per-row."""
    same_shape = all(tuple(t.shape) == tuple(target_shape) for t, _ in tensors_and_weights)
    acc = torch.zeros(target_shape, dtype=torch.float32)
    if same_shape:
        total_w = 0.0
        for tensor, weight in tensors_and_weights:
            acc.add_(tensor.detach().cpu().float(), alpha=weight)
            total_w += weight
        if total_w > 0:
            acc.div_(total_w)
        return acc.to(target_dtype)

    w_shape = (target_shape[0],) + (1,) * (len(target_shape) - 1)
    row_weights = torch.zeros(w_shape, dtype=torch.float32)
    for tensor, weight in tensors_and_weights:
        rows = tensor.shape[0]
        acc[:rows].add_(tensor.detach().cpu().float(), alpha=weight)
        row_weights[:rows].add_(weight)
    out = torch.where(row_weights > 0, acc / row_weights.clamp(min=1e-12), torch.zeros_like(acc))
    return out.to(target_dtype)


def _slerp_pair_fp32(v0: torch.Tensor, v1: torch.Tensor, t: float) -> torch.Tensor:
    flat0 = v0.reshape(-1)
    flat1 = v1.reshape(-1)
    norm0 = torch.linalg.norm(flat0)
    norm1 = torch.linalg.norm(flat1)
    if norm0 == 0 or norm1 == 0:
        return (1.0 - t) * v0 + t * v1
    dot = torch.clamp(torch.dot(flat0 / norm0, flat1 / norm1), -1.0, 1.0)
    if dot.abs().item() > 0.9995:
        return (1.0 - t) * v0 + t * v1
    theta_0 = torch.acos(dot)
    sin_theta_0 = torch.sin(theta_0)
    s0 = torch.sin((1.0 - t) * theta_0) / sin_theta_0
    s1 = torch.sin(t * theta_0) / sin_theta_0
    return s0 * v0 + s1 * v1


def _build_vocab_alignment_map(
    ref_vocab: Dict[str, int],
    exp_vocab: Dict[str, int],
    ref_num_rows: int,
    exp_num_rows: Optional[int] = None,
    is_ref_expert: bool = False,
) -> torch.Tensor:
    """
    Builds a 1D int64 remapping tensor of length `ref_num_rows` mapping each reference
    token ID `r_id` -> expert token ID `e_id` whenever `token_str in exp_vocab` (and
    in bounds for `exp_num_rows`), else `-1` (unmatched).
    """
    mapping = torch.full((ref_num_rows,), -1, dtype=torch.long)
    if is_ref_expert:
        limit = min(ref_num_rows, exp_num_rows) if exp_num_rows is not None else ref_num_rows
        mapping[:limit] = torch.arange(limit, dtype=torch.long)
        return mapping

    for token_str, r_id in ref_vocab.items():
        if not (0 <= r_id < ref_num_rows):
            continue
        e_id = exp_vocab.get(token_str)
        if e_id is not None and e_id >= 0:
            if exp_num_rows is None or e_id < exp_num_rows:
                mapping[r_id] = e_id
    return mapping


def _merge_aligned_average_fp32(
    tensors_weights_maps: Sequence[Tuple[torch.Tensor, float, torch.Tensor]],
    target_shape: Tuple[int, ...],
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """
    Weighted float32 average for vocabulary-indexed tensors aligned by token string.
    Only matched token IDs (`mapping >= 0`) accumulate into `row_counts` / `row_weights`.
    """
    acc = torch.zeros(target_shape, dtype=torch.float32)
    w_shape = (target_shape[0],) + (1,) * (len(target_shape) - 1)
    row_weights = torch.zeros(w_shape, dtype=torch.float32)
    for tensor, weight, mapping in tensors_weights_maps:
        t_f = tensor.detach().cpu().float()
        valid = (mapping >= 0) & (mapping < t_f.shape[0])
        if valid.any():
            ref_ids = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            exp_ids = mapping[ref_ids]
            acc.index_add_(0, ref_ids, t_f.index_select(0, exp_ids), alpha=weight)
            row_weights[ref_ids] += weight
    out = torch.where(
        row_weights > 0, acc / row_weights.clamp(min=1e-12), torch.zeros_like(acc)
    )
    return out.to(target_dtype)


def _align_vocab_tensor(
    tensor: torch.Tensor,
    mapping: torch.Tensor,
    fallback: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Remaps a vocabulary-indexed tensor into the reference vocabulary's row layout.
    Unmatched rows (`mapping == -1`) take `fallback` if provided, else zeros.
    """
    t_cpu = tensor.detach().cpu()
    ref_rows = int(mapping.shape[0])
    if fallback is not None:
        out = fallback.detach().cpu().to(t_cpu.dtype).clone()
        if out.shape[0] != ref_rows:
            out = _pad_rows_to(out[:ref_rows], ref_rows)
    else:
        out = torch.zeros((ref_rows, *t_cpu.shape[1:]), dtype=t_cpu.dtype)
    valid = (mapping >= 0) & (mapping < t_cpu.shape[0])
    if valid.any():
        ref_ids = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        exp_ids = mapping[ref_ids]
        out[ref_ids] = t_cpu[exp_ids]
    return out


def _merge_slerp_fp32(
    t0: torch.Tensor,
    t1: torch.Tensor,
    t: float,
    target_shape: Tuple[int, ...],
    target_dtype: torch.dtype,
) -> torch.Tensor:
    v0 = t0.detach().cpu().float()
    v1 = t1.detach().cpu().float()
    if v0.shape == v1.shape:
        return _slerp_pair_fp32(v0, v1, t).to(target_dtype)
    common = min(v0.shape[0], v1.shape[0])
    out = torch.zeros(target_shape, dtype=torch.float32)
    out[:common] = _slerp_pair_fp32(v0[:common], v1[:common], t)
    longer = v0 if v0.shape[0] > v1.shape[0] else v1
    out[common : longer.shape[0]] = longer[common:]
    return out.to(target_dtype)


def _merge_multi_slerp(
    tensors: Sequence[torch.Tensor],
    weights: Sequence[float],
) -> torch.Tensor:
    """
    N-expert barycentric spherical interpolation (Multi-SLERP) in float32 via
    Riemannian tangent-space log/exp projection at the normalized barycenter.
    Works for any N >= 2 experts (and reduces to standard SLERP for N == 2).
    """
    if not tensors:
        raise ValueError("_merge_multi_slerp requires at least 1 tensor")
    if len(tensors) != len(weights):
        raise ValueError(
            f"tensors length ({len(tensors)}) must match weights length ({len(weights)})"
        )
    w_list = [float(w) for w in weights]
    total_w = sum(w_list)
    if total_w <= 0.0:
        raise ValueError(f"weights must sum to a positive number, got {weights!r}")
    norm_w = [w / total_w for w in w_list]

    vecs = [t.detach().cpu().float() for t in tensors]
    shape = vecs[0].shape
    if len(vecs) == 1:
        return vecs[0].clone()
    if any(v.shape != shape for v in vecs[1:]):
        raise ValueError(
            "All tensors in _merge_multi_slerp must have identical shapes, "
            f"got {[tuple(v.shape) for v in vecs]}"
        )

    def _linear_fallback() -> torch.Tensor:
        out = torch.zeros(shape, dtype=torch.float32)
        for v, w in zip(vecs, norm_w):
            out.add_(v, alpha=w)
        return out

    flats = [v.reshape(-1) for v in vecs]
    norms = [torch.linalg.norm(f) for f in flats]
    if any(n.item() < 1e-8 for n in norms):
        return _linear_fallback()

    units = [f / n for f, n in zip(flats, norms)]

    mu = torch.zeros_like(units[0])
    for u, w in zip(units, norm_w):
        mu.add_(u, alpha=w)
    mu_norm = torch.linalg.norm(mu)
    if mu_norm.item() < 1e-8:
        return _linear_fallback()
    mu = mu / mu_norm

    # Riemannian tangent-space log map at mu
    t_avg = torch.zeros_like(mu)
    for u, w in zip(units, norm_w):
        cos_i = torch.clamp(torch.dot(mu, u), -1.0, 1.0)
        theta_i = torch.acos(cos_i)
        proj = u - cos_i * mu
        if theta_i.item() < 1e-5:
            t_i = proj
        else:
            sin_i = torch.sin(theta_i)
            if sin_i.item() < 1e-7:
                t_i = proj
            else:
                t_i = (theta_i / sin_i) * proj
        t_avg.add_(t_i, alpha=w)

    # Exponential map at mu (first-order limit u_out = mu when ||t_avg|| < 1e-8)
    t_norm = torch.linalg.norm(t_avg)
    if t_norm.item() < 1e-8:
        u_out = mu
    else:
        u_out = torch.cos(t_norm) * mu + torch.sin(t_norm) * (t_avg / t_norm)
        u_out_norm = torch.linalg.norm(u_out)
        if u_out_norm.item() < 1e-8:
            return _linear_fallback()
        u_out = u_out / u_out_norm

    norm_out = sum(w * n for w, n in zip(norm_w, norms))
    return (u_out * norm_out).reshape(shape)


def _merge_multi_slerp_fp32(
    tensors: Sequence[torch.Tensor],
    weights: Sequence[float],
    target_shape: Tuple[int, ...],
    target_dtype: torch.dtype,
) -> torch.Tensor:
    if all(tuple(t.shape) == tuple(target_shape) for t in tensors):
        return _merge_multi_slerp(tensors, weights).to(target_dtype)
    common = min(t.shape[0] for t in tensors)
    out = torch.zeros(target_shape, dtype=torch.float32)
    out[:common] = _merge_multi_slerp([t[:common] for t in tensors], weights)
    extra_rows = target_shape[0] - common
    if extra_rows > 0:
        extra_acc = torch.zeros((extra_rows, *target_shape[1:]), dtype=torch.float32)
        extra_w = torch.zeros((extra_rows,) + (1,) * (len(target_shape) - 1), dtype=torch.float32)
        for t, w in zip(tensors, weights):
            if t.shape[0] > common:
                span = t.shape[0] - common
                w_eff = float(w) if w > 0 else 1.0
                extra_acc[:span].add_(t[common:].detach().cpu().float(), alpha=w_eff)
                extra_w[:span].add_(w_eff)
        out[common:] = torch.where(
            extra_w > 0, extra_acc / extra_w.clamp(min=1e-12), torch.zeros_like(extra_acc)
        )
    return out.to(target_dtype)


def _merge_task_arithmetic_fp32(
    base_tensor: torch.Tensor,
    contributors: Sequence[Tuple[Any, float]],
    scale: float,
    target_shape: Tuple[int, ...],
    target_dtype: torch.dtype,
) -> torch.Tensor:
    base_f = base_tensor.detach().cpu().float()
    base_rows = base_f.shape[0]
    out = torch.zeros(target_shape, dtype=torch.float32)
    out[:base_rows] = base_f

    extra_rows = target_shape[0] - base_rows
    extra_acc = None
    extra_w = None
    if extra_rows > 0:
        extra_acc = torch.zeros((extra_rows, *target_shape[1:]), dtype=torch.float32)
        extra_w = torch.zeros((extra_rows,) + (1,) * (len(target_shape) - 1), dtype=torch.float32)

    for load_fn, weight in contributors:
        t_f = load_fn().detach().cpu().float()
        common = min(base_rows, t_f.shape[0])
        out[:common].add_(t_f[:common] - base_f[:common], alpha=scale * weight)
        if extra_acc is not None and t_f.shape[0] > base_rows:
            span = t_f.shape[0] - base_rows
            w_abs = abs(weight) if weight != 0 else 1.0
            extra_acc[:span].add_(t_f[base_rows:], alpha=w_abs)
            extra_w[:span].add_(w_abs)

    if extra_acc is not None:
        out[base_rows:] = torch.where(
            extra_w > 0, extra_acc / extra_w.clamp(min=1e-12), torch.zeros_like(extra_acc)
        )
    return out.to(target_dtype)


def _trim_delta_fp32(delta: torch.Tensor, density: float) -> torch.Tensor:
    if density >= 1.0 or delta.numel() == 0:
        return delta
    flat_abs = delta.abs().reshape(-1)
    k = max(1, int(round(density * flat_abs.numel())))
    if k >= flat_abs.numel():
        return delta
    threshold = torch.kthvalue(flat_abs, flat_abs.numel() - k + 1).values
    mask = (delta.abs() >= threshold) & (delta != 0)
    return delta * mask


def _merge_ties_fp32(
    base_tensor: torch.Tensor,
    contributors: Sequence[Tuple[Any, float]],
    density: float,
    scale: float,
    target_shape: Tuple[int, ...],
    target_dtype: torch.dtype,
) -> torch.Tensor:
    base_f = base_tensor.detach().cpu().float()
    base_rows = base_f.shape[0]
    out = torch.zeros(target_shape, dtype=torch.float32)
    out[:base_rows] = base_f
    if not contributors:
        return out.to(target_dtype)

    extra_rows = target_shape[0] - base_rows
    extra_acc = None
    extra_w = None
    if extra_rows > 0:
        extra_acc = torch.zeros((extra_rows, *target_shape[1:]), dtype=torch.float32)
        extra_w = torch.zeros((extra_rows,) + (1,) * (len(target_shape) - 1), dtype=torch.float32)

    # Pass 1: magnitude-trim each delta and elect majority sign (keeps peak RAM O(single tensor))
    total_signed = torch.zeros_like(base_f)
    for load_fn, weight in contributors:
        t_f = load_fn().detach().cpu().float()
        common = min(base_rows, t_f.shape[0])
        delta = _trim_delta_fp32(t_f[:common] - base_f[:common], density)
        total_signed[:common].add_(delta, alpha=weight)
        if extra_acc is not None and t_f.shape[0] > base_rows:
            span = t_f.shape[0] - base_rows
            w_abs = abs(weight) if weight != 0 else 1.0
            extra_acc[:span].add_(t_f[base_rows:], alpha=w_abs)
            extra_w[:span].add_(w_abs)
    elected_sign = torch.sign(total_signed)

    # Pass 2: disjoint merge over deltas agreeing with the elected sign
    agree_sum = torch.zeros_like(base_f)
    agree_count = torch.zeros_like(base_f)
    for load_fn, weight in contributors:
        t_f = load_fn().detach().cpu().float()
        common = min(base_rows, t_f.shape[0])
        delta = _trim_delta_fp32(t_f[:common] - base_f[:common], density) * weight
        sign_match = (torch.sign(delta) == elected_sign[:common]) & (elected_sign[:common] != 0)
        agree_sum[:common].add_(torch.where(sign_match, delta, torch.zeros_like(delta)))
        agree_count[:common].add_(sign_match.float())

    merged_delta = torch.where(
        agree_count > 0, agree_sum / agree_count.clamp(min=1.0), torch.zeros_like(agree_sum)
    )
    out[:base_rows] = base_f + scale * merged_delta
    if extra_acc is not None:
        out[base_rows:] = torch.where(
            extra_w > 0, extra_acc / extra_w.clamp(min=1e-12), torch.zeros_like(extra_acc)
        )
    return out.to(target_dtype)


def _dare_tensor_seed(merge_seed: int, tensor_name: str, expert_idx: int) -> int:
    """Derives a deterministic cross-process 63-bit seed from (merge_seed, tensor_name, expert_idx)."""
    payload = f"{merge_seed}:{tensor_name}:{expert_idx}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def _dare_drop_and_rescale_fp32(
    delta: torch.Tensor,
    drop_rate: float,
    seed: int,
) -> torch.Tensor:
    """Drop And REscale (DARE): drops entries with probability `drop_rate` and rescales kept ones."""
    if drop_rate <= 0.0 or delta.numel() == 0:
        return delta
    gen = torch.Generator(device="cpu").manual_seed(seed)
    keep_prob = 1.0 - drop_rate
    mask = torch.rand(delta.shape, generator=gen, dtype=torch.float32) >= drop_rate
    return torch.where(mask, delta / keep_prob, torch.zeros_like(delta))


def _merge_dare_ties_fp32(
    base_tensor: torch.Tensor,
    contributors: Sequence[Tuple[Any, float, int]],
    drop_rate: float,
    density: float,
    scale: float,
    merge_seed: int,
    tensor_name: str,
    target_shape: Tuple[int, ...],
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """DARE-TIES merge in float32 using deterministic per-(tensor, expert) seeds and O(single tensor) RAM."""
    base_f = base_tensor.detach().cpu().float()
    base_rows = base_f.shape[0]
    out = torch.zeros(target_shape, dtype=torch.float32)
    out[:base_rows] = base_f
    if not contributors:
        return out.to(target_dtype)

    extra_rows = target_shape[0] - base_rows
    extra_acc = None
    extra_w = None
    if extra_rows > 0:
        extra_acc = torch.zeros((extra_rows, *target_shape[1:]), dtype=torch.float32)
        extra_w = torch.zeros((extra_rows,) + (1,) * (len(target_shape) - 1), dtype=torch.float32)

    # Pass 1: DARE drop+rescale -> TIES magnitude trim -> elect majority sign
    total_signed = torch.zeros_like(base_f)
    for load_fn, weight, expert_idx in contributors:
        t_f = load_fn().detach().cpu().float()
        common = min(base_rows, t_f.shape[0])
        seed = _dare_tensor_seed(merge_seed, tensor_name, expert_idx)
        dare_delta = _dare_drop_and_rescale_fp32(t_f[:common] - base_f[:common], drop_rate, seed)
        delta = _trim_delta_fp32(dare_delta, density)
        total_signed[:common].add_(delta, alpha=weight)
        if extra_acc is not None and t_f.shape[0] > base_rows:
            span = t_f.shape[0] - base_rows
            w_abs = abs(weight) if weight != 0 else 1.0
            extra_acc[:span].add_(t_f[base_rows:], alpha=w_abs)
            extra_w[:span].add_(w_abs)
    elected_sign = torch.sign(total_signed)

    # Pass 2: replay deterministic DARE+TIES and average deltas agreeing with elected sign
    agree_sum = torch.zeros_like(base_f)
    agree_count = torch.zeros_like(base_f)
    for load_fn, weight, expert_idx in contributors:
        t_f = load_fn().detach().cpu().float()
        common = min(base_rows, t_f.shape[0])
        seed = _dare_tensor_seed(merge_seed, tensor_name, expert_idx)
        dare_delta = _dare_drop_and_rescale_fp32(t_f[:common] - base_f[:common], drop_rate, seed)
        delta = _trim_delta_fp32(dare_delta, density) * weight
        sign_match = (torch.sign(delta) == elected_sign[:common]) & (elected_sign[:common] != 0)
        agree_sum[:common].add_(torch.where(sign_match, delta, torch.zeros_like(delta)))
        agree_count[:common].add_(sign_match.float())

    merged_delta = torch.where(
        agree_count > 0, agree_sum / agree_count.clamp(min=1.0), torch.zeros_like(agree_sum)
    )
    out[:base_rows] = base_f + scale * merged_delta
    if extra_acc is not None:
        out[base_rows:] = torch.where(
            extra_w > 0, extra_acc / extra_w.clamp(min=1e-12), torch.zeros_like(extra_acc)
        )
    return out.to(target_dtype)


def _della_magprune_fp32(
    delta: torch.Tensor,
    density: float,
    epsilon: float,
    seed: int,
) -> torch.Tensor:
    """
    DELLA-MagPrune: magnitude-adaptive stochastic drop & rescale in float32.
    Smallest-magnitude entries receive drop prob `p_base + eps`; largest-magnitude
    entries receive drop prob `p_base - eps`.
    """
    if delta.numel() == 0:
        return delta
    p_base = 1.0 - float(density)
    if p_base <= 0.0:
        return delta
    eps = min(float(epsilon), p_base, 1.0 - p_base)
    flat_abs = delta.abs().reshape(-1)
    n = flat_abs.numel()
    if n == 1 or eps <= 0.0:
        p_drop = torch.full(delta.shape, p_base, dtype=torch.float32)
    else:
        order = torch.argsort(flat_abs, stable=True)
        ranks = torch.empty(n, dtype=torch.float32)
        ranks[order] = torch.arange(n, dtype=torch.float32) / float(n - 1)
        p_drop = (p_base + eps - 2.0 * eps * ranks).clamp(0.0, 1.0 - 1e-6).reshape(delta.shape)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    keep_mask = torch.rand(delta.shape, generator=gen, dtype=torch.float32) >= p_drop
    keep_prob = (1.0 - p_drop).clamp(min=1e-6)
    return torch.where(keep_mask, delta / keep_prob, torch.zeros_like(delta))


def _merge_della_fp32(
    base_tensor: torch.Tensor,
    contributors: Sequence[Tuple[Any, float, int]],
    density: float,
    epsilon: float,
    scale: float,
    merge_seed: int,
    tensor_name: str,
    target_shape: Tuple[int, ...],
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """
    DELLA-MagPrune merge in float32: magnitude-adaptive drop + rescale + TIES
    majority sign election + agreeing-sign weighted mean, using deterministic
    per-(merge_seed, tensor_name, expert_idx) seeds and O(single tensor) RAM.
    """
    base_f = base_tensor.detach().cpu().float()
    base_rows = base_f.shape[0]
    out = torch.zeros(target_shape, dtype=torch.float32)
    out[:base_rows] = base_f
    if not contributors:
        return out.to(target_dtype)

    extra_rows = target_shape[0] - base_rows
    extra_acc = None
    extra_w = None
    if extra_rows > 0:
        extra_acc = torch.zeros((extra_rows, *target_shape[1:]), dtype=torch.float32)
        extra_w = torch.zeros((extra_rows,) + (1,) * (len(target_shape) - 1), dtype=torch.float32)

    # Pass 1: DELLA magprune each delta and elect majority sign
    total_signed = torch.zeros_like(base_f)
    for load_fn, weight, expert_idx in contributors:
        t_f = load_fn().detach().cpu().float()
        common = min(base_rows, t_f.shape[0])
        seed = _dare_tensor_seed(merge_seed, tensor_name, expert_idx)
        delta = _della_magprune_fp32(t_f[:common] - base_f[:common], density, epsilon, seed)
        total_signed[:common].add_(delta, alpha=weight)
        if extra_acc is not None and t_f.shape[0] > base_rows:
            span = t_f.shape[0] - base_rows
            w_abs = abs(weight) if weight != 0 else 1.0
            extra_acc[:span].add_(t_f[base_rows:], alpha=w_abs)
            extra_w[:span].add_(w_abs)
    elected_sign = torch.sign(total_signed)

    # Pass 2: replay deterministic DELLA magprune and compute agreeing-sign weighted mean
    agree_sum = torch.zeros_like(base_f)
    agree_weight = torch.zeros_like(base_f)
    for load_fn, weight, expert_idx in contributors:
        t_f = load_fn().detach().cpu().float()
        common = min(base_rows, t_f.shape[0])
        seed = _dare_tensor_seed(merge_seed, tensor_name, expert_idx)
        pruned = _della_magprune_fp32(t_f[:common] - base_f[:common], density, epsilon, seed)
        weighted_delta = pruned * weight
        sign_match = (torch.sign(weighted_delta) == elected_sign[:common]) & (
            elected_sign[:common] != 0
        )
        agree_sum[:common].add_(
            torch.where(sign_match, weighted_delta, torch.zeros_like(weighted_delta))
        )
        agree_weight[:common].add_(
            torch.where(
                sign_match,
                torch.full_like(weighted_delta, abs(weight)),
                torch.zeros_like(weighted_delta),
            )
        )

    merged_delta = torch.where(
        agree_weight > 0,
        agree_sum / agree_weight.clamp(min=1e-12),
        torch.zeros_like(agree_sum),
    )
    out[:base_rows] = base_f + scale * merged_delta
    if extra_acc is not None:
        out[base_rows:] = torch.where(
            extra_w > 0, extra_acc / extra_w.clamp(min=1e-12), torch.zeros_like(extra_acc)
        )
    return out.to(target_dtype)


def _make_random_gate(
    num_experts: int,
    in_features: int,
    std: float,
    seed: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (
        torch.empty((num_experts, in_features), dtype=torch.float32)
        .normal_(mean=0.0, std=std, generator=gen)
        .to(dtype)
    )


def _resolve_multimodal_model_cls(config: Any) -> Optional[Type[Any]]:
    """
    Resolves the concrete outer multimodal model class (e.g., `Gemma3ForConditionalGeneration`)
    for a multimodal config across Transformers 4.51, 4.52, and 5.x.
    """
    cfg_type = type(config)
    for mapping_name in (
        "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING",
        "MODEL_FOR_MULTIMODAL_LM_MAPPING",
        "MODEL_FOR_VISION_2_SEQ_MAPPING",
    ):
        mapping = getattr(_modeling_auto, mapping_name, None)
        if mapping is not None and cfg_type in mapping:
            resolved = mapping[cfg_type]
            if isinstance(resolved, (tuple, list)):
                resolved = resolved[0]
            if resolved is not None:
                return resolved

    architectures = getattr(config, "architectures", None) or []
    for arch in architectures:
        cls = getattr(transformers, arch, None)
        if cls is not None:
            return cls

    return getattr(transformers, "AutoModelForImageTextToText", None)


class MoeExperts:
    def __init__(
        self,
        config: Dict[str, Any],
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str = "cpu",
        device_map: Optional[Any] = None,
        max_shard_size: Union[int, str] = "9GB",
        model_cls: Type[Any] = AutoModelForCausalLM,
        streaming: bool = True,
        preserve_vision: Optional[bool] = None,
    ):
        """
        This class prepares the unified checkpoint with the provided experts.
        Parameters
        ----------
        config: dict
            The configuration required to setup the composer.
        torch_dtype: torch.dtype, default=torch.bfloat16
            The datatype for loading and saving the weights.
        device: str, default="cpu"
            The device to load the model to.
        device_map: str, default=None
            When in inference mode, it shards the model on Multi-GPUs.
        max_shard_size: str, default="9GB"
            The largest size of a safetensors shard when saving the checkpoint.
        model_cls: type, default=AutoModelForCausalLM
            The class used to load the experts, e.g. for models whose architecture is not mapped by the transformers auto classes.
        streaming: bool, default=True
            Read the experts and write the merged checkpoint tensor by tensor from the
            safetensors files, instead of loading every expert as a full model.
            It falls back to full loading when the files do not match the model.
        preserve_vision: bool, optional
            When True on multimodal checkpoints (e.g. Gemma3ForConditionalGeneration),
            preserves the full multimodal model class, vision tower, multimodal projector,
            and full multimodal config instead of stripping down to the text-only backbone.
            Defaults to `config.get("preserve_vision", False)`.
        """
        if not isinstance(config, dict):
            raise ValueError("config must be a dict")
        # Deep-copy so the caller's dictionary is never mutated
        self.config = copy.deepcopy(config)
        self.torch_dtype = torch_dtype
        self.device = device
        self.device_map = device_map
        self.max_shard_size = max_shard_size
        self.model_cls = model_cls
        self.streaming = streaming

        # An empty list means that every transformer block is converted
        self.config.setdefault("router_layers_index", [])
        # The defaults of `mixturekit build`
        self.config.setdefault("router_layers", [])
        self.config.setdefault("num_experts_per_tok", 2)
        self.config.setdefault("shared_weights", "average")
        self.config.setdefault("router_init", "none")
        self.config.setdefault("router_seed", 42)
        self.config.setdefault("routing_strategy", "topk_softmax")
        self.config.setdefault("align_vocabularies", False)
        self.config.setdefault("router_z_loss_coef", 0.0)
        if preserve_vision is not None:
            if not isinstance(preserve_vision, bool):
                raise ValueError(f"preserve_vision must be a bool, got {preserve_vision!r}")
            self.config["preserve_vision"] = preserve_vision
        else:
            self.config.setdefault("preserve_vision", False)

        self.preserve_vision: bool = False
        self._is_multimodal_preserved: bool = False
        self._calibration_prompts: List[str] = []
        self._activation_energies: List[Dict[str, torch.Tensor]] = []
        self._base_expert_idx = 0
        self._base_model_id: Optional[str] = None
        self._expert_weights: List[float] = []
        self._has_explicit_weights = False
        self._shared_expert_spec: Optional[Union[str, int]] = None
        self._validate_config()

        self.state_dict: Dict[str, torch.Tensor] = {}
        # Streaming mode: the merged tensors as (name, shape, dtype, compute) entries
        self._plan = None
        self._open_checkpoints: List[ExpertCheckpoint] = []
        self.model_configs: List[Dict[str, Any]] = []
        self.generation_configs: List[Dict[str, Any]] = []
        # (causal LM class, config class) of each expert, the base of the merged model
        self.model_classes: List[Tuple[str, str]] = []
        self._tied_weights_keys: List[str] = []
        self._lora_untied_embeddings: bool = False
        # The router layers found in the experts, the others are dropped from the config
        self._matched_router_layers: set = set()
        # Structural metadata of the expert architecture (decoder/layers prefixes, projections, vocab)
        self._model_structure: Dict[str, Any] = {}
        # The expert providing the configuration and the tokenizer of the merged model,
        # switched to the expert with the largest vocabulary when vocab sizes differ
        self.select_moe_model_config_idx = (
            self._base_expert_idx if self.config["shared_weights"] == "base" else 0
        )

        # Non-streaming temporary merge state
        self._avg_accum: Dict[str, torch.Tensor] = {}
        self._avg_weight_sum: Dict[str, Any] = {}
        self._shared_inputs: Dict[str, Dict[int, torch.Tensor]] = {}
        self._shared_ref_shapes: Dict[str, Tuple[int, ...]] = {}
        self._shared_ref_expert: Dict[str, int] = {}
        self._routed_shapes: Dict[str, Tuple[int, ...]] = {}
        self._bts_ref_shapes: Dict[str, Tuple[int, ...]] = {}
        self._ref_embed_weights: Dict[int, torch.Tensor] = {}
        self._vocab_alignments: Dict[int, torch.Tensor] = {}
        self._base_vocab_alignment: Optional[torch.Tensor] = None
        self._vocab_align_ref_idx: int = 0
        self._vocab_align_ref_rows: Optional[int] = None

    def _validate_config(self) -> None:
        """Validates core build configuration upfront before loading any weights."""
        _validate_model_type(self.config.get("model_type"), check_collision=True)

        moe_method = self.config.get("moe_method")
        if moe_method not in _VALID_METHODS:
            raise ValueError(
                f"Invalid moe_method {moe_method!r}: must be one of {', '.join(_VALID_METHODS)}"
            )

        preserve_vision = self.config.get("preserve_vision", False)
        if not isinstance(preserve_vision, bool):
            raise ValueError(f"preserve_vision must be a bool, got {preserve_vision!r}")
        self.preserve_vision = preserve_vision
        if self.preserve_vision and moe_method == "bts":
            raise ValueError(
                "preserve_vision=True is not supported with moe_method='bts'; "
                "use 'traditional' or 'btx'."
            )

        align_vocabularies = self.config.get("align_vocabularies", False)
        if not isinstance(align_vocabularies, bool):
            raise ValueError(
                f"align_vocabularies must be a bool, got {align_vocabularies!r}"
            )
        if align_vocabularies and moe_method == "bts":
            raise ValueError(
                "align_vocabularies=True is not supported with moe_method='bts'; "
                "use 'traditional' or 'btx'."
            )

        routing_strategy = self.config.get("routing_strategy", "topk_softmax")
        if routing_strategy not in _VALID_ROUTING_STRATEGIES:
            raise ValueError(
                f"Invalid routing_strategy {routing_strategy!r}: must be one of "
                f"{', '.join(_VALID_ROUTING_STRATEGIES)}"
            )

        base_model = self.config.get("base_model")
        if base_model is not None:
            if not isinstance(base_model, str) or not base_model.strip():
                raise ValueError(f"base_model must be a non-empty string, got {base_model!r}")
            self._base_model_id = base_model

        experts = self.config.get("experts")
        if not isinstance(experts, (list, tuple)) or len(experts) == 0:
            raise ValueError("config['experts'] must be a non-empty list of expert dicts")
        experts = list(experts)
        self.config["experts"] = experts
        for idx, entry in enumerate(experts):
            if not isinstance(entry, dict):
                raise ValueError(
                    f"config['experts'][{idx}] must be a dict with a non-empty string 'model_id'"
                )
            if ("model_id" not in entry or entry["model_id"] is None) and self._base_model_id is not None:
                entry["model_id"] = self._base_model_id
            if not isinstance(entry.get("model_id"), str) or not entry["model_id"].strip():
                raise ValueError(
                    f"config['experts'][{idx}] must be a dict with a non-empty string 'model_id'"
                )
            adapter_id = entry.get("adapter_id")
            if adapter_id is not None:
                if not isinstance(adapter_id, str) or not adapter_id.strip():
                    raise ValueError(
                        f"config['experts'][{idx}]['adapter_id'] must be a non-empty string, "
                        f"got {adapter_id!r}"
                    )

        if moe_method == "bts" and len(experts) < 2:
            raise ValueError(
                "BTS requires at least 2 experts (expert 0 as the hub and at least 1 expert stream)"
            )

        if moe_method in ("btx", "traditional"):
            top_k = self.config.get("num_experts_per_tok")
            if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= len(experts)):
                raise ValueError(
                    f"num_experts_per_tok ({top_k!r}) must be an integer between 1 and {len(experts)}"
                )

        router_layers = self.config.get("router_layers")
        if not isinstance(router_layers, (list, tuple)):
            raise ValueError("router_layers must be a list of projection names")
        if moe_method == "btx":
            if not router_layers or not all(isinstance(x, str) and x.strip() for x in router_layers):
                raise ValueError("BTX requires a non-empty router_layers list of non-empty strings")

        selected = self.config.get("router_layers_index")
        if not isinstance(selected, (list, tuple)):
            raise ValueError("router_layers_index must be a list of block indices")
        if selected and not (len(selected) == 1 and selected[0] is None):
            for idx in selected:
                if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
                    raise ValueError(
                        f"router_layers_index entries must be non-negative integers, got {idx!r}"
                    )

        alpha = self.config.get("alpha", 0.0)
        if not _is_number(alpha) or alpha < 0:
            raise ValueError(f"alpha must be a non-negative finite number, got {alpha!r}")

        z_loss = self.config.get("router_z_loss_coef", 0.0)
        if not _is_number(z_loss) or z_loss < 0:
            raise ValueError(
                f"router_z_loss_coef must be a non-negative finite number, got {z_loss!r}"
            )

        router_bias_speed = self.config.get("router_bias_update_speed")
        if router_bias_speed is not None:
            if not _is_number(router_bias_speed) or router_bias_speed < 0:
                raise ValueError(
                    "router_bias_update_speed must be a non-negative finite number, "
                    f"got {router_bias_speed!r}"
                )

        router_top_p = self.config.get("router_top_p")
        if router_top_p is not None:
            if not _is_number(router_top_p) or not (0.0 < router_top_p <= 1.0):
                raise ValueError(
                    f"router_top_p must be a finite number in (0.0, 1.0], got {router_top_p!r}"
                )

        expert_capacity_factor = self.config.get("expert_capacity_factor")
        if expert_capacity_factor is not None:
            if not _is_number(expert_capacity_factor) or expert_capacity_factor <= 0.0:
                raise ValueError(
                    "expert_capacity_factor must be a positive finite number (> 0.0), "
                    f"got {expert_capacity_factor!r}"
                )

        if moe_method == "bts":
            stitch_freq = self.config.get("stitch_freq", 5)
            if isinstance(stitch_freq, bool) or not isinstance(stitch_freq, int) or stitch_freq <= 0:
                raise ValueError(
                    f"stitch_freq must be a positive integer, got {stitch_freq!r}"
                )
            stitch_indices = self.config.get("stitch_layers_index")
            if stitch_indices is not None:
                if not isinstance(stitch_indices, (list, tuple)):
                    raise ValueError("stitch_layers_index must be a list of non-negative integers")
                for idx in stitch_indices:
                    if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
                        raise ValueError(
                            f"stitch_layers_index entries must be non-negative integers, got {idx!r}"
                        )
                self.config["stitch_layers_index"] = sorted(set(stitch_indices))

        # Shared-weight merging options (IMM-01)
        shared_weights = self.config.get("shared_weights", "average")
        if shared_weights not in _VALID_SHARED_WEIGHTS:
            raise ValueError(
                f"Invalid shared_weights {shared_weights!r}: must be one of {', '.join(_VALID_SHARED_WEIGHTS)}"
            )
        if shared_weights == "slerp" and moe_method != "bts" and len(experts) != 2:
            raise ValueError(
                f"shared_weights='slerp' requires exactly 2 experts, got {len(experts)}"
            )
        if shared_weights == "multi_slerp" and moe_method != "bts" and len(experts) < 2:
            raise ValueError(
                f"shared_weights='multi_slerp' requires at least 2 experts, got {len(experts)}"
            )

        if "base_expert" in self.config and self.config["base_expert"] is not None:
            self._base_expert_idx = _resolve_expert_ref(
                self.config["base_expert"], experts, "base_expert"
            )
        else:
            self._base_expert_idx = 0

        top_weights = self.config.get("expert_weights")
        per_expert_has_weight = any("weight" in e and e["weight"] is not None for e in experts)
        if top_weights is not None and per_expert_has_weight:
            raise ValueError(
                "Specify either top-level 'expert_weights' or per-expert 'weight', not both"
            )
        if top_weights is not None:
            if not isinstance(top_weights, (list, tuple)) or len(top_weights) != len(experts):
                raise ValueError(
                    f"expert_weights must be a list of length {len(experts)}"
                )
            weights = []
            for w in top_weights:
                if not _is_number(w) or w < 0:
                    raise ValueError(f"expert_weights entries must be non-negative finite numbers, got {w!r}")
                weights.append(float(w))
            if sum(weights) <= 0:
                raise ValueError("expert_weights must sum to a positive number")
            self._expert_weights = weights
            self._has_explicit_weights = True
        elif per_expert_has_weight:
            weights = []
            for idx, entry in enumerate(experts):
                w = entry.get("weight", 1.0)
                if w is None:
                    w = 1.0
                if not _is_number(w) or w < 0:
                    raise ValueError(
                        f"experts[{idx}]['weight'] must be a non-negative finite number, got {w!r}"
                    )
                weights.append(float(w))
            if sum(weights) <= 0:
                raise ValueError("Per-expert weights must sum to a positive number")
            self._expert_weights = weights
            self._has_explicit_weights = True
        else:
            self._expert_weights = [1.0] * len(experts)
            self._has_explicit_weights = False

        if "slerp_t" in self.config and self.config["slerp_t"] is not None:
            slerp_t = self.config["slerp_t"]
            if not _is_number(slerp_t) or not (0.0 <= slerp_t <= 1.0):
                raise ValueError(f"slerp_t must be in [0.0, 1.0], got {slerp_t!r}")

        if "ties_density" in self.config and self.config["ties_density"] is not None:
            density = self.config["ties_density"]
            if not _is_number(density) or not (0.0 < density <= 1.0):
                raise ValueError(f"ties_density must be in (0.0, 1.0], got {density!r}")

        if "dare_drop_rate" in self.config and self.config["dare_drop_rate"] is not None:
            drop_rate = self.config["dare_drop_rate"]
            if not _is_number(drop_rate) or not (0.0 <= drop_rate < 1.0):
                raise ValueError(f"dare_drop_rate must be in [0.0, 1.0), got {drop_rate!r}")

        if "della_density" in self.config and self.config["della_density"] is not None:
            della_density = self.config["della_density"]
            if not _is_number(della_density) or not (0.0 < della_density <= 1.0):
                raise ValueError(f"della_density must be in (0.0, 1.0], got {della_density!r}")

        if "della_epsilon" in self.config and self.config["della_epsilon"] is not None:
            della_epsilon = self.config["della_epsilon"]
            if not _is_number(della_epsilon) or not (0.0 <= della_epsilon < 0.5):
                raise ValueError(f"della_epsilon must be in [0.0, 0.5), got {della_epsilon!r}")

        if "merge_seed" in self.config and self.config["merge_seed"] is not None:
            merge_seed = self.config["merge_seed"]
            if isinstance(merge_seed, bool) or not isinstance(merge_seed, int):
                raise ValueError(f"merge_seed must be an integer, got {merge_seed!r}")

        for scale_key in ("merge_scale", "ties_scale"):
            if scale_key in self.config and self.config[scale_key] is not None:
                if not _is_number(self.config[scale_key]):
                    raise ValueError(f"{scale_key} must be a finite number")

        if "activation_max_length" in self.config and self.config["activation_max_length"] is not None:
            act_max_len = self.config["activation_max_length"]
            if isinstance(act_max_len, bool) or not isinstance(act_max_len, int) or act_max_len <= 0:
                raise ValueError(
                    f"activation_max_length must be a positive integer, got {act_max_len!r}"
                )

        if "activation_eps" in self.config and self.config["activation_eps"] is not None:
            act_eps = self.config["activation_eps"]
            if not _is_number(act_eps) or act_eps <= 0.0:
                raise ValueError(
                    f"activation_eps must be a positive finite number, got {act_eps!r}"
                )

        if shared_weights == "activation" and moe_method != "bts":
            cal_prompts = self.config.get("calibration_prompts")
            if cal_prompts is not None:
                if (
                    not isinstance(cal_prompts, (list, tuple))
                    or not cal_prompts
                    or not all(isinstance(p, str) and p.strip() for p in cal_prompts)
                ):
                    raise ValueError(
                        "calibration_prompts must be a non-empty list of non-empty strings"
                    )
                self._calibration_prompts = list(cal_prompts)
            else:
                collected: List[str] = []
                for idx, entry in enumerate(experts):
                    pos = entry.get("positive_prompts")
                    if pos is None:
                        continue
                    if not isinstance(pos, (list, tuple)) or not all(isinstance(p, str) for p in pos):
                        raise ValueError(
                            f"experts[{idx}]['positive_prompts'] must be a list of strings"
                        )
                    for p in pos:
                        if p.strip():
                            collected.append(p)
                self._calibration_prompts = list(dict.fromkeys(collected))
                if not self._calibration_prompts:
                    raise ValueError(
                        "shared_weights='activation' requires non-empty 'calibration_prompts' "
                        "(list of strings) or per-expert 'positive_prompts'."
                    )

        # Router initialization options (IMM-02)
        router_init = self.config.get("router_init", "none")
        if router_init not in _VALID_ROUTER_INITS:
            raise ValueError(
                f"Invalid router_init {router_init!r}: must be one of {', '.join(_VALID_ROUTER_INITS)}"
            )
        router_seed = self.config.get("router_seed", 42)
        if isinstance(router_seed, bool) or not isinstance(router_seed, int):
            raise ValueError(f"router_seed must be an integer, got {router_seed!r}")
        if router_init in ("cheap_embed", "hidden") and moe_method in ("btx", "traditional"):
            for idx, entry in enumerate(experts):
                pos = entry.get("positive_prompts")
                if (
                    not isinstance(pos, (list, tuple))
                    or not pos
                    or not all(isinstance(p, str) and p.strip() for p in pos)
                ):
                    raise ValueError(
                        f"router_init={router_init!r} requires non-empty 'positive_prompts' "
                        f"(list of non-empty strings) on experts[{idx}]"
                    )
                neg = entry.get("negative_prompts")
                if neg is not None:
                    if not isinstance(neg, (list, tuple)) or not all(isinstance(p, str) for p in neg):
                        raise ValueError(
                            f"experts[{idx}]['negative_prompts'] must be a list of strings"
                        )

        # Shared expert option for traditional MoE (Worker 2 hook)
        shared_expert = self.config.get("shared_expert")
        if shared_expert is not None:
            if moe_method != "traditional":
                raise ValueError("shared_expert is only supported when moe_method == 'traditional'")
            if shared_expert == "average":
                self._shared_expert_spec = "average"
            else:
                self._shared_expert_spec = _resolve_expert_ref(
                    shared_expert, experts, "shared_expert"
                )

    def _close_checkpoints(self) -> None:
        for ckpt in self._open_checkpoints:
            ckpt.close()
        self._open_checkpoints = []

    def _routes_block(self, block_id: int) -> bool:
        """
        This function checks whether the transformer block is selected for the moe conversion.

        Parameters
        ----------
        block_id: int
            The index of the transformer block.
        """
        selected = self.config["router_layers_index"]
        if not selected:
            return True
        if selected[0] is None:
            return False
        return block_id in selected

    def _parse_layer_param(self, param_name: str) -> Optional[Tuple[int, str]]:
        """
        Extracts `(block_id, relative_path)` for parameters inside a decoder block,
        using the model's actual `layers_prefix` (e.g. `model.layers` or `model.decoder.layers`).
        """
        layers_prefix = self._model_structure.get("layers_prefix")
        if layers_prefix:
            prefix_dot = f"{layers_prefix}."
            if not param_name.startswith(prefix_dot):
                return None
            rest = param_name[len(prefix_dot) :]
            block_str, dot, rel = rest.partition(".")
            if not dot or not block_str.isdigit():
                return None
            return int(block_str), rel
        match = _FALLBACK_LAYER_RE.match(param_name)
        if match is None:
            return None
        return int(match.group(1)), match.group(2)

    def _is_routed(self, param_name: str, router_layers: Sequence[str]) -> bool:
        """
        This function checks whether the parameter belongs to a layer converted to experts.

        Parameters
        ----------
        param_name: str
            The name of the parameter in the state dict of the expert.
        router_layers: list
            The layers to convert, e.g. ["mlp.gate_proj", "self_attn.q_proj"].

        Returns
        -------
        A boolean value reflecting whether the parameter is kept per expert.
        """
        parsed = self._parse_layer_param(param_name)
        if parsed is None:
            return False
        block_id, rel = parsed
        sub_path, sep, _ = rel.rpartition(".")
        if not sep:
            return False

        if self.config.get("moe_method") == "traditional":
            # Traditional MoE converts the entire .mlp submodule of every block
            return rel.startswith("mlp.")

        if not self._routes_block(block_id):
            return False

        # BTX: exact submodule path relative to the decoder block (e.g. "mlp.gate_proj")
        if sub_path not in router_layers:
            return False
        block_projs = self._model_structure.get("block_projections")
        if block_projs is not None and block_id in block_projs:
            if sub_path not in block_projs[block_id]:
                return False
        self._matched_router_layers.add(sub_path)
        return True

    def _validate_router_layers_against_structure(self, router_layers: Sequence[str]) -> None:
        """
        Validates configured `router_layers` (or `.mlp` for traditional) against
        the expert model skeleton so invalid/container layer names fail upfront.
        """
        moe_method = self.config["moe_method"]
        if moe_method == "traditional":
            block_mlps = self._model_structure.get("block_mlps")
            if block_mlps and not any(block_mlps.values()):
                raise ValueError(
                    "Traditional MoE requires decoder layers with an '.mlp' submodule, "
                    "but none were found in this architecture."
                )
            return

        if moe_method != "btx":
            return
        block_projs = self._model_structure.get("block_projections")
        block_subs = self._model_structure.get("block_submodules")
        if not block_projs:
            return

        selected_blocks = [b for b in block_projs if self._routes_block(b)]
        unique_layers = list(dict.fromkeys(router_layers))

        valid_matches = []
        for layer in unique_layers:
            is_proj = any(layer in block_projs[b] for b in selected_blocks)
            if is_proj:
                valid_matches.append(layer)
                continue
            # Exists on the block as a container or non-2D module (e.g. "mlp", "self_attn", "input_layernorm")
            if block_subs and any(layer in block_subs.get(b, set()) for b in selected_blocks):
                raise ValueError(
                    f"router_layer '{layer}' is not a projection module with a 2D weight "
                    f"(specify its projection submodules, e.g. '{layer}.gate_proj')."
                )

        if not valid_matches:
            raise ValueError(
                f"None of the router layers {unique_layers} is in the selected blocks of the "
                "experts: check router_layers and router_layers_index"
            )

    def _expert_key(self, name: str, expert_idx: int) -> str:
        """
        The name of a routed parameter in the merged model:
        BTX: model.layers.0.mlp.up_proj.experts.expert_1.weight (one router per projection)
        traditional: model.layers.0.mlp.experts.1.up_proj.weight (one router per layer)
        """
        if self.config.get("moe_method") == "traditional":
            before, after = name.split(".mlp.", 1)
            return f"{before}.mlp.experts.{expert_idx}.{after}"
        prefix, _, leaf = name.rpartition(".")
        return f"{prefix}.experts.expert_{expert_idx}.{leaf}"

    @staticmethod
    def _shared_expert_key(name: str) -> str:
        """Traditional MoE shared expert parameter key."""
        before, after = name.split(".mlp.", 1)
        return f"{before}.mlp.shared_expert.{after}"

    @staticmethod
    def _bts_key(
        name: str,
        expert_idx: int,
        decoder_prefix: str = "model",
        layers_prefix: str = "model.layers",
        embed_prefix: str = "model.embed_tokens",
    ) -> Optional[str]:
        """
        The name of a parameter of a non-hub expert in the BTS model,
        None for the parameters that are not kept (final norm, lm_head).
        """
        prefix, _, leaf = name.rpartition(".")
        slot = expert_idx - 1
        layers_dot = f"{layers_prefix}."
        if name.startswith(layers_dot):
            # e.g. "19.self_attn.q_proj" -> "19", "self_attn.q_proj"; a parameter of the layer
            # itself (e.g. Gemma 4's layer scalar) has no sub-path
            rest = prefix[len(layers_dot) :]
            block_id, _, sub_path = rest.partition(".")
            if block_id.isdigit():
                out_layers = f"{decoder_prefix}.expert_layers" if decoder_prefix else "expert_layers"
                parts = [f"{out_layers}.{block_id}.{slot}", sub_path, leaf]
                return ".".join(part for part in parts if part)
        # The token embedding only (not e.g. Gemma 4's per-layer embeddings)
        if embed_prefix and prefix == embed_prefix:
            out_embed = f"{decoder_prefix}.expert_embed_tokens" if decoder_prefix else "expert_embed_tokens"
            return f"{out_embed}.{slot}.{leaf}"
        return None

    def _bts_prefixes(self) -> Tuple[str, str, str]:
        decoder_prefix = self._model_structure.get("decoder_prefix") or "model"
        layers_prefix = self._model_structure.get("layers_prefix") or f"{decoder_prefix}.layers"
        embed_prefix = self._model_structure.get("embed_prefix") or f"{decoder_prefix}.embed_tokens"
        return decoder_prefix, layers_prefix, embed_prefix

    def _is_vocab_tensor(self, name: str, shape: Tuple[int, ...], expert_idx: int) -> bool:
        """Returns True iff `name` is a 2D vocabulary-indexed parameter matching the expert's vocab_size."""
        if len(shape) != 2:
            return False
        vocab_params = self._model_structure.get("vocab_params")
        if vocab_params and name not in vocab_params:
            return False
        cfg = self.model_configs[expert_idx]
        cfg = cfg.get("text_config") or cfg
        vocab_size = cfg.get("vocab_size")
        return vocab_size is not None and shape[0] == vocab_size

    def _all_tie_word_embeddings(self) -> bool:
        if not self.model_configs:
            return False
        return all(
            bool((c.get("text_config") or c).get("tie_word_embeddings", False))
            for c in self.model_configs
        )

    def _load_expert(self, model_id: str, adapter_id: Optional[str] = None):
        """
        This function loads the requested model using its id, optionally applying
        a PEFT LoRA adapter in-place without requiring `peft`.

        Parameters
        ----------
        model_id: str
            The id of the corresponding model from HF or local directory.
        adapter_id: str, optional
            Optional PEFT LoRA adapter (local directory or HF Hub ID).

        Returns
        -------
        model: transformers_modules
            The loaded pretrained model.
        """
        lora: Optional[LoraAdapter] = LoraAdapter(adapter_id) if adapter_id is not None else None
        try:
            config_cls = getattr(self.model_cls, "config_class", None)
            if config_cls is None:
                pre_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
            else:
                pre_config = config_cls.from_pretrained(model_id)
            if _has_quantization_config(pre_config):
                raise ValueError(
                    f"{model_id} is a quantized checkpoint (quantization_config is set): "
                    "merging quantized checkpoints is not supported; dequantize the experts first."
                )

            model, loading_info = self.model_cls.from_pretrained(
                model_id,
                **dtype_kwargs(self.torch_dtype),
                device_map=self.device_map,
                trust_remote_code=True,
                output_loading_info=True,
            )
            text_config = (
                model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
            )
            ties_embeddings = bool(getattr(text_config, "tie_word_embeddings", False))
            tied_keys = set(getattr(model, "_tied_weights_keys", None) or []) if ties_embeddings else set()
            if tied_keys:
                state = model.state_dict()
                missing_set = set(loading_info["missing_keys"])
                loaded_ptrs = {
                    tensor.data_ptr()
                    for k, tensor in state.items()
                    if k not in missing_set and tensor.numel() > 0
                }
                tied_keys = {
                    k
                    for k in tied_keys
                    if k in state and state[k].numel() > 0 and state[k].data_ptr() in loaded_ptrs
                }
            missing = [key for key in loading_info["missing_keys"] if key not in tied_keys]
            if missing:
                raise ValueError(
                    f"{model_id} does not store {len(missing)} weights of {type(model).__name__}, "
                    f"they would be randomly initialized: {missing[:5]}"
                )
            # Moving a dispatched model would break its device map
            if self.device_map is None:
                model = model.to(self.device)

            if lora is not None:
                state = model.state_dict()
                ptr_to_keys: Dict[int, List[str]] = {}
                for name, param in state.items():
                    if param.numel() > 0:
                        ptr_to_keys.setdefault(param.data_ptr(), []).append(name)

                updates: List[Tuple[str, torch.Tensor, bool]] = []
                handled_ptrs: set = set()
                for name, param in state.items():
                    ptr = param.data_ptr() if param.numel() > 0 else None
                    group = ptr_to_keys.get(ptr, [name]) if ptr is not None else [name]
                    if len(group) == 1:
                        if lora.has_delta(name):
                            updates.append((name, lora.apply_delta(name, param), False))
                    else:
                        if ptr in handled_ptrs:
                            continue
                        handled_ptrs.add(ptr)
                        direct = [k for k in group if lora.has_delta(k)]
                        if not direct:
                            continue
                        owner = next((k for k in group if k not in tied_keys), group[0])
                        if direct == [owner]:
                            updates.append((owner, lora.apply_delta(owner, state[owner]), False))
                        else:
                            for k in direct:
                                untie = k != owner
                                if untie:
                                    self._lora_untied_embeddings = True
                                updates.append((k, lora.apply_delta(k, state[k]), untie))

                with torch.no_grad():
                    for name, updated, untie in updates:
                        if untie:
                            mod_path, _, param_name = name.rpartition(".")
                            parent = model.get_submodule(mod_path) if mod_path else model
                            if param_name in parent._parameters:
                                orig = parent._parameters[param_name]
                                parent._parameters[param_name] = torch.nn.Parameter(
                                    updated.clone(), requires_grad=orig.requires_grad
                                )
                            elif param_name in parent._buffers:
                                parent._buffers[param_name] = updated.clone()
                        else:
                            state[name].copy_(updated)
            return model
        finally:
            if lora is not None:
                lora.close()

    def _record_metadata(self, model) -> None:
        """
        This function keeps the configurations and the tied weights of the loaded expert.
        """
        text_config = (
            model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        )
        ties_embeddings = bool(getattr(text_config, "tie_word_embeddings", False))
        tied_keys = getattr(model, "_tied_weights_keys", None) if ties_embeddings else None
        if tied_keys:
            # transformers 5 maps the tied copies to their source
            self._tied_weights_keys.extend(list(tied_keys))
        self.model_configs.append(model.config.to_dict())
        self.generation_configs.append(model.generation_config.to_dict())
        self.model_classes.append((type(model).__name__, type(model.config).__name__))

    def _check_same_architecture(self) -> None:
        if len(set(self.model_classes)) > 1:
            details = ", ".join(
                f"expert {idx}: {cls_name} ({cfg_name})"
                for idx, (cls_name, cfg_name) in enumerate(self.model_classes)
            )
            raise ValueError(
                f"All experts must share the same model architecture, found: {details}"
            )

    def _check_transformers_classes(self) -> None:
        for model_class, config_class in self.model_classes:
            for name in (model_class, config_class):
                if not hasattr(transformers, name):
                    raise ValueError(
                        f"{name} is not a transformers class: experts with custom (remote) "
                        "code are not supported."
                    )

    def _check_same_parameters(self, names_per_expert: Sequence[Sequence[str]]) -> None:
        """
        This function checks that all the experts have the same parameter names, otherwise
        the averages would be wrong and some experts would be missing from the checkpoint.
        """
        reference = set(names_per_expert[0])
        for expert_idx, names in enumerate(names_per_expert[1:], start=1):
            names = set(names)
            if names != reference:
                model_id = self.config["experts"][expert_idx]["model_id"]
                only_here = sorted(names - reference)[:3]
                only_first = sorted(reference - names)[:3]
                raise ValueError(
                    f"Expert {expert_idx} ({model_id}) does not have the same parameters "
                    f"as expert 0: {only_here} only in expert {expert_idx}, "
                    f"{only_first} only in expert 0. The experts must share one architecture."
                )

    def _validate_shared_shape(
        self,
        name: str,
        ref_shape: Tuple[int, ...],
        ref_expert_idx: int,
        incoming_shape: Tuple[int, ...],
        incoming_expert_idx: int,
    ) -> Tuple[int, ...]:
        if incoming_shape == ref_shape:
            return ref_shape
        if (
            incoming_shape[1:] == ref_shape[1:]
            and self._is_vocab_tensor(name, ref_shape, ref_expert_idx)
            and self._is_vocab_tensor(name, incoming_shape, incoming_expert_idx)
        ):
            if incoming_shape[0] > ref_shape[0]:
                self.select_moe_model_config_idx = incoming_expert_idx
                return incoming_shape
            return ref_shape
        raise ValueError(
            f"Cannot merge '{name}': expert {incoming_expert_idx} has shape "
            f"{tuple(incoming_shape)} while previous experts have {tuple(ref_shape)}. "
            "Only vocabulary-indexed tensors may differ in dimension 0."
        )

    def _grow_rows(
        self,
        name: str,
        merged: torch.Tensor,
        incoming: torch.Tensor,
        expert_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Zero-pads dimension 0 of the smaller vocabulary-indexed tensor when experts
        have different vocabulary sizes.
        """
        if merged.shape[1:] != incoming.shape[1:] or not self._is_vocab_tensor(
            name, tuple(incoming.shape), expert_idx
        ):
            raise ValueError(
                f"Cannot merge '{name}': expert {expert_idx} has shape "
                f"{tuple(incoming.shape)} while the previous experts have "
                f"{tuple(merged.shape)}. Only vocabulary-indexed tensors may differ in dimension 0."
            )
        rows = max(merged.shape[0], incoming.shape[0])
        if incoming.shape[0] == rows and incoming.shape[0] > merged.shape[0]:
            self.select_moe_model_config_idx = expert_idx
        return _pad_rows_to(merged, rows), _pad_rows_to(incoming, rows)

    def _slerp_t(self) -> float:
        if "slerp_t" in self.config and self.config["slerp_t"] is not None:
            return float(self.config["slerp_t"])
        if self._has_explicit_weights:
            w0, w1 = self._expert_weights[0], self._expert_weights[1]
            return w1 / (w0 + w1)
        return 0.5

    def _multi_slerp_weights(self, holders: Sequence[int]) -> List[float]:
        if self._has_explicit_weights:
            return [self._expert_weights[i] for i in holders]
        if len(holders) == 2 and "slerp_t" in self.config and self.config["slerp_t"] is not None:
            t = float(self.config["slerp_t"])
            return [1.0 - t, t]
        return [self._expert_weights[i] for i in holders]

    def _prepare_vocab_alignment(
        self,
        vocab_sizes: Optional[Sequence[Optional[int]]] = None,
    ) -> None:
        """
        Loads each expert's tokenizer when `align_vocabularies=True` and builds a
        token-string-indexed remapping table `ref_id -> exp_id` (or `-1` if unmatched)
        for every expert so embedding and lm_head rows are never scrambled across
        misaligned token IDs.
        """
        self._vocab_alignments = {}
        self._base_vocab_alignment = None
        self._vocab_align_ref_rows = None
        if not self.config.get("align_vocabularies", False) or self.config["moe_method"] == "bts":
            return

        experts_cfg = self.config["experts"]
        if vocab_sizes is not None:
            resolved_vocab_sizes = list(vocab_sizes)
        else:
            resolved_vocab_sizes = []
            for entry in experts_cfg:
                cfg = AutoConfig.from_pretrained(entry["model_id"], trust_remote_code=True)
                resolved_vocab_sizes.append(get_text_vocab_size(cfg))

        ref_idx = self._base_expert_idx if self.config["shared_weights"] == "base" else 0
        ref_v = resolved_vocab_sizes[ref_idx] or 0
        for idx, v in enumerate(resolved_vocab_sizes):
            if v is not None and v > ref_v:
                ref_idx = idx
                ref_v = v
        self.select_moe_model_config_idx = ref_idx
        self._vocab_align_ref_idx = ref_idx

        vocab_cache: Dict[str, Dict[str, int]] = {}
        vocabs: List[Dict[str, int]] = []
        for entry in experts_cfg:
            model_id = entry["model_id"]
            if model_id not in vocab_cache:
                tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
                vocab_cache[model_id] = tok.get_vocab()
            vocabs.append(vocab_cache[model_id])

        ref_vocab = vocabs[ref_idx]
        ref_rows = resolved_vocab_sizes[ref_idx] or (
            max(ref_vocab.values()) + 1 if ref_vocab else 0
        )
        self._vocab_align_ref_rows = ref_rows

        for idx, exp_vocab in enumerate(vocabs):
            self._vocab_alignments[idx] = _build_vocab_alignment_map(
                ref_vocab=ref_vocab,
                exp_vocab=exp_vocab,
                ref_num_rows=ref_rows,
                exp_num_rows=resolved_vocab_sizes[idx],
                is_ref_expert=(idx == ref_idx),
            )

        if (
            self._base_model_id is not None
            and self.config["shared_weights"] in ("task_arithmetic", "ties", "dare_ties", "della")
        ):
            try:
                if self._base_model_id not in vocab_cache:
                    base_tok = AutoTokenizer.from_pretrained(
                        self._base_model_id, trust_remote_code=True
                    )
                    vocab_cache[self._base_model_id] = base_tok.get_vocab()
                base_cfg = AutoConfig.from_pretrained(
                    self._base_model_id, trust_remote_code=True
                )
                self._base_vocab_alignment = _build_vocab_alignment_map(
                    ref_vocab=ref_vocab,
                    exp_vocab=vocab_cache[self._base_model_id],
                    ref_num_rows=ref_rows,
                    exp_num_rows=get_text_vocab_size(base_cfg),
                    is_ref_expert=False,
                )
            except Exception:
                self._base_vocab_alignment = None

    def _delta_weights(self, holders: Sequence[int], has_base_model: bool) -> List[Tuple[int, float]]:
        contributor_ids = (
            list(holders) if has_base_model else [i for i in holders if i != self._base_expert_idx]
        )
        if not contributor_ids:
            return []
        if self._has_explicit_weights:
            return [(i, self._expert_weights[i]) for i in contributor_ids]
        strategy = self.config["shared_weights"]
        if strategy == "task_arithmetic":
            w = 1.0 / len(contributor_ids)
            return [(i, w) for i in contributor_ids]
        return [(i, 1.0) for i in contributor_ids]

    def _merge_scale(self) -> float:
        if self.config.get("ties_scale") is not None:
            return float(self.config["ties_scale"])
        if self.config.get("merge_scale") is not None:
            return float(self.config["merge_scale"])
        return 1.0

    def _accumulate_fp32_average(
        self,
        key: str,
        orig_name: str,
        tensor: torch.Tensor,
        expert_idx: int,
        weight: float,
    ) -> None:
        """Accumulates a floating-point tensor into float32 average buffers (non-streaming)."""
        t_f = tensor.detach().cpu().float()
        if (
            bool(self._vocab_alignments)
            and key == orig_name
            and expert_idx in self._vocab_alignments
            and self._is_vocab_tensor(orig_name, tuple(tensor.shape), expert_idx)
        ):
            mapping = self._vocab_alignments[expert_idx]
            ref_rows = int(mapping.shape[0])
            target_shape = (ref_rows, *t_f.shape[1:])
            if key not in self._avg_accum:
                acc = torch.zeros(target_shape, dtype=torch.float32)
                w_shape = (ref_rows,) + (1,) * (t_f.ndim - 1)
                wsum = torch.zeros(w_shape, dtype=torch.float32)
                self._avg_accum[key] = acc
                self._avg_weight_sum[key] = wsum
                self._shared_ref_shapes[key] = target_shape
                self._shared_ref_expert[key] = self._vocab_align_ref_idx
            else:
                acc = self._avg_accum[key]
                wsum = self._avg_weight_sum[key]
                if t_f.shape[1:] != acc.shape[1:]:
                    raise ValueError(
                        f"Cannot merge '{orig_name}': expert {expert_idx} has shape "
                        f"{tuple(t_f.shape)} while reference has {tuple(acc.shape)}."
                    )
            valid = (mapping >= 0) & (mapping < t_f.shape[0])
            if valid.any():
                ref_ids = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                exp_ids = mapping[ref_ids]
                acc.index_add_(0, ref_ids, t_f.index_select(0, exp_ids), alpha=weight)
                wsum[ref_ids] += weight
            return

        if key not in self._avg_accum:
            self._avg_accum[key] = t_f * weight
            self._avg_weight_sum[key] = float(weight)
            self._shared_ref_shapes[key] = tuple(tensor.shape)
            self._shared_ref_expert[key] = expert_idx
            return

        acc = self._avg_accum[key]
        if tuple(t_f.shape) != tuple(acc.shape):
            ref_idx = self._shared_ref_expert[key]
            new_shape = self._validate_shared_shape(
                orig_name,
                tuple(acc.shape),
                ref_idx,
                tuple(t_f.shape),
                expert_idx,
            )
            if new_shape != tuple(acc.shape):
                self._shared_ref_expert[key] = expert_idx
            max_rows = max(acc.shape[0], t_f.shape[0])
            wsum = self._avg_weight_sum[key]
            w_shape = (max_rows,) + (1,) * (acc.ndim - 1)
            if isinstance(wsum, float):
                w_tensor = torch.zeros(w_shape, dtype=torch.float32)
                w_tensor[: acc.shape[0]] = wsum
                wsum = w_tensor
            elif wsum.shape[0] < max_rows:
                wsum = _pad_rows_to(wsum, max_rows)
            if acc.shape[0] < max_rows:
                acc = _pad_rows_to(acc, max_rows)
            acc[: t_f.shape[0]].add_(t_f, alpha=weight)
            wsum[: t_f.shape[0]].add_(weight)
            self._avg_accum[key] = acc
            self._avg_weight_sum[key] = wsum
            self._shared_ref_shapes[key] = tuple(acc.shape)
            return

        acc.add_(t_f, alpha=weight)
        wsum = self._avg_weight_sum[key]
        if isinstance(wsum, float):
            self._avg_weight_sum[key] = wsum + weight
        else:
            wsum[: t_f.shape[0]].add_(weight)

    def _add_to_average(
        self,
        name: str,
        tensor: torch.Tensor,
        expert_idx: int,
        n_experts: int,
    ) -> None:
        """
        Adds the current expert's contribution to a shared (non-routed) parameter
        according to `self.config["shared_weights"]` (non-streaming mode).
        """
        if not tensor.is_floating_point():
            # Integer buffers are copied from the base/first expert
            if expert_idx == (
                self._base_expert_idx if self.config["shared_weights"] == "base" else 0
            ) or name not in self.state_dict:
                self.state_dict[name] = tensor.to(self.device)
            return

        strategy = self.config["shared_weights"]
        if strategy == "average":
            self._accumulate_fp32_average(
                name, name, tensor, expert_idx, self._expert_weights[expert_idx]
            )
            return

        # Validate shape across experts for all non-average strategies too
        shape = tuple(tensor.shape)
        if name in self._shared_ref_shapes:
            ref_shape = self._shared_ref_shapes[name]
            ref_idx = self._shared_ref_expert[name]
            new_shape = self._validate_shared_shape(name, ref_shape, ref_idx, shape, expert_idx)
            if new_shape != ref_shape:
                self._shared_ref_shapes[name] = new_shape
                self._shared_ref_expert[name] = expert_idx
        else:
            self._shared_ref_shapes[name] = shape
            self._shared_ref_expert[name] = expert_idx

        if strategy == "base":
            if expert_idx == self._base_expert_idx:
                tied_keys = set(self._tied_weights_keys)
                t = tensor.clone() if name in tied_keys else tensor
                self.state_dict[name] = t.to(self.device)
            return

        # slerp / task_arithmetic / ties: collect CPU tensors to finalize identically to streaming
        self._shared_inputs.setdefault(name, {})[expert_idx] = tensor.detach().cpu()

    def _finalize_shared_weights(
        self, base_weights: Optional[Dict[str, torch.Tensor]] = None
    ) -> None:
        """Finalizes fp32-accumulated shared weights and strategy merges into `self.state_dict`."""
        # Finalize any fp32 averages (shared weights in "average" mode + traditional shared_expert="average")
        for key, acc in self._avg_accum.items():
            wsum = self._avg_weight_sum[key]
            if isinstance(wsum, float):
                out = (acc / wsum if wsum > 0 else acc).to(self.torch_dtype)
            else:
                out = torch.where(
                    wsum > 0, acc / wsum.clamp(min=1e-12), torch.zeros_like(acc)
                ).to(self.torch_dtype)
            self.state_dict[key] = out.to(self.device)
        self._avg_accum.clear()
        self._avg_weight_sum.clear()

        strategy = self.config["shared_weights"]
        if strategy == "base":
            # Ensure base vocab tensors are padded if a later expert had a larger vocabulary
            for name, target_shape in self._shared_ref_shapes.items():
                if name in self.state_dict and tuple(self.state_dict[name].shape) != target_shape:
                    self.state_dict[name] = _pad_rows_to(
                        self.state_dict[name], target_shape[0]
                    ).to(self.device)
            return

        if strategy == "slerp":
            t_val = self._slerp_t()
            for name, per_expert in self._shared_inputs.items():
                target_shape = self._shared_ref_shapes[name]
                t0, t1 = per_expert[0], per_expert[1]
                if bool(self._vocab_alignments) and self._is_vocab_tensor(
                    name, target_shape, self._shared_ref_expert[name]
                ):
                    ref_t = per_expert[self._vocab_align_ref_idx]
                    t0 = _align_vocab_tensor(t0, self._vocab_alignments[0], fallback=ref_t)
                    t1 = _align_vocab_tensor(t1, self._vocab_alignments[1], fallback=ref_t)
                out = _merge_slerp_fp32(
                    t0, t1, t_val, target_shape, self.torch_dtype
                )
                self.state_dict[name] = out.to(self.device)
        elif strategy == "multi_slerp":
            for name, per_expert in self._shared_inputs.items():
                target_shape = self._shared_ref_shapes[name]
                holders = sorted(per_expert)
                weights = self._multi_slerp_weights(holders)
                tensors = [per_expert[i] for i in holders]
                if bool(self._vocab_alignments) and self._is_vocab_tensor(
                    name, target_shape, self._shared_ref_expert[name]
                ):
                    ref_t = per_expert[self._vocab_align_ref_idx]
                    tensors = [
                        _align_vocab_tensor(t, self._vocab_alignments[i], fallback=ref_t)
                        for i, t in zip(holders, tensors)
                    ]
                out = _merge_multi_slerp_fp32(tensors, weights, target_shape, self.torch_dtype)
                self.state_dict[name] = out.to(self.device)
        elif strategy == "activation":
            eps = float(self.config.get("activation_eps", 1e-6))
            for name, per_expert in self._shared_inputs.items():
                target_shape = self._shared_ref_shapes[name]
                holders = sorted(per_expert)
                tensors = [per_expert[i] for i in holders]
                if bool(self._vocab_alignments) and self._is_vocab_tensor(
                    name, target_shape, self._shared_ref_expert[name]
                ):
                    ref_t = per_expert[self._vocab_align_ref_idx]
                    tensors = [
                        _align_vocab_tensor(t, self._vocab_alignments[i], fallback=ref_t)
                        for i, t in zip(holders, tensors)
                    ]
                weights = [self._expert_weights[i] for i in holders]
                energies = [
                    self._activation_energies[i].get(name)
                    if i < len(self._activation_energies)
                    else None
                    for i in holders
                ]
                out = merge_activation_weighted(tensors, energies, weights, eps=eps).to(
                    self.torch_dtype
                )
                self.state_dict[name] = out.to(self.device)
        elif strategy in ("task_arithmetic", "ties", "dare_ties", "della"):
            has_base_model = base_weights is not None
            scale = self._merge_scale()
            density = float(self.config.get("ties_density", 0.5))
            drop_rate = float(self.config.get("dare_drop_rate", 0.3))
            della_density = float(self.config.get("della_density", 0.5))
            della_epsilon = float(self.config.get("della_epsilon", 0.15))
            merge_seed = int(self.config.get("merge_seed", 42))
            for name, per_expert in self._shared_inputs.items():
                target_shape = self._shared_ref_shapes[name]
                holders = sorted(per_expert)
                is_aligned_vocab = bool(self._vocab_alignments) and self._is_vocab_tensor(
                    name, target_shape, self._shared_ref_expert[name]
                )
                base_t = base_weights[name] if has_base_model else per_expert[self._base_expert_idx]
                if is_aligned_vocab:
                    ref_t = per_expert[self._vocab_align_ref_idx]
                    if has_base_model:
                        if self._base_vocab_alignment is not None:
                            base_t = _align_vocab_tensor(
                                base_t, self._base_vocab_alignment, fallback=ref_t
                            )
                    else:
                        base_t = _align_vocab_tensor(
                            base_t, self._vocab_alignments[self._base_expert_idx], fallback=ref_t
                        )
                elif base_t.shape[0] > target_shape[0]:
                    target_shape = tuple(base_t.shape)
                delta_spec = self._delta_weights(holders, has_base_model)

                def _load_exp(exp_i: int, _pe=per_expert, _base=base_t, _align=is_aligned_vocab):
                    t = _pe[exp_i]
                    if _align:
                        return _align_vocab_tensor(t, self._vocab_alignments[exp_i], fallback=_base)
                    return t

                if strategy == "task_arithmetic":
                    contrib = [(partial(_load_exp, i), w) for i, w in delta_spec]
                    out = _merge_task_arithmetic_fp32(
                        base_t, contrib, scale, target_shape, self.torch_dtype
                    )
                elif strategy == "ties":
                    contrib = [(partial(_load_exp, i), w) for i, w in delta_spec]
                    out = _merge_ties_fp32(
                        base_t, contrib, density, scale, target_shape, self.torch_dtype
                    )
                elif strategy == "dare_ties":
                    contrib_dare = [(partial(_load_exp, i), w, i) for i, w in delta_spec]
                    out = _merge_dare_ties_fp32(
                        base_t,
                        contrib_dare,
                        drop_rate,
                        density,
                        scale,
                        merge_seed,
                        name,
                        target_shape,
                        self.torch_dtype,
                    )
                else:
                    contrib_della = [(partial(_load_exp, i), w, i) for i, w in delta_spec]
                    out = _merge_della_fp32(
                        base_t,
                        contrib_della,
                        della_density,
                        della_epsilon,
                        scale,
                        merge_seed,
                        name,
                        target_shape,
                        self.torch_dtype,
                    )
                self.state_dict[name] = out.to(self.device)
        self._shared_inputs.clear()

    def _expert_intermediate_sizes(self) -> Optional[List[int]]:
        """
        Returns the list of per-expert integer `intermediate_size` values when every
        loaded expert defines one on its text config, or None otherwise.
        """
        if not self.model_configs:
            return None
        sizes: List[int] = []
        for cfg in self.model_configs:
            size = get_text_intermediate_size(cfg)
            if size is None:
                return None
            sizes.append(size)
        return sizes

    def _has_heterogeneous_intermediate_sizes(self) -> bool:
        sizes = self._expert_intermediate_sizes()
        return sizes is not None and len(set(sizes)) > 1

    def _validate_heterogeneous_shared_expert(self) -> None:
        if (
            self.config.get("moe_method") == "traditional"
            and self._shared_expert_spec == "average"
            and self._has_heterogeneous_intermediate_sizes()
        ):
            sizes = self._expert_intermediate_sizes()
            raise ValueError(
                "shared_expert='average' is not supported when traditional MoE experts "
                f"have heterogeneous intermediate_size values ({sizes}); specify an expert "
                "index or expert name for shared_expert instead."
            )

    def _validate_routed_shape(
        self,
        name: str,
        shape: Tuple[int, ...],
        ref_shape: Tuple[int, ...],
        expert_idx: int,
        ref_expert_idx: int,
    ) -> None:
        if self.config.get("moe_method") != "traditional":
            if shape != ref_shape:
                raise ValueError(
                    f"Cannot route '{name}': expert {expert_idx} has shape {shape} "
                    f"while expert {ref_expert_idx} has {ref_shape}."
                )
            return
        parsed = self._parse_layer_param(name)
        rel_path = parsed[1] if parsed is not None else name
        expert_cfg = self.model_configs[expert_idx] if expert_idx < len(self.model_configs) else None
        ref_cfg = (
            self.model_configs[ref_expert_idx]
            if ref_expert_idx < len(self.model_configs)
            else None
        )
        validate_traditional_mlp_tensor_shape(
            name=name,
            rel_path=rel_path,
            shape=shape,
            ref_shape=ref_shape,
            expert_idx=expert_idx,
            ref_expert_idx=ref_expert_idx,
            expert_intermediate_size=get_text_intermediate_size(expert_cfg),
            ref_intermediate_size=get_text_intermediate_size(ref_cfg),
            expert_hidden_size=get_text_hidden_size(expert_cfg),
            ref_hidden_size=get_text_hidden_size(ref_cfg),
        )

    def _add_btx_expert(
        self,
        weights: Dict[str, torch.Tensor],
        expert_idx: int,
        n_experts: int,
        router_layers: Sequence[str],
    ) -> Tuple[int, int]:
        """
        BTX / traditional: the routed layers are kept per expert,
        all the other parameters are merged across the experts.

        Returns
        -------
        The number of routed and averaged tensors.
        """
        self._validate_heterogeneous_shared_expert()
        moe_method = self.config["moe_method"]
        n_routed, n_averaged = 0, 0
        for name, tensor in tqdm(weights.items()):
            if self._is_routed(name, router_layers):
                shape = tuple(tensor.shape)
                if name in self._routed_shapes:
                    self._validate_routed_shape(
                        name, shape, self._routed_shapes[name], expert_idx, 0
                    )
                else:
                    self._routed_shapes[name] = shape
                    self._validate_routed_shape(name, shape, shape, expert_idx, expert_idx)
                key = self._expert_key(name, expert_idx)
                if key in self.state_dict:
                    raise ValueError(f"Duplicated expert parameter '{key}'.")
                self.state_dict[key] = tensor.to(self.device)

                if moe_method == "traditional" and self._shared_expert_spec is not None:
                    shared_key = self._shared_expert_key(name)
                    if self._shared_expert_spec == "average":
                        if tensor.is_floating_point():
                            self._accumulate_fp32_average(
                                shared_key, name, tensor, expert_idx, self._expert_weights[expert_idx]
                            )
                        else:
                            self.state_dict.setdefault(shared_key, tensor.clone().to(self.device))
                    elif expert_idx == self._shared_expert_spec:
                        # Clone so shared_expert doesn't alias expert_i storage in save_torch_state_dict
                        self.state_dict[shared_key] = tensor.clone().to(self.device)
                n_routed += 1
            else:
                self._add_to_average(name, tensor, expert_idx, n_experts)
                n_averaged += 1
        return n_routed, n_averaged

    def _add_bts_expert(self, weights: Dict[str, torch.Tensor], expert_idx: int) -> None:
        """
        BTS: every expert is kept intact. The first expert is the hub (shared backbone),
        the other experts only contribute their transformer blocks and embeddings.
        """
        tied_keys = set(self._tied_weights_keys)
        decoder_prefix, layers_prefix, embed_prefix = self._bts_prefixes()
        n_layer_weights = 0
        for name, tensor in tqdm(weights.items()):
            shape = tuple(tensor.shape)
            if expert_idx == 0:
                self._bts_ref_shapes[name] = shape
                key = name
            else:
                if name in self._bts_ref_shapes and shape != self._bts_ref_shapes[name]:
                    raise ValueError(
                        f"BTS expert {expert_idx} parameter '{name}' has shape {shape}, "
                        f"expected {self._bts_ref_shapes[name]} (matching hub expert 0)."
                    )
                key = self._bts_key(
                    name,
                    expert_idx,
                    decoder_prefix=decoder_prefix,
                    layers_prefix=layers_prefix,
                    embed_prefix=embed_prefix,
                )
                if key is not None and name.startswith(f"{layers_prefix}."):
                    n_layer_weights += 1
            if key is not None:
                # Tied copies are stored as separate tensors, as in the streamed build
                tensor = tensor.clone() if key in tied_keys else tensor
                self.state_dict[key] = tensor.to(self.device)
        if expert_idx > 0 and n_layer_weights == 0:
            raise ValueError(
                f"BTS expert {expert_idx} contributed 0 layer weights "
                f"(expected decoder layer prefix '{layers_prefix}.')."
            )

    def _plan_average(
        self,
        name: str,
        experts: Sequence[ExpertCheckpoint],
        holders: Sequence[int],
        n_experts: int,
        output_key: Optional[str] = None,
        force_average: bool = False,
        base_ckpt: Optional[ExpertCheckpoint] = None,
    ):
        """
        Plans the merging of a shared parameter across experts according to
        `self.config["shared_weights"]` (or fp32 weighted average when `force_average=True`).
        The output shape is known upfront; values are computed tensor-by-tensor when written.
        """
        out_name = output_key or name
        strategy = "average" if force_average else self.config["shared_weights"]
        first_idx = self._base_expert_idx if strategy == "base" else holders[0]
        first = experts[first_idx]
        dtype = first.dtype(name)
        if not dtype.is_floating_point:
            # Integer buffers are copied from the base/first expert
            return (out_name, first.shape(name), dtype, partial(first.tensor, name))

        ref_idx = holders[0]
        shape = experts[ref_idx].shape(name)
        for expert_idx in holders[1:]:
            incoming = experts[expert_idx].shape(name)
            new_shape = self._validate_shared_shape(name, shape, ref_idx, incoming, expert_idx)
            if new_shape != shape:
                shape = new_shape
                ref_idx = expert_idx

        is_aligned_vocab = (
            bool(self._vocab_alignments)
            and not force_average
            and self._is_vocab_tensor(name, shape, ref_idx)
        )

        if base_ckpt is not None and name in base_ckpt:
            base_shape = base_ckpt.shape(name)
            if base_shape != shape:
                if base_shape[1:] != shape[1:] or not self._is_vocab_tensor(name, shape, ref_idx):
                    raise ValueError(
                        f"Cannot merge '{name}': base_model has shape {base_shape} "
                        f"while experts have {shape}."
                    )
                if base_shape[0] > shape[0] and not is_aligned_vocab:
                    shape = base_shape

        if strategy == "base":
            base_expert = experts[self._base_expert_idx]
            if base_expert.shape(name) == shape:
                return (out_name, shape, dtype, partial(base_expert.tensor, name))

            def compute_base_padded():
                return _pad_rows_to(base_expert.tensor(name), shape[0])

            return (out_name, shape, dtype, compute_base_padded)

        if strategy == "average":
            weights = [self._expert_weights[i] for i in holders]
            if is_aligned_vocab:
                maps = [self._vocab_alignments[i] for i in holders]

                def compute_aligned_avg():
                    items = [
                        (experts[i].tensor(name), w, m)
                        for i, w, m in zip(holders, weights, maps)
                    ]
                    return _merge_aligned_average_fp32(items, shape, self.torch_dtype)

                return (out_name, shape, dtype, compute_aligned_avg)

            def compute_avg():
                items = [(experts[i].tensor(name), w) for i, w in zip(holders, weights)]
                return _merge_average_fp32(items, shape, self.torch_dtype)

            return (out_name, shape, dtype, compute_avg)

        if strategy == "slerp":
            t_val = self._slerp_t()

            def compute_slerp():
                t0 = experts[holders[0]].tensor(name)
                t1 = experts[holders[1]].tensor(name)
                if is_aligned_vocab:
                    ref_t = experts[self._vocab_align_ref_idx].tensor(name)
                    t0 = _align_vocab_tensor(t0, self._vocab_alignments[holders[0]], fallback=ref_t)
                    t1 = _align_vocab_tensor(t1, self._vocab_alignments[holders[1]], fallback=ref_t)
                return _merge_slerp_fp32(
                    t0,
                    t1,
                    t_val,
                    shape,
                    self.torch_dtype,
                )

            return (out_name, shape, dtype, compute_slerp)

        if strategy == "multi_slerp":
            weights = self._multi_slerp_weights(holders)

            def compute_multi_slerp():
                tensors = [experts[i].tensor(name) for i in holders]
                if is_aligned_vocab:
                    ref_t = experts[self._vocab_align_ref_idx].tensor(name)
                    tensors = [
                        _align_vocab_tensor(t, self._vocab_alignments[i], fallback=ref_t)
                        for i, t in zip(holders, tensors)
                    ]
                return _merge_multi_slerp_fp32(tensors, weights, shape, self.torch_dtype)

            return (out_name, shape, dtype, compute_multi_slerp)

        if strategy == "activation":
            weights = [self._expert_weights[i] for i in holders]
            eps = float(self.config.get("activation_eps", 1e-6))
            energies = [
                self._activation_energies[i].get(name)
                if i < len(self._activation_energies)
                else None
                for i in holders
            ]

            def compute_activation():
                tensors = [experts[i].tensor(name) for i in holders]
                if is_aligned_vocab:
                    ref_t = experts[self._vocab_align_ref_idx].tensor(name)
                    tensors = [
                        _align_vocab_tensor(t, self._vocab_alignments[i], fallback=ref_t)
                        for i, t in zip(holders, tensors)
                    ]
                return merge_activation_weighted(tensors, energies, weights, eps=eps).to(
                    self.torch_dtype
                )

            return (out_name, shape, dtype, compute_activation)

        # task_arithmetic / ties / dare_ties / della
        has_base_model = base_ckpt is not None
        anchor_ckpt = base_ckpt if has_base_model else experts[self._base_expert_idx]
        contrib_spec = self._delta_weights(holders, has_base_model)
        scale = self._merge_scale()
        density = float(self.config.get("ties_density", 0.5))
        drop_rate = float(self.config.get("dare_drop_rate", 0.3))
        della_density = float(self.config.get("della_density", 0.5))
        della_epsilon = float(self.config.get("della_epsilon", 0.15))
        merge_seed = int(self.config.get("merge_seed", 42))

        def compute_delta():
            base_t = anchor_ckpt.tensor(name)
            if is_aligned_vocab:
                ref_t = experts[self._vocab_align_ref_idx].tensor(name)
                if has_base_model:
                    if self._base_vocab_alignment is not None:
                        base_t = _align_vocab_tensor(
                            base_t, self._base_vocab_alignment, fallback=ref_t
                        )
                else:
                    base_t = _align_vocab_tensor(
                        base_t, self._vocab_alignments[self._base_expert_idx], fallback=ref_t
                    )

            def _load_stream_exp(exp_i: int):
                t = experts[exp_i].tensor(name)
                if is_aligned_vocab:
                    return _align_vocab_tensor(t, self._vocab_alignments[exp_i], fallback=base_t)
                return t

            if strategy == "task_arithmetic":
                contributors = [(partial(_load_stream_exp, i), w) for i, w in contrib_spec]
                return _merge_task_arithmetic_fp32(base_t, contributors, scale, shape, self.torch_dtype)
            if strategy == "ties":
                contributors = [(partial(_load_stream_exp, i), w) for i, w in contrib_spec]
                return _merge_ties_fp32(base_t, contributors, density, scale, shape, self.torch_dtype)
            if strategy == "dare_ties":
                contributors_dare = [(partial(_load_stream_exp, i), w, i) for i, w in contrib_spec]
                return _merge_dare_ties_fp32(
                    base_t,
                    contributors_dare,
                    drop_rate,
                    density,
                    scale,
                    merge_seed,
                    name,
                    shape,
                    self.torch_dtype,
                )
            contributors_della = [(partial(_load_stream_exp, i), w, i) for i, w in contrib_spec]
            return _merge_della_fp32(
                base_t,
                contributors_della,
                della_density,
                della_epsilon,
                scale,
                merge_seed,
                name,
                shape,
                self.torch_dtype,
            )

        return (out_name, shape, dtype, compute_delta)

    def _shared_expert_gate_entries(self):
        """Returns zero-initialized `shared_expert_gate.weight` entries for traditional MoE."""
        if self.config["moe_method"] != "traditional" or self._shared_expert_spec is None:
            return []
        model_config = self.model_configs[self.select_moe_model_config_idx]
        model_config = model_config.get("text_config") or model_config
        hidden_size = model_config["hidden_size"]
        _, layers_prefix, _ = self._bts_prefixes()
        block_mlps = self._model_structure.get("block_mlps") or {}
        n_blocks = model_config.get("n_layer", model_config.get("num_hidden_layers"))
        blocks = (
            [b for b, has_mlp in sorted(block_mlps.items()) if has_mlp]
            if block_mlps
            else list(range(n_blocks))
        )
        shape = (1, hidden_size)
        zeros = lambda: torch.zeros(shape, dtype=self.torch_dtype)
        return [
            (f"{layers_prefix}.{block_id}.mlp.shared_expert_gate.weight", shape, self.torch_dtype, zeros)
            for block_id in blocks
        ]

    def _gate_targets(self) -> List[Tuple[str, int, int, str]]:
        """
        Lists every router gate `(gate_key, in_features, block_id, submodule_path)`
        for BTX and Traditional MoE checkpoints.
        """
        moe_method = self.config["moe_method"]
        if moe_method not in ("btx", "traditional"):
            return []
        model_config = self.model_configs[self.select_moe_model_config_idx]
        model_config = model_config.get("text_config") or model_config
        hidden_size = model_config["hidden_size"]
        n_blocks = model_config.get("n_layer", model_config.get("num_hidden_layers"))
        _, layers_prefix, _ = self._bts_prefixes()

        targets: List[Tuple[str, int, int, str]] = []
        if moe_method == "traditional":
            block_mlps = self._model_structure.get("block_mlps") or {}
            blocks = (
                [b for b, has_mlp in sorted(block_mlps.items()) if has_mlp]
                if block_mlps
                else list(range(n_blocks))
            )
            for block_id in blocks:
                targets.append(
                    (f"{layers_prefix}.{block_id}.mlp.gate.weight", hidden_size, block_id, "mlp")
                )
            return targets

        # BTX
        active_layers = self._router_layers()
        block_projs = self._model_structure.get("block_projections") or {}
        selected = self.config["router_layers_index"]
        blocks = (
            list(range(n_blocks))
            if not selected
            else sorted(i for i in set(selected) if i is not None and 0 <= i < n_blocks)
        )
        for block_id in blocks:
            projs = block_projs.get(block_id, {})
            for layer_name in active_layers:
                if layer_name in projs:
                    in_features, _ = projs[layer_name]
                    targets.append(
                        (
                            f"{layers_prefix}.{block_id}.{layer_name}.gate.weight",
                            in_features,
                            block_id,
                            layer_name,
                        )
                    )
        return targets

    def _embed_weight_key(self, available_keys: Sequence[str]) -> str:
        embed_prefix = self._model_structure.get("embed_prefix")
        if embed_prefix:
            candidate = f"{embed_prefix}.weight"
            if candidate in available_keys:
                return candidate
        for key in available_keys:
            if key.endswith("embed_tokens.weight"):
                return key
        raise ValueError("Cannot locate input embedding weight for router_init='cheap_embed'")

    def _compute_cheap_embed_prototype(
        self,
        experts: Optional[Sequence[ExpertCheckpoint]] = None,
    ) -> torch.Tensor:
        """
        Computes a `(num_experts, hidden_size)` L2-normalized semantic router prototype
        matrix using only the reference expert's `embed_tokens.weight` and tokenizer.
        """
        ref_idx = self.select_moe_model_config_idx
        ref_model_id = self.config["experts"][ref_idx]["model_id"]
        if experts is not None:
            ref_ckpt = experts[ref_idx]
            embed_key = self._embed_weight_key(ref_ckpt.names())
            embed_weight = ref_ckpt.tensor(embed_key).detach().cpu().float()
        elif ref_idx in self._ref_embed_weights:
            embed_weight = self._ref_embed_weights[ref_idx].float()
        else:
            embed_key = self._embed_weight_key(list(self.state_dict))
            embed_weight = self.state_dict[embed_key].detach().cpu().float()

        tokenizer = AutoTokenizer.from_pretrained(ref_model_id, trust_remote_code=True)
        neg_weight = float(self.config.get("negative_prompt_weight", 0.5))

        def mean_prompt_embed(prompts: Sequence[str]) -> torch.Tensor:
            vecs = []
            for prompt in prompts:
                ids = tokenizer.encode(prompt, add_special_tokens=False)
                if not ids:
                    ids = tokenizer.encode(prompt)
                if not ids:
                    raise ValueError(f"Prompt {prompt!r} tokenized to 0 tokens")
                vecs.append(embed_weight[ids].mean(dim=0))
            return torch.stack(vecs, dim=0).mean(dim=0)

        rows = []
        for entry in self.config["experts"]:
            pos_vec = mean_prompt_embed(entry["positive_prompts"])
            neg_prompts = entry.get("negative_prompts") or []
            if neg_prompts:
                neg_vec = mean_prompt_embed(neg_prompts)
                vec = F.normalize(pos_vec, dim=0) - neg_weight * F.normalize(neg_vec, dim=0)
            else:
                vec = pos_vec
            rows.append(F.normalize(vec, dim=0))
        return torch.stack(rows, dim=0).to(self.torch_dtype)

    def _compute_hidden_router_weights(
        self,
        targets: Sequence[Tuple[str, int, int, str]],
    ) -> Dict[str, torch.Tensor]:
        """
        Runs a single `torch.no_grad()` forward pass of the reference expert over each
        expert's prompts with forward pre-hooks on every routed module to build exact
        layer-wise semantic router weights.
        """
        ref_idx = self.select_moe_model_config_idx
        ref_entry = self.config["experts"][ref_idx]
        ref_model_id = ref_entry["model_id"]
        tokenizer = AutoTokenizer.from_pretrained(ref_model_id, trust_remote_code=True)
        ref_model = self._load_expert(
            ref_model_id, adapter_id=ref_entry.get("adapter_id")
        ).eval()
        neg_weight = float(self.config.get("negative_prompt_weight", 0.5))
        num_experts = len(self.config["experts"])

        _, layers = _find_decoder_and_layers(ref_model)
        if layers is None:
            raise ValueError(
                f"Cannot locate decoder layers on {type(ref_model).__name__} for router_init='hidden'"
            )
        captured: Dict[str, List[torch.Tensor]] = {gate_key: [] for gate_key, _, _, _ in targets}
        hooks = []
        try:
            for gate_key, _, block_id, sub_path in targets:
                module = layers[block_id].get_submodule(sub_path)

                def _hook(_mod, args, key=gate_key):
                    if args and isinstance(args[0], torch.Tensor):
                        inp = args[0].detach().float()
                        captured[key].append(inp.reshape(-1, inp.shape[-1]).mean(dim=0).cpu())

                hooks.append(module.register_forward_pre_hook(_hook))

            def collect_means(prompts: Sequence[str], model=ref_model) -> Dict[str, torch.Tensor]:
                for key in captured:
                    captured[key].clear()
                model_device = next(model.parameters()).device
                with torch.no_grad():
                    for prompt in prompts:
                        encoded = tokenizer(prompt, return_tensors="pt")
                        input_ids = encoded["input_ids"].to(model_device)
                        if input_ids.numel() == 0:
                            raise ValueError(f"Prompt {prompt!r} tokenized to 0 tokens")
                        attn_mask = encoded.get("attention_mask")
                        if attn_mask is not None:
                            attn_mask = attn_mask.to(model_device)
                        model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                return {
                    key: torch.stack(vals, dim=0).mean(dim=0)
                    for key, vals in captured.items()
                    if vals
                }

            per_gate_rows: Dict[str, List[Optional[torch.Tensor]]] = {
                gate_key: [None] * num_experts for gate_key, _, _, _ in targets
            }
            for expert_idx, entry in enumerate(self.config["experts"]):
                pos_means = collect_means(entry["positive_prompts"])
                neg_prompts = entry.get("negative_prompts") or []
                neg_means = collect_means(neg_prompts) if neg_prompts else {}
                for gate_key, _, _, _ in targets:
                    if gate_key not in pos_means:
                        continue
                    pos_vec = pos_means[gate_key]
                    if gate_key in neg_means:
                        vec = F.normalize(pos_vec, dim=0) - neg_weight * F.normalize(
                            neg_means[gate_key], dim=0
                        )
                    else:
                        vec = pos_vec
                    per_gate_rows[gate_key][expert_idx] = F.normalize(vec, dim=0)
        finally:
            for handle in hooks:
                handle.remove()
            del ref_model
            gc.collect()

        results: Dict[str, torch.Tensor] = {}
        for gate_key, _, _, _ in targets:
            rows = per_gate_rows[gate_key]
            if all(r is not None for r in rows):
                results[gate_key] = torch.stack(rows, dim=0).to(self.torch_dtype)
        return results

    def _router_entries(self, experts: Optional[Sequence[ExpertCheckpoint]] = None):
        """
        Plans initial `*.gate.weight` tensors for BTX and Traditional MoE builds.
        Returns an empty list when `router_init == "none"` (the default) to preserve
        existing checkpoint layout; otherwise emits deterministic router weights.
        """
        router_init = self.config.get("router_init", "none")
        if router_init == "none":
            return []

        targets = self._gate_targets()
        if not targets:
            return []

        num_experts = len(self.config["experts"])
        router_seed = int(self.config.get("router_seed", 42))
        model_config = self.model_configs[self.select_moe_model_config_idx]
        model_config = model_config.get("text_config") or model_config
        hidden_size = model_config["hidden_size"]
        init_std = float(model_config.get("initializer_range", 0.02))

        if router_init == "uniform":
            entries = []
            for gate_key, in_features, _, _ in targets:
                shape = (num_experts, in_features)
                entries.append(
                    (
                        gate_key,
                        shape,
                        self.torch_dtype,
                        lambda s=shape: torch.zeros(s, dtype=self.torch_dtype),
                    )
                )
            return entries

        if router_init == "random":
            entries = []
            for idx, (gate_key, in_features, _, _) in enumerate(targets):
                shape = (num_experts, in_features)
                entries.append(
                    (
                        gate_key,
                        shape,
                        self.torch_dtype,
                        partial(
                            _make_random_gate,
                            num_experts,
                            in_features,
                            init_std,
                            router_seed + idx,
                            self.torch_dtype,
                        ),
                    )
                )
            return entries

        if router_init == "cheap_embed":
            proto = self._compute_cheap_embed_prototype(experts=experts)
            entries = []
            for idx, (gate_key, in_features, _, _) in enumerate(targets):
                shape = (num_experts, in_features)
                if in_features == hidden_size:
                    entries.append(
                        (gate_key, shape, self.torch_dtype, lambda p=proto: p.clone())
                    )
                else:
                    entries.append(
                        (
                            gate_key,
                            shape,
                            self.torch_dtype,
                            partial(
                                _make_random_gate,
                                num_experts,
                                in_features,
                                init_std,
                                router_seed + idx,
                                self.torch_dtype,
                            ),
                        )
                    )
            return entries

        # router_init == "hidden"
        hidden_weights = self._compute_hidden_router_weights(targets)
        entries = []
        for idx, (gate_key, in_features, _, _) in enumerate(targets):
            shape = (num_experts, in_features)
            if gate_key in hidden_weights:
                w = hidden_weights[gate_key]
                entries.append((gate_key, shape, self.torch_dtype, lambda t=w: t))
            else:
                entries.append(
                    (
                        gate_key,
                        shape,
                        self.torch_dtype,
                        partial(
                            _make_random_gate,
                            num_experts,
                            in_features,
                            init_std,
                            router_seed + idx,
                            self.torch_dtype,
                        ),
                    )
                )
        return entries

    def _router_bias_entries(self):
        """
        Plans zero-initialized fp32 `*.e_score_correction_bias` buffers when
        DeepSeek-V3 auxiliary-loss-free load balancing (`router_bias_update_speed > 0`)
        or `use_router_bias` is configured.
        """
        speed = float(self.config.get("router_bias_update_speed") or 0.0)
        if speed <= 0.0 and not self.config.get("use_router_bias", False):
            return []
        targets = self._gate_targets()
        if not targets:
            return []
        num_experts = len(self.config["experts"])
        shape = (num_experts,)
        zeros = lambda: torch.zeros(shape, dtype=torch.float32)
        return [
            (
                gate_key[: -len("gate.weight")] + "e_score_correction_bias",
                shape,
                torch.float32,
                zeros,
            )
            for gate_key, _, _, _ in targets
        ]

    def _plan_btx(
        self,
        experts: Sequence[ExpertCheckpoint],
        router_layers: Sequence[str],
        base_ckpt: Optional[ExpertCheckpoint] = None,
    ):
        self._validate_heterogeneous_shared_expert()
        moe_method = self.config["moe_method"]
        plan, n_routed, n_averaged = [], 0, 0
        seen_keys = set()
        names = list(dict.fromkeys(name for ckpt in experts for name in ckpt.names()))
        for name in names:
            holders = [i for i, ckpt in enumerate(experts) if name in ckpt]
            if self._is_routed(name, router_layers):
                ref_idx = holders[0]
                ref_shape = experts[ref_idx].shape(name)
                for expert_idx in holders:
                    ckpt = experts[expert_idx]
                    shape = ckpt.shape(name)
                    self._validate_routed_shape(name, shape, ref_shape, expert_idx, ref_idx)
                    key = self._expert_key(name, expert_idx)
                    if key in seen_keys:
                        raise ValueError(f"Duplicated expert parameter '{key}'.")
                    seen_keys.add(key)
                    plan.append((key, shape, ckpt.dtype(name), partial(ckpt.tensor, name)))
                    n_routed += 1
                if moe_method == "traditional" and self._shared_expert_spec is not None:
                    shared_key = self._shared_expert_key(name)
                    if self._shared_expert_spec == "average":
                        plan.append(
                            self._plan_average(
                                name,
                                experts,
                                holders,
                                len(experts),
                                output_key=shared_key,
                                force_average=True,
                            )
                        )
                    else:
                        s_ckpt = experts[self._shared_expert_spec]
                        plan.append(
                            (
                                shared_key,
                                s_ckpt.shape(name),
                                s_ckpt.dtype(name),
                                partial(s_ckpt.tensor, name),
                            )
                        )
            else:
                plan.append(
                    self._plan_average(
                        name, experts, holders, len(experts), base_ckpt=base_ckpt
                    )
                )
                n_averaged += 1
        if n_routed == 0:
            if moe_method == "traditional":
                raise ValueError(
                    "Traditional MoE routed 0 parameters: this architecture has no '.mlp' "
                    "submodule on its decoder layers."
                )
            raise ValueError(
                f"None of the router layers {list(dict.fromkeys(self.config['router_layers']))} "
                "is in the selected blocks of the experts: check router_layers and router_layers_index"
            )
        print(f"routed tensors : {n_routed} | averaged tensors : {n_averaged}")
        plan.extend(self._shared_expert_gate_entries())
        plan.extend(self._router_entries(experts=experts))
        plan.extend(self._router_bias_entries())
        return plan

    def _stitch_entries(self):
        """
        This function plans the initial weights of the BTS stitch layers, saved with the
        checkpoint so that a freshly built model is deterministic: the projections from the
        experts to the hub start as identities and the gates at zero.
        Their positions follow the stitch layers created by the modeling file.
        """
        model_config = self.model_configs[self.select_moe_model_config_idx]
        model_config = model_config.get("text_config") or model_config
        hidden_size = model_config["hidden_size"]
        n_blocks = model_config.get("n_layer", model_config.get("num_hidden_layers"))
        n_streams = len(self.config["experts"])
        _, layers_prefix, _ = self._bts_prefixes()

        stitch_freq = self.config.get("stitch_freq", 5)
        raw_layers = self.config.get("stitch_layers_index")
        if raw_layers:
            stitch_layers = sorted(set(raw_layers))
        else:
            stitch_layers = [i for i in range(n_blocks) if i % stitch_freq == 0 and i != 0]
        invalid = [i for i in stitch_layers if not 0 <= i < n_blocks]
        if invalid:
            raise ValueError(
                f"stitch_layers_index {invalid} is out of range, the model has {n_blocks} blocks"
            )
        if n_blocks - 1 not in stitch_layers:
            stitch_layers.append(n_blocks - 1)

        shape = (hidden_size, hidden_size)
        identity = lambda: torch.eye(hidden_size, dtype=self.torch_dtype)
        zeros = lambda: torch.zeros(shape, dtype=self.torch_dtype)
        entries = []
        for block_id in stitch_layers:
            prefix = f"{layers_prefix}.{block_id}.stitches"
            for stream in range(n_streams - 1):
                entries.append((f"{prefix}.w_proj.{stream}.weight", shape, self.torch_dtype, identity))
            for stream in range(n_streams):
                entries.append((f"{prefix}.w_gate.{stream}.weight", shape, self.torch_dtype, zeros))
        return entries

    def _check_bts_vocabularies(self) -> None:
        """
        BTS keeps one embedding per expert, all fed with the same token ids: the experts
        must share one vocabulary.
        """
        sizes = {(c.get("text_config") or c).get("vocab_size") for c in self.model_configs}
        if len(sizes) > 1:
            raise ValueError(
                f"BTS needs experts with the same vocabulary, found vocabulary sizes {sorted(sizes)}"
            )

    def _plan_bts(self, experts: Sequence[ExpertCheckpoint]):
        plan = []
        decoder_prefix, layers_prefix, embed_prefix = self._bts_prefixes()
        hub = experts[0]
        for expert_idx, ckpt in enumerate(experts):
            n_layer_weights = 0
            for name in ckpt.names():
                if expert_idx == 0:
                    # Tied copies (e.g. lm_head) are stored too: some transformers versions
                    # do not tie them again when loading the merged model
                    key = name
                else:
                    if ckpt.shape(name) != hub.shape(name):
                        raise ValueError(
                            f"BTS expert {expert_idx} parameter '{name}' has shape {ckpt.shape(name)}, "
                            f"expected {hub.shape(name)} (matching hub expert 0)."
                        )
                    key = self._bts_key(
                        name,
                        expert_idx,
                        decoder_prefix=decoder_prefix,
                        layers_prefix=layers_prefix,
                        embed_prefix=embed_prefix,
                    )
                    if key is not None and name.startswith(f"{layers_prefix}."):
                        n_layer_weights += 1
                if key is not None:
                    plan.append(
                        (key, ckpt.shape(name), ckpt.dtype(name), partial(ckpt.tensor, name))
                    )
            if expert_idx > 0 and n_layer_weights == 0:
                raise ValueError(
                    f"BTS expert {expert_idx} contributed 0 layer weights "
                    f"(expected decoder layer prefix '{layers_prefix}.')."
                )
        return plan + self._stitch_entries()

    def _collect_all_activation_energies(self) -> None:
        """
        Collects diagonal input-activation energies one expert at a time (freeing each
        expert before loading the next so peak memory stays at one expert).
        """
        max_length = int(self.config.get("activation_max_length", 256))
        self._activation_energies = []
        for expert in self.config["experts"]:
            adapter_id = expert.get("adapter_id")
            if adapter_id:
                print(f"collecting activations : {expert['model_id']} + adapter {adapter_id}")
            else:
                print(f"collecting activations : {expert['model_id']}")
            energies = collect_activation_energies(
                expert["model_id"],
                self._calibration_prompts,
                adapter_id=adapter_id,
                max_length=max_length,
                device=self.device,
                torch_dtype=self.torch_dtype,
                model_cls=self.model_cls,
            )
            self._activation_energies.append(energies)

    def _compose_streaming(self, router_layers: Sequence[str]) -> None:
        """
        This function maps the experts lazily and plans the merged tensors.

        Raises
        ------
        NotStreamable
            When an expert cannot be read tensor by tensor.
        """
        experts: List[ExpertCheckpoint] = []
        base_ckpt: Optional[ExpertCheckpoint] = None
        try:
            for expert in self.config["experts"]:
                adapter_id = expert.get("adapter_id")
                if adapter_id:
                    print(f"mapping expert : {expert['model_id']} + adapter {adapter_id}")
                else:
                    print(f"mapping expert : {expert['model_id']}")
                ckpt = ExpertCheckpoint(
                    expert["model_id"],
                    self.model_cls,
                    self.torch_dtype,
                    adapter_id=adapter_id,
                    keep_multimodal=self._is_multimodal_preserved,
                )
                if ckpt.lora_unties_embeddings:
                    self._lora_untied_embeddings = True
                experts.append(ckpt)
                self._open_checkpoints.append(ckpt)

            if (
                self.config["moe_method"] != "bts"
                and self.config["shared_weights"] in ("task_arithmetic", "ties", "dare_ties", "della")
                and self._base_model_id is not None
            ):
                print(f"mapping base model : {self._base_model_id}")
                base_ckpt = ExpertCheckpoint(
                    self._base_model_id,
                    self.model_cls,
                    self.torch_dtype,
                    keep_multimodal=self._is_multimodal_preserved,
                )
                self._open_checkpoints.append(base_ckpt)

            for ckpt in experts:
                self._tied_weights_keys.extend(ckpt.tied_keys)
                self.model_configs.append(ckpt.config.to_dict())
                self.generation_configs.append(ckpt.generation_config)
                self.model_classes.append((ckpt.model_class_name, type(ckpt.config).__name__))

            self._model_structure = experts[0].structure
            self._check_same_architecture()
            self._check_transformers_classes()
            self._check_same_parameters([ckpt.names() for ckpt in experts])

            if base_ckpt is not None:
                if (base_ckpt.model_class_name, type(base_ckpt.config).__name__) != self.model_classes[0]:
                    raise ValueError(
                        f"base_model ({self._base_model_id}) has architecture "
                        f"{base_ckpt.model_class_name}, expected {self.model_classes[0][0]}"
                    )
                if set(base_ckpt.names()) != set(experts[0].names()):
                    raise ValueError(
                        f"base_model ({self._base_model_id}) does not have the same parameters as the experts."
                    )

            if self.config["moe_method"] == "bts":
                self._check_bts_vocabularies()
                self._plan = self._plan_bts(experts)
            else:
                self._validate_router_layers_against_structure(router_layers)
                if self.config.get("align_vocabularies", False):
                    self._prepare_vocab_alignment(
                        vocab_sizes=[get_text_vocab_size(c) for c in self.model_configs]
                    )
                if self.config["shared_weights"] == "activation":
                    self._collect_all_activation_energies()
                self._plan = self._plan_btx(experts, router_layers, base_ckpt=base_ckpt)
        except Exception:
            self._close_checkpoints()
            raise

    def _use_text_model_for_multimodal(self) -> None:
        """
        Handles multimodal checkpoints (e.g. Gemma3 checkpoints with a vision tower):
        - When `preserve_vision=False` (default): strips to the text-only causal LM class.
        - When `preserve_vision=True`: preserves the full multimodal outer model class
          (e.g. `Gemma3ForConditionalGeneration`) so vision tower, multimodal projector,
          and full multimodal config remain intact while the inner language decoder becomes MoE.
        """
        self._is_multimodal_preserved = False
        configs = [
            AutoConfig.from_pretrained(expert["model_id"], trust_remote_code=True)
            for expert in self.config["experts"]
        ]
        if all(config.get_text_config() is config for config in configs):
            return

        if self.preserve_vision:
            if self.config["moe_method"] == "bts":
                raise ValueError(
                    "preserve_vision=True is not supported with moe_method='bts'; "
                    "use 'traditional' or 'btx'."
                )
            cfg_types = {type(c) for c in configs}
            if len(cfg_types) > 1:
                raise ValueError(
                    "All experts must share the same multimodal model architecture when "
                    f"preserve_vision=True, found: {sorted(t.__name__ for t in cfg_types)}"
                )
            self._is_multimodal_preserved = True
            if self.model_cls is AutoModelForCausalLM:
                multimodal_cls = _resolve_multimodal_model_cls(configs[0])
                if multimodal_cls is not None:
                    print(
                        "Multimodal experts (preserve_vision=True): preserving full multimodal "
                        f"architecture with {multimodal_cls.__name__}."
                    )
                    self.model_cls = multimodal_cls
            return

        if self.model_cls is not AutoModelForCausalLM:
            return
        text_types = {type(config.get_text_config()) for config in configs}
        if len(text_types) > 1:
            raise ValueError(
                "The experts have different language model types: "
                f"{sorted(t.__name__ for t in text_types)}"
            )
        try:
            text_cls = MODEL_FOR_CAUSAL_LM_MAPPING[text_types.pop()]
        except KeyError:
            return
        print(
            f"Multimodal experts: merging their language model with {text_cls.__name__}, "
            "the vision tower is not kept."
        )
        self.model_cls = text_cls

    def _reset_compose_state(self) -> None:
        self._close_checkpoints()
        self.state_dict = {}
        self._plan = None
        self._tied_weights_keys = []
        self._lora_untied_embeddings = False
        self.model_configs = []
        self.generation_configs = []
        self.model_classes = []
        self._model_structure = {}
        self.select_moe_model_config_idx = (
            self._base_expert_idx if self.config["shared_weights"] == "base" else 0
        )
        self._matched_router_layers = set()
        self._activation_energies = []
        self._avg_accum = {}
        self._avg_weight_sum = {}
        self._shared_inputs = {}
        self._shared_ref_shapes = {}
        self._shared_ref_expert = {}
        self._routed_shapes = {}
        self._bts_ref_shapes = {}
        self._ref_embed_weights = {}
        self._vocab_alignments = {}
        self._base_vocab_alignment = None
        self._vocab_align_ref_idx = 0
        self._vocab_align_ref_rows = None

    def compose(self) -> None:
        """
        This function composes all the experts into a single unified checkpoint
        with or without a Mixture of Experts (MoE) conversion.
        """
        experts = self.config["experts"]
        moe_method = self.config["moe_method"]
        self._use_text_model_for_multimodal()
        router_layers = (
            ["mlp"] if moe_method == "traditional" else list(self.config["router_layers"])
        )
        print(f"MoE Layer Index : {self.config['router_layers_index'] or '[*]'}")

        if self.streaming:
            if self.device != "cpu" or self.device_map is not None:
                print("Streaming merges on CPU, the device and device_map arguments are ignored.")
            try:
                self._compose_streaming(router_layers)
                return
            except NotStreamable as reason:
                print(f"Streaming disabled ({reason}), loading the full experts.")
                self._reset_compose_state()

        base_weights: Optional[Dict[str, torch.Tensor]] = None
        base_class_info: Optional[Tuple[str, str]] = None
        if (
            moe_method != "bts"
            and self.config["shared_weights"] in ("task_arithmetic", "ties", "dare_ties", "della")
            and self._base_model_id is not None
        ):
            base_model = self._load_expert(self._base_model_id)
            base_class_info = (type(base_model).__name__, type(base_model.config).__name__)
            base_weights = {k: v.detach().cpu() for k, v in base_model.state_dict().items()}
            del base_model
            gc.collect()

        if moe_method != "bts" and self.config.get("align_vocabularies", False):
            self._prepare_vocab_alignment()

        names_per_expert = []
        for expert_idx, expert in enumerate(experts):
            adapter_id = expert.get("adapter_id")
            model = self._load_expert(expert["model_id"], adapter_id=adapter_id)
            if adapter_id:
                print(f"merging expert : {expert['model_id']} + adapter {adapter_id}")
            else:
                print(f"merging expert : {expert['model_id']}")
            self._record_metadata(model)
            if expert_idx == 0:
                self._model_structure = inspect_model_structure(model)
                self._check_transformers_classes()
                if moe_method != "bts":
                    self._validate_router_layers_against_structure(router_layers)
            self._check_same_architecture()

            weights = model.state_dict()
            names_per_expert.append(list(weights))
            self._check_same_parameters(names_per_expert)
            if expert_idx == 0 and base_weights is not None:
                if base_class_info != self.model_classes[0]:
                    raise ValueError(
                        f"base_model ({self._base_model_id}) has architecture "
                        f"{base_class_info[0]}, expected {self.model_classes[0][0]}"
                    )
                if set(base_weights) != set(weights):
                    raise ValueError(
                        f"base_model ({self._base_model_id}) does not have the same parameters as the experts."
                    )

            if self.config.get("router_init") == "cheap_embed" and moe_method != "bts":
                embed_key = self._embed_weight_key(list(weights))
                self._ref_embed_weights[expert_idx] = weights[embed_key].detach().cpu().clone()

            if moe_method != "bts" and self.config["shared_weights"] == "activation":
                tokenizer = AutoTokenizer.from_pretrained(
                    expert["model_id"], trust_remote_code=True
                )
                energies = collect_activation_energies_from_model(
                    model,
                    tokenizer,
                    self._calibration_prompts,
                    max_length=int(self.config.get("activation_max_length", 256)),
                )
                self._activation_energies.append(energies)
                del tokenizer

            if moe_method == "bts":
                self._check_bts_vocabularies()
                self._add_bts_expert(weights, expert_idx)
            else:
                n_routed, n_averaged = self._add_btx_expert(
                    weights, expert_idx, len(experts), router_layers
                )
                if n_routed == 0:
                    if moe_method == "traditional":
                        raise ValueError(
                            "Traditional MoE routed 0 parameters: this architecture has no '.mlp' "
                            "submodule on its decoder layers."
                        )
                    raise ValueError(
                        f"None of the router layers {list(dict.fromkeys(self.config['router_layers']))} "
                        "is in the selected blocks of the experts: check router_layers and router_layers_index"
                    )
                print(f"routed tensors : {n_routed} | averaged tensors : {n_averaged}")

            # Release the expert before loading the next one
            del model, weights
            gc.collect()

        if moe_method == "bts":
            for name, _, _, init in self._stitch_entries():
                self.state_dict[name] = init().to(self.device)
        else:
            self._finalize_shared_weights(base_weights=base_weights)
            for name, _, _, init in self._shared_expert_gate_entries():
                self.state_dict[name] = init().to(self.device)
            for name, _, _, init in self._router_entries(experts=None):
                self.state_dict[name] = init().to(self.device)
            for name, _, _, init in self._router_bias_entries():
                self.state_dict[name] = init().to(self.device)
            self._ref_embed_weights.clear()

    def _router_layers(self) -> List[str]:
        """
        This function returns the router layers of the merged model, without duplicates.
        For BTX, only the layers found in the experts are kept, since the number of
        routers sets the scale of the load balancing loss.
        """
        router_layers = list(dict.fromkeys(self.config["router_layers"]))
        if self.config.get("moe_method") != "btx":
            return router_layers
        missing = [layer for layer in router_layers if layer not in self._matched_router_layers]
        if len(missing) == len(router_layers):
            raise ValueError(
                f"None of the router layers {router_layers} is in the selected blocks of the "
                "experts: check router_layers and router_layers_index"
            )
        if missing:
            print(f"Router layers not found in the experts, ignored: {missing}")
        return [layer for layer in router_layers if layer in self._matched_router_layers]

    def _moe_config(self) -> Dict[str, Any]:
        """
        This function builds the configuration of the merged model from the
        configuration of the selected expert.

        Returns
        -------
        The new configuration as a dict.
        """
        config = copy.deepcopy(self.model_configs[self.select_moe_model_config_idx])
        # Strip transient/internal keys that cause save_pretrained roundtrip mismatches
        config.pop("_attn_implementation_autoset", None)
        config.pop("quantization_config", None)
        if isinstance(config.get("text_config"), dict):
            config["text_config"].pop("_attn_implementation_autoset", None)
            config["text_config"].pop("quantization_config", None)

        text_cfg = config.get("text_config") or config
        moe_method = self.config["moe_method"]
        n_blocks = text_cfg.get("n_layer", text_cfg.get("num_hidden_layers"))
        selected = self.config["router_layers_index"]
        if moe_method == "traditional" or not selected:
            router_layers_index = list(range(n_blocks))
        else:
            router_layers_index = sorted(
                i for i in set(selected) if i is not None and 0 <= i < n_blocks
            )

        # If experts disagree on tie_word_embeddings under shared merging, or LoRA unties lm_head
        if (
            (
                moe_method != "bts"
                and self.config["shared_weights"] != "base"
                and not self._all_tie_word_embeddings()
            )
            or self._lora_untied_embeddings
        ):
            config["tie_word_embeddings"] = False
            if isinstance(config.get("text_config"), dict):
                config["text_config"]["tie_word_embeddings"] = False

        auto_map = {
            "AutoConfig": f"configuration_{self.config['model_type']}.MixtureKitConfig",
            "AutoModelForCausalLM": f"modeling_{self.config['model_type']}.MixtureKitForCausalLM",
        }
        if self._is_multimodal_preserved:
            auto_map["AutoModelForImageTextToText"] = (
                f"modeling_{self.config['model_type']}.MixtureKitForCausalLM"
            )

        config.update(
            {
                "model_type": self.config["model_type"],
                "architectures": ["MixtureKitForCausalLM"],
                "auto_map": auto_map,
                "base_model_class": self.model_classes[self.select_moe_model_config_idx][0],
                "moe_method": moe_method,
                "num_experts": len(self.config["experts"]),
                # Shown by the routing visualizer
                "expert_names": [
                    expert.get("expert_name") or expert.get("adapter_id") or expert["model_id"]
                    for expert in self.config["experts"]
                ],
                "expert_model_ids": [expert["model_id"] for expert in self.config["experts"]],
                # Local directories are never listed as Hub models (model card)
                "expert_is_local": [
                    os.path.isdir(expert["model_id"]) for expert in self.config["experts"]
                ],
                "num_experts_per_tok": self.config["num_experts_per_tok"],
                "alpha": self.config.get("alpha", 0.0),
                "router_z_loss_coef": float(self.config.get("router_z_loss_coef", 0.0)),
                "router_layers": self._router_layers(),
                "router_layers_index": router_layers_index,
                "_name_or_path": "",
            }
        )
        if self._is_multimodal_preserved:
            config["preserve_vision"] = True
        adapter_ids = [expert.get("adapter_id") for expert in self.config["experts"]]
        if any(adapter_ids):
            config["expert_adapter_ids"] = adapter_ids
            config["expert_adapter_is_local"] = [
                bool(aid) and os.path.isdir(aid) for aid in adapter_ids
            ]
        if moe_method != "bts":
            config["shared_weights"] = self.config.get("shared_weights", "average")
            config["router_init"] = self.config.get("router_init", "none")
            config["routing_strategy"] = self.config.get("routing_strategy", "topk_softmax")
        if self.config.get("align_vocabularies", False):
            config["align_vocabularies"] = True
        router_bias_speed = float(self.config.get("router_bias_update_speed") or 0.0)
        if router_bias_speed > 0.0:
            config["router_bias_update_speed"] = router_bias_speed
            if moe_method != "bts":
                config["use_router_bias"] = True
        elif self.config.get("use_router_bias", False) and moe_method != "bts":
            config["use_router_bias"] = True
        router_top_p = self.config.get("router_top_p")
        if router_top_p is not None:
            config["router_top_p"] = float(router_top_p)
        expert_capacity_factor = self.config.get("expert_capacity_factor")
        if expert_capacity_factor is not None:
            config["expert_capacity_factor"] = float(expert_capacity_factor)
        if moe_method == "traditional" and self._shared_expert_spec is not None:
            config["has_shared_expert"] = True
        if moe_method == "traditional":
            sizes = self._expert_intermediate_sizes()
            if sizes is not None and len(set(sizes)) > 1:
                config["expert_intermediate_sizes"] = [int(s) for s in sizes]
                if isinstance(config.get("text_config"), dict):
                    config["text_config"]["intermediate_size"] = max(sizes)
                else:
                    config["intermediate_size"] = max(sizes)
                if self._shared_expert_spec is not None:
                    self._validate_heterogeneous_shared_expert()
                    config["shared_expert_intermediate_size"] = int(
                        sizes[self._shared_expert_spec]
                    )

        _add_legacy_rope_fields(config, self.model_classes[self.select_moe_model_config_idx][1])
        if moe_method == "bts":
            config["stitch_freq"] = self.config.get("stitch_freq", 5)
            if self.config.get("stitch_layers_index"):
                config["stitch_layers_index"] = list(self.config["stitch_layers_index"])
        return config

    def save_checkpoint(self, checkpoint_path: str) -> None:
        """
        This function saves the composed unified checkpoint as safe tensors in shards (chunks),
        with its configuration, tokenizer and modeling files.

        Parameters
        ----------
        checkpoint_path: str
            The path to save the composed unified checkpoint.
        """
        model_type = self.config["model_type"]
        _validate_model_type(model_type, check_collision=True)
        self._check_transformers_classes()
        config = self._moe_config()
        generation_config = self.generation_configs[self.select_moe_model_config_idx]
        model_class, config_class = self.model_classes[self.select_moe_model_config_idx]

        os.makedirs(checkpoint_path, exist_ok=True)

        ##### SafeTensors #####
        try:
            if self._plan is not None:
                write_safetensors(checkpoint_path, self._plan, self.max_shard_size)
            else:
                clean_safetensors_shards(checkpoint_path)
                discard = self._tied_weights_keys if self._all_tie_word_embeddings() else []
                save_torch_state_dict(
                    state_dict=self.state_dict,
                    save_directory=checkpoint_path,
                    max_shard_size=self.max_shard_size,
                    shared_tensors_to_discard=discard,
                )
        finally:
            self._close_checkpoints()
            self._plan = None

        ##### Tokenizer & optional multimodal processor files #####
        source_id = self.config["experts"][self.select_moe_model_config_idx]["model_id"]
        if self._is_multimodal_preserved:
            try:
                from transformers import AutoProcessor

                AutoProcessor.from_pretrained(source_id, trust_remote_code=True).save_pretrained(
                    checkpoint_path
                )
            except Exception:
                pass
        AutoTokenizer.from_pretrained(source_id, trust_remote_code=True).save_pretrained(
            checkpoint_path
        )
        _make_tokenizer_config_portable(checkpoint_path)

        ##### Modeling and configuration files #####
        write_modeling_files(checkpoint_path, model_type, model_class, config_class)
        with open(os.path.join(checkpoint_path, "config.json"), "w") as f:
            json.dump(config, f, indent=1)
        # Only the values that are set: transformers 5 lists every field, and its null
        # values are rejected by transformers 4
        generation_config = {k: v for k, v in generation_config.items() if v is not None}
        with open(os.path.join(checkpoint_path, "generation_config.json"), "w") as f:
            json.dump(generation_config, f, indent=1)
        print(f"checkpoint saved at {checkpoint_path}")


def write_modeling_files(
    checkpoint_path: str,
    model_type: str,
    model_class: str,
    config_class: str,
) -> None:
    """
    This function writes the modeling and configuration files of a merged model:
    small files subclassing the transformers classes of the experts, so the merged
    model follows the installed transformers version.

    Parameters
    ----------
    checkpoint_path: str
        The directory of the merged model.
    model_type: str
        The model type of the merged model.
    model_class: str
        The transformers causal LM class of the experts, e.g. "Qwen3ForCausalLM".
    config_class: str
        The transformers configuration class of the experts, e.g. "Qwen3Config".
    """
    _validate_model_type(model_type, check_collision=False)
    for name in (model_class, config_class):
        if not hasattr(transformers, name):
            raise ValueError(
                f"{name} is not a transformers class: experts with custom (remote) "
                "code are not supported."
            )

    configuration = CONFIGURATION_TEMPLATE.format(
        config_class_repr=repr(config_class),
        model_type_repr=repr(model_type),
    )
    with open(os.path.join(checkpoint_path, f"configuration_{model_type}.py"), "w") as f:
        f.write(configuration)

    template = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modeling_template.py")
    with open(template, "r", encoding="utf-8") as f:
        modeling = f.read()
    modeling = modeling.replace("__CONFIG_MODULE__", f"configuration_{model_type}")
    modeling = modeling.replace("__BASE_MODEL_CLASS__", model_class)
    with open(os.path.join(checkpoint_path, f"modeling_{model_type}.py"), "w") as f:
        f.write(modeling)


def _make_tokenizer_config_portable(checkpoint_path: str) -> None:
    """
    transformers 5 saves the extra special tokens as a list, which transformers 4 reads
    as a mapping: they are stored under `additional_special_tokens`, read by both.
    """
    path = os.path.join(checkpoint_path, "tokenizer_config.json")
    if not os.path.isfile(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        tokenizer_config = json.load(f)
    extra = tokenizer_config.get("extra_special_tokens")
    if not isinstance(extra, list):
        return
    tokenizer_config.pop("extra_special_tokens")
    if extra:
        additional = tokenizer_config.get("additional_special_tokens") or []
        tokenizer_config["additional_special_tokens"] = additional + [
            t for t in extra if t not in additional
        ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(tokenizer_config, f, indent=2, ensure_ascii=False)


def _legacy_rope_fields(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    transformers 5 stores the rotary embedding settings in `rope_parameters`, possibly per
    attention type (Gemma3). transformers 4 reads `rope_theta` / `rope_scaling` (and
    `rope_local_base_freq` for Gemma3) and would silently use its defaults: they are added
    so that a model built with transformers 5 loads the same with transformers 4.
    """
    rope = config.get("rope_parameters")
    if not isinstance(rope, dict):
        return {}
    legacy: Dict[str, Any] = {}
    per_attention = isinstance(rope.get("full_attention"), dict)
    full = rope["full_attention"] if per_attention else rope
    if "rope_theta" in full:
        legacy["rope_theta"] = full["rope_theta"]
    scaling = {k: v for k, v in full.items() if k != "rope_theta"}
    if scaling.get("rope_type", "default") != "default":
        legacy["rope_scaling"] = scaling
    if per_attention and isinstance(rope.get("sliding_attention"), dict):
        local = rope["sliding_attention"].get("rope_theta")
        if local is not None:
            legacy["rope_local_base_freq"] = local
    return {k: v for k, v in legacy.items() if k not in config}


def _add_legacy_rope_fields(config: Dict[str, Any], config_class: Optional[str] = None) -> None:
    """
    Adds the transformers 4 rotary fields (see _legacy_rope_fields) when the configuration
    class of the experts reads them back without changing the rotary settings. Families that
    only exist in transformers 5 (e.g. Gemma 4) would read them as an override.
    """
    legacy = _legacy_rope_fields(config)
    if not legacy:
        return
    cls = getattr(transformers, config_class, None) if config_class else None
    if cls is not None:
        try:
            before = cls.from_dict(dict(config)).to_dict().get("rope_parameters")
            after = cls.from_dict({**config, **legacy}).to_dict().get("rope_parameters")
        except Exception:
            return
        if before != after:
            return
    config.update(legacy)
    # Saved again by the configuration class when transformers 5 saves the model (training)
    config["mixturekit_legacy_rope"] = legacy


CONFIGURATION_TEMPLATE = '''"""
Configuration of a Mixture-of-Experts model built with MixtureKit: the configuration
of the experts with the Mixture-of-Experts fields (moe_method, num_experts, ...).
"""

import transformers


class MixtureKitConfig(getattr(transformers, {config_class_repr})):
    model_type = {model_type_repr}

    def to_dict(self):
        output = super().to_dict()
        # The rotary fields read by transformers 4, which transformers 5 does not save
        for key, value in (output.get("mixturekit_legacy_rope") or {{}}).items():
            output.setdefault(key, value)
        return output


# save_pretrained copies this file next to the weights
MixtureKitConfig.register_for_auto_class()
'''


def _resolve_build_dtype(dtype_value: Any) -> torch.dtype:
    if isinstance(dtype_value, torch.dtype):
        return dtype_value
    if isinstance(dtype_value, str) and dtype_value in _BUILD_DTYPE_MAP:
        return _BUILD_DTYPE_MAP[dtype_value]
    raise ValueError(
        f"Invalid dtype {dtype_value!r}: must be a torch.dtype or one of {', '.join(_BUILD_DTYPE_MAP)}"
    )


def build_moe(
    config: Dict[str, Any],
    torch_dtype: Optional[torch.dtype] = None,
    model_cls: Type[Any] = AutoModelForCausalLM,
    streaming: Optional[bool] = None,
    output_dir: Optional[str] = None,
    preserve_vision: Optional[bool] = None,
) -> str:
    """
    This function merges the experts into a Mixture-of-Experts model and writes it,
    with its modeling files, to a directory that transformers loads with
    `AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)`.

    Parameters
    ----------
    config: dict
        The merge: moe_method, model_type, experts and the other keys described in
        the Configuration page of the documentation. May also contain optional build
        keys (`dtype`, `output_dir`, `streaming`) which are honored when the
        corresponding function arguments are omitted, without mutating `config` or
        writing them into `mixturekit_config.json`.
    torch_dtype: torch.dtype, optional
        The datatype for loading and saving the weights (defaults to `config["dtype"]`
        or `torch.bfloat16`).
    model_cls: type, default=AutoModelForCausalLM
        The class used to load the experts, e.g. for models whose architecture is not mapped by the transformers auto classes.
    streaming: bool, optional
        Read the experts and write the merged checkpoint tensor by tensor,
        which keeps the memory usage low. Set to False to load full experts
        (defaults to `config["streaming"]` or `True`).
    output_dir: str, optional
        Where to write the merged model (defaults to `config["output_dir"]` or
        `models_merge/<model_type>`).
    preserve_vision: bool, optional
        When True on multimodal checkpoints (e.g. Gemma3ForConditionalGeneration),
        preserves the vision tower, multimodal projector, and full multimodal config.
        Defaults to `config.get("preserve_vision", False)`.

    Returns
    -------
    str
        The directory of the merged model.
    """
    if not isinstance(config, dict):
        raise ValueError("config must be a dict")

    # Never mutate caller's config dict
    working_config = copy.deepcopy(config)
    cfg_dtype = working_config.pop("dtype", None)
    cfg_output_dir = working_config.pop("output_dir", None)
    cfg_streaming = working_config.pop("streaming", None)
    if preserve_vision is not None:
        if not isinstance(preserve_vision, bool):
            raise ValueError(f"preserve_vision must be a bool, got {preserve_vision!r}")
        working_config["preserve_vision"] = preserve_vision

    resolved_dtype = (
        torch_dtype
        if torch_dtype is not None
        else (_resolve_build_dtype(cfg_dtype) if cfg_dtype is not None else torch.bfloat16)
    )
    if streaming is not None:
        resolved_streaming = streaming
    elif cfg_streaming is not None:
        if not isinstance(cfg_streaming, bool):
            raise ValueError(f"config['streaming'] must be a bool, got {cfg_streaming!r}")
        resolved_streaming = cfg_streaming
    else:
        resolved_streaming = True

    _validate_model_type(working_config.get("model_type"), check_collision=True)
    if output_dir is not None:
        resolved_output_dir = output_dir
    elif cfg_output_dir is not None:
        if not isinstance(cfg_output_dir, str) or not cfg_output_dir.strip():
            raise ValueError(f"config['output_dir'] must be a non-empty string, got {cfg_output_dir!r}")
        resolved_output_dir = cfg_output_dir
    else:
        resolved_output_dir = os.path.join("models_merge", working_config["model_type"])

    # Kept as given, excluding transient build-only keys (dtype, output_dir, streaming)
    build_config = json.loads(json.dumps(working_config, default=str))
    bias_speed = working_config.get("router_bias_update_speed")
    if isinstance(bias_speed, (int, float)) and not isinstance(bias_speed, bool) and bias_speed > 0:
        build_config["router_bias_update_speed"] = float(bias_speed)
    else:
        build_config.pop("router_bias_update_speed", None)
    top_p = working_config.get("router_top_p")
    if _is_number(top_p) and 0.0 < top_p <= 1.0:
        build_config["router_top_p"] = float(top_p)
    else:
        build_config.pop("router_top_p", None)
    cap_factor = working_config.get("expert_capacity_factor")
    if _is_number(cap_factor) and cap_factor > 0.0:
        build_config["expert_capacity_factor"] = float(cap_factor)
    else:
        build_config.pop("expert_capacity_factor", None)
    expertmerger = MoeExperts(
        working_config,
        torch_dtype=resolved_dtype,
        model_cls=model_cls,
        streaming=resolved_streaming,
    )
    expertmerger.compose()
    expertmerger.save_checkpoint(resolved_output_dir)
    # The configuration it was built from, to rebuild it or describe it (model card)
    with open(os.path.join(resolved_output_dir, "mixturekit_config.json"), "w") as f:
        json.dump(build_config, f, indent=2)
    return resolved_output_dir
