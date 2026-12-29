"""
Low-memory diagonal activation collector and RegMean-style activation-aware weight merging.

Collects per-input-channel activation energies `E[x^2]` for every `nn.Linear` module
of a single expert using forward pre-hooks (O(in_features) memory per linear layer)
and merges shared weights across experts weighted by per-channel activation energy.
"""

from __future__ import annotations

import gc
import math
from typing import Any, Dict, Optional, Sequence, Tuple, Type

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING

from ._lora import LoraAdapter
from ._streaming import _has_quantization_config, dtype_kwargs


def _apply_lora_inplace(model: nn.Module, lora: LoraAdapter) -> None:
    """Applies a PEFT LoRA adapter in-place to a loaded model, preserving tied-weight semantics."""
    text_config = (
        model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    )
    ties_embeddings = bool(getattr(text_config, "tie_word_embeddings", False))
    tied_keys = set(getattr(model, "_tied_weights_keys", None) or []) if ties_embeddings else set()

    state = model.state_dict()
    ptr_to_keys: Dict[int, list[str]] = {}
    for name, param in state.items():
        if param.numel() > 0:
            ptr_to_keys.setdefault(param.data_ptr(), []).append(name)

    updates: list[Tuple[str, torch.Tensor, bool]] = []
    handled_ptrs: set[int] = set()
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
                    updates.append((k, lora.apply_delta(k, state[k]), k != owner))

    with torch.no_grad():
        for name, updated, untie in updates:
            if untie:
                mod_path, _, param_name = name.rpartition(".")
                parent = model.get_submodule(mod_path) if mod_path else model
                if param_name in parent._parameters:
                    orig = parent._parameters[param_name]
                    parent._parameters[param_name] = nn.Parameter(
                        updated.clone(), requires_grad=orig.requires_grad
                    )
                elif param_name in parent._buffers:
                    parent._buffers[param_name] = updated.clone()
            else:
                state[name].copy_(updated)


def _validate_prompts(prompts: Sequence[str]) -> list[str]:
    if not isinstance(prompts, (list, tuple)) or len(prompts) == 0:
        raise ValueError("prompts must be a non-empty sequence of non-empty strings")
    cleaned: list[str] = []
    for p in prompts:
        if not isinstance(p, str) or not p.strip():
            raise ValueError(f"Each prompt must be a non-empty string, got {p!r}")
        cleaned.append(p)
    return cleaned


def collect_activation_energies_from_model(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    max_length: int = 256,
) -> Dict[str, torch.Tensor]:
    """
    Collects normalized diagonal input-activation energies `{param_name: tensor([in_features])}`
    for every `nn.Linear` module on an already-loaded model.
    """
    prompt_list = _validate_prompts(prompts)
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
        raise ValueError(f"max_length must be a positive integer, got {max_length!r}")

    was_training = model.training
    model.eval()

    energy_sums: Dict[str, torch.Tensor] = {}
    token_counts: Dict[str, int] = {}
    handles = []

    try:
        for mod_name, mod in model.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            param_name = f"{mod_name}.weight" if mod_name else "weight"
            in_features = int(mod.in_features)

            def _pre_hook(
                _module: nn.Module,
                args: Tuple[Any, ...],
                key: str = param_name,
                expected_in: int = in_features,
            ) -> None:
                if not args or not isinstance(args[0], torch.Tensor):
                    return
                x = args[0].detach()
                if x.numel() == 0 or x.shape[-1] != expected_in:
                    return
                x_flat = x.float().reshape(-1, expected_in)
                sq_sum = x_flat.square().sum(dim=0).cpu()
                if key in energy_sums:
                    energy_sums[key].add_(sq_sum)
                else:
                    energy_sums[key] = sq_sum
                token_counts[key] = token_counts.get(key, 0) + int(x_flat.shape[0])

            handles.append(mod.register_forward_pre_hook(_pre_hook))

        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            model_device = torch.device("cpu")

        with torch.no_grad():
            for prompt in prompt_list:
                encoded = tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                )
                input_ids = encoded["input_ids"]
                if input_ids.numel() == 0:
                    raise ValueError(f"Prompt {prompt!r} tokenized to 0 tokens")
                input_ids = input_ids.to(model_device)
                attn_mask = encoded.get("attention_mask")
                if attn_mask is not None:
                    attn_mask = attn_mask.to(model_device)
                kwargs: Dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
                if attn_mask is not None:
                    kwargs["attention_mask"] = attn_mask
                try:
                    model(**kwargs)
                except TypeError:
                    kwargs.pop("use_cache", None)
                    model(**kwargs)
    finally:
        for handle in handles:
            handle.remove()
        if was_training:
            model.train()

    energies: Dict[str, torch.Tensor] = {}
    for key, total_energy in energy_sums.items():
        count = token_counts.get(key, 0)
        if count > 0:
            energies[key] = (total_energy / float(count)).to(torch.float32)
    return energies


def _resolve_loader_class(model_id: str, model_cls: Optional[Type[Any]]) -> Type[Any]:
    if model_cls is not None:
        config_cls = getattr(model_cls, "config_class", None)
        pre_config = (
            AutoConfig.from_pretrained(model_id, trust_remote_code=True)
            if config_cls is None
            else config_cls.from_pretrained(model_id)
        )
        if _has_quantization_config(pre_config):
            raise ValueError(
                f"{model_id} is a quantized checkpoint (quantization_config is set): "
                "activation collection on quantized checkpoints is not supported."
            )
        return model_cls

    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if _has_quantization_config(config):
        raise ValueError(
            f"{model_id} is a quantized checkpoint (quantization_config is set): "
            "activation collection on quantized checkpoints is not supported."
        )
    if hasattr(config, "get_text_config") and config.get_text_config() is not config:
        text_cls = MODEL_FOR_CAUSAL_LM_MAPPING.get(type(config.get_text_config()))
        if text_cls is not None:
            return text_cls
    return AutoModelForCausalLM


def collect_activation_energies(
    model_id: str,
    prompts: Sequence[str],
    *,
    adapter_id: Optional[str] = None,
    max_length: int = 256,
    device: Optional[str] = None,
    torch_dtype: Optional[torch.dtype] = None,
    model_cls: Optional[Type[Any]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Loads a single expert (and optional PEFT LoRA adapter), collects diagonal input-activation
    energies `E[x^2]` for every `nn.Linear` module across `prompts`, and frees the model
    before returning `{param_name: tensor([in_features], dtype=float32)}`.
    """
    prompt_list = _validate_prompts(prompts)
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
        raise ValueError(f"max_length must be a positive integer, got {max_length!r}")

    loader_cls = _resolve_loader_class(model_id, model_cls)
    target_device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")

    model = None
    tokenizer = None
    lora: Optional[LoraAdapter] = LoraAdapter(adapter_id) if adapter_id is not None else None
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        load_kwargs: Dict[str, Any] = {"trust_remote_code": True}
        if torch_dtype is not None:
            load_kwargs.update(dtype_kwargs(torch_dtype))
        model = loader_cls.from_pretrained(model_id, **load_kwargs)
        model = model.to(target_device)
        if lora is not None:
            _apply_lora_inplace(model, lora)
        return collect_activation_energies_from_model(
            model, tokenizer, prompt_list, max_length=max_length
        )
    finally:
        if lora is not None:
            lora.close()
        del model, tokenizer
        gc.collect()
        if str(target_device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _weighted_average_fp32(
    tensors: Sequence[torch.Tensor],
    weights: Sequence[float],
) -> torch.Tensor:
    """Weighted average in float32, supporting extended dim-0 vocab rows."""
    first_shape = tuple(tensors[0].shape)
    same_shape = all(tuple(t.shape) == first_shape for t in tensors)
    if same_shape:
        acc = torch.zeros(first_shape, dtype=torch.float32)
        total_w = 0.0
        for tensor, weight in zip(tensors, weights):
            acc.add_(tensor.detach().cpu().float(), alpha=weight)
            total_w += weight
        if total_w > 0.0:
            acc.div_(total_w)
        return acc

    tail_shape = first_shape[1:]
    if not all(tuple(t.shape[1:]) == tail_shape for t in tensors):
        shapes = [tuple(t.shape) for t in tensors]
        raise ValueError(f"Cannot merge incompatible tensor shapes: {shapes}")
    max_rows = max(t.shape[0] for t in tensors)
    target_shape = (max_rows, *tail_shape)
    acc = torch.zeros(target_shape, dtype=torch.float32)
    w_shape = (max_rows,) + (1,) * (len(target_shape) - 1)
    row_weights = torch.zeros(w_shape, dtype=torch.float32)
    for tensor, weight in zip(tensors, weights):
        rows = tensor.shape[0]
        acc[:rows].add_(tensor.detach().cpu().float(), alpha=weight)
        row_weights[:rows].add_(weight)
    return torch.where(
        row_weights > 0, acc / row_weights.clamp(min=1e-12), torch.zeros_like(acc)
    )


def merge_activation_weighted(
    tensors: Sequence[torch.Tensor],
    energies: Sequence[Optional[torch.Tensor]],
    weights: Sequence[float],
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Merges tensors across experts using RegMean-style per-input-channel activation energy weighting.

    For 2D linear weights `(out_features, in_features)` when activation energies are present
    for all experts, computes per-input-column normalized weights:
        `w_i(c) = (base_weight_i * (energy_i[c] + eps)) / sum_j(base_weight_j * (energy_j[c] + eps))`
    in float32 and returns `sum_i W_i.float() * w_i[None, :]`.

    For non-2D tensors (norms, embeddings, biases) or layers without complete activation stats,
    falls back cleanly to weighted FP32 averaging.
    """
    if not tensors:
        raise ValueError("tensors must be non-empty")
    if not (len(tensors) == len(energies) == len(weights)):
        raise ValueError(
            f"tensors ({len(tensors)}), energies ({len(energies)}), and weights ({len(weights)}) "
            "must have the same length"
        )
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or eps <= 0.0
    ):
        raise ValueError(f"eps must be a positive finite number, got {eps!r}")

    norm_weights: list[float] = []
    for w in weights:
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0.0:
            raise ValueError(f"weights must be non-negative finite numbers, got {w!r}")
        norm_weights.append(float(w))
    if sum(norm_weights) <= 0.0:
        raise ValueError("weights must sum to a positive number")

    is_2d = all(t.ndim == 2 for t in tensors)
    if is_2d and all(e is not None for e in energies):
        in_features = tensors[0].shape[1]
        same_in = all(t.shape[1] == in_features for t in tensors)
        valid_energies = same_in and all(
            isinstance(e, torch.Tensor) and e.ndim == 1 and e.shape[0] == in_features
            for e in energies
        )
        if valid_energies:
            scores = [
                w * (e.detach().cpu().float().clamp(min=0.0) + float(eps))
                for w, e in zip(norm_weights, energies)
                if e is not None
            ]
            first_rows = tensors[0].shape[0]
            if all(t.shape[0] == first_rows for t in tensors):
                denom = torch.stack(scores, dim=0).sum(dim=0).clamp(min=1e-12)
                out = torch.zeros((first_rows, in_features), dtype=torch.float32)
                for tensor, score in zip(tensors, scores):
                    col_w = score / denom
                    out.add_(tensor.detach().cpu().float() * col_w.unsqueeze(0))
                return out

            max_rows = max(t.shape[0] for t in tensors)
            acc = torch.zeros((max_rows, in_features), dtype=torch.float32)
            denom = torch.zeros((max_rows, in_features), dtype=torch.float32)
            for tensor, score in zip(tensors, scores):
                rows = tensor.shape[0]
                acc[:rows].add_(tensor.detach().cpu().float() * score.unsqueeze(0))
                denom[:rows].add_(score.unsqueeze(0))
            return torch.where(
                denom > 0, acc / denom.clamp(min=1e-12), torch.zeros_like(acc)
            )

    return _weighted_average_fp32(tensors, norm_weights)
