"""
Quantization sensitivity & router protection auditor for MixtureKit MoE models.

Measures how much protecting MoE router gates in FP32 (``ffn_gate_inp=f32``) preserves
token routing stability and next-token output quality under symmetric INT2/INT3/INT4/INT8
or OCP Microscaling MXFP4 (E2M1 + block-32 E8M0) fake quantization::

    from MixtureKit.quant_audit import audit_quantization

    report = audit_quantization(
        "models_merge/my_moe",
        ["Write a Python function to reverse a linked list.", "Solve 2x + 5 = 17."],
        bits=4,
        group_size=64,
    )
    print(report["markdown"])
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .routing import RoutingTrace, load_model, trace_routing

_VALID_BITS = (2, 3, 4, 8)
_VALID_QUANT_FORMATS = ("int", "mxfp4")
_MXFP4_E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_MXFP4_MAX_VAL = 6.0
_SCALE_EPS = 1e-12
_LLAMA_QUANTIZE_FLAG = "llama-quantize --tensor-type ffn_gate_inp=f32"

__all__ = [
    "fake_quantize_tensor",
    "fake_quantize_mxfp4",
    "audit_quantization",
    "format_quant_audit_markdown",
]


def _validate_quant_params(bits: int, group_size: int) -> None:
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in _VALID_BITS:
        raise ValueError(f"bits must be one of {_VALID_BITS}, got {bits!r}")
    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError(f"group_size must be an integer, got {group_size!r}")


def _validate_quant_format(quant_format: str) -> str:
    if not isinstance(quant_format, str) or quant_format.strip().lower() not in _VALID_QUANT_FORMATS:
        raise ValueError(
            f"quant_format must be one of {_VALID_QUANT_FORMATS}, got {quant_format!r}"
        )
    return quant_format.strip().lower()


def _normalize_prompts(prompts: Union[str, Sequence[str]]) -> List[str]:
    if isinstance(prompts, str):
        prompt_list = [prompts]
    elif isinstance(prompts, Sequence):
        prompt_list = list(prompts)
    else:
        raise TypeError(
            f"prompts must be a string or a sequence of strings, got {type(prompts).__name__}"
        )
    if not prompt_list:
        raise ValueError("prompts must contain at least one non-empty prompt")
    cleaned: List[str] = []
    for idx, item in enumerate(prompt_list):
        if not isinstance(item, str):
            raise TypeError(
                f"prompts[{idx}] must be a string, got {type(item).__name__}"
            )
        if not item.strip():
            raise ValueError(f"prompts[{idx}] is empty or whitespace-only")
        cleaned.append(item)
    return cleaned


def _is_embedding_or_head(param_name: str) -> bool:
    parts = param_name.split(".")
    return "embed_tokens" in parts or "lm_head" in parts


def _is_router_gate(param_name: str) -> bool:
    return (
        param_name == "gate.weight"
        or param_name.endswith(".gate.weight")
        or param_name == "shared_expert_gate.weight"
        or param_name.endswith(".shared_expert_gate.weight")
        or param_name.startswith("stitches.")
        or ".stitches." in param_name
    )


def _classify_linear_weights(
    model: nn.Module,
) -> Tuple[List[Tuple[str, nn.Parameter]], List[Tuple[str, nn.Parameter]]]:
    """
    Separates ``nn.Linear`` weights into:
    - ``non_router``: all Linear weights excluding router gates and ``embed_tokens`` / ``lm_head``
    - ``router``: router gate Linear weights (``*.gate.weight``, ``*.shared_expert_gate.weight``,
      ``*.stitches.*``)
    """
    non_router: List[Tuple[str, nn.Parameter]] = []
    router: List[Tuple[str, nn.Parameter]] = []
    seen_param_ids: set[int] = set()

    for mod_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        weight = getattr(module, "weight", None)
        if weight is None or not isinstance(weight, torch.Tensor):
            continue
        param_name = f"{mod_name}.weight" if mod_name else "weight"
        if _is_embedding_or_head(param_name):
            continue
        param_id = id(weight)
        if param_id in seen_param_ids:
            continue
        seen_param_ids.add(param_id)

        if _is_router_gate(param_name):
            router.append((param_name, weight))
        else:
            non_router.append((param_name, weight))

    return non_router, router


def fake_quantize_tensor(
    tensor: torch.Tensor,
    bits: int = 4,
    group_size: int = 64,
) -> torch.Tensor:
    """
    Symmetric per-group (or per-row when ``group_size <= 0`` or ``in_features < group_size``)
    fake quantization computed in float32, returning the dequantized tensor in ``tensor.dtype``.

    Parameters
    ----------
    tensor: torch.Tensor
        Weight tensor to fake-quantize along its last dimension.
    bits: int, default=4
        Bit-width; must be one of ``(2, 3, 4, 8)``.
    group_size: int, default=64
        Number of elements per quantization group along the last dimension. Values ``<= 0``
        or larger than ``tensor.shape[-1]`` fall back to per-row quantization.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"tensor must be a torch.Tensor, got {type(tensor).__name__}")
    _validate_quant_params(bits, group_size)

    if tensor.numel() == 0:
        return tensor.clone()

    orig_shape = tensor.shape
    orig_dtype = tensor.dtype
    qmax = float((1 << (bits - 1)) - 1)

    x = tensor.detach().to(dtype=torch.float32)
    if x.ndim == 0:
        x_2d = x.reshape(1, 1)
    else:
        x_2d = x.reshape(-1, x.shape[-1])

    rows, in_features = x_2d.shape
    if group_size <= 0 or in_features < group_size:
        effective_group = in_features
        pad = 0
        padded = x_2d
    else:
        effective_group = group_size
        pad = (effective_group - (in_features % effective_group)) % effective_group
        padded = F.pad(x_2d, (0, pad)) if pad > 0 else x_2d

    num_groups = padded.shape[-1] // effective_group
    grouped = padded.reshape(rows, num_groups, effective_group)

    scale = (grouped.abs().amax(dim=-1, keepdim=True) / qmax).clamp(min=_SCALE_EPS)
    quantized = torch.round(grouped / scale).clamp(-qmax, qmax)
    dequantized = (quantized * scale).reshape(rows, -1)

    if pad > 0:
        dequantized = dequantized[:, :in_features]

    return dequantized.reshape(orig_shape).to(dtype=orig_dtype)


def fake_quantize_mxfp4(
    tensor: torch.Tensor,
    block_size: int = 32,
) -> torch.Tensor:
    """
    OCP Microscaling MXFP4 (FP4 E2M1 + per-block shared E8M0 power-of-two scale)
    fake quantization computed in float32, returning the dequantized tensor in ``tensor.dtype``.

    Parameters
    ----------
    tensor: torch.Tensor
        Weight tensor to fake-quantize along its last dimension.
    block_size: int, default=32
        Number of elements per microscaling block along the last dimension (OCP default: 32).
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"tensor must be a torch.Tensor, got {type(tensor).__name__}")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError(f"block_size must be a positive integer, got {block_size!r}")

    if tensor.numel() == 0:
        return tensor.clone()

    orig_shape = tensor.shape
    orig_dtype = tensor.dtype

    x = tensor.detach().to(dtype=torch.float32)
    if x.ndim == 0:
        x_2d = x.reshape(1, 1)
    else:
        x_2d = x.reshape(-1, x.shape[-1])

    rows, in_features = x_2d.shape
    pad = (block_size - (in_features % block_size)) % block_size
    padded = F.pad(x_2d, (0, pad)) if pad > 0 else x_2d

    num_blocks = padded.shape[-1] // block_size
    blocks = padded.reshape(rows, num_blocks, block_size)

    # OCP E8M0 shared power-of-two block scale (keep zero blocks exact zero)
    max_abs = blocks.abs().amax(dim=-1, keepdim=True)
    is_zero_block = max_abs == 0.0
    exp = torch.floor(
        torch.log2(max_abs.clamp(min=1e-38) / _MXFP4_MAX_VAL)
    ).clamp(-127.0, 127.0)
    scale = torch.where(is_zero_block, torch.ones_like(exp), torch.pow(2.0, exp))

    scaled = blocks / scale
    abs_scaled = scaled.abs()

    # Exact nearest FP4 E2M1 grid value in {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    grid = torch.tensor(_MXFP4_E2M1_GRID, dtype=torch.float32, device=blocks.device)
    idx = (
        (abs_scaled > 0.25).to(torch.long)
        + (abs_scaled > 0.75).to(torch.long)
        + (abs_scaled > 1.25).to(torch.long)
        + (abs_scaled > 1.75).to(torch.long)
        + (abs_scaled > 2.50).to(torch.long)
        + (abs_scaled > 3.50).to(torch.long)
        + (abs_scaled > 5.00).to(torch.long)
    )
    q_mag = grid[idx]
    q_block = torch.where((blocks < 0) & (q_mag > 0), -q_mag, q_mag)
    q_block = torch.where(blocks == 0.0, torch.zeros_like(q_block), q_block)

    dequantized = torch.where(is_zero_block, torch.zeros_like(q_block), q_block * scale)
    dequantized = dequantized.reshape(rows, -1)

    if pad > 0:
        dequantized = dequantized[:, :in_features]

    return dequantized.reshape(orig_shape).to(dtype=orig_dtype)


def _extract_logits(output: Any) -> torch.Tensor:
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, tuple) and output:
        return output[0]
    if isinstance(output, torch.Tensor):
        return output
    raise TypeError(f"Could not extract logits from model output of type {type(output).__name__}")


def _collect_logits_and_traces(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    max_length: int,
) -> Tuple[List[torch.Tensor], List[RoutingTrace]]:
    """Runs each prompt once, capturing float32 CPU logits and its ``RoutingTrace``."""
    logits_list: List[torch.Tensor] = []
    traces: List[RoutingTrace] = []

    for prompt in prompts:
        captured: Dict[str, torch.Tensor] = {}

        def _capture_hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
            raw_logits = _extract_logits(output)
            captured["logits"] = raw_logits.detach().to(dtype=torch.float32, device="cpu")

        handle = model.register_forward_hook(_capture_hook)
        try:
            trace = trace_routing(model, tokenizer, prompt, max_length=max_length)
        finally:
            handle.remove()

        if "logits" not in captured:
            encoded = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            )
            model_device = next(model.parameters()).device
            input_ids = encoded["input_ids"].to(model_device)
            with torch.no_grad():
                out = model(input_ids=input_ids, use_cache=False)
            captured["logits"] = _extract_logits(out).detach().to(
                dtype=torch.float32, device="cpu"
            )

        logits = captured["logits"]
        if logits.ndim == 3 and logits.shape[0] == 1:
            logits = logits[0]
        logits_list.append(logits)
        traces.append(trace)

    return logits_list, traces


def _evaluate_against_baseline(
    ref_logits_list: Sequence[torch.Tensor],
    ref_traces: Sequence[RoutingTrace],
    cand_logits_list: Sequence[torch.Tensor],
    cand_traces: Sequence[RoutingTrace],
) -> Dict[str, float]:
    """Computes logit drift (MSE, KL, Top-1 agreement) and routing drift vs FP baseline."""
    sq_err_sum = 0.0
    total_elements = 0
    kl_sum = 0.0
    top1_matches = 0
    total_positions = 0
    flip_rates: List[float] = []
    entropy_deltas: List[float] = []
    mean_entropies: List[float] = []

    for ref_logits, cand_logits, ref_trace, cand_trace in zip(
        ref_logits_list, cand_logits_list, ref_traces, cand_traces
    ):
        ref_2d = ref_logits.reshape(-1, ref_logits.shape[-1])
        cand_2d = cand_logits.reshape(-1, cand_logits.shape[-1])

        diff_logits = ref_2d - cand_2d
        sq_err_sum += float((diff_logits * diff_logits).sum().item())
        total_elements += int(ref_2d.numel())

        ref_log_probs = F.log_softmax(ref_2d, dim=-1)
        cand_log_probs = F.log_softmax(cand_2d, dim=-1)
        ref_probs = ref_log_probs.exp()
        token_kl = (ref_probs * (ref_log_probs - cand_log_probs)).sum(dim=-1).clamp(min=0.0)
        kl_sum += float(token_kl.sum().item())

        top1_matches += int((ref_2d.argmax(dim=-1) == cand_2d.argmax(dim=-1)).sum().item())
        total_positions += int(ref_2d.shape[0])

        comparison = ref_trace.compare(cand_trace)
        flip_rates.append(float(comparison["flip_rate"]))
        entropy_deltas.append(float(comparison["entropy_delta"]))
        mean_entropies.append(float(cand_trace.mean_entropy()))

    n_prompts = max(1, len(flip_rates))
    return {
        "logit_mse": float(sq_err_sum / max(1, total_elements)),
        "logit_kl": float(kl_sum / max(1, total_positions)),
        "top1_token_agreement": float(top1_matches / max(1, total_positions)),
        "routing_flip_rate": float(sum(flip_rates) / n_prompts),
        "mean_entropy": float(sum(mean_entropies) / n_prompts),
        "entropy_delta": float(sum(entropy_deltas) / n_prompts),
    }


def _build_recommendation(
    *,
    bits: int,
    quant_format: str = "int",
    num_prompts: int,
    protected_router_tensors: int,
    safe_metrics: Dict[str, Any],
    naive_metrics: Dict[str, Any],
    benefit: Dict[str, float],
) -> str:
    flip_red = benefit["flip_rate_reduction"]
    kl_red = benefit["kl_reduction"]
    safe_flip = float(safe_metrics["routing_flip_rate"])
    naive_flip = float(naive_metrics["routing_flip_rate"])
    safe_kl = float(safe_metrics["logit_kl"])
    naive_kl = float(naive_metrics["logit_kl"])
    quant_desc = "OCP MXFP4 (E2M1 + E8M0)" if quant_format == "mxfp4" else f"{bits}-bit"

    if protected_router_tensors == 0:
        return (
            f"No Linear router gate tensors were detected for {quant_desc} protection; "
            f"when exporting native MoE models to GGUF, still pass `{_LLAMA_QUANTIZE_FLAG}` "
            "to keep router projections in FP32."
        )

    if flip_red > 1e-6 or kl_red > 1e-6:
        return (
            f"Protect router gates in FP32 for {quant_desc} quantization: keeping "
            f"{protected_router_tensors} router tensor(s) unquantized reduced routing flip rate "
            f"by {flip_red:.1%} ({naive_flip:.1%} -> {safe_flip:.1%}) and logit KL divergence "
            f"by {kl_red:.4f} ({naive_kl:.4f} -> {safe_kl:.4f}). "
            f"Export GGUF with `{_LLAMA_QUANTIZE_FLAG}`."
        )

    return (
        f"Router quantization caused minimal drift on the {num_prompts} audited prompt(s) at "
        f"{quant_desc} (flip rate {safe_flip:.1%} vs {naive_flip:.1%}, KL {safe_kl:.4f} vs "
        f"{naive_kl:.4f}), but keeping {protected_router_tensors} router tensor(s) in FP32 "
        "adds negligible size overhead and guards against routing collapse on unseen inputs. "
        f"Export GGUF with `{_LLAMA_QUANTIZE_FLAG}`."
    )


def format_quant_audit_markdown(report: Dict[str, Any]) -> str:
    """
    Renders a crisp Markdown comparison table for ``Baseline``, ``Router-Safe (gates FP32)``,
    and ``Naive (gates quantized)`` from an ``audit_quantization`` report dict.
    """
    model_dir = report.get("model_dir", "unknown")
    bits = report.get("bits", 4)
    group_size = report.get("group_size", 64)
    quant_format = report.get("quant_format", "int")
    num_prompts = report.get("num_prompts", 0)
    group_label = "per-row" if isinstance(group_size, int) and group_size <= 0 else str(group_size)
    if quant_format == "mxfp4":
        block_size = group_size if isinstance(group_size, int) and group_size > 0 else 32
        quant_summary = (
            f"OCP MXFP4 (E2M1 + E8M0, block size: `{block_size}`, format: `mxfp4`)"
        )
    else:
        quant_summary = f"{bits}-bit symmetric (group size: `{group_label}`)"

    baseline = report.get("baseline", {})
    router_safe = report.get("router_safe", {})
    naive_all = report.get("naive_all", {})
    benefit = report.get("router_protection_benefit", {})
    recommendation = report.get("recommendation", "")

    def _row(label: str, metrics: Dict[str, Any]) -> str:
        mse = float(metrics.get("logit_mse", 0.0))
        kl = float(metrics.get("logit_kl", 0.0))
        top1 = float(metrics.get("top1_token_agreement", 1.0))
        flip = float(metrics.get("routing_flip_rate", 0.0))
        ent = float(metrics.get("mean_entropy", 0.0))
        ent_delta = float(metrics.get("entropy_delta", 0.0))
        return (
            f"| {label} | {mse:.6f} | {kl:.6f} | {top1:.1%} | {flip:.1%} | "
            f"{ent:.4f} | {ent_delta:+.4f} |"
        )

    lines = [
        "### Quantization Sensitivity & Router Protection Audit",
        "",
        f"- **Model:** `{model_dir}`",
        f"- **Quantization:** {quant_summary}",
        f"- **Prompts audited:** {num_prompts}",
        "",
        "| Configuration | Logit MSE | Logit KL | Top-1 Agreement | Routing Flip Rate | Mean Entropy | Entropy Delta |",
        "|---|---:|---:|---:|---:|---:|---:|",
        _row("Baseline", baseline),
        _row("Router-Safe (gates FP32)", router_safe),
        _row("Naive (gates quantized)", naive_all),
        "",
        "**Router Protection Benefit:** "
        f"Flip-rate reduction `{float(benefit.get('flip_rate_reduction', 0.0)):+.1%}` · "
        f"KL reduction `{float(benefit.get('kl_reduction', 0.0)):+.6f}` · "
        f"Top-1 agreement gain `{float(benefit.get('top1_agreement_gain', 0.0)):+.1%}`",
    ]
    if recommendation:
        lines.extend(["", f"**Recommendation:** {recommendation}"])
    return "\n".join(lines)


def audit_quantization(
    model_dir: str,
    prompts: Union[str, Sequence[str]],
    *,
    bits: int = 4,
    group_size: int = 64,
    quant_format: str = "int",
    device: Optional[str] = None,
    max_length: int = 256,
) -> Dict[str, Any]:
    """
    Audits quantization sensitivity and proves the impact of protecting MoE router gates
    (``ffn_gate_inp=f32``) on routing stability and output quality.

    Loads the model and tokenizer once in ``eval()`` mode under ``torch.no_grad()``,
    evaluates three configurations (Baseline FP, Router-Safe quantized, and Naive quantized
    including router gates), and always restores all original weights in ``try/finally``.

    Parameters
    ----------
    model_dir: str
        Local directory or Hub id of a MixtureKit MoE checkpoint.
    prompts: str or sequence of str
        One or more prompts to evaluate across all three configurations.
    bits: int, default=4
        Fake-quantization bit-width for ``quant_format="int"``; one of ``(2, 3, 4, 8)``.
    group_size: int, default=64
        Symmetric group size along ``in_features`` (``<= 0`` for per-row quantization in
        ``"int"`` mode, or default block size ``32`` in ``"mxfp4"`` mode).
    quant_format: str, default="int"
        Quantization format: ``"int"`` (symmetric INT2/3/4/8) or ``"mxfp4"`` (OCP
        Microscaling MXFP4 with FP4 E2M1 values and shared E8M0 block scales).
    device: str, optional
        Device override (``"cuda"``, ``"mps"``, or ``"cpu"``); defaults to ``default_device()``.
    max_length: int, default=256
        Maximum token sequence length per prompt.

    Returns
    -------
    dict
        Structured audit report with keys ``model_dir``, ``bits``, ``group_size``,
        ``quant_format``, ``num_prompts``, ``baseline``, ``router_safe``, ``naive_all``,
        ``router_protection_benefit``, ``recommendation``, and ``markdown``.
    """
    quant_format_norm = _validate_quant_format(quant_format)
    _validate_quant_params(bits, group_size)
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
        raise ValueError(f"max_length must be a positive integer, got {max_length!r}")
    prompt_list = _normalize_prompts(prompts)

    effective_block_size = group_size if group_size > 0 else 32

    def _quantize_weight(weight: torch.Tensor) -> torch.Tensor:
        if quant_format_norm == "mxfp4":
            return fake_quantize_mxfp4(weight, block_size=effective_block_size)
        return fake_quantize_tensor(weight, bits=bits, group_size=group_size)

    model, tokenizer = load_model(model_dir, device=device)
    was_training = model.training
    model.eval()

    text_cfg = (
        model.config.get_text_config()
        if hasattr(model.config, "get_text_config")
        else model.config
    )
    max_pos = getattr(text_cfg, "max_position_embeddings", None) or getattr(
        text_cfg, "n_positions", None
    )
    effective_max_length = min(max_length, int(max_pos)) if max_pos is not None else max_length

    non_router_weights, router_weights = _classify_linear_weights(model)
    saved_originals: Dict[nn.Parameter, torch.Tensor] = {}

    try:
        with torch.no_grad():
            # 1. Baseline (FP / native precision)
            ref_logits_list, ref_traces = _collect_logits_and_traces(
                model, tokenizer, prompt_list, effective_max_length
            )
            baseline_mean_entropy = float(
                sum(trace.mean_entropy() for trace in ref_traces) / max(1, len(ref_traces))
            )
            baseline_report: Dict[str, Any] = {
                "mode": "baseline",
                "logit_mse": 0.0,
                "logit_kl": 0.0,
                "top1_token_agreement": 1.0,
                "routing_flip_rate": 0.0,
                "mean_entropy": baseline_mean_entropy,
                "entropy_delta": 0.0,
                "quantized_tensors": 0,
                "protected_router_tensors": len(router_weights),
            }

            # 2. Router-Safe Quantized (experts_only / ffn_gate_inp=f32)
            for _, param in non_router_weights:
                if param not in saved_originals:
                    saved_originals[param] = param.detach().clone().cpu()
                q_weight = _quantize_weight(param.data)
                param.data.copy_(q_weight)

            safe_logits_list, safe_traces = _collect_logits_and_traces(
                model, tokenizer, prompt_list, effective_max_length
            )
            router_safe_report: Dict[str, Any] = {
                "mode": "experts_only",
                **_evaluate_against_baseline(
                    ref_logits_list, ref_traces, safe_logits_list, safe_traces
                ),
                "quantized_tensors": len(non_router_weights),
                "protected_router_tensors": len(router_weights),
            }

            # 3. Naive Quantized (all_including_routers)
            for _, param in router_weights:
                if param not in saved_originals:
                    saved_originals[param] = param.detach().clone().cpu()
                q_weight = _quantize_weight(param.data)
                param.data.copy_(q_weight)

            naive_logits_list, naive_traces = _collect_logits_and_traces(
                model, tokenizer, prompt_list, effective_max_length
            )
            naive_all_report: Dict[str, Any] = {
                "mode": "all_including_routers",
                **_evaluate_against_baseline(
                    ref_logits_list, ref_traces, naive_logits_list, naive_traces
                ),
                "quantized_tensors": len(non_router_weights) + len(router_weights),
                "protected_router_tensors": 0,
            }
    finally:
        with torch.no_grad():
            for param, orig_cpu in saved_originals.items():
                param.data.copy_(orig_cpu.to(device=param.device, dtype=param.dtype))
        model.train(was_training)

    flip_rate_reduction = float(
        naive_all_report["routing_flip_rate"] - router_safe_report["routing_flip_rate"]
    )
    kl_reduction = float(naive_all_report["logit_kl"] - router_safe_report["logit_kl"])
    mse_reduction = float(naive_all_report["logit_mse"] - router_safe_report["logit_mse"])
    top1_agreement_gain = float(
        router_safe_report["top1_token_agreement"] - naive_all_report["top1_token_agreement"]
    )
    naive_kl = float(naive_all_report["logit_kl"])
    relative_kl_reduction = float(kl_reduction / naive_kl) if naive_kl > _SCALE_EPS else 0.0

    benefit: Dict[str, float] = {
        "flip_rate_reduction": flip_rate_reduction,
        "kl_reduction": kl_reduction,
        "mse_reduction": mse_reduction,
        "top1_agreement_gain": top1_agreement_gain,
        "relative_kl_reduction": relative_kl_reduction,
    }

    recommendation = _build_recommendation(
        bits=4 if quant_format_norm == "mxfp4" else bits,
        quant_format=quant_format_norm,
        num_prompts=len(prompt_list),
        protected_router_tensors=len(router_weights),
        safe_metrics=router_safe_report,
        naive_metrics=naive_all_report,
        benefit=benefit,
    )

    report: Dict[str, Any] = {
        "model_dir": model_dir,
        "bits": 4 if quant_format_norm == "mxfp4" else bits,
        "group_size": effective_block_size if quant_format_norm == "mxfp4" else group_size,
        "quant_format": quant_format_norm,
        "num_prompts": len(prompt_list),
        "baseline": baseline_report,
        "router_safe": router_safe_report,
        "naive_all": naive_all_report,
        "router_protection_benefit": benefit,
        "recommendation": recommendation,
    }
    report["markdown"] = format_quant_audit_markdown(report)
    return report
