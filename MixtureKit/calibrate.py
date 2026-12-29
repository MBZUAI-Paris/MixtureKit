"""
Closed-form router calibration for Mixture-of-Experts models built with MixtureKit.

Calibrates every routed layer's gate weights in a single forward pass over per-expert
calibration prompts (no gradient descent required), supporting both:
- ``"ridge"``: closed-form L2-regularized ridge regression over collected activations
- ``"prototype"``: L2-normalized class-mean activation vectors per expert

    from MixtureKit.calibrate import calibrate_routers

    summary = calibrate_routers("models_merge/my_moe", "prompts.yaml", method="ridge")
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from ._streaming import _FROM_SAFETENSORS, dtype_kwargs, write_safetensors
from .MoeExperts import _make_tokenizer_config_portable
from .routing import default_device

_VALID_CALIBRATION_METHODS = ("ridge", "prototype")
_SUPPORTED_MOE_METHODS = ("traditional", "btx")
_DTYPE_ALIASES = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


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


def _resolve_exec_dtype(dtype: Optional[Union[torch.dtype, str]], device: str) -> torch.dtype:
    if dtype is None:
        return torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    if isinstance(dtype, torch.dtype):
        if not dtype.is_floating_point:
            raise ValueError(f"dtype must be a floating-point torch.dtype, got {dtype!r}")
        return dtype
    if isinstance(dtype, str):
        cleaned = dtype.strip().removeprefix("torch.").lower()
        if cleaned in _DTYPE_ALIASES:
            return _DTYPE_ALIASES[cleaned]
    raise ValueError(
        f"Invalid dtype {dtype!r}: must be a floating-point torch.dtype or one of "
        "bfloat16, float16, float32"
    )


def _expert_names_from_config(config: Mapping[str, Any]) -> List[str]:
    """Returns deterministic expert names of length ``num_experts`` matching routing.py."""
    raw = list(config.get("expert_names") or [])
    n_experts = int(config.get("num_experts", len(raw)))
    names = raw[:n_experts] + [f"expert {i}" for i in range(len(raw), n_experts)]
    return [f"{name} #{i}" if names.count(name) > 1 else name for i, name in enumerate(names)]


def _resolve_expert_name(
    key: Any,
    expert_names: Sequence[str],
    raw_names: Optional[Sequence[str]] = None,
) -> str:
    """Resolves an expert name or integer index (int or str) to a canonical name in ``expert_names``."""
    if isinstance(key, bool):
        raise ValueError(f"Invalid expert identifier: {key!r}")

    # Exact match against canonical expert_names first (even if an expert is named "0")
    if isinstance(key, str) and key in expert_names:
        return key

    # Integer index (int or numeric string)
    idx: Optional[int] = None
    if isinstance(key, int):
        idx = key
    elif isinstance(key, str) and key.strip().isdigit():
        idx = int(key.strip())
    if idx is not None:
        if 0 <= idx < len(expert_names):
            return expert_names[idx]
        raise ValueError(
            f"Expert index {idx} is out of range for {len(expert_names)} experts "
            f"({list(expert_names)})"
        )

    # Fallback: unique match in raw un-disambiguated names if provided
    if isinstance(key, str) and raw_names is not None:
        matches = [i for i, name in enumerate(raw_names) if name == key]
        if len(matches) == 1:
            return expert_names[matches[0]]
        if len(matches) > 1:
            raise ValueError(
                f"Expert name {key!r} is ambiguous (matches indices {matches}); "
                f"use one of {[expert_names[i] for i in matches]} or an integer index"
            )

    raise ValueError(
        f"Unknown expert {key!r}; expected one of {list(expert_names)} "
        f"or an index in 0..{len(expert_names) - 1}"
    )


def _extract_prompts_from_build_config(
    entries: Any,
    expert_names: Sequence[str],
) -> Dict[str, List[str]]:
    """Extracts ``positive_prompts`` from a MixtureKit build config's ``experts`` list."""
    if not isinstance(entries, list) or not entries:
        raise ValueError("Build config 'experts' must be a non-empty list of expert dicts")

    collected: Dict[str, List[str]] = {name: [] for name in expert_names}
    for idx, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise ValueError(f"experts[{idx}] must be a mapping, got {type(entry).__name__}")

        target_name: Optional[str] = None
        for candidate in (entry.get("expert_name"), entry.get("model_id")):
            if isinstance(candidate, str) and candidate in expert_names:
                target_name = candidate
                break
        if target_name is None:
            if idx < len(expert_names):
                target_name = expert_names[idx]
            else:
                raise ValueError(
                    f"Cannot map experts[{idx}] ({entry.get('expert_name') or entry.get('model_id')!r}) "
                    f"to any of {list(expert_names)}"
                )

        raw_prompts = entry.get("positive_prompts")
        if raw_prompts is None:
            raise ValueError(
                f"Expert {target_name!r} (index {idx}) has no 'positive_prompts' in build config"
            )
        if not isinstance(raw_prompts, (list, tuple)):
            raise ValueError(
                f"'positive_prompts' for expert {target_name!r} must be a list of strings"
            )
        for p in raw_prompts:
            if not isinstance(p, str):
                raise ValueError(
                    f"Prompt for expert {target_name!r} must be a string, got {type(p).__name__}"
                )
            if p.strip():
                collected[target_name].append(p)
    return collected


def _extract_prompts_from_mapping(
    mapping: Mapping[Any, Any],
    expert_names: Sequence[str],
) -> Dict[str, List[str]]:
    """Extracts prompts from either ``{expert_name_or_idx: [prompts...]}`` or a build config dict."""
    if "experts" in mapping and isinstance(mapping["experts"], list) and "experts" not in expert_names:
        return _extract_prompts_from_build_config(mapping["experts"], expert_names)

    collected: Dict[str, List[str]] = {name: [] for name in expert_names}
    for key, raw_prompts in mapping.items():
        canonical = _resolve_expert_name(key, expert_names)
        if not isinstance(raw_prompts, (list, tuple)):
            raise ValueError(
                f"Prompts for expert {key!r} must be a list of strings, got {type(raw_prompts).__name__}"
            )
        for p in raw_prompts:
            if not isinstance(p, str):
                raise ValueError(
                    f"Prompt for expert {key!r} must be a string, got {type(p).__name__}"
                )
            if p.strip():
                collected[canonical].append(p)
    return collected


def load_calibration_prompts(
    data_source: Union[str, os.PathLike, Mapping[Any, Any]],
    expert_names: Sequence[str],
) -> Dict[str, List[str]]:
    """
    Loads and validates per-expert calibration prompts.

    Parameters
    ----------
    data_source: dict or path-like
        One of:
        - a ``dict`` mapping expert name (or integer index / index string) -> list of prompts
          (or a MixtureKit build config dict with an ``experts`` list containing ``positive_prompts``)
        - a ``.yaml`` / ``.yml`` file (either ``{expert_name: [prompts...]}`` or a MixtureKit
          build config containing ``experts: [{expert_name, positive_prompts: [...]}]``)
        - a ``.json`` file (``{expert_name: [prompts...]}`` or a MixtureKit build config)
        - a ``.jsonl`` file where each non-empty line is ``{"expert": "<name_or_index>", "text": "<prompt>"}``
    expert_names: sequence of str
        Ordered list of expert names for the model.

    Returns
    -------
    dict[str, list[str]]
        Mapping from each expert name in ``expert_names`` to its list of non-empty prompts.
    """
    names = list(expert_names)
    if not names:
        raise ValueError("expert_names must be a non-empty sequence of expert names")

    if isinstance(data_source, Mapping):
        collected = _extract_prompts_from_mapping(data_source, names)
    elif isinstance(data_source, (str, os.PathLike)):
        path = Path(data_source)
        if not path.is_file():
            raise ValueError(f"Calibration data file not found: {path}")
        suffix = path.suffix.lower()
        if suffix in (".yaml", ".yml"):
            with open(path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f)
            if not isinstance(loaded, Mapping):
                raise ValueError(f"Expected a YAML mapping in {path}, got {type(loaded).__name__}")
            collected = _extract_prompts_from_mapping(loaded, names)
        elif suffix == ".json":
            with open(path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if not isinstance(loaded, Mapping):
                raise ValueError(f"Expected a JSON object in {path}, got {type(loaded).__name__}")
            collected = _extract_prompts_from_mapping(loaded, names)
        elif suffix == ".jsonl":
            collected = {name: [] for name in names}
            with open(path, "r", encoding="utf-8") as f:
                for line_no, raw_line in enumerate(f, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"Invalid JSON on line {line_no} of {path}: {error}") from error
                    if not isinstance(record, Mapping) or "expert" not in record or "text" not in record:
                        raise ValueError(
                            f"Line {line_no} of {path} must be a JSON object with 'expert' and 'text' keys"
                        )
                    text = record["text"]
                    if not isinstance(text, str):
                        raise ValueError(
                            f"Line {line_no} of {path}: 'text' must be a string, got {type(text).__name__}"
                        )
                    canonical = _resolve_expert_name(record["expert"], names)
                    if text.strip():
                        collected[canonical].append(text)
        else:
            raise ValueError(
                f"Unsupported calibration data format {suffix!r} for {path}: "
                "expected .yaml, .yml, .json, or .jsonl"
            )
    else:
        raise ValueError(
            f"data_source must be a dict or path to .yaml/.yml/.json/.jsonl, got {type(data_source).__name__}"
        )

    missing = [name for name in names if not collected.get(name)]
    if missing:
        raise ValueError(
            f"Missing non-empty calibration prompts for expert(s): {missing}. "
            "Every expert must have at least 1 non-empty prompt."
        )
    return {name: collected[name] for name in names}


def _fit_gate_weights(
    activations: torch.Tensor,
    labels: torch.Tensor,
    num_experts: int,
    method: str,
    ridge_alpha: float,
) -> Tuple[torch.Tensor, float]:
    """
    Fits a ``(num_experts, hidden_dim)`` float32 gate weight matrix and returns
    ``(W, train_accuracy)``.
    """
    x = activations.to(dtype=torch.float32)
    y = labels.to(dtype=torch.long)

    if method == "prototype":
        rows = []
        for expert_idx in range(num_experts):
            mask = y == expert_idx
            class_mean = x[mask].mean(dim=0)
            rows.append(F.normalize(class_mean, p=2, dim=0, eps=1e-12))
        weight = torch.stack(rows, dim=0)
    elif method == "ridge":
        # Solve in float64 for numerical stability; use exact dual Woodbury identity when N < D
        x64 = x.to(dtype=torch.float64)
        n_samples, dim = x64.shape
        one_hot = F.one_hot(y, num_classes=num_experts).to(dtype=torch.float64)
        targets = one_hot - (1.0 / num_experts)

        if ridge_alpha == 0.0:
            w_t = torch.linalg.lstsq(x64, targets).solution
        elif n_samples < dim:
            gram = x64 @ x64.T
            gram.diagonal().add_(ridge_alpha)
            try:
                dual = torch.linalg.solve(gram, targets)
            except RuntimeError:
                dual = torch.linalg.lstsq(gram, targets).solution
            w_t = x64.T @ dual
            if not torch.isfinite(w_t).all():
                dual = torch.linalg.lstsq(gram, targets).solution
                w_t = x64.T @ dual
        else:
            xtx = x64.T @ x64
            xtx.diagonal().add_(ridge_alpha)
            xty = x64.T @ targets
            try:
                w_t = torch.linalg.solve(xtx, xty)
            except RuntimeError:
                w_t = torch.linalg.lstsq(xtx, xty).solution
            if not torch.isfinite(w_t).all():
                w_t = torch.linalg.lstsq(xtx, xty).solution

        weight = w_t.T.to(dtype=torch.float32)
        # Uniform per-layer scaling keeps decision boundaries exact while normalizing logit scale
        mean_norm = weight.norm(p=2, dim=-1).mean()
        if torch.isfinite(mean_norm) and mean_norm.item() > 1e-12:
            weight = weight / mean_norm
    else:
        raise ValueError(
            f"Invalid calibration method {method!r}: must be one of {_VALID_CALIBRATION_METHODS}"
        )

    logits = x @ weight.T
    preds = logits.argmax(dim=-1)
    accuracy = float((preds == y).float().mean().item())
    return weight, accuracy


def _weight_files(model_dir: str) -> List[str]:
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index, "r", encoding="utf-8") as f:
            return sorted(set(json.load(f)["weight_map"].values()))
    if os.path.isfile(os.path.join(model_dir, "model.safetensors")):
        return ["model.safetensors"]
    raise ValueError(f"{model_dir} has no safetensors weights")


def _read_tensor(path: str, name: str) -> torch.Tensor:
    with safe_open(path, framework="pt", device="cpu") as handle:
        return handle.get_tensor(name)


def _atomic_write_json(target_path: str, payload: Dict[str, Any], indent: int = 2) -> None:
    directory = os.path.dirname(os.path.abspath(target_path))
    fd, tmp_path = tempfile.mkstemp(prefix=".mixturekit-calibrate-", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=indent)
        os.replace(tmp_path, target_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _commit_staged_dir(staging_dir: str, output_abs: str) -> None:
    """Atomically swaps ``staging_dir`` into ``output_abs``, restoring any previous dir on error."""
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


def _copy_non_weight_files(src_dir: str, dst_dir: str, skip: Sequence[str] = ()) -> None:
    """Copies modeling, tokenizer, and metadata files from ``src_dir`` to ``dst_dir``."""
    skip_set = set(skip)
    for entry in os.listdir(src_dir):
        if entry in skip_set:
            continue
        if entry.startswith(".mixturekit-"):
            continue
        if entry == "model.safetensors.index.json" or entry.endswith(".safetensors"):
            continue
        src_path = os.path.join(src_dir, entry)
        dst_path = os.path.join(dst_dir, entry)
        if os.path.isfile(src_path):
            shutil.copy2(src_path, dst_path)


def _resolve_saved_dtype(config: Mapping[str, Any], fallback_dtype: torch.dtype) -> torch.dtype:
    raw = config.get("torch_dtype") or config.get("dtype")
    if isinstance(raw, str):
        cleaned = raw.replace("torch.", "")
        candidate = getattr(torch, cleaned, None)
        if isinstance(candidate, torch.dtype) and candidate.is_floating_point:
            return candidate
    return fallback_dtype


def calibrate_routers(
    model_dir: str,
    data: Optional[Union[str, os.PathLike, Mapping[Any, Any]]] = None,
    *,
    method: str = "ridge",
    ridge_alpha: float = 1.0,
    output_dir: Optional[str] = None,
    device: Optional[str] = None,
    max_length: int = 512,
    dtype: Optional[Union[torch.dtype, str]] = None,
) -> Dict[str, Any]:
    """
    Calibrates all router gate weights of a MixtureKit MoE checkpoint using a single
    forward pass over per-expert calibration prompts and closed-form fitting.

    Parameters
    ----------
    model_dir: str
        Local directory of a MixtureKit ``traditional`` or ``btx`` MoE checkpoint.
    data: dict or path-like, optional
        Calibration prompts source (dict, ``.yaml``/``.yml``, ``.json``, or ``.jsonl``).
        When ``None``, reads ``positive_prompts`` from ``<model_dir>/mixturekit_config.json``.
    method: str, default="ridge"
        Calibration algorithm: ``"ridge"`` (L2-regularized closed-form regression) or
        ``"prototype"`` (L2-normalized class-mean activation vectors).
    ridge_alpha: float, default=1.0
        L2 regularization strength for ``method="ridge"`` (non-negative finite float).
    output_dir: str, optional
        Destination directory. When ``None``, updates ``model_dir`` atomically in place.
    device: str, optional
        Device to run forward passes on (defaults to CUDA -> MPS -> CPU).
    max_length: int, default=512
        Maximum token sequence length for calibration prompts.
    dtype: torch.dtype, optional
        Model execution dtype (defaults to ``bfloat16`` on CUDA, ``float32`` elsewhere).

    Returns
    -------
    dict
        Summary dict with keys: ``output_dir``, ``method``, ``num_layers_calibrated``,
        ``num_experts``, ``prompts_per_expert``, ``mean_train_accuracy``.
    """
    if not os.path.isdir(model_dir):
        raise ValueError(f"model_dir is not an existing local directory: {model_dir!r}")

    config_file = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_file):
        raise ValueError(f"{model_dir} is not a model directory (no config.json)")
    with open(config_file, "r", encoding="utf-8") as f:
        config = json.load(f)

    moe_method = config.get("moe_method")
    if moe_method == "bts":
        raise ValueError(
            "Router calibration is not supported for BTS models (moe_method='bts' uses "
            "stitch layers rather than top-k routers; supported methods: 'traditional', 'btx')."
        )
    if moe_method not in _SUPPORTED_MOE_METHODS:
        raise ValueError(
            f"Unsupported moe_method {moe_method!r} in {model_dir}; "
            f"expected one of {_SUPPORTED_MOE_METHODS}"
        )

    if method not in _VALID_CALIBRATION_METHODS:
        raise ValueError(
            f"Invalid calibration method {method!r}: expected one of {_VALID_CALIBRATION_METHODS}"
        )
    if (
        isinstance(ridge_alpha, bool)
        or not isinstance(ridge_alpha, (int, float))
        or not math.isfinite(ridge_alpha)
        or ridge_alpha < 0
    ):
        raise ValueError(f"ridge_alpha must be a non-negative finite number, got {ridge_alpha!r}")
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
        raise ValueError(f"max_length must be a positive integer, got {max_length!r}")

    num_experts = int(config.get("num_experts", 0))
    if num_experts < 1:
        raise ValueError(f"Invalid num_experts ({num_experts}) in {config_file}")
    exp_names = _expert_names_from_config(config)

    if data is None:
        mk_config_path = os.path.join(model_dir, "mixturekit_config.json")
        if not os.path.isfile(mk_config_path):
            raise ValueError(
                f"No calibration data provided and {mk_config_path} does not exist. "
                "Pass a prompts dict or path to a .yaml/.json/.jsonl file."
            )
        prompts_by_expert = load_calibration_prompts(mk_config_path, exp_names)
    else:
        prompts_by_expert = load_calibration_prompts(data, exp_names)

    weight_files = _weight_files(model_dir)

    in_place = output_dir is None or os.path.realpath(output_dir) == os.path.realpath(model_dir)
    if not in_place:
        assert output_dir is not None
        if os.path.exists(output_dir) and not os.path.isdir(output_dir):
            raise ValueError(f"{output_dir} exists and is not a directory")
        real_model = os.path.realpath(model_dir)
        real_out = os.path.realpath(output_dir)
        try:
            is_ancestor = os.path.commonpath([real_out, real_model]) == real_out
        except ValueError:
            is_ancestor = False
        if is_ancestor:
            raise ValueError(
                f"output_dir ({output_dir}) cannot be an ancestor of model_dir ({model_dir})"
            )

    resolved_device = device or default_device()
    resolved_dtype = _resolve_exec_dtype(dtype, resolved_device)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = None
    gate_keys: List[str] = []
    captured: Dict[str, List[torch.Tensor]] = {}
    hooks = []
    saved_dispatch_attrs: List[Tuple[nn.Module, Any, Any]] = []
    labels_list: List[int] = []

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            trust_remote_code=True,
            **dtype_kwargs(resolved_dtype),
        )
        model = model.to(resolved_device).eval()

        text_cfg = (
            model.config.get_text_config()
            if hasattr(model.config, "get_text_config")
            else model.config
        )
        max_pos = getattr(text_cfg, "max_position_embeddings", None) or getattr(
            text_cfg, "n_positions", None
        )
        effective_max_length = min(max_length, int(max_pos)) if max_pos is not None else max_length

        module_names = {id(mod): name for name, mod in model.named_modules()}
        routed_modules = [
            mod
            for mod in (
                model.__dict__.get("_routed_modules")
                or [m for m in model.modules() if hasattr(m, "gate") and hasattr(m, "experts")]
            )
            if isinstance(getattr(mod, "gate", None), nn.Linear)
        ]
        if not routed_modules:
            raise ValueError(f"No routed MoE modules with nn.Linear '.gate' found in {model_dir}")

        # Temporarily disable adaptive top-p and expert capacity clipping during activation
        # collection so dropped/truncated tokens never distort downstream layer inputs.
        for mod in routed_modules:
            orig_top_p = getattr(mod, "router_top_p", None)
            orig_cap = getattr(mod, "expert_capacity_factor", None)
            if orig_top_p is not None or orig_cap is not None:
                saved_dispatch_attrs.append((mod, orig_top_p, orig_cap))
                if orig_top_p is not None:
                    mod.router_top_p = None
                if orig_cap is not None:
                    mod.expert_capacity_factor = None

            mod_name = module_names.get(id(mod))
            if not mod_name:
                continue
            gate_key = f"{mod_name}.gate.weight"
            gate_keys.append(gate_key)
            captured[gate_key] = []

            def _pre_hook(_module, args, key=gate_key):
                if args and isinstance(args[0], torch.Tensor):
                    inp = args[0].detach().float()
                    captured[key].append(inp.reshape(-1, inp.shape[-1]).mean(dim=0).cpu())

            hooks.append(mod.register_forward_pre_hook(_pre_hook))

        if not hooks:
            raise ValueError(f"Could not resolve module names for routed layers in {model_dir}")

        model_device = next(model.parameters()).device
        with torch.no_grad():
            for expert_idx, name in enumerate(exp_names):
                for prompt in prompts_by_expert[name]:
                    encoded = tokenizer(
                        prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=effective_max_length,
                    )
                    input_ids = encoded["input_ids"].to(model_device)
                    if input_ids.numel() == 0:
                        raise ValueError(
                            f"Calibration prompt {prompt!r} for expert {name!r} tokenized to 0 tokens"
                        )
                    attn_mask = encoded.get("attention_mask")
                    if attn_mask is not None:
                        attn_mask = attn_mask.to(model_device)
                    model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                    labels_list.append(expert_idx)
    finally:
        for handle in hooks:
            handle.remove()
        for mod, orig_top_p, orig_cap in saved_dispatch_attrs:
            mod.router_top_p = orig_top_p
            mod.expert_capacity_factor = orig_cap
        del model
        _clear_memory()

    labels = torch.tensor(labels_list, dtype=torch.long)
    calibrated_fp32: Dict[str, torch.Tensor] = {}
    accuracies: List[float] = []
    for gate_key in gate_keys:
        vecs = captured[gate_key]
        if len(vecs) != len(labels_list):
            continue
        activations = torch.stack(vecs, dim=0)
        weight, acc = _fit_gate_weights(
            activations=activations,
            labels=labels,
            num_experts=num_experts,
            method=method,
            ridge_alpha=float(ridge_alpha),
        )
        calibrated_fp32[gate_key] = weight
        accuracies.append(acc)

    if not calibrated_fp32:
        raise RuntimeError(
            "No router activations were captured during calibration forward passes."
        )

    # Build streaming entries: preserve every non-gate tensor and store calibrated gate weights
    entries = []
    emitted_gates = set()
    inferred_fp_dtype: Optional[torch.dtype] = None

    for file in weight_files:
        path = os.path.join(model_dir, file)
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                info = handle.get_slice(key)
                stored_dtype = _FROM_SAFETENSORS[info.get_dtype()]
                if inferred_fp_dtype is None and stored_dtype.is_floating_point:
                    inferred_fp_dtype = stored_dtype

                if key in calibrated_fp32:
                    tensor = calibrated_fp32[key].to(dtype=stored_dtype)
                    entries.append((key, tuple(tensor.shape), stored_dtype, lambda t=tensor: t))
                    emitted_gates.add(key)
                else:
                    entries.append((
                        key,
                        tuple(info.get_shape()),
                        stored_dtype,
                        lambda p=path, k=key: _read_tensor(p, k),
                    ))

    target_gate_dtype = _resolve_saved_dtype(config, inferred_fp_dtype or resolved_dtype)
    for gate_key, weight_fp32 in calibrated_fp32.items():
        if gate_key not in emitted_gates:
            tensor = weight_fp32.to(dtype=target_gate_dtype)
            entries.append((gate_key, tuple(tensor.shape), target_gate_dtype, lambda t=tensor: t))

    updated_config = copy.deepcopy(config)
    updated_config["router_init"] = f"calibrated_{method}"
    updated_config["mixturekit_trained"] = True

    final_output_dir = model_dir if in_place else output_dir
    assert final_output_dir is not None

    if in_place:
        # write_safetensors stages all new shards in .mixturekit-staging and swaps atomically
        write_safetensors(model_dir, entries)
        _atomic_write_json(config_file, updated_config, indent=1)
    else:
        output_abs = os.path.abspath(final_output_dir)
        parent_dir = os.path.dirname(output_abs)
        os.makedirs(parent_dir, exist_ok=True)
        staging_dir = tempfile.mkdtemp(prefix=".mixturekit-calibrate-", dir=parent_dir)
        try:
            write_safetensors(staging_dir, entries)
            _copy_non_weight_files(model_dir, staging_dir, skip=("config.json",))
            with open(os.path.join(staging_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(updated_config, f, indent=1)
            _make_tokenizer_config_portable(staging_dir)
            _commit_staged_dir(staging_dir, output_abs)
        except BaseException:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    mean_train_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0.0
    return {
        "output_dir": final_output_dir,
        "method": method,
        "num_layers_calibrated": len(calibrated_fp32),
        "num_experts": num_experts,
        "prompts_per_expert": {name: len(prompts_by_expert[name]) for name in exp_names},
        "mean_train_accuracy": float(mean_train_accuracy),
    }
