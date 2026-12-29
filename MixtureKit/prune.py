"""
Expert utilization analysis and dead-expert pruning for MixtureKit MoE checkpoints.

Analyzes routing load across evaluation prompts to detect unused/dead experts, then
streams a pruned checkpoint shard-by-shard with dropped experts removed, remaining
experts contiguously re-indexed, router gate rows sliced, and configs updated cleanly.

    from MixtureKit.prune import analyze_experts, prune_experts

    report = analyze_experts("models_merge/my_moe", prompts)
    plan = prune_experts("models_merge/my_moe", "models_merge/my_moe_pruned", prompts=prompts)
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import re
import shutil
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
from safetensors import safe_open

from ._streaming import _FROM_SAFETENSORS, write_safetensors
from .MoeExperts import _make_tokenizer_config_portable
from .routing import load_model, trace_routing

_SUPPORTED_PRUNE_METHODS = ("traditional", "btx")
_TRADITIONAL_EXPERT_RE = re.compile(r"^(.*\.mlp\.experts\.)(\d+)(\..+)$")
_BTX_EXPERT_RE = re.compile(r"^(.*\.experts\.expert_)(\d+)(\..+)$")


def _expert_names_from_config(config: Mapping[str, Any]) -> List[str]:
    """Returns deterministic expert names of length ``num_experts`` matching routing.py."""
    raw = list(config.get("expert_names") or [])
    n_experts = int(config.get("num_experts", len(raw)))
    names = raw[:n_experts] + [f"expert {i}" for i in range(len(raw), n_experts)]
    return [f"{name} #{i}" if names.count(name) > 1 else name for i, name in enumerate(names)]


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


def _read_and_slice_rows(path: str, name: str, keep_indices: torch.Tensor) -> torch.Tensor:
    with safe_open(path, framework="pt", device="cpu") as handle:
        tensor = handle.get_tensor(name)
    return tensor.index_select(0, keep_indices).contiguous()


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


def _resolve_drop_index(
    spec: Union[str, int],
    canonical_names: Sequence[str],
    raw_names: Sequence[str],
    model_ids: Sequence[str],
) -> int:
    """Resolves an expert name or index to its integer slot in ``0..num_experts-1``."""
    if isinstance(spec, bool):
        raise ValueError(f"Invalid expert identifier: {spec!r}")
    if isinstance(spec, str) and spec in canonical_names:
        return canonical_names.index(spec)

    idx: Optional[int] = None
    if isinstance(spec, int):
        idx = spec
    elif isinstance(spec, str) and spec.strip().isdigit():
        idx = int(spec.strip())
    if idx is not None:
        if 0 <= idx < len(canonical_names):
            return idx
        raise ValueError(
            f"Expert index {idx} is out of range for {len(canonical_names)} experts "
            f"({list(canonical_names)})"
        )

    if isinstance(spec, str):
        for candidate_list in (raw_names, model_ids):
            matches = [i for i, val in enumerate(candidate_list) if val == spec]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise ValueError(
                    f"Expert identifier {spec!r} is ambiguous (matches indices {matches}); "
                    f"use one of {[canonical_names[i] for i in matches]} or an integer index"
                )

    raise ValueError(
        f"Unknown expert {spec!r}; expected one of {list(canonical_names)} "
        f"or an index in 0..{len(canonical_names) - 1}"
    )


def analyze_experts(
    model_dir: str,
    prompts: List[str],
    *,
    threshold: float = 0.01,
    device: Optional[str] = None,
    max_length: int = 512,
) -> Dict[str, Any]:
    """
    Runs routing traces across ``prompts`` to measure per-expert average load,
    normalized routing entropy, and identify under-utilized (dead) experts.

    Parameters
    ----------
    model_dir: str
        Local directory (or Hub id) of a MixtureKit MoE model.
    prompts: list of str
        Non-empty list of evaluation prompts to trace.
    threshold: float, default=0.01
        Experts with average load strictly below ``threshold`` are flagged as dead.
    device: str, optional
        Device for inference (defaults to CUDA -> MPS -> CPU).
    max_length: int, default=512
        Maximum token sequence length per prompt.

    Returns
    -------
    dict
        Report dict with keys: ``model_dir``, ``moe_method``, ``experts``,
        ``expert_load``, ``mean_entropy``, ``threshold``, ``dead_experts``, ``num_prompts``.
    """
    if (
        not isinstance(prompts, (list, tuple))
        or not prompts
        or not all(isinstance(p, str) and p.strip() for p in prompts)
    ):
        raise ValueError("prompts must be a non-empty list of non-empty strings")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not (0.0 <= float(threshold) <= 1.0)
    ):
        raise ValueError(f"threshold must be a finite number in [0.0, 1.0], got {threshold!r}")
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
        raise ValueError(f"max_length must be a positive integer, got {max_length!r}")

    model, tokenizer = load_model(model_dir, device=device)
    try:
        config = model.config
        moe_method = getattr(config, "moe_method", None)
        text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
        max_pos = getattr(text_cfg, "max_position_embeddings", None) or getattr(
            text_cfg, "n_positions", None
        )
        effective_max_length = min(max_length, int(max_pos)) if max_pos is not None else max_length

        experts: List[str] = []
        prompt_loads: List[torch.Tensor] = []
        entropies: List[float] = []

        for prompt in prompts:
            trace = trace_routing(model, tokenizer, prompt, max_length=effective_max_length)
            if not experts:
                experts = list(trace.experts)
            layer_load = trace.layer_load()
            if layer_load.numel() > 0:
                prompt_loads.append(layer_load.mean(dim=0))
            else:
                prompt_loads.append(torch.zeros(len(experts), dtype=torch.float))
            entropies.append(float(trace.mean_entropy()))
    finally:
        del model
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

    avg_load = torch.stack(prompt_loads, dim=0).mean(dim=0).tolist()
    expert_load = {name: float(val) for name, val in zip(experts, avg_load)}
    mean_entropy = float(sum(entropies) / len(entropies)) if entropies else 0.0
    dead_experts = [name for name, val in zip(experts, avg_load) if val < threshold]

    return {
        "model_dir": model_dir,
        "moe_method": moe_method,
        "experts": experts,
        "expert_load": expert_load,
        "mean_entropy": mean_entropy,
        "threshold": float(threshold),
        "dead_experts": dead_experts,
        "num_prompts": len(prompts),
    }


def _collect_routed_prefixes(all_keys: Sequence[str], moe_method: str) -> set:
    """Finds module prefixes that own routed experts so only real router tensors are sliced."""
    prefixes = set()
    if moe_method == "traditional":
        for key in all_keys:
            match = _TRADITIONAL_EXPERT_RE.match(key)
            if match:
                # "<prefix>.mlp.experts." -> "<prefix>.mlp"
                prefixes.add(match.group(1)[: -len(".experts.")])
    else:
        for key in all_keys:
            match = _BTX_EXPERT_RE.match(key)
            if match:
                # "<prefix>.experts.expert_" -> "<prefix>"
                prefixes.add(match.group(1)[: -len(".experts.expert_")])
    return prefixes


def _is_router_tensor_to_slice(
    key: str,
    shape: Tuple[int, ...],
    old_num_experts: int,
    routed_prefixes: set,
    moe_method: str,
) -> bool:
    if not shape or shape[0] != old_num_experts:
        return False
    if key.endswith(".shared_expert_gate.weight") or key.endswith(".shared_expert_gate.bias"):
        return False

    if key.endswith(".e_score_correction_bias"):
        prefix = key.rsplit(".e_score_correction_bias", 1)[0]
        if routed_prefixes:
            return prefix in routed_prefixes
        return moe_method == "btx" or prefix.endswith(".mlp")

    if key.endswith(".gate.weight") or key.endswith(".gate.bias"):
        prefix = key.rsplit(".gate.", 1)[0]
        if routed_prefixes:
            return prefix in routed_prefixes
        return moe_method == "btx" or prefix.endswith(".mlp")

    return False


def _slice_if_matching_length(values: Any, old_len: int, kept_indices: Sequence[int]) -> Any:
    if isinstance(values, list) and len(values) == old_len:
        return [values[i] for i in kept_indices]
    return values


def prune_experts(
    model_dir: str,
    output_dir: str,
    *,
    drop_experts: Optional[List[Union[str, int]]] = None,
    prompts: Optional[List[str]] = None,
    threshold: float = 0.01,
    device: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Prunes unused or explicitly selected experts from a MixtureKit ``traditional`` or
    ``btx`` MoE checkpoint and streams the compacted checkpoint to ``output_dir``.

    Parameters
    ----------
    model_dir: str
        Local directory of the source MixtureKit checkpoint.
    output_dir: str
        Destination directory for the pruned checkpoint.
    drop_experts: list of str or int, optional
        Explicit expert names or indices to remove. Mutually exclusive with ``prompts``.
    prompts: list of str, optional
        Evaluation prompts used with :func:`analyze_experts` to auto-detect dead experts
        whose average routing load falls below ``threshold``.
    threshold: float, default=0.01
        Load threshold for dead-expert auto-detection when ``prompts`` is provided.
    device: str, optional
        Device for routing analysis when ``prompts`` is provided.
    dry_run: bool, default=False
        If True, computes and returns the pruning plan without writing any files.

    Returns
    -------
    dict
        Summary dict with keys: ``output_dir``, ``kept_experts``, ``dropped_experts``,
        ``old_num_experts``, ``new_num_experts``, ``num_experts_per_tok``, ``dry_run``.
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
            "Expert pruning is not supported for BTS models (moe_method='bts' uses coupled "
            "parallel streams and stitch layers; supported methods: 'traditional', 'btx')."
        )
    if moe_method not in _SUPPORTED_PRUNE_METHODS:
        raise ValueError(
            f"Unsupported moe_method {moe_method!r} in {model_dir}; "
            f"expected one of {_SUPPORTED_PRUNE_METHODS}"
        )

    if drop_experts is None and prompts is None:
        raise ValueError("Specify either drop_experts or prompts to determine which experts to prune")
    if drop_experts is not None and prompts is not None:
        raise ValueError("Specify either drop_experts or prompts, not both")

    old_num_experts = int(config.get("num_experts", 0))
    if old_num_experts < 2:
        raise ValueError(f"Cannot prune a model with num_experts={old_num_experts}")

    canonical_names = _expert_names_from_config(config)
    raw_names = list(config.get("expert_names") or [])
    model_ids = list(config.get("expert_model_ids") or [])

    if drop_experts is not None:
        if not isinstance(drop_experts, (list, tuple)):
            raise ValueError("drop_experts must be a list of expert names or indices")
        drop_indices = sorted(
            {
                _resolve_drop_index(spec, canonical_names, raw_names, model_ids)
                for spec in drop_experts
            }
        )
    else:
        assert prompts is not None
        report = analyze_experts(model_dir, prompts, threshold=threshold, device=device)
        dead_set = set(report["dead_experts"])
        drop_indices = [
            idx for idx, name in enumerate(report["experts"]) if name in dead_set
        ]

    drop_set = set(drop_indices)
    kept_indices = [i for i in range(old_num_experts) if i not in drop_set]
    new_num_experts = len(kept_indices)

    if new_num_experts < 2:
        raise ValueError(
            f"Pruning {len(drop_indices)} expert(s) out of {old_num_experts} would leave "
            f"{new_num_experts} expert(s); at least 2 experts must remain for a valid MoE."
        )

    old_top_k = int(config.get("num_experts_per_tok", 2))
    new_top_k = min(old_top_k, new_num_experts)
    kept_experts = [canonical_names[i] for i in kept_indices]
    dropped_experts = [canonical_names[i] for i in drop_indices]

    summary = {
        "output_dir": output_dir,
        "kept_experts": kept_experts,
        "dropped_experts": dropped_experts,
        "old_num_experts": old_num_experts,
        "new_num_experts": new_num_experts,
        "num_experts_per_tok": new_top_k,
        "dry_run": bool(dry_run),
    }
    if dry_run:
        return summary

    if not isinstance(output_dir, str) or not output_dir.strip():
        raise ValueError(f"output_dir must be a non-empty path string, got {output_dir!r}")
    if os.path.exists(output_dir) and not os.path.isdir(output_dir):
        raise ValueError(f"{output_dir} exists and is not a directory")
    real_model = os.path.realpath(model_dir)
    real_out = os.path.realpath(output_dir)
    try:
        is_ancestor = os.path.commonpath([real_out, real_model]) == real_out
    except ValueError:
        is_ancestor = False
    if real_out == real_model or is_ancestor:
        raise ValueError(
            f"output_dir ({output_dir}) must be a different directory from model_dir ({model_dir})"
        )

    weight_files = _weight_files(model_dir)
    all_keys: List[str] = []
    shard_meta: List[Tuple[str, List[Tuple[str, Tuple[int, ...], torch.dtype]]]] = []
    for file in weight_files:
        path = os.path.join(model_dir, file)
        items = []
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                info = handle.get_slice(key)
                shape = tuple(info.get_shape())
                dtype = _FROM_SAFETENSORS[info.get_dtype()]
                all_keys.append(key)
                items.append((key, shape, dtype))
        shard_meta.append((path, items))

    routed_prefixes = _collect_routed_prefixes(all_keys, moe_method)
    old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(kept_indices)}
    keep_tensor = torch.tensor(kept_indices, dtype=torch.long)
    expert_re = _TRADITIONAL_EXPERT_RE if moe_method == "traditional" else _BTX_EXPERT_RE

    entries = []
    for path, items in shard_meta:
        for key, shape, dtype in items:
            match = expert_re.match(key)
            if match:
                old_idx = int(match.group(2))
                if old_idx not in old_to_new:
                    continue
                new_key = f"{match.group(1)}{old_to_new[old_idx]}{match.group(3)}"
                entries.append((
                    new_key,
                    shape,
                    dtype,
                    lambda p=path, k=key: _read_tensor(p, k),
                ))
                continue

            if _is_router_tensor_to_slice(key, shape, old_num_experts, routed_prefixes, moe_method):
                new_shape = (new_num_experts, *shape[1:])
                entries.append((
                    key,
                    new_shape,
                    dtype,
                    lambda p=path, k=key, idx=keep_tensor: _read_and_slice_rows(p, k, idx),
                ))
                continue

            entries.append((
                key,
                shape,
                dtype,
                lambda p=path, k=key: _read_tensor(p, k),
            ))

    new_config = copy.deepcopy(config)
    new_config["num_experts"] = new_num_experts
    new_config["num_experts_per_tok"] = new_top_k
    if (
        isinstance(new_config.get("expert_names"), list)
        and len(new_config["expert_names"]) == old_num_experts
    ):
        new_config["expert_names"] = [new_config["expert_names"][i] for i in kept_indices]
    else:
        new_config["expert_names"] = kept_experts
    if "expert_model_ids" in new_config:
        new_config["expert_model_ids"] = _slice_if_matching_length(
            new_config["expert_model_ids"], old_num_experts, kept_indices
        )
    if "expert_is_local" in new_config:
        new_config["expert_is_local"] = _slice_if_matching_length(
            new_config["expert_is_local"], old_num_experts, kept_indices
        )
    if "experts" in new_config:
        new_config["experts"] = _slice_if_matching_length(
            new_config["experts"], old_num_experts, kept_indices
        )

    mk_config_src = os.path.join(model_dir, "mixturekit_config.json")
    updated_mk_config: Optional[Dict[str, Any]] = None
    if os.path.isfile(mk_config_src):
        with open(mk_config_src, "r", encoding="utf-8") as f:
            mk_config = json.load(f)
        if isinstance(mk_config, dict):
            updated_mk_config = copy.deepcopy(mk_config)
            if "experts" in updated_mk_config:
                updated_mk_config["experts"] = _slice_if_matching_length(
                    updated_mk_config["experts"], old_num_experts, kept_indices
                )
            if "expert_weights" in updated_mk_config:
                updated_mk_config["expert_weights"] = _slice_if_matching_length(
                    updated_mk_config["expert_weights"], old_num_experts, kept_indices
                )
            if "num_experts" in updated_mk_config:
                updated_mk_config["num_experts"] = new_num_experts
            if "num_splits" in updated_mk_config:
                updated_mk_config["num_splits"] = new_num_experts
            if "num_experts_per_tok" in updated_mk_config:
                updated_mk_config["num_experts_per_tok"] = new_top_k

    output_abs = os.path.abspath(output_dir)
    parent_dir = os.path.dirname(output_abs)
    os.makedirs(parent_dir, exist_ok=True)
    staging_dir = tempfile.mkdtemp(prefix=".mixturekit-prune-", dir=parent_dir)
    try:
        write_safetensors(staging_dir, entries)
        _copy_non_weight_files(
            model_dir,
            staging_dir,
            skip=("config.json", "mixturekit_config.json"),
        )
        with open(os.path.join(staging_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(new_config, f, indent=1)
        if updated_mk_config is not None:
            with open(
                os.path.join(staging_dir, "mixturekit_config.json"), "w", encoding="utf-8"
            ) as f:
                json.dump(updated_mk_config, f, indent=2)
        _make_tokenizer_config_portable(staging_dir)
        _commit_staged_dir(staging_dir, output_abs)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    return summary
