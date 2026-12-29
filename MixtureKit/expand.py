"""
Progressive Expert Expansion (arXiv 2026) for MixtureKit MoE checkpoints.

Expands the expert capacity of a ``traditional`` or ``btx`` MixtureKit MoE checkpoint
by cloning selected (or highest-load bottleneck) experts into new expert slots with
tiny deterministic seeded Gaussian symmetry-breaking perturbations and duplicating
the corresponding router gate rows (and router bias entries when present) so initial
routing affinity is preserved for continued pre-training or fine-tuning.

    from MixtureKit.expand import expand_experts

    plan = expand_experts(
        "models_merge/my_moe",
        "models_merge/my_moe_expanded",
        add_experts=2,
        prompts=["Explain quantum entanglement.", "Write a Python binary search."],
        noise_std=1e-4,
    )
"""

from __future__ import annotations

import copy
from functools import partial
import gc
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
from safetensors import safe_open

from ._streaming import _FROM_SAFETENSORS, _parse_size, write_safetensors
from .MoeExperts import _make_tokenizer_config_portable
from .routing import load_model, trace_routing

_SUPPORTED_EXPAND_METHODS = ("traditional", "btx")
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


def _expansion_tensor_seed(seed: int, tensor_name: str) -> int:
    """Derives a deterministic cross-process 63-bit seed from ``(seed, tensor_name)``."""
    payload = f"{seed}:{tensor_name}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def _read_and_perturb_tensor(
    path: str,
    src_key: str,
    dst_key: str,
    noise_std: float,
    seed: int,
) -> torch.Tensor:
    tensor = _read_tensor(path, src_key)
    if noise_std == 0.0 or not tensor.is_floating_point() or tensor.numel() == 0:
        return tensor.clone().contiguous()
    orig_dtype = tensor.dtype
    tensor_seed = _expansion_tensor_seed(seed, dst_key)
    gen = torch.Generator(device="cpu").manual_seed(tensor_seed)
    noise = torch.randn(tensor.shape, generator=gen, dtype=torch.float32) * float(noise_std)
    return (tensor.detach().cpu().float() + noise).to(orig_dtype).contiguous()


def _read_and_expand_router_rows(
    path: str,
    name: str,
    row_indices: torch.Tensor,
) -> torch.Tensor:
    tensor = _read_tensor(path, name)
    return tensor.index_select(0, row_indices).contiguous()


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


def _resolve_expert_index(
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


def _collect_routed_prefixes(all_keys: Sequence[str], moe_method: str) -> set:
    """Finds module prefixes that own routed experts so only real router tensors are expanded."""
    prefixes = set()
    if moe_method == "traditional":
        for key in all_keys:
            match = _TRADITIONAL_EXPERT_RE.match(key)
            if match:
                prefixes.add(match.group(1)[: -len(".experts.")])
    else:
        for key in all_keys:
            match = _BTX_EXPERT_RE.match(key)
            if match:
                prefixes.add(match.group(1)[: -len(".experts.expert_")])
    return prefixes


def _is_router_tensor_to_expand(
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


def _is_compressed_config(config: Mapping[str, Any]) -> bool:
    if config.get("expert_compression"):
        return True
    text_cfg = config.get("text_config")
    if isinstance(text_cfg, Mapping) and text_cfg.get("expert_compression"):
        return True
    return False


def _compute_average_expert_loads(
    model_dir: str,
    prompts: Sequence[str],
    *,
    device: Optional[str] = None,
    max_length: int = 512,
) -> List[float]:
    """Runs ``trace_routing`` over ``prompts`` and returns per-expert average routing loads."""
    model, tokenizer = load_model(model_dir, device=device)
    try:
        config = model.config
        text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
        max_pos = getattr(text_cfg, "max_position_embeddings", None) or getattr(
            text_cfg, "n_positions", None
        )
        effective_max_length = min(max_length, int(max_pos)) if max_pos is not None else max_length

        prompt_loads: List[torch.Tensor] = []
        n_experts = int(getattr(config, "num_experts", 0))
        for prompt in prompts:
            trace = trace_routing(model, tokenizer, prompt, max_length=effective_max_length)
            layer_load = trace.layer_load()
            if layer_load.numel() > 0:
                prompt_loads.append(layer_load.mean(dim=0).detach().cpu().float())
            else:
                prompt_loads.append(torch.zeros(len(trace.experts) or n_experts, dtype=torch.float))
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

    return [float(v) for v in torch.stack(prompt_loads, dim=0).mean(dim=0).tolist()]


def _extend_if_matching_length(
    values: Any,
    old_len: int,
    source_indices: Sequence[int],
    *,
    added_names: Optional[Sequence[str]] = None,
) -> Any:
    if not (isinstance(values, list) and len(values) == old_len):
        return values
    extended = copy.deepcopy(values)
    for k, src_idx in enumerate(source_indices):
        item = copy.deepcopy(values[src_idx])
        if added_names is not None and isinstance(item, dict) and "expert_name" in item:
            item["expert_name"] = added_names[k]
        extended.append(item)
    return extended


def expand_experts(
    model_dir: str,
    output_dir: str,
    *,
    add_experts: Optional[int] = None,
    source_experts: Optional[Sequence[Union[str, int]]] = None,
    prompts: Optional[Sequence[str]] = None,
    noise_std: float = 1e-4,
    seed: int = 42,
    device: Optional[str] = None,
    max_shard_size: Union[int, str] = 5 * 1024**3,
) -> Dict[str, Any]:
    """
    Expands a MixtureKit ``traditional`` or ``btx`` MoE checkpoint by cloning selected
    or highest-load experts into new slots with tiny deterministic Gaussian symmetry-
    breaking perturbations and duplicating their router rows.

    Parameters
    ----------
    model_dir: str
        Local directory of the source MixtureKit checkpoint.
    output_dir: str
        Destination directory for the expanded checkpoint.
    add_experts: int, optional
        Number of new experts to add (``>= 1``). Defaults to ``len(source_experts)``
        when ``source_experts`` is provided, or ``1`` otherwise. When both
        ``add_experts`` and ``source_experts`` are specified, their lengths must match.
    source_experts: sequence of str or int, optional
        Explicit source expert names or indices to clone into the new expert slots.
        Mutually exclusive with ``prompts``.
    prompts: sequence of str, optional
        Evaluation prompts used with :func:`trace_routing` to rank experts by routing
        load and duplicate the highest-load bottleneck experts (cycling if
        ``add_experts > num_experts``). Mutually exclusive with ``source_experts``.
    noise_std: float, default=1e-4
        Standard deviation of the deterministic seeded FP32 Gaussian noise added to
        cloned expert weights (cast back to original dtype). Set to ``0.0`` for exact
        unperturbed clones.
    seed: int, default=42
        Random seed for deterministic per-tensor perturbation.
    device: str, optional
        Device for routing analysis when ``prompts`` is provided.
    max_shard_size: int or str, default=5 GiB
        Maximum size of each output safetensors shard.

    Returns
    -------
    dict
        Summary dict with keys: ``output_dir``, ``old_num_experts``,
        ``new_num_experts``, ``added_experts``, ``source_experts``, ``noise_std``.
    """
    # ------------------------------------------------------------------
    # 1. Validate arguments and checkpoint config
    # ------------------------------------------------------------------
    if not isinstance(model_dir, str) or not os.path.isdir(model_dir):
        raise ValueError(f"model_dir is not an existing local directory: {model_dir!r}")

    if source_experts is not None and prompts is not None:
        raise ValueError("Specify either source_experts or prompts, not both")

    if add_experts is not None:
        if isinstance(add_experts, bool) or not isinstance(add_experts, int) or add_experts < 1:
            raise ValueError(f"add_experts must be an integer >= 1, got {add_experts!r}")

    if (
        isinstance(noise_std, bool)
        or not isinstance(noise_std, (int, float))
        or not math.isfinite(noise_std)
        or float(noise_std) < 0.0
    ):
        raise ValueError(
            f"noise_std must be a non-negative finite number, got {noise_std!r}"
        )
    noise_std_f = float(noise_std)

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    _parse_size(max_shard_size)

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

    config_file = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_file):
        raise ValueError(f"{model_dir} is not a model directory (no config.json)")
    with open(config_file, "r", encoding="utf-8") as f:
        config = json.load(f)

    moe_method = config.get("moe_method")
    if moe_method == "bts":
        raise ValueError(
            "Expert expansion is not supported for BTS models (moe_method='bts' uses coupled "
            "parallel streams and stitch layers; supported methods: 'traditional', 'btx')."
        )
    if moe_method not in _SUPPORTED_EXPAND_METHODS:
        raise ValueError(
            f"Unsupported moe_method {moe_method!r} in {model_dir}; "
            f"expected one of {_SUPPORTED_EXPAND_METHODS}"
        )

    if _is_compressed_config(config):
        raise ValueError(
            f"Expert expansion is not supported for compressed checkpoints "
            f"(expert_compression={config.get('expert_compression')!r} in {model_dir})."
        )

    old_num_experts = int(config.get("num_experts", 0))
    if old_num_experts < 1:
        raise ValueError(f"Cannot expand a model with num_experts={old_num_experts}")

    canonical_names = _expert_names_from_config(config)
    raw_names = list(config.get("expert_names") or [])
    model_ids = list(config.get("expert_model_ids") or [])

    # ------------------------------------------------------------------
    # 2. Select source expert indices to duplicate
    # ------------------------------------------------------------------
    if source_experts is not None:
        if (
            isinstance(source_experts, (str, bytes))
            or not isinstance(source_experts, Sequence)
            or len(source_experts) == 0
        ):
            raise ValueError(
                "source_experts must be a non-empty sequence of expert names or indices"
            )
        resolved = [
            _resolve_expert_index(spec, canonical_names, raw_names, model_ids)
            for spec in source_experts
        ]
        if add_experts is not None and len(resolved) != add_experts:
            raise ValueError(
                f"Length of source_experts ({len(resolved)}) must match add_experts ({add_experts})"
            )
        n_add = len(resolved)
        source_indices = resolved
    elif prompts is not None:
        if (
            isinstance(prompts, (str, bytes))
            or not isinstance(prompts, Sequence)
            or len(prompts) == 0
            or not all(isinstance(p, str) and p.strip() for p in prompts)
        ):
            raise ValueError("prompts must be a non-empty sequence of non-empty strings")
        n_add = 1 if add_experts is None else add_experts
        avg_loads = _compute_average_expert_loads(model_dir, prompts, device=device)
        if len(avg_loads) != old_num_experts:
            raise ValueError(
                f"Routing trace returned {len(avg_loads)} expert loads for "
                f"num_experts={old_num_experts}"
            )
        ranked_by_load = sorted(
            range(old_num_experts),
            key=lambda i: (-avg_loads[i], i),
        )
        source_indices = [ranked_by_load[k % old_num_experts] for k in range(n_add)]
    else:
        n_add = 1 if add_experts is None else add_experts
        source_indices = [k % old_num_experts for k in range(n_add)]

    new_num_experts = old_num_experts + n_add

    # Build added expert names (disambiguating only if an identical name already exists)
    base_names = (
        list(raw_names) if len(raw_names) == old_num_experts else list(canonical_names)
    )
    used_names = set(base_names)
    added_experts: List[str] = []
    for k, src_idx in enumerate(source_indices):
        src_name = base_names[src_idx]
        suffix_id = k
        candidate = f"{src_name}_exp{suffix_id}"
        while candidate in used_names:
            suffix_id += 1
            candidate = f"{src_name}_exp{suffix_id}"
        used_names.add(candidate)
        added_experts.append(candidate)

    source_expert_names = [canonical_names[src_idx] for src_idx in source_indices]

    # ------------------------------------------------------------------
    # 3. Inspect safetensors headers and plan streaming expansion
    # ------------------------------------------------------------------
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
                dtype_code = info.get_dtype()
                if dtype_code not in _FROM_SAFETENSORS:
                    raise ValueError(f"Unsupported safetensors dtype {dtype_code!r} for '{key}'")
                dtype = _FROM_SAFETENSORS[dtype_code]
                all_keys.append(key)
                items.append((key, shape, dtype))
        shard_meta.append((path, items))

    routed_prefixes = _collect_routed_prefixes(all_keys, moe_method)
    expert_re = _TRADITIONAL_EXPERT_RE if moe_method == "traditional" else _BTX_EXPERT_RE

    # Map each source expert index to all new expert slots cloned from it
    clones_for_source: Dict[int, List[int]] = {}
    for k, src_idx in enumerate(source_indices):
        clones_for_source.setdefault(src_idx, []).append(old_num_experts + k)

    router_row_indices = torch.tensor(
        list(range(old_num_experts)) + list(source_indices),
        dtype=torch.long,
    )

    entries: List[Tuple[str, Tuple[int, ...], torch.dtype, Any]] = []
    for path, items in shard_meta:
        for key, shape, dtype in items:
            match = expert_re.match(key)
            if match:
                prefix, idx_str, suffix = match.group(1), match.group(2), match.group(3)
                old_idx = int(idx_str)
                entries.append((key, shape, dtype, partial(_read_tensor, path, key)))
                for new_idx in clones_for_source.get(old_idx, ()):
                    new_key = f"{prefix}{new_idx}{suffix}"
                    entries.append(
                        (
                            new_key,
                            shape,
                            dtype,
                            partial(
                                _read_and_perturb_tensor,
                                path,
                                key,
                                new_key,
                                noise_std_f,
                                seed,
                            ),
                        )
                    )
                continue

            if _is_router_tensor_to_expand(
                key, shape, old_num_experts, routed_prefixes, moe_method
            ):
                new_shape = (new_num_experts, *shape[1:])
                entries.append(
                    (
                        key,
                        new_shape,
                        dtype,
                        partial(_read_and_expand_router_rows, path, key, router_row_indices),
                    )
                )
                continue

            entries.append((key, shape, dtype, partial(_read_tensor, path, key)))

    # ------------------------------------------------------------------
    # 4. Update config.json and mixturekit_config.json
    # ------------------------------------------------------------------
    new_config = copy.deepcopy(config)
    new_config["num_experts"] = new_num_experts
    new_config["expert_names"] = base_names + added_experts
    if "expert_model_ids" in new_config:
        new_config["expert_model_ids"] = _extend_if_matching_length(
            new_config["expert_model_ids"], old_num_experts, source_indices
        )
    if "expert_is_local" in new_config:
        new_config["expert_is_local"] = _extend_if_matching_length(
            new_config["expert_is_local"], old_num_experts, source_indices
        )
    if "expert_adapter_ids" in new_config:
        new_config["expert_adapter_ids"] = _extend_if_matching_length(
            new_config["expert_adapter_ids"], old_num_experts, source_indices
        )
    if "expert_adapter_is_local" in new_config:
        new_config["expert_adapter_is_local"] = _extend_if_matching_length(
            new_config["expert_adapter_is_local"], old_num_experts, source_indices
        )
    if "experts" in new_config:
        new_config["experts"] = _extend_if_matching_length(
            new_config["experts"],
            old_num_experts,
            source_indices,
            added_names=added_experts,
        )
    if "expert_intermediate_sizes" in new_config:
        new_config["expert_intermediate_sizes"] = _extend_if_matching_length(
            new_config["expert_intermediate_sizes"], old_num_experts, source_indices
        )
    if (
        isinstance(new_config.get("text_config"), dict)
        and "expert_intermediate_sizes" in new_config["text_config"]
    ):
        new_config["text_config"]["expert_intermediate_sizes"] = _extend_if_matching_length(
            new_config["text_config"]["expert_intermediate_sizes"],
            old_num_experts,
            source_indices,
        )

    mk_config_src = os.path.join(model_dir, "mixturekit_config.json")
    updated_mk_config: Optional[Dict[str, Any]] = None
    if os.path.isfile(mk_config_src):
        with open(mk_config_src, "r", encoding="utf-8") as f:
            mk_config = json.load(f)
        if isinstance(mk_config, dict):
            updated_mk_config = copy.deepcopy(mk_config)
            if "experts" in updated_mk_config:
                updated_mk_config["experts"] = _extend_if_matching_length(
                    updated_mk_config["experts"],
                    old_num_experts,
                    source_indices,
                    added_names=added_experts,
                )
            if "expert_weights" in updated_mk_config:
                updated_mk_config["expert_weights"] = _extend_if_matching_length(
                    updated_mk_config["expert_weights"], old_num_experts, source_indices
                )
            if "expert_intermediate_sizes" in updated_mk_config:
                updated_mk_config["expert_intermediate_sizes"] = _extend_if_matching_length(
                    updated_mk_config["expert_intermediate_sizes"],
                    old_num_experts,
                    source_indices,
                )
            if "num_experts" in updated_mk_config:
                updated_mk_config["num_experts"] = new_num_experts
            if "num_splits" in updated_mk_config:
                updated_mk_config["num_splits"] = new_num_experts

    # ------------------------------------------------------------------
    # 5. Stream weights and commit expanded checkpoint atomically
    # ------------------------------------------------------------------
    output_abs = os.path.abspath(output_dir)
    parent_dir = os.path.dirname(output_abs)
    os.makedirs(parent_dir, exist_ok=True)
    staging_dir = tempfile.mkdtemp(prefix=".mixturekit-expand-", dir=parent_dir)
    try:
        write_safetensors(staging_dir, entries, max_shard_size=max_shard_size)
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

    return {
        "output_dir": output_dir,
        "old_num_experts": old_num_experts,
        "new_num_experts": new_num_experts,
        "added_experts": added_experts,
        "source_experts": source_expert_names,
        "noise_std": noise_std_f,
    }
