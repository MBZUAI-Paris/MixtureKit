"""
D^2-MoE / MoE-SVD Delta-SVD Expert Compression for MixtureKit Traditional MoE checkpoints.

Decomposes every routed layer's SwiGLU/GeGLU expert MLP weights into a shared base MLP
plus low-rank per-expert delta factors:

    W_i ~= W_base + U_i @ V_i

where ``W_base`` is either the per-projection mean across experts (``base_strategy="mean"``)
or expert 0's weights (``base_strategy="expert_0"``), and ``(U_i, V_i)`` are the rank-``r``
truncated SVD factors of ``delta_i = W_i - W_base``.

Compression streams projection-by-projection so peak RAM stays bounded by a single
projection matrix rather than holding the full model in memory.

    from MixtureKit.compress import compress_experts_svd

    stats = compress_experts_svd(
        "models_merge/my_moe",
        "models_merge/my_moe_svd16",
        rank=16,
        base_strategy="mean",
    )
"""

from __future__ import annotations

import copy
from functools import partial
import gc
import json
import os
import re
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import transformers
from safetensors import safe_open

from ._streaming import _FROM_SAFETENSORS, _parse_size, write_safetensors
from .MoeExperts import _make_tokenizer_config_portable, write_modeling_files

_SUPPORTED_BASE_STRATEGIES = ("mean", "expert_0")
_SUPPORTED_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_EXPERT_WEIGHT_RE = re.compile(
    r"^(.*\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)
_EXPERT_BIAS_RE = re.compile(
    r"^(.*\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.bias$"
)
_ANY_EXPERT_KEY_RE = re.compile(r"^(.*\.mlp)\.experts\.(\d+)\.(.+)$")
_LAYER_INDEX_RE = re.compile(r"\.(?:layers|h|blocks)\.(\d+)\.mlp$")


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


def _copy_non_weight_files(
    src_dir: str,
    dst_dir: str,
    *,
    skip: Sequence[str] = (),
    skip_modeling: bool = False,
) -> None:
    """Copies tokenizer, generation config, and metadata files from ``src_dir`` to ``dst_dir``."""
    skip_set = set(skip)
    for entry in os.listdir(src_dir):
        if entry in skip_set:
            continue
        if entry.startswith(".mixturekit-"):
            continue
        if entry == "model.safetensors.index.json" or entry.endswith(".safetensors"):
            continue
        if skip_modeling and (
            (entry.startswith("modeling_") or entry.startswith("configuration_"))
            and entry.endswith(".py")
        ):
            continue
        src_path = os.path.join(src_dir, entry)
        dst_path = os.path.join(dst_dir, entry)
        if os.path.isfile(src_path):
            shutil.copy2(src_path, dst_path)


def _layer_sort_key(mlp_prefix: str) -> Tuple[int, str]:
    match = _LAYER_INDEX_RE.search(mlp_prefix)
    if match:
        return (int(match.group(1)), mlp_prefix)
    return (10**9, mlp_prefix)


def _has_heterogeneous_widths(config: Dict[str, Any]) -> bool:
    for container in (
        config,
        config.get("text_config") if isinstance(config.get("text_config"), dict) else None,
    ):
        if container is None:
            continue
        sizes = container.get("expert_intermediate_sizes")
        if isinstance(sizes, list) and len(set(int(s) for s in sizes)) > 1:
            return True
    return False


def _is_already_compressed(config: Dict[str, Any]) -> bool:
    if config.get("expert_compression"):
        return True
    text_cfg = config.get("text_config")
    if isinstance(text_cfg, dict) and text_cfg.get("expert_compression"):
        return True
    return False


class _DeltaSVDGroupCache:
    """
    Streaming 1-projection cache for Delta-SVD compression.

    Holds at most a single projection's ``W_base`` (FP32) and the currently active
    expert's ``v`` factor so peak memory remains O(single weight matrix).
    """

    def __init__(
        self,
        groups: Dict[Tuple[str, str], List[Tuple[str, str, Tuple[int, ...], torch.dtype]]],
        rank: int,
        base_strategy: str,
    ):
        self._groups = groups
        self._rank = rank
        self._base_strategy = base_strategy
        self._active_group: Optional[Tuple[str, str]] = None
        self._base_fp32: Optional[torch.Tensor] = None
        self._pending_v: Dict[Tuple[Tuple[str, str], int], torch.Tensor] = {}
        self.relative_errors: List[float] = []

    def _compute_base(self, group_key: Tuple[str, str]) -> Tuple[torch.Tensor, torch.dtype]:
        sources = self._groups[group_key]
        orig_dtype = sources[0][3]
        if self._base_strategy == "expert_0":
            path0, key0, _, _ = sources[0]
            base_fp32 = _read_tensor(path0, key0).detach().cpu().float()
        else:
            shape = sources[0][2]
            acc = torch.zeros(shape, dtype=torch.float32)
            for path, key, _, _ in sources:
                acc.add_(_read_tensor(path, key).detach().cpu().float())
            acc.div_(float(len(sources)))
            base_fp32 = acc
        base_stored = base_fp32.to(orig_dtype).contiguous()
        self._active_group = group_key
        # Subtract the stored representation so any bf16/fp16 base rounding is absorbed by deltas
        self._base_fp32 = base_stored.float()
        self._pending_v.clear()
        return base_stored, orig_dtype

    def get_base(self, group_key: Tuple[str, str]) -> torch.Tensor:
        base_stored, _ = self._compute_base(group_key)
        return base_stored

    def _decompose_expert(
        self, group_key: Tuple[str, str], expert_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._active_group != group_key or self._base_fp32 is None:
            self._compute_base(group_key)
        assert self._base_fp32 is not None

        path, key, _, orig_dtype = self._groups[group_key][expert_idx]
        w_fp32 = _read_tensor(path, key).detach().cpu().float()
        delta = w_fp32 - self._base_fp32

        u, s, vh = torch.linalg.svd(delta, full_matrices=False)
        r = min(self._rank, int(s.numel()))
        u_factor = (u[:, :r] * s[:r]).to(orig_dtype).contiguous()
        v_factor = vh[:r, :].to(orig_dtype).contiguous()

        recon = u_factor.float() @ v_factor.float()
        err_num = torch.linalg.norm(delta - recon).item()
        denom = max(torch.linalg.norm(w_fp32).item(), 1e-12)
        self.relative_errors.append(float(err_num / denom))

        return u_factor, v_factor

    def get_u(self, group_key: Tuple[str, str], expert_idx: int) -> torch.Tensor:
        u_factor, v_factor = self._decompose_expert(group_key, expert_idx)
        self._pending_v[(group_key, expert_idx)] = v_factor
        return u_factor

    def get_v(self, group_key: Tuple[str, str], expert_idx: int) -> torch.Tensor:
        cache_key = (group_key, expert_idx)
        v_factor = self._pending_v.pop(cache_key, None)
        if v_factor is None:
            _, v_factor = self._decompose_expert(group_key, expert_idx)
        if expert_idx == len(self._groups[group_key]) - 1 and not self._pending_v:
            self._base_fp32 = None
            self._active_group = None
        return v_factor

    def clear(self) -> None:
        self._active_group = None
        self._base_fp32 = None
        self._pending_v.clear()


def _compute_base_bias(
    sources: Sequence[Tuple[str, str, Tuple[int, ...], torch.dtype]],
    base_strategy: str,
) -> torch.Tensor:
    orig_dtype = sources[0][3]
    if base_strategy == "expert_0":
        path0, key0, _, _ = sources[0]
        return _read_tensor(path0, key0).detach().cpu().to(orig_dtype).contiguous()
    acc = torch.zeros(sources[0][2], dtype=torch.float32)
    for path, key, _, _ in sources:
        acc.add_(_read_tensor(path, key).detach().cpu().float())
    acc.div_(float(len(sources)))
    return acc.to(orig_dtype).contiguous()


def compress_experts_svd(
    model_dir: str,
    output_dir: str,
    *,
    rank: int = 16,
    base_strategy: str = "mean",
    max_shard_size: Union[int, str] = 5 * 1024**3,
) -> Dict[str, Any]:
    """
    Compresses a MixtureKit Traditional MoE checkpoint using D^2-MoE / MoE-SVD
    Delta-SVD decomposition and writes the compressed checkpoint atomically to
    ``output_dir``.

    For each routed layer ``L`` and each SwiGLU projection
    ``p in ("gate_proj", "up_proj", "down_proj")``, computes a shared base weight
    ``W_base`` (mean across experts or expert 0) and low-rank SVD delta factors
    ``(u, v)`` of rank ``r = min(rank, min(out_features, in_features))`` for every
    expert ``i``, emitting:
      - ``<mlp_prefix>.base_mlp.<p>.weight``
      - ``<mlp_prefix>.experts.<i>.<p>.u``
      - ``<mlp_prefix>.experts.<i>.<p>.v``

    Parameters
    ----------
    model_dir: str
        Local directory of the source Traditional MoE MixtureKit checkpoint.
    output_dir: str
        Destination directory for the compressed checkpoint.
    rank: int, default=16
        Target SVD truncation rank for per-expert deltas (must be an int >= 1).
    base_strategy: str, default="mean"
        Shared base weight strategy: ``"mean"`` (mean across all experts) or
        ``"expert_0"`` (expert 0's weight matrix).
    max_shard_size: int or str, default=5 GiB
        Maximum size of each output safetensors shard.

    Returns
    -------
    dict
        Compression statistics dict with keys: ``output_dir``, ``rank``,
        ``base_strategy``, ``num_experts``, ``num_layers``,
        ``original_expert_bytes``, ``compressed_expert_bytes``,
        ``expert_compression_ratio`` (``original_expert_bytes / compressed_expert_bytes``),
        and ``mean_relative_error``.
    """
    # ------------------------------------------------------------------
    # 1. Validate arguments and checkpoint config
    # ------------------------------------------------------------------
    if not isinstance(model_dir, str) or not os.path.isdir(model_dir):
        raise ValueError(f"model_dir is not an existing local directory: {model_dir!r}")

    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError(f"rank must be an integer >= 1, got {rank!r}")

    if base_strategy not in _SUPPORTED_BASE_STRATEGIES:
        raise ValueError(
            f"Unsupported base_strategy {base_strategy!r}; "
            f"expected one of {_SUPPORTED_BASE_STRATEGIES}"
        )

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
    if moe_method != "traditional":
        raise ValueError(
            f"Delta-SVD expert compression only supports Traditional MoE checkpoints "
            f"(moe_method='traditional'), got moe_method={moe_method!r} in {model_dir}."
        )

    if _is_already_compressed(config):
        raise ValueError(
            f"{model_dir} is already compressed (expert_compression="
            f"{config.get('expert_compression')!r}); cannot compress an already-compressed checkpoint."
        )

    if _has_heterogeneous_widths(config):
        raise ValueError(
            f"Delta-SVD expert compression requires homogeneous expert MLP dimensions across "
            f"experts; {model_dir} has heterogeneous expert_intermediate_sizes."
        )

    num_experts = int(config.get("num_experts", 0))
    if num_experts < 1:
        raise ValueError(f"Invalid num_experts={num_experts} in {model_dir}")

    model_type = config.get("model_type")
    if not isinstance(model_type, str) or not model_type.strip():
        raise ValueError(f"{model_dir} config.json is missing a valid 'model_type'")

    base_model_class = config.get("base_model_class")
    if not isinstance(base_model_class, str) or not base_model_class.strip():
        raise ValueError(
            f"{model_dir} config.json is missing 'base_model_class'; "
            "upgrade the checkpoint with upgrade_checkpoint() first."
        )
    model_cls = getattr(transformers, base_model_class, None)
    if model_cls is None:
        raise ValueError(
            f"{model_dir} uses base_model_class={base_model_class!r}, which is not "
            f"available in transformers {transformers.__version__}."
        )
    config_class = model_cls.config_class.__name__

    # ------------------------------------------------------------------
    # 2. Inspect safetensors headers without loading weights into RAM
    # ------------------------------------------------------------------
    weight_files = _weight_files(model_dir)
    non_expert_items: List[Tuple[str, Tuple[int, ...], torch.dtype, str]] = []
    weight_groups_raw: Dict[Tuple[str, str], Dict[int, Tuple[str, str, Tuple[int, ...], torch.dtype]]] = {}
    bias_groups_raw: Dict[Tuple[str, str], Dict[int, Tuple[str, str, Tuple[int, ...], torch.dtype]]] = {}

    for file in weight_files:
        path = os.path.join(model_dir, file)
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                info = handle.get_slice(key)
                shape = tuple(info.get_shape())
                dtype_code = info.get_dtype()
                if dtype_code not in _FROM_SAFETENSORS:
                    raise ValueError(f"Unsupported safetensors dtype {dtype_code!r} for '{key}'")
                dtype = _FROM_SAFETENSORS[dtype_code]

                w_match = _EXPERT_WEIGHT_RE.match(key)
                if w_match:
                    mlp_prefix, idx_str, proj = w_match.group(1), w_match.group(2), w_match.group(3)
                    expert_idx = int(idx_str)
                    weight_groups_raw.setdefault((mlp_prefix, proj), {})[expert_idx] = (
                        path,
                        key,
                        shape,
                        dtype,
                    )
                    continue

                b_match = _EXPERT_BIAS_RE.match(key)
                if b_match:
                    mlp_prefix, idx_str, proj = b_match.group(1), b_match.group(2), b_match.group(3)
                    expert_idx = int(idx_str)
                    bias_groups_raw.setdefault((mlp_prefix, proj), {})[expert_idx] = (
                        path,
                        key,
                        shape,
                        dtype,
                    )
                    continue

                any_match = _ANY_EXPERT_KEY_RE.match(key)
                if any_match:
                    suffix = any_match.group(3)
                    if suffix.endswith(".u") or suffix.endswith(".v"):
                        raise ValueError(
                            f"{model_dir} already contains Delta-SVD factor tensor '{key}'."
                        )
                    raise ValueError(
                        f"Unsupported expert parameter '{key}' for Delta-SVD compression; "
                        f"expected standard SwiGLU/GeGLU weights in {_SUPPORTED_PROJECTIONS}."
                    )

                non_expert_items.append((key, shape, dtype, path))

    if not weight_groups_raw:
        raise ValueError(
            f"No Traditional MoE expert projection weights (*.mlp.experts.<i>."
            f"{{gate_proj,up_proj,down_proj}}.weight) found in {model_dir}."
        )

    # ------------------------------------------------------------------
    # 3. Validate groups, compute effective rank and byte budgets
    # ------------------------------------------------------------------
    mlp_prefixes = sorted({prefix for prefix, _ in weight_groups_raw}, key=_layer_sort_key)
    ordered_group_keys: List[Tuple[str, str]] = []
    for mlp_prefix in mlp_prefixes:
        for proj in _SUPPORTED_PROJECTIONS:
            group_key = (mlp_prefix, proj)
            if group_key not in weight_groups_raw:
                raise ValueError(
                    f"Missing '{proj}.weight' for routed experts under '{mlp_prefix}' in {model_dir}."
                )
            ordered_group_keys.append(group_key)

    weight_groups: Dict[Tuple[str, str], List[Tuple[str, str, Tuple[int, ...], torch.dtype]]] = {}
    group_ranks: Dict[Tuple[str, str], int] = {}
    original_expert_bytes = 0
    compressed_expert_bytes = 0

    expected_indices = set(range(num_experts))
    for group_key in ordered_group_keys:
        mlp_prefix, proj = group_key
        by_idx = weight_groups_raw[group_key]
        if set(by_idx.keys()) != expected_indices:
            raise ValueError(
                f"Expected experts 0..{num_experts - 1} for '{mlp_prefix}.experts.*.{proj}.weight', "
                f"found indices {sorted(by_idx.keys())}."
            )
        sources = [by_idx[i] for i in range(num_experts)]
        ref_shape = sources[0][2]
        ref_dtype = sources[0][3]
        if len(ref_shape) != 2:
            raise ValueError(
                f"Expected 2D weight matrix for '{sources[0][1]}', got shape {ref_shape}."
            )
        if not ref_dtype.is_floating_point:
            raise ValueError(
                f"Expected floating-point dtype for '{sources[0][1]}', got {ref_dtype}."
            )
        for i, (_, key, shape, dtype) in enumerate(sources[1:], start=1):
            if shape != ref_shape:
                raise ValueError(
                    f"Heterogeneous expert weight shapes detected for '{mlp_prefix}' '{proj}': "
                    f"expert 0 has shape {ref_shape} while expert {i} ('{key}') has shape {shape}. "
                    "Delta-SVD compression requires homogeneous expert widths."
                )
            if dtype != ref_dtype:
                raise ValueError(
                    f"Mismatched expert weight dtypes for '{mlp_prefix}' '{proj}': "
                    f"expert 0 has {ref_dtype} while expert {i} ('{key}') has {dtype}."
                )

        out_f, in_f = ref_shape
        r = min(rank, out_f, in_f)
        weight_groups[group_key] = sources
        group_ranks[group_key] = r

        itemsize = ref_dtype.itemsize
        original_expert_bytes += num_experts * out_f * in_f * itemsize
        compressed_expert_bytes += (
            out_f * in_f + num_experts * (out_f * r + r * in_f)
        ) * itemsize

    bias_groups: Dict[Tuple[str, str], List[Tuple[str, str, Tuple[int, ...], torch.dtype]]] = {}
    for group_key in ordered_group_keys:
        if group_key not in bias_groups_raw:
            continue
        by_idx = bias_groups_raw[group_key]
        if set(by_idx.keys()) != expected_indices:
            mlp_prefix, proj = group_key
            raise ValueError(
                f"Expected experts 0..{num_experts - 1} for '{mlp_prefix}.experts.*.{proj}.bias', "
                f"found indices {sorted(by_idx.keys())}."
            )
        sources = [by_idx[i] for i in range(num_experts)]
        ref_shape = sources[0][2]
        ref_dtype = sources[0][3]
        for i, (_, key, shape, dtype) in enumerate(sources[1:], start=1):
            if shape != ref_shape or dtype != ref_dtype:
                raise ValueError(
                    f"Heterogeneous expert bias shape/dtype for '{key}': "
                    f"expected {ref_shape} {ref_dtype}, got {shape} {dtype}."
                )
        bias_groups[group_key] = sources
        n_elem = torch.Size(ref_shape).numel()
        original_expert_bytes += num_experts * n_elem * ref_dtype.itemsize
        compressed_expert_bytes += n_elem * ref_dtype.itemsize

    effective_rank = min(group_ranks.values())

    # ------------------------------------------------------------------
    # 4. Build streaming write plan (non-expert + Delta-SVD base/u/v)
    # ------------------------------------------------------------------
    cache = _DeltaSVDGroupCache(weight_groups, rank=rank, base_strategy=base_strategy)
    entries: List[Tuple[str, Tuple[int, ...], torch.dtype, Any]] = []

    for key, shape, dtype, path in non_expert_items:
        entries.append((key, shape, dtype, partial(_read_tensor, path, key)))

    for group_key in ordered_group_keys:
        mlp_prefix, proj = group_key
        ref_shape = weight_groups[group_key][0][2]
        ref_dtype = weight_groups[group_key][0][3]
        out_f, in_f = ref_shape
        r = group_ranks[group_key]

        entries.append(
            (
                f"{mlp_prefix}.base_mlp.{proj}.weight",
                ref_shape,
                ref_dtype,
                partial(cache.get_base, group_key),
            )
        )
        if group_key in bias_groups:
            b_sources = bias_groups[group_key]
            entries.append(
                (
                    f"{mlp_prefix}.base_mlp.{proj}.bias",
                    b_sources[0][2],
                    b_sources[0][3],
                    partial(_compute_base_bias, b_sources, base_strategy),
                )
            )
        for i in range(num_experts):
            entries.append(
                (
                    f"{mlp_prefix}.experts.{i}.{proj}.u",
                    (out_f, r),
                    ref_dtype,
                    partial(cache.get_u, group_key, i),
                )
            )
            entries.append(
                (
                    f"{mlp_prefix}.experts.{i}.{proj}.v",
                    (r, in_f),
                    ref_dtype,
                    partial(cache.get_v, group_key, i),
                )
            )

    # ------------------------------------------------------------------
    # 5. Prepare updated config.json and mixturekit_config.json
    # ------------------------------------------------------------------
    new_config = copy.deepcopy(config)
    new_config["expert_compression"] = "delta_svd"
    new_config["expert_compression_rank"] = int(effective_rank)
    new_config["expert_compression_base_strategy"] = base_strategy

    mk_config_src = os.path.join(model_dir, "mixturekit_config.json")
    updated_mk_config: Optional[Dict[str, Any]] = None
    if os.path.isfile(mk_config_src):
        with open(mk_config_src, "r", encoding="utf-8") as f:
            mk_config = json.load(f)
        if isinstance(mk_config, dict):
            updated_mk_config = copy.deepcopy(mk_config)
            updated_mk_config["expert_compression"] = "delta_svd"
            updated_mk_config["expert_compression_rank"] = int(effective_rank)
            updated_mk_config["expert_compression_base_strategy"] = base_strategy

    # ------------------------------------------------------------------
    # 6. Stream weights and commit output checkpoint atomically
    # ------------------------------------------------------------------
    output_abs = os.path.abspath(output_dir)
    parent_dir = os.path.dirname(output_abs)
    os.makedirs(parent_dir, exist_ok=True)
    staging_dir = tempfile.mkdtemp(prefix=".mixturekit-compress-", dir=parent_dir)
    try:
        write_safetensors(staging_dir, entries, max_shard_size=max_shard_size)
        _copy_non_weight_files(
            model_dir,
            staging_dir,
            skip=("config.json", "mixturekit_config.json"),
            skip_modeling=True,
        )
        write_modeling_files(staging_dir, model_type, base_model_class, config_class)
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
    finally:
        cache.clear()
        gc.collect()

    mean_relative_error = (
        float(sum(cache.relative_errors) / len(cache.relative_errors))
        if cache.relative_errors
        else 0.0
    )
    expert_compression_ratio = (
        float(original_expert_bytes) / float(compressed_expert_bytes)
        if compressed_expert_bytes > 0
        else 1.0
    )

    return {
        "output_dir": output_dir,
        "rank": int(effective_rank),
        "base_strategy": base_strategy,
        "num_experts": num_experts,
        "num_layers": len(mlp_prefixes),
        "original_expert_bytes": int(original_expert_bytes),
        "compressed_expert_bytes": int(compressed_expert_bytes),
        "expert_compression_ratio": expert_compression_ratio,
        "mean_relative_error": mean_relative_error,
    }
