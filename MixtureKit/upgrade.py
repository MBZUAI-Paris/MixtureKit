"""
Upgrades a model merged with an earlier MixtureKit version (whose modeling files were
generated from the transformers 4.52 sources) to the current modeling files, so that it
loads with every supported transformers version.
"""

import json
import os
import re
import shutil
import tempfile
import warnings
from typing import Union

import torch
import transformers
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from ._streaming import _FROM_SAFETENSORS
from .MoeExperts import _add_legacy_rope_fields, write_modeling_files

# Traditional MoE, previous layout -> current layout
_OLD_ROUTER = re.compile(r"^(.*\.layers\.\d+)\.gate\.weight$")
_OLD_EXPERT = re.compile(r"^(.*\.layers\.\d+)\.mlp\.([^.]+)\.experts\.expert_(\d+)\.(weight|bias)$")
_SHARD_PATTERN = re.compile(r"^model(?:-\d+-of-\d+|-stitches)?\.safetensors$")


def _traditional_key(key: str) -> str:
    match = _OLD_ROUTER.match(key)
    if match:
        return f"{match.group(1)}.mlp.gate.weight"
    match = _OLD_EXPERT.match(key)
    if match:
        block, projection, expert, leaf = match.groups()
        return f"{block}.mlp.experts.{expert}.{projection}.{leaf}"
    return key


def _stitch_layers(config) -> list:
    n_blocks = config["num_hidden_layers"]
    raw_index = config.get("stitch_layers_index")
    if raw_index:
        invalid = [i for i in raw_index if not isinstance(i, int) or not 0 <= i < n_blocks]
        if invalid:
            raise ValueError(
                f"stitch_layers_index {invalid} is out of range, the model has {n_blocks} blocks"
            )
        layers = sorted(set(raw_index))
    else:
        stitch_freq = config.get("stitch_freq", 5)
        if stitch_freq is None or stitch_freq <= 0:
            raise ValueError(f"stitch_freq must be a positive integer, got {stitch_freq!r}")
        layers = [i for i in range(n_blocks) if i % stitch_freq == 0 and i != 0]
    if n_blocks - 1 not in layers:
        layers.append(n_blocks - 1)
    return layers


def _resolve_weight_files(checkpoint_path: str) -> list:
    """
    Resolves the safetensors files belonging to the checkpoint without picking up stray
    files (e.g. adapter_model.safetensors) and without glob bracket-escaping pitfalls.
    """
    index_file = os.path.join(checkpoint_path, "model.safetensors.index.json")
    if os.path.isfile(index_file):
        try:
            with open(index_file, "r", encoding="utf-8") as f:
                weight_map = json.load(f).get("weight_map") or {}
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid model.safetensors.index.json in {checkpoint_path}: {error}") from error
        files = [os.path.join(checkpoint_path, name) for name in sorted(set(weight_map.values()))]
        missing = [f for f in files if not os.path.isfile(f)]
        if missing:
            raise ValueError(f"Missing weight shard(s) referenced by index: {missing[:3]}")
        if files:
            return files

    single = os.path.join(checkpoint_path, "model.safetensors")
    if os.path.isfile(single):
        return [single]

    entries = sorted(os.listdir(checkpoint_path))
    model_shards = [
        os.path.join(checkpoint_path, name)
        for name in entries
        if _SHARD_PATTERN.match(name) and os.path.isfile(os.path.join(checkpoint_path, name))
    ]
    if model_shards:
        return model_shards

    raise ValueError(
        f"{checkpoint_path} has no safetensors weights (model.safetensors or sharded "
        "safetensors required; legacy .bin checkpoints are not supported)"
    )


def _inspect_shard(path: str):
    """Returns (keys, total_bytes) from safetensors metadata without loading tensors into RAM."""
    keys = []
    total_bytes = 0
    with safe_open(path, framework="pt") as handle:
        for key in handle.keys():
            keys.append(key)
            info = handle.get_slice(key)
            dtype = _FROM_SAFETENSORS.get(info.get_dtype())
            if dtype is None:
                raise ValueError(f"Unsupported safetensors dtype {info.get_dtype()} for '{key}' in {path}")
            total_bytes += torch.Size(info.get_shape()).numel() * dtype.itemsize
    return keys, total_bytes


def _atomic_save_safetensors(tensors: dict, target_path: str) -> None:
    directory = os.path.dirname(os.path.abspath(target_path))
    fd, tmp_path = tempfile.mkstemp(prefix=".upgrade-", suffix=".safetensors", dir=directory)
    os.close(fd)
    try:
        save_file(tensors, tmp_path, metadata={"format": "pt"})
        os.replace(tmp_path, target_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _atomic_write_json(target_path: str, payload: dict, indent: int = 2) -> None:
    directory = os.path.dirname(os.path.abspath(target_path))
    fd, tmp_path = tempfile.mkstemp(prefix=".upgrade-", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=indent)
        os.replace(tmp_path, target_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _atomic_write_modeling_files(
    checkpoint_path: str, model_type: str, model_class: str, config_class: str
) -> set:
    """Writes modeling & configuration files via temp dir + os.replace; returns written filenames."""
    staging = tempfile.mkdtemp(prefix=".upgrade-modeling-", dir=checkpoint_path)
    written = set()
    try:
        write_modeling_files(staging, model_type, model_class, config_class)
        for name in os.listdir(staging):
            os.replace(os.path.join(staging, name), os.path.join(checkpoint_path, name))
            written.add(name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return written


def _remove_obsolete_py_files(checkpoint_path: str, keep: set) -> None:
    for name in os.listdir(checkpoint_path):
        if name in keep:
            continue
        if (name.startswith("modeling_") or name.startswith("configuration_")) and name.endswith(".py"):
            path = os.path.join(checkpoint_path, name)
            if os.path.isfile(path):
                os.remove(path)


def _check_weights(
    checkpoint_path: str,
    weight_files: list,
    config: dict,
    model_type: str,
    model_class: str,
    config_class: str,
    moe_method: str,
) -> None:
    """
    This function builds the upgraded model without weights and compares its parameters
    with the stored weights (after renaming), so that a wrong base class is reported
    before the checkpoint is changed.
    """
    stored = set()
    for file in weight_files:
        with safe_open(file, framework="pt") as handle:
            stored.update(handle.keys())
    if moe_method == "traditional":
        stored = {_traditional_key(key) for key in stored}

    work = tempfile.mkdtemp()
    try:
        with open(os.path.join(work, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f)
        write_modeling_files(work, model_type, model_class, config_class)
        auto_config = transformers.AutoConfig.from_pretrained(work, trust_remote_code=True)
        with torch.device("meta"):
            model = transformers.AutoModelForCausalLM.from_config(auto_config, trust_remote_code=True)
        expected = set(model.state_dict())
        ties_embeddings = getattr(auto_config.get_text_config(), "tie_word_embeddings", False)
        if ties_embeddings:
            raw_tied = (
                getattr(model, "all_tied_weights_keys", None)
                or getattr(model, "_tied_weights_keys", None)
                or []
            )
            tied = set(raw_tied)
        else:
            tied = set()
    except Exception as error:
        raise ValueError(
            f"Cannot build {model_class} from the configuration of {checkpoint_path}: {error}"
        ) from error
    finally:
        shutil.rmtree(work, ignore_errors=True)

    # Routers and stitch layers may be missing (untrained models): they are initialized
    optional = lambda key: key.endswith(".gate.weight") or ".stitches." in key or key in tied
    missing = sorted(k for k in expected - stored if not optional(k))
    unexpected = sorted(stored - expected)
    if missing or unexpected:
        raise ValueError(
            f"The weights of {checkpoint_path} do not match {model_class}: missing "
            f"{missing[:3]}, unexpected {unexpected[:3]}. Check base_model_class."
        )


def upgrade_checkpoint(checkpoint_path: str, base_model_class: Union[str, type]) -> None:
    """
    This function upgrades, in place, a merged model built with an earlier MixtureKit
    version. Its weights are kept: only the configuration and modeling files are
    replaced (only the modeling files and legacy RoPE fields for a model already in the
    current layout), traditional MoE weights are renamed to the current layout, and
    missing BTS stitch layers are added (identity projections, zero gates, as in training).

    Parameters
    ----------
    checkpoint_path: str
        The local directory of the merged model.
    base_model_class: str or type
        The transformers causal LM class of the experts, e.g. "Gemma3ForCausalLM" for
        Gemma 3 experts (multimodal ones included) or "Qwen3ForCausalLM".
    """
    if not os.path.isdir(checkpoint_path):
        raise ValueError(
            f"{checkpoint_path!r} is not an existing local directory. "
            "Only local checkpoints can be upgraded in place (download Hub models locally first)."
        )
    if not isinstance(base_model_class, str):
        base_model_class = base_model_class.__name__
    model_cls = getattr(transformers, base_model_class, None)
    if model_cls is None:
        raise ValueError(f"{base_model_class} is not a transformers class")
    config_class = model_cls.config_class.__name__

    config_file = os.path.join(checkpoint_path, "config.json")
    if not os.path.isfile(config_file):
        raise ValueError(f"{checkpoint_path} is not a model directory (no config.json)")
    try:
        with open(config_file, "r", encoding="utf-8") as f:
            config = json.load(f)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid config.json in {checkpoint_path}: {error}") from error

    moe_method = config.get("moe_method")
    if moe_method is None and config.get("router_layers") and config.get("num_experts"):
        # The first MixtureKit versions only built BTX models and did not save the method
        moe_method = config["moe_method"] = "btx"
    if moe_method not in ("btx", "traditional", "bts"):
        raise ValueError(f"{checkpoint_path} is not a model merged with MixtureKit")

    if config.get("base_model_class"):
        # Already in the current layout: refresh modeling files and legacy RoPE fields
        current = config["base_model_class"]
        if base_model_class != current:
            warnings.warn(
                f"{checkpoint_path} already has base_model_class={current!r} "
                f"(requested {base_model_class!r}); keeping {current!r}."
            )
        current_cls = getattr(transformers, current, None)
        if current_cls is None:
            raise ValueError(
                f"{checkpoint_path} uses base_model_class={current!r}, "
                f"which is not available in transformers {transformers.__version__}"
            )
        current_config = current_cls.config_class.__name__
        written = _atomic_write_modeling_files(
            checkpoint_path, config["model_type"], current, current_config
        )
        refreshed = dict(config)
        refreshed.pop("_attn_implementation_autoset", None)
        _add_legacy_rope_fields(refreshed, current_config)
        if refreshed != config:
            _atomic_write_json(config_file, refreshed, indent=1)
        _remove_obsolete_py_files(checkpoint_path, written)
        print(f"{checkpoint_path}: modeling files updated")
        return

    # Resolve weight files before making any changes
    weight_files = _resolve_weight_files(checkpoint_path)

    # Previous versions suffixed the model type of text models taken from multimodal ones
    model_type = config["model_type"]
    if model_type.endswith("_text"):
        model_type = model_type[: -len("_text")]
    if model_type in CONFIG_MAPPING:
        candidate = f"{model_type}_moe"
        model_type = f"{model_type}_mixturekit" if candidate in CONFIG_MAPPING else candidate

    # The upgraded configuration, checked against the stored weights before any change
    new_config = dict(config)
    new_config.pop("_attn_implementation_autoset", None)
    raw_rli = new_config.get("router_layers_index")
    cleaned_rli = [i for i in (raw_rli or []) if i is not None]
    if moe_method == "traditional" or not cleaned_rli:
        new_config["router_layers_index"] = list(range(new_config["num_hidden_layers"]))
    else:
        new_config["router_layers_index"] = cleaned_rli
    if moe_method in ("btx", "traditional") and not new_config.get("num_experts_per_tok"):
        new_config["num_experts_per_tok"] = min(2, new_config.get("num_experts", 2))
    new_config.update(
        {
            "model_type": model_type,
            "architectures": ["MixtureKitForCausalLM"],
            "auto_map": {
                "AutoConfig": f"configuration_{model_type}.MixtureKitConfig",
                "AutoModelForCausalLM": f"modeling_{model_type}.MixtureKitForCausalLM",
            },
            "base_model_class": base_model_class,
        }
    )
    _add_legacy_rope_fields(new_config, config_class)
    if moe_method == "bts":
        # Validate stitch config before mutating any weights
        _stitch_layers(new_config)
    _check_weights(
        checkpoint_path, weight_files, new_config, model_type, base_model_class, config_class, moe_method
    )

    # Weights: inspect headers only via safe_open; only load shards that actually need rewriting
    index_file = os.path.join(checkpoint_path, "model.safetensors.index.json")
    keys = set()
    for file in weight_files:
        shard_keys, _ = _inspect_shard(file)
        if moe_method == "traditional" and any(_traditional_key(k) != k for k in shard_keys):
            weights = load_file(file)
            renamed = {_traditional_key(k): v for k, v in weights.items()}
            _atomic_save_safetensors(renamed, file)
            keys.update(renamed.keys())
        else:
            keys.update(shard_keys)

    if moe_method == "bts":
        hidden_size = config["hidden_size"]
        dtype_name = str(config.get("torch_dtype") or config.get("dtype") or "float32").replace(
            "torch.", ""
        )
        dtype = getattr(torch, dtype_name, torch.float32)
        stitches = {}
        for block_id in _stitch_layers(new_config):
            prefix = f"model.layers.{block_id}.stitches"
            for stream in range(config["num_experts"] - 1):
                stitches[f"{prefix}.w_proj.{stream}.weight"] = torch.eye(hidden_size, dtype=dtype)
            for stream in range(config["num_experts"]):
                stitches[f"{prefix}.w_gate.{stream}.weight"] = torch.zeros(
                    hidden_size, hidden_size, dtype=dtype
                )
        stitches = {k: v for k, v in stitches.items() if k not in keys}
        if stitches:
            if (
                len(weight_files) == 1
                and os.path.basename(weight_files[0]) == "model.safetensors"
                and not os.path.exists(index_file)
            ):
                # Single model.safetensors without an index: embed stitches inside it
                weights = load_file(weight_files[0])
                weights.update(stitches)
                _atomic_save_safetensors(weights, weight_files[0])
            else:
                file = os.path.join(checkpoint_path, "model-stitches.safetensors")
                _atomic_save_safetensors(stitches, file)
                weight_files.append(file)
            print(f"added {len(stitches)} initial stitch weights")

    # Regenerate index whenever multi-shard OR an index file already exists (including 1-shard checkpoints)
    if len(weight_files) > 1 or os.path.exists(index_file):
        weight_map = {}
        total_size = 0
        for file in weight_files:
            shard_keys, shard_bytes = _inspect_shard(file)
            basename = os.path.basename(file)
            for key in shard_keys:
                weight_map[key] = basename
            total_size += shard_bytes
        _atomic_write_json(
            index_file,
            {"metadata": {"total_size": total_size}, "weight_map": weight_map},
            indent=2,
        )

    # Atomically write new modeling/config files and config.json BEFORE deleting obsolete .py files
    written = _atomic_write_modeling_files(checkpoint_path, model_type, base_model_class, config_class)
    _atomic_write_json(config_file, new_config, indent=1)
    _remove_obsolete_py_files(checkpoint_path, written)
    print(f"{checkpoint_path} upgraded")
