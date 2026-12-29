"""
Export of a traditional MoE to the native Mixture-of-Experts model of transformers:
Llama and Mistral experts give a Mixtral model, Qwen2 experts a Qwen2-MoE model,
Qwen3 experts a Qwen3-MoE model, and Granite experts a Granite-MoE model. The
exported model loads without trust_remote_code and works with the tools that support
these architectures (llama.cpp and GGUF, vLLM, SGLang, MLX, ...).

    from MixtureKit.export import export_native

    export_native("models_merge/llama3moe", "llama3moe-mixtral")
"""

import json
import os
import re
import shutil
import tempfile
import warnings
from typing import Any, Dict

import torch
import transformers
from safetensors import safe_open

from ._streaming import _FROM_SAFETENSORS, write_safetensors
from .MoeExperts import (
    _add_legacy_rope_fields,
    _legacy_rope_fields,
    _make_tokenizer_config_portable,
)

# base_model_class -> (target config class, target model class, renaming of the MoE block)
TARGETS = {
    "LlamaForCausalLM": ("MixtralConfig", "MixtralForCausalLM", "mixtral"),
    "MistralForCausalLM": ("MixtralConfig", "MixtralForCausalLM", "mixtral"),
    "Qwen2ForCausalLM": ("Qwen2MoeConfig", "Qwen2MoeForCausalLM", "qwen2_moe"),
    "Qwen3ForCausalLM": ("Qwen3MoeConfig", "Qwen3MoeForCausalLM", "qwen3_moe"),
    "GraniteForCausalLM": ("GraniteMoeConfig", "GraniteMoeForCausalLM", "granite_moe"),
}

# Mixtral checkpoints name the projections of an expert w1 (gate), w3 (up) and w2 (down)
_MIXTRAL_PROJECTIONS = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}

# Keys of a MixtureKit configuration that describe the merge, not the architecture
_MERGE_KEYS = {
    "architectures", "auto_map", "base_model_class", "moe_method", "num_experts",
    "expert_names", "expert_model_ids", "expert_is_local", "num_experts_per_tok", "alpha",
    "router_layers", "router_layers_index", "stitch_freq", "stitch_layers_index",
    "mixturekit_trained", "mixturekit_legacy_rope", "router_z_loss_coef", "router_init",
    "has_shared_expert", "shared_expert", "norm_topk_prob", "_attn_implementation_autoset",
    "model_type", "transformers_version", "_name_or_path",
}
_ALWAYS_KEPT = {
    "rope_theta", "rope_scaling", "rope_parameters", "torch_dtype", "dtype", "head_dim",
    "tie_word_embeddings", "bos_token_id", "eos_token_id", "pad_token_id",
}
_COPIED_FILES = (
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model",
    "tokenizer.model.v3", "tekken.json", "sentencepiece.bpe.model", "tiktoken.model",
    "spiece.model", "vocab.json", "merges.txt", "added_tokens.json",
    "chat_template.jinja", "chat_template.json", "generation_config.json",
)

_GRANITE_EXPERT_KEY = re.compile(
    r"^(.*\.layers\.(\d+))\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)
_GRANITE_ROUTER_KEY = re.compile(r"^(.*\.layers\.\d+)\.mlp\.gate\.weight$")


def _native_key(name: str, layout: str) -> str:
    """The name of a weight of the merged model in the native checkpoint."""
    if layout != "mixtral" or ".mlp." not in name:
        return name  # Qwen2-MoE and Qwen3-MoE use the layout of MixtureKit: mlp.gate, mlp.experts.N.*
    before, after = name.split(".mlp.", 1)
    parts = after.split(".")
    if len(parts) > 2 and parts[0] == "experts" and parts[2] in _MIXTRAL_PROJECTIONS:
        parts[2] = _MIXTRAL_PROJECTIONS[parts[2]]
    return f"{before}.block_sparse_moe.{'.'.join(parts)}"


def native_config(config: Dict[str, Any]):
    """
    This function returns the configuration of the native MoE model for the configuration
    (dict) of a traditional MoE merged with MixtureKit.
    """
    base = config.get("base_model_class")
    if config.get("moe_method") != "traditional":
        raise ValueError(
            f"Only traditional MoE models have a native transformers equivalent, not "
            f"{config.get('moe_method')!r}: BTX routes each projection on its own and BTS "
            "runs every expert"
        )
    if base not in TARGETS:
        raise ValueError(
            f"No native MoE architecture for {base} experts; supported: {', '.join(TARGETS)}"
        )
    config_class_name, target_arch, layout = TARGETS[base]
    if config.get("mlp_bias") or (config.get("attention_bias") and layout == "mixtral"):
        raise ValueError(
            f"{target_arch} has no bias in its projections: these experts cannot be exported"
        )
    if layout == "qwen3_moe" and (
        config.get("use_sliding_window")
        or "sliding_attention" in (config.get("layer_types") or [])
    ):
        # Qwen3 slides the window on some layers only, Qwen3-MoE (transformers 5) on all
        raise ValueError("Qwen3 experts with use_sliding_window cannot be exported to Qwen3-MoE")
    if config.get("has_shared_expert") and layout != "qwen2_moe":
        raise ValueError(
            f"{target_arch} does not support a shared expert (only Qwen2MoeForCausalLM does)"
        )

    config_class = getattr(transformers, config_class_name, None)
    if config_class is None:
        raise ValueError(
            f"{config_class_name} is not available in transformers {transformers.__version__}"
        )

    allowed = set(config_class().to_dict()) | _ALWAYS_KEPT
    values = {k: v for k, v in config.items() if k in allowed and k not in _MERGE_KEYS}

    # Extract legacy RoPE fields (rope_theta, rope_scaling) from transformers-5 rope_parameters
    # BEFORE constructing config_class so transformers-4 does not default rope_theta to 1e6.
    for key, value in _legacy_rope_fields(config).items():
        if key in allowed and key not in values:
            values[key] = value

    # Normalize transformers-5 `dtype` <-> transformers-4 `torch_dtype`
    if "dtype" in values and "torch_dtype" not in values:
        values["torch_dtype"] = values["dtype"]

    top_k = config["num_experts_per_tok"]
    norm_topk_prob = config.get("norm_topk_prob")
    if norm_topk_prob is None:
        norm_topk_prob = top_k > 1
    norm_topk_prob = bool(norm_topk_prob)

    if layout in ("mixtral", "granite_moe") and not norm_topk_prob:
        warnings.warn(
            f"{target_arch} always renormalizes top-k routing weights (top_k=1 weights become "
            "1.0), whereas this MixtureKit model uses unnormalized routing probabilities "
            "(norm_topk_prob=False); exported outputs will differ from MixtureKit."
        )

    if layout == "mixtral":
        values.update(
            num_local_experts=config["num_experts"],
            sliding_window=config.get("sliding_window"),
        )
    elif layout == "granite_moe":
        values.update(num_local_experts=config["num_experts"])
    elif layout == "qwen2_moe":
        has_shared = bool(config.get("has_shared_expert", False))
        values.update(
            num_experts=config["num_experts"],
            moe_intermediate_size=config["intermediate_size"],
            shared_expert_intermediate_size=config["intermediate_size"] if has_shared else 1,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            norm_topk_prob=norm_topk_prob,
            qkv_bias=True,
        )
    else:  # qwen3_moe
        values.update(
            num_experts=config["num_experts"],
            moe_intermediate_size=config["intermediate_size"],
            decoder_sparse_step=1,
            mlp_only_layers=[],
            norm_topk_prob=norm_topk_prob,
        )

    alpha = config.get("alpha") or 0.0
    values.update(
        num_experts_per_tok=top_k,
        # The load balancing loss of MixtureKit is the one of transformers divided by top-k
        router_aux_loss_coef=alpha / top_k,
        output_router_logits=False,
        architectures=[target_arch],
    )
    return config_class.from_dict(values)


def _build_entries(model_dir: str, files, config: Dict[str, Any], layout: str):
    """Builds streaming (name, shape, dtype, compute) entries for the target layout."""
    if layout == "granite_moe":
        return _build_granite_entries(model_dir, files, config)

    entries = []
    seen_keys = set()
    layer_dtypes = {}
    fallback_dtype = torch.float32
    for file in files:
        path = os.path.join(model_dir, file)
        with safe_open(path, framework="pt") as handle:
            for name in handle.keys():
                info = handle.get_slice(name)
                dtype = _FROM_SAFETENSORS[info.get_dtype()]
                if dtype.is_floating_point:
                    fallback_dtype = dtype
                if name.endswith(".mlp.gate.weight"):
                    layer_dtypes[name.split(".mlp.gate.weight", 1)[0]] = dtype
                native_name = _native_key(name, layout)
                seen_keys.add(native_name)
                entries.append((
                    native_name,
                    info.get_shape(),
                    dtype,
                    lambda path=path, name=name: _read(path, name),
                ))

    # For Qwen2-MoE without a trained shared expert, synthesize minimal zeroed shared_expert
    # weights (shared_expert_intermediate_size=1) so outputs are mathematically identical.
    if layout == "qwen2_moe" and not config.get("has_shared_expert", False):
        hidden_size = config["hidden_size"]
        for i in range(config["num_hidden_layers"]):
            prefix = f"model.layers.{i}"
            dtype = layer_dtypes.get(prefix, fallback_dtype)
            synthetic = [
                (f"{prefix}.mlp.shared_expert.gate_proj.weight", (1, hidden_size)),
                (f"{prefix}.mlp.shared_expert.up_proj.weight", (1, hidden_size)),
                (f"{prefix}.mlp.shared_expert.down_proj.weight", (hidden_size, 1)),
                (f"{prefix}.mlp.shared_expert_gate.weight", (1, hidden_size)),
            ]
            for name, shape in synthetic:
                if name not in seen_keys:
                    entries.append((
                        name,
                        shape,
                        dtype,
                        lambda shape=shape, dtype=dtype: torch.zeros(shape, dtype=dtype),
                    ))
    return entries


def _build_granite_entries(model_dir: str, files, config: Dict[str, Any]):
    """
    Streams Granite traditional MoE weights to GraniteMoeForCausalLM layout one layer at a time:
    - mlp.gate.weight -> block_sparse_moe.router.layer.weight
    - experts.{e}.{gate_proj,up_proj}.weight -> stacked block_sparse_moe.input_linear.weight [E, 2*I, H]
    - experts.{e}.down_proj.weight -> stacked block_sparse_moe.output_linear.weight [E, H, I]
    """
    entries = []
    # prefix -> {expert_idx: {proj: (path, key, shape, dtype)}}
    expert_sources: Dict[str, Dict[int, Dict[str, tuple]]] = {}
    num_experts = config["num_experts"]

    for file in files:
        path = os.path.join(model_dir, file)
        with safe_open(path, framework="pt") as handle:
            for name in handle.keys():
                info = handle.get_slice(name)
                shape = tuple(info.get_shape())
                dtype = _FROM_SAFETENSORS[info.get_dtype()]

                router_match = _GRANITE_ROUTER_KEY.match(name)
                if router_match:
                    target_name = f"{router_match.group(1)}.block_sparse_moe.router.layer.weight"
                    entries.append((
                        target_name,
                        shape,
                        dtype,
                        lambda path=path, name=name: _read(path, name),
                    ))
                    continue

                expert_match = _GRANITE_EXPERT_KEY.match(name)
                if expert_match:
                    prefix, _, expert_idx, proj = expert_match.groups()
                    expert_sources.setdefault(prefix, {}).setdefault(int(expert_idx), {})[proj] = (
                        path,
                        name,
                        shape,
                        dtype,
                    )
                    continue

                entries.append((
                    name,
                    shape,
                    dtype,
                    lambda path=path, name=name: _read(path, name),
                ))

    for prefix, by_expert in sorted(expert_sources.items()):
        if len(by_expert) != num_experts:
            raise ValueError(
                f"Expected {num_experts} experts under {prefix}.mlp.experts, found {len(by_expert)}"
            )
        sample_gate = by_expert[0]["gate_proj"]
        sample_down = by_expert[0]["down_proj"]
        intermediate_size, hidden_size = sample_gate[2]
        in_dtype = sample_gate[3]
        out_dtype = sample_down[3]

        def make_input_linear(by_expert=by_expert, num_experts=num_experts, in_dtype=in_dtype):
            stacked = []
            for e in range(num_experts):
                g_path, g_key, _, _ = by_expert[e]["gate_proj"]
                u_path, u_key, _, _ = by_expert[e]["up_proj"]
                stacked.append(
                    torch.cat([_read(g_path, g_key), _read(u_path, u_key)], dim=0).to(in_dtype)
                )
            return torch.stack(stacked, dim=0)

        def make_output_linear(by_expert=by_expert, num_experts=num_experts, out_dtype=out_dtype):
            stacked = []
            for e in range(num_experts):
                d_path, d_key, _, _ = by_expert[e]["down_proj"]
                stacked.append(_read(d_path, d_key).to(out_dtype))
            return torch.stack(stacked, dim=0)

        entries.append((
            f"{prefix}.block_sparse_moe.input_linear.weight",
            (num_experts, 2 * intermediate_size, hidden_size),
            in_dtype,
            make_input_linear,
        ))
        entries.append((
            f"{prefix}.block_sparse_moe.output_linear.weight",
            (num_experts, hidden_size, intermediate_size),
            out_dtype,
            make_output_linear,
        ))

    return entries


def _expected_portable_keys(
    meta_model: transformers.PreTrainedModel,
    auto_config: transformers.PretrainedConfig,
    target_arch: str,
) -> set[str]:
    """
    Returns the portable checkpoint keys expected by `target_arch`.

    In transformers 5.x, native MoE classes (`Mixtral`, `Qwen2Moe`, `Qwen3Moe`, `GraniteMoe`)
    instantiate fused 3D expert tensors (`*.experts.gate_up_proj`, `*.experts.down_proj`) in
    `state_dict()` and convert portable safetensors checkpoints on load via
    `get_model_conversion_mapping`. Expand any fused 3D keys back to their portable on-disk
    counterparts so `--verify` works identically across transformers 4.52 and 5.x.
    """
    raw_expected = set(meta_model.state_dict())
    num_experts = int(
        getattr(auto_config, "num_local_experts", None)
        or getattr(auto_config, "num_experts", None)
        or 0
    )
    expected: set[str] = set()
    for key in raw_expected:
        if target_arch == "MixtralForCausalLM":
            if key.endswith(".mlp.gate.weight"):
                expected.add(key.replace(".mlp.gate.weight", ".block_sparse_moe.gate.weight"))
                continue
            if key.endswith(".mlp.experts.gate_up_proj"):
                prefix = key[: -len(".mlp.experts.gate_up_proj")]
                for i in range(num_experts):
                    expected.add(f"{prefix}.block_sparse_moe.experts.{i}.w1.weight")
                    expected.add(f"{prefix}.block_sparse_moe.experts.{i}.w3.weight")
                continue
            if key.endswith(".mlp.experts.down_proj"):
                prefix = key[: -len(".mlp.experts.down_proj")]
                for i in range(num_experts):
                    expected.add(f"{prefix}.block_sparse_moe.experts.{i}.w2.weight")
                continue
        elif target_arch in ("Qwen2MoeForCausalLM", "Qwen3MoeForCausalLM"):
            if key.endswith(".mlp.experts.gate_up_proj"):
                prefix = key[: -len(".mlp.experts.gate_up_proj")]
                for i in range(num_experts):
                    expected.add(f"{prefix}.mlp.experts.{i}.gate_proj.weight")
                    expected.add(f"{prefix}.mlp.experts.{i}.up_proj.weight")
                continue
            if key.endswith(".mlp.experts.down_proj"):
                prefix = key[: -len(".mlp.experts.down_proj")]
                for i in range(num_experts):
                    expected.add(f"{prefix}.mlp.experts.{i}.down_proj.weight")
                continue
        elif target_arch == "GraniteMoeForCausalLM":
            if key.endswith(".block_sparse_moe.router.weight"):
                expected.add(
                    key.replace(".block_sparse_moe.router.weight", ".block_sparse_moe.router.layer.weight")
                )
                continue
            if key.endswith(".block_sparse_moe.experts.gate_up_proj"):
                expected.add(
                    key.replace(
                        ".block_sparse_moe.experts.gate_up_proj", ".block_sparse_moe.input_linear.weight"
                    )
                )
                continue
            if key.endswith(".block_sparse_moe.experts.down_proj"):
                expected.add(
                    key.replace(
                        ".block_sparse_moe.experts.down_proj", ".block_sparse_moe.output_linear.weight"
                    )
                )
                continue
        expected.add(key)
    return expected


def _verify_export(directory: str, target_arch: str) -> None:
    """Validates that the exported checkpoint loads natively with 0 missing/unexpected keys."""
    auto_config = transformers.AutoConfig.from_pretrained(directory)
    with torch.device("meta"):
        meta_model = transformers.AutoModelForCausalLM.from_config(auto_config)
    if type(meta_model).__name__ != target_arch:
        raise RuntimeError(
            f"Export verification failed: AutoModelForCausalLM resolved to "
            f"{type(meta_model).__name__}, expected {target_arch}"
        )
    expected = _expected_portable_keys(meta_model, auto_config, target_arch)
    ties_embeddings = getattr(auto_config.get_text_config(), "tie_word_embeddings", False)
    if ties_embeddings:
        raw_tied = (
            getattr(meta_model, "all_tied_weights_keys", None)
            or getattr(meta_model, "_tied_weights_keys", None)
            or []
        )
        tied = set(raw_tied)
    else:
        tied = set()

    stored = set()
    for file in _weight_files(directory):
        with safe_open(os.path.join(directory, file), framework="pt") as handle:
            stored.update(handle.keys())

    missing = sorted(expected - stored - tied)
    unexpected = sorted(stored - expected)
    if missing or unexpected:
        raise RuntimeError(
            f"Export verification failed for {target_arch}: "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}"
        )
    print(
        f"Verified native {target_arch} export ({len(stored)} tensors, "
        "0 missing, 0 unexpected). Compatible with transformers (without trust_remote_code), "
        "vLLM, SGLang, and llama.cpp / GGUF conversion."
    )


def export_native(model_dir: str, output_dir: str, verify: bool = False) -> str:
    """
    This function writes a traditional MoE merged with MixtureKit as the native MoE model
    of transformers (Mixtral for Llama/Mistral, Qwen2-MoE for Qwen2, Qwen3-MoE for Qwen3,
    Granite-MoE for Granite), tensor by tensor, and returns the output directory.

    Parameters
    ----------
    model_dir: str
        The directory of the merged model, with its routers trained (or initialized & saved).
    output_dir: str
        Where to write the native model: a new or empty directory, or a previous export.
    verify: bool, default=False
        If True, validates the exported checkpoint against the native transformers model on
        meta device (0 missing/unexpected keys) and prints deployment compatibility notes.
    """
    config_file = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_file):
        raise ValueError(f"{model_dir} is not a model directory (no config.json)")
    with open(config_file, encoding="utf-8") as f:
        config = json.load(f)
    target = native_config(config)
    config_class_name, target_arch, layout = TARGETS[config["base_model_class"]]
    files = _weight_files(model_dir)
    _check_routers(model_dir, files, config)
    if not config.get("mixturekit_trained") and config.get("router_init") not in (
        "cheap_embed",
        "hidden",
    ):
        print("Warning: the routers of this model are not marked as trained (mixturekit train)")
    _validate_output_dir(model_dir, output_dir)

    output_abs = os.path.abspath(output_dir)
    parent_dir = os.path.dirname(output_abs)
    os.makedirs(parent_dir, exist_ok=True)
    staging_dir = tempfile.mkdtemp(prefix=".mixturekit-export-", dir=parent_dir)
    try:
        entries = _build_entries(model_dir, files, config, layout)
        write_safetensors(staging_dir, entries)
        target.save_pretrained(staging_dir)

        # Readable by transformers 4 and by the tools that read config.json themselves
        saved_config_path = os.path.join(staging_dir, "config.json")
        with open(saved_config_path, encoding="utf-8") as f:
            saved = json.load(f)
        _add_legacy_rope_fields(saved, config_class_name)
        saved.pop("mixturekit_legacy_rope", None)
        if "dtype" in saved and "torch_dtype" not in saved:
            saved["torch_dtype"] = saved["dtype"]
        elif "torch_dtype" not in saved and (config.get("torch_dtype") or config.get("dtype")):
            saved["torch_dtype"] = config.get("torch_dtype") or config.get("dtype")
        if layout in ("qwen3_moe", "qwen2_moe"):
            saved.setdefault("num_experts", config["num_experts"])
        with open(saved_config_path, "w", encoding="utf-8") as f:
            json.dump(saved, f, indent=2)

        for file in _COPIED_FILES:
            src = os.path.join(model_dir, file)
            if os.path.isfile(src):
                shutil.copy(src, os.path.join(staging_dir, file))
        _make_tokenizer_config_portable(staging_dir)

        if verify:
            _verify_export(staging_dir, target_arch)

        _commit_staged_dir(staging_dir, output_abs)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return output_dir


def _weight_files(model_dir: str):
    """The safetensors files of the model: the ones of its index, or its single file."""
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index, encoding="utf-8") as f:
            return sorted(set(json.load(f)["weight_map"].values()))
    if os.path.exists(os.path.join(model_dir, "model.safetensors")):
        return ["model.safetensors"]
    raise ValueError(f"{model_dir} has no safetensors weights")


def _check_routers(model_dir: str, files, config: Dict[str, Any]) -> None:
    """A fresh merge does not store its routers (random at every load): nothing to export."""
    keys = set()
    for file in files:
        with safe_open(os.path.join(model_dir, file), framework="pt") as handle:
            keys.update(handle.keys())
    missing = [
        i for i in range(config["num_hidden_layers"]) if f"model.layers.{i}.mlp.gate.weight" not in keys
    ]
    if missing:
        raise ValueError(
            f"{model_dir} has no trained routers (layers {missing[:5]}...): train them first "
            "(mixturekit train), the routers of a fresh merge are random"
        )


def _validate_output_dir(model_dir: str, output_dir: str) -> None:
    if os.path.exists(output_dir) and not os.path.isdir(output_dir):
        raise ValueError(f"{output_dir} exists and is not a directory")
    real_model = os.path.realpath(model_dir)
    real_out = os.path.realpath(output_dir)
    if real_out == real_model or os.path.commonpath([real_out, real_model]) == real_out:
        raise ValueError("Export to another directory than the merged model")
    if os.path.isdir(output_dir) and os.listdir(output_dir):
        previous = os.path.join(output_dir, "config.json")
        architectures = []
        if os.path.isfile(previous):
            try:
                with open(previous, encoding="utf-8") as f:
                    architectures = json.load(f).get("architectures") or []
            except (OSError, json.JSONDecodeError):
                architectures = []
        if not set(architectures) & {target[1] for target in TARGETS.values()}:
            raise ValueError(f"{output_dir} is not empty: export to a new directory")


def _commit_staged_dir(staging_dir: str, output_abs: str) -> None:
    """Atomically swaps `staging_dir` into `output_abs`, preserving any previous export on error."""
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


def _read(path: str, name: str):
    with safe_open(path, framework="pt") as handle:
        return handle.get_tensor(name)
