"""
Memory-light composition. The experts are read tensor by tensor from their
safetensors files and the merged checkpoint is written tensor by tensor, so the
peak memory stays around the size of the largest tensor instead of whole models.
"""

from collections import OrderedDict
import json
import os
import re
import shutil
import struct
from typing import Optional

import torch
import transformers
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.utils import EntryNotFoundError
from safetensors import safe_open
from transformers import AutoConfig, GenerationConfig

from ._lora import LoraAdapter

_TO_SAFETENSORS = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}
for _name, _code in [
    ("uint16", "U16"),
    ("uint32", "U32"),
    ("uint64", "U64"),
    ("float8_e4m3fn", "F8_E4M3"),
    ("float8_e5m2", "F8_E5M2"),
]:
    if hasattr(torch, _name):
        _TO_SAFETENSORS[getattr(torch, _name)] = _code
_FROM_SAFETENSORS = {name: dtype for dtype, name in _TO_SAFETENSORS.items()}
_QUANTIZED_SAFETENSORS_DTYPES = frozenset({"F8_E4M3", "F8_E5M2"})


def dtype_kwargs(torch_dtype):
    """`dtype` replaces `torch_dtype` in from_pretrained / from_config from transformers 4.56."""
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype" if (major, minor) >= (4, 56) else "torch_dtype": torch_dtype}


class NotStreamable(Exception):
    """The expert checkpoint cannot be mapped tensor by tensor onto the model parameters."""


def _resolve_model_class(model_cls, config):
    """
    Resolves and imports the concrete model class on CPU before entering
    `torch.device("meta")`, preventing lazy imports (`transformers.modeling_utils`,
    `torch._dynamo`) from executing under a meta device context.
    """
    import transformers.modeling_utils  # noqa: F401

    mapping = getattr(model_cls, "_model_mapping", None)
    if mapping is None:
        return model_cls

    auto_map = getattr(config, "auto_map", None) or {}
    has_remote_code = model_cls.__name__ in auto_map
    if not has_remote_code and type(config) in mapping:
        try:
            from transformers.models.auto.auto_factory import _get_model_class

            return _get_model_class(config, mapping)
        except Exception:
            resolved = mapping[type(config)]
            if isinstance(resolved, (tuple, list)):
                return resolved[0]
            return resolved
    return model_cls


def _instantiate_on_meta(model_cls, config, torch_dtype):
    """
    This function builds the model skeleton without allocating any weight.
    """
    resolved_cls = _resolve_model_class(model_cls, config)
    with torch.device("meta"):
        if hasattr(resolved_cls, "from_config"):
            return resolved_cls.from_config(
                config, trust_remote_code=True, **dtype_kwargs(torch_dtype)
            )
        return resolved_cls._from_config(config, **dtype_kwargs(torch_dtype))


def _has_quantization_config(config):
    """Returns True if `config` or its text sub-config defines a quantization_config."""
    if getattr(config, "quantization_config", None):
        return True
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else None
    if text_config is not None and text_config is not config:
        if getattr(text_config, "quantization_config", None):
            return True
    return False


def get_text_intermediate_size(config) -> Optional[int]:
    """Returns the text model's positive integer `intermediate_size` from a config object or dict."""
    if config is None:
        return None
    if isinstance(config, dict):
        text_cfg = config.get("text_config")
        val = (
            text_cfg.get("intermediate_size")
            if isinstance(text_cfg, dict)
            else config.get("intermediate_size")
        )
    else:
        text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
        val = getattr(text_cfg, "intermediate_size", None)
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return int(val)
    return None


def get_text_hidden_size(config) -> Optional[int]:
    """Returns the text model's positive integer `hidden_size` from a config object or dict."""
    if config is None:
        return None
    if isinstance(config, dict):
        text_cfg = config.get("text_config")
        val = (
            text_cfg.get("hidden_size")
            if isinstance(text_cfg, dict)
            else config.get("hidden_size")
        )
    else:
        text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
        val = getattr(text_cfg, "hidden_size", None)
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return int(val)
    return None


def get_text_vocab_size(config) -> Optional[int]:
    """Returns the text model's positive integer `vocab_size` from a config object or dict."""
    if config is None:
        return None
    if isinstance(config, dict):
        text_cfg = config.get("text_config")
        val = (
            text_cfg.get("vocab_size")
            if isinstance(text_cfg, dict)
            else config.get("vocab_size")
        )
    else:
        text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
        val = getattr(text_cfg, "vocab_size", None)
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return int(val)
    return None


def validate_traditional_mlp_tensor_shape(
    name: str,
    rel_path: str,
    shape: tuple,
    ref_shape: tuple,
    expert_idx: int,
    ref_expert_idx: int,
    expert_intermediate_size: Optional[int],
    ref_intermediate_size: Optional[int],
    expert_hidden_size: Optional[int] = None,
    ref_hidden_size: Optional[int] = None,
) -> None:
    """
    Validates a routed Traditional MoE MLP tensor shape across experts.
    Allows heterogeneous `intermediate_size` across experts for `mlp.gate_proj`,
    `mlp.up_proj`, `mlp.down_proj`, and `mlp.gate_up_proj` weights and biases when
    `hidden_size` matches across all experts and each expert's intermediate dimension
    matches its own text config's `intermediate_size`.
    """
    if (
        expert_hidden_size is not None
        and ref_hidden_size is not None
        and expert_hidden_size != ref_hidden_size
    ):
        raise ValueError(
            f"Cannot route '{name}': expert {expert_idx} has hidden_size={expert_hidden_size} "
            f"while expert {ref_expert_idx} has hidden_size={ref_hidden_size}."
        )

    mlp_rel = rel_path[len("mlp.") :] if rel_path.startswith("mlp.") else rel_path

    if mlp_rel in ("gate_proj.weight", "up_proj.weight"):
        if len(shape) != 2 or len(ref_shape) != 2:
            raise ValueError(
                f"Cannot route '{name}': expected 2D weight, got expert {expert_idx} shape "
                f"{shape} and expert {ref_expert_idx} shape {ref_shape}."
            )
        if shape[1] != ref_shape[1] or (
            expert_hidden_size is not None and shape[1] != expert_hidden_size
        ):
            raise ValueError(
                f"Cannot route '{name}': expert {expert_idx} has hidden dimension {shape[1]} "
                f"(shape {shape}) while expert {ref_expert_idx} has {ref_shape[1]} "
                f"(shape {ref_shape})."
            )
        if expert_intermediate_size is not None and ref_intermediate_size is not None:
            if shape[0] != expert_intermediate_size or ref_shape[0] != ref_intermediate_size:
                raise ValueError(
                    f"Cannot route '{name}': expert {expert_idx} has shape {shape} "
                    f"(expected intermediate_size={expert_intermediate_size}) while expert "
                    f"{ref_expert_idx} has shape {ref_shape} "
                    f"(expected intermediate_size={ref_intermediate_size})."
                )
            return
        if shape != ref_shape:
            raise ValueError(
                f"Cannot route '{name}': expert {expert_idx} has shape {shape} "
                f"while expert {ref_expert_idx} has {ref_shape}."
            )
        return

    if mlp_rel in ("gate_proj.bias", "up_proj.bias"):
        if len(shape) != 1 or len(ref_shape) != 1:
            raise ValueError(
                f"Cannot route '{name}': expected 1D bias, got expert {expert_idx} shape "
                f"{shape} and expert {ref_expert_idx} shape {ref_shape}."
            )
        if expert_intermediate_size is not None and ref_intermediate_size is not None:
            if shape[0] != expert_intermediate_size or ref_shape[0] != ref_intermediate_size:
                raise ValueError(
                    f"Cannot route '{name}': expert {expert_idx} has shape {shape} "
                    f"(expected intermediate_size={expert_intermediate_size}) while expert "
                    f"{ref_expert_idx} has shape {ref_shape} "
                    f"(expected intermediate_size={ref_intermediate_size})."
                )
            return
        if shape != ref_shape:
            raise ValueError(
                f"Cannot route '{name}': expert {expert_idx} has shape {shape} "
                f"while expert {ref_expert_idx} has {ref_shape}."
            )
        return

    if mlp_rel == "down_proj.weight":
        if len(shape) != 2 or len(ref_shape) != 2:
            raise ValueError(
                f"Cannot route '{name}': expected 2D weight, got expert {expert_idx} shape "
                f"{shape} and expert {ref_expert_idx} shape {ref_shape}."
            )
        if shape[0] != ref_shape[0] or (
            expert_hidden_size is not None and shape[0] != expert_hidden_size
        ):
            raise ValueError(
                f"Cannot route '{name}': expert {expert_idx} has hidden dimension {shape[0]} "
                f"(shape {shape}) while expert {ref_expert_idx} has {ref_shape[0]} "
                f"(shape {ref_shape})."
            )
        if expert_intermediate_size is not None and ref_intermediate_size is not None:
            if shape[1] != expert_intermediate_size or ref_shape[1] != ref_intermediate_size:
                raise ValueError(
                    f"Cannot route '{name}': expert {expert_idx} has shape {shape} "
                    f"(expected intermediate_size={expert_intermediate_size}) while expert "
                    f"{ref_expert_idx} has shape {ref_shape} "
                    f"(expected intermediate_size={ref_intermediate_size})."
                )
            return
        if shape != ref_shape:
            raise ValueError(
                f"Cannot route '{name}': expert {expert_idx} has shape {shape} "
                f"while expert {ref_expert_idx} has {ref_shape}."
            )
        return

    if mlp_rel == "down_proj.bias":
        if shape != ref_shape or (
            expert_hidden_size is not None and (len(shape) != 1 or shape[0] != expert_hidden_size)
        ):
            raise ValueError(
                f"Cannot route '{name}': expert {expert_idx} has shape {shape} "
                f"while expert {ref_expert_idx} has {ref_shape}."
            )
        return

    if mlp_rel == "gate_up_proj.weight":
        if len(shape) != 2 or len(ref_shape) != 2:
            raise ValueError(
                f"Cannot route '{name}': expected 2D weight, got expert {expert_idx} shape "
                f"{shape} and expert {ref_expert_idx} shape {ref_shape}."
            )
        if shape[1] != ref_shape[1] or (
            expert_hidden_size is not None and shape[1] != expert_hidden_size
        ):
            raise ValueError(
                f"Cannot route '{name}': expert {expert_idx} has hidden dimension {shape[1]} "
                f"(shape {shape}) while expert {ref_expert_idx} has {ref_shape[1]} "
                f"(shape {ref_shape})."
            )
        if expert_intermediate_size is not None and ref_intermediate_size is not None:
            if (
                shape[0] != 2 * expert_intermediate_size
                or ref_shape[0] != 2 * ref_intermediate_size
            ):
                raise ValueError(
                    f"Cannot route '{name}': expert {expert_idx} has shape {shape} "
                    f"(expected 2 * intermediate_size={2 * expert_intermediate_size}) while expert "
                    f"{ref_expert_idx} has shape {ref_shape} "
                    f"(expected 2 * intermediate_size={2 * ref_intermediate_size})."
                )
            return
        if shape != ref_shape:
            raise ValueError(
                f"Cannot route '{name}': expert {expert_idx} has shape {shape} "
                f"while expert {ref_expert_idx} has {ref_shape}."
            )
        return

    if mlp_rel == "gate_up_proj.bias":
        if len(shape) != 1 or len(ref_shape) != 1:
            raise ValueError(
                f"Cannot route '{name}': expected 1D bias, got expert {expert_idx} shape "
                f"{shape} and expert {ref_expert_idx} shape {ref_shape}."
            )
        if expert_intermediate_size is not None and ref_intermediate_size is not None:
            if (
                shape[0] != 2 * expert_intermediate_size
                or ref_shape[0] != 2 * ref_intermediate_size
            ):
                raise ValueError(
                    f"Cannot route '{name}': expert {expert_idx} has shape {shape} "
                    f"(expected 2 * intermediate_size={2 * expert_intermediate_size}) while expert "
                    f"{ref_expert_idx} has shape {ref_shape} "
                    f"(expected 2 * intermediate_size={2 * ref_intermediate_size})."
                )
            return
        if shape != ref_shape:
            raise ValueError(
                f"Cannot route '{name}': expert {expert_idx} has shape {shape} "
                f"while expert {ref_expert_idx} has {ref_shape}."
            )
        return

    if shape != ref_shape:
        raise ValueError(
            f"Cannot route '{name}': expert {expert_idx} has shape {shape} "
            f"while expert {ref_expert_idx} has {ref_shape}."
        )


def _find_layers_on(module):
    """Returns the transformer block ModuleList (`layers`, `h`, or `blocks`) directly on `module`."""
    if module is None:
        return None
    for attr in ("layers", "h", "blocks"):
        candidate = getattr(module, attr, None)
        if isinstance(candidate, torch.nn.ModuleList):
            return candidate
    return None


def _find_decoder_and_layers(model):
    """
    Dynamically locates `(decoder_module, layers_module_list)` for both text-only
    causal LMs (`LlamaForCausalLM`, `GPT2LMHeadModel`, etc.) and multimodal VLMs
    (`Gemma3ForConditionalGeneration` in both transformers 4.51 `language_model.model`
    and 4.52+/5.x `model.language_model`, `Idefics*`, `Qwen2VL*`, `Mistral3*`, etc.)
    without ever picking a vision encoder's layers.
    """
    visited = set()

    def _try_candidate(mod):
        if mod is None or id(mod) in visited:
            return None
        visited.add(id(mod))
        layers = _find_layers_on(mod)
        if layers is not None:
            return mod, layers
        if hasattr(mod, "get_decoder"):
            try:
                dec = mod.get_decoder()
            except Exception:
                dec = None
            if dec is not None and id(dec) != id(mod):
                res = _try_candidate(dec)
                if res is not None:
                    return res
        for attr in ("language_model", "text_model", "decoder", "model"):
            sub = getattr(mod, attr, None)
            if sub is not None and id(sub) != id(mod):
                res = _try_candidate(sub)
                if res is not None:
                    return res
        return None

    # 1. Explicit get_decoder() on the outer model (works for Llama, Qwen, Gemma3 4.51 & 4.52+/5.x)
    if hasattr(model, "get_decoder"):
        try:
            dec = model.get_decoder()
        except Exception:
            dec = None
        res = _try_candidate(dec)
        if res is not None:
            return res

    # 2. Explicit language/text backbones on multimodal models
    for attr in ("language_model", "text_model"):
        res = _try_candidate(getattr(model, attr, None))
        if res is not None:
            return res

    outer_model = getattr(model, "model", None)
    if outer_model is not None:
        for attr in ("language_model", "text_model"):
            res = _try_candidate(getattr(outer_model, attr, None))
            if res is not None:
                return res
        res = _try_candidate(outer_model)
        if res is not None:
            return res

    # 3. Fallback to base_model_prefix (e.g. GPT-2's `transformer.h`)
    base_prefix = getattr(model, "base_model_prefix", "")
    base = getattr(model, base_prefix, None) if base_prefix else None
    res = _try_candidate(base)
    if res is not None:
        return res

    # Fallback when no block ModuleList is present
    fallback_decoder = None
    if hasattr(model, "get_decoder"):
        try:
            fallback_decoder = model.get_decoder()
        except Exception:
            fallback_decoder = None
    if fallback_decoder is None:
        fallback_decoder = base
    return fallback_decoder, None


def inspect_model_structure(model):
    """
    Extracts structural metadata from a causal LM or multimodal VLM (meta or materialized):
    decoder prefix, layers prefix, embedding prefix, per-block projection
    modules (with 2D `.weight` and feature dims), per-block submodules,
    MLP presence, and vocabulary-indexed parameter names.
    """
    module_names = {id(mod): name for name, mod in model.named_modules()}

    decoder, layers = _find_decoder_and_layers(model)
    base_prefix = getattr(model, "base_model_prefix", "")
    decoder_prefix = (
        module_names.get(id(decoder), base_prefix) if decoder is not None else base_prefix
    )
    layers_prefix = module_names.get(id(layers), "") if layers is not None else ""
    embed_mod = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if embed_mod is None and decoder is not None:
        embed_mod = getattr(decoder, "embed_tokens", None)
    out_embed_mod = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    embed_prefix = module_names.get(id(embed_mod), "") if embed_mod is not None else ""

    vocab_params = set()
    for mod in (embed_mod, out_embed_mod):
        if mod is not None:
            mod_name = module_names.get(id(mod), "")
            for p_name, _ in mod.named_parameters(recurse=False):
                full = f"{mod_name}.{p_name}" if mod_name else p_name
                vocab_params.add(full)
    if embed_mod is not None and hasattr(embed_mod, "weight"):
        embed_weight_id = id(embed_mod.weight)
        for name, tensor in model.state_dict(keep_vars=True).items():
            if id(tensor) == embed_weight_id:
                vocab_params.add(name)

    block_projections = {}
    block_submodules = {}
    block_mlps = {}
    if layers is not None:
        for block_id, layer in enumerate(layers):
            projs = {}
            subs = set()
            for sub_name, sub_mod in layer.named_modules():
                if not sub_name:
                    continue
                subs.add(sub_name)
                if isinstance(sub_mod, torch.nn.Embedding):
                    continue
                weight = sub_mod._parameters.get("weight") if hasattr(sub_mod, "_parameters") else None
                if isinstance(weight, torch.Tensor) and weight.ndim == 2:
                    if isinstance(sub_mod, torch.nn.Linear):
                        in_f, out_f = sub_mod.in_features, sub_mod.out_features
                    else:
                        # transformers Conv1D stores (in_features, out_features)
                        in_f, out_f = weight.shape[0], weight.shape[1]
                    projs[sub_name] = (int(in_f), int(out_f))
            block_projections[block_id] = projs
            block_submodules[block_id] = subs
            mlp = getattr(layer, "mlp", None)
            block_mlps[block_id] = mlp is not None and any(True for _ in mlp.parameters())

    return {
        "decoder_prefix": decoder_prefix,
        "layers_prefix": layers_prefix,
        "embed_prefix": embed_prefix,
        "num_layers": len(layers) if layers is not None else 0,
        "block_projections": block_projections,
        "block_submodules": block_submodules,
        "block_mlps": block_mlps,
        "vocab_params": vocab_params,
        "intermediate_size": get_text_intermediate_size(getattr(model, "config", None)),
    }


class ExpertCheckpoint:
    MAX_OPEN_HANDLES = 4

    def __init__(
        self,
        model_id,
        model_cls,
        torch_dtype,
        adapter_id: Optional[str] = None,
        keep_multimodal: bool = False,
    ):
        """
        A lazy, read-only view of the weights of an expert, keyed by the
        parameter names of the model (as in `model.state_dict()`).

        Parameters
        ----------
        model_id: str
            The id of the expert on the HF Hub or a local directory.
        model_cls: type
            The class used to load the expert.
        torch_dtype: torch.dtype
            The datatype of the floating point weights.
        adapter_id: str, optional
            Optional PEFT LoRA adapter (local directory or HF Hub ID) whose
            deltas are applied lazily on every `tensor()` read.
        keep_multimodal: bool, default=False
            When True, preserves full multimodal checkpoints (vision tower,
            multimodal projector, and `language_model.` prefixes) instead of
            stripping them down to a text-only causal LM.

        Raises
        ------
        NotStreamable
            When the safetensors files do not match the model parameters.
        """
        self.model_id = model_id
        self.adapter_id = adapter_id
        self.torch_dtype = torch_dtype
        self.keep_multimodal = bool(keep_multimodal)
        self._handles = OrderedDict()
        self._shapes = {}
        self._stored_dtypes = {}
        self._owners = {}
        self.lora_unties_embeddings = False
        self._lora = LoraAdapter(adapter_id) if adapter_id is not None else None

        try:
            # Same configuration class as from_pretrained, e.g. the text config of a
            # multimodal checkpoint when the model class is a text-only causal LM
            config_cls = getattr(model_cls, "config_class", None)
            if config_cls is None:
                config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
            else:
                config = config_cls.from_pretrained(model_id)
        except Exception as error:
            self.close()
            raise NotStreamable(f"cannot load the model config: {error}") from error

        if _has_quantization_config(config):
            self.close()
            raise NotStreamable(
                f"{model_id} is a quantized checkpoint (quantization_config is set); "
                "streaming cannot dequantize weights"
            )

        try:
            model = _instantiate_on_meta(model_cls, config, torch_dtype)
        except Exception as error:
            self.close()
            raise NotStreamable(f"cannot build the model skeleton: {error}") from error

        if getattr(model, "_keep_in_fp32_modules", None):
            self.close()
            raise NotStreamable(f"{type(model).__name__} keeps modules in float32")

        self.model_class_name = type(model).__name__
        # transformers 5: {tied copy: source}, earlier versions: [tied copies]
        tied = getattr(model, "_tied_weights_keys", None) or []
        text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
        ties_embeddings = bool(getattr(text_config, "tie_word_embeddings", False))
        self.ties_word_embeddings = ties_embeddings
        self._tie_sources = dict(tied) if isinstance(tied, dict) and ties_embeddings else {}
        self.tied_keys = list(tied) if ties_embeddings else []
        self.config = model.config
        self.config.torch_dtype = torch_dtype
        self.intermediate_size = get_text_intermediate_size(self.config)
        self.hidden_size = get_text_hidden_size(self.config)
        self.vocab_size = get_text_vocab_size(self.config)
        self.generation_config = self._generation_config(model_id, model)
        self.structure = inspect_model_structure(model)

        expected = model.state_dict(keep_vars=True)
        expected_names = set(expected)
        self._directory = self._local_directory(model_id)

        try:
            stored = self._stored_tensors(model, expected_names)
            if not self.keep_multimodal:
                language_model = self._language_model_tensors(model)
                # A text-only causal LM read from a multimodal checkpoint
                if sum(n in language_model for n in expected) > sum(n in stored for n in expected):
                    stored = language_model
            del model

            # Tied parameters share the same object, e.g. lm_head and embed_tokens
            owners = {}
            for name, tensor in expected.items():
                owners.setdefault(id(tensor), []).append(name)

            # A tied copy always takes the values of the owner of the shared parameter,
            # as the loaded model does, even when the checkpoint also stores the copy
            self._sources = {}
            self._owners = {}
            self.aliases = set()
            for name, tensor in expected.items():
                group = owners[id(tensor)]
                if name in self._tie_sources and self._tie_sources[name] in stored:
                    group = [self._tie_sources[name]]
                owner = next((n for n in group if n in stored), None)
                if owner is None:
                    raise NotStreamable(f"'{name}' is not stored in {model_id}")
                self._sources[name] = stored[owner]
                self._owners[name] = owner
                if name != owner:
                    self.aliases.add(name)

                file, key = self._sources[name]
                slice_info = self._handle(file).get_slice(key)
                stored_dtype = slice_info.get_dtype()
                if stored_dtype in _QUANTIZED_SAFETENSORS_DTYPES:
                    raise NotStreamable(
                        f"quantized/FP8 dtype {stored_dtype} for '{name}' is not supported in streaming mode"
                    )
                if stored_dtype not in _FROM_SAFETENSORS:
                    raise NotStreamable(f"unsupported dtype {stored_dtype} for '{name}'")
                shape = tuple(slice_info.get_shape())
                if shape != tuple(tensor.shape):
                    raise NotStreamable(
                        f"'{name}' has shape {shape} in {model_id}, expected {tuple(tensor.shape)}"
                    )
                self._shapes[name] = shape
                self._stored_dtypes[name] = _FROM_SAFETENSORS[stored_dtype]
            if self._lora is not None:
                self.lora_unties_embeddings = any(
                    self._lora.has_delta(alias) for alias in self.aliases
                )
        finally:
            # Release all shard file descriptors after metadata inspection
            self.close()

    @staticmethod
    def _generation_config(model_id, model):
        try:
            return GenerationConfig.from_pretrained(model_id).to_dict()
        except OSError:
            return model.generation_config.to_dict()

    @staticmethod
    def _local_directory(model_id):
        if os.path.isdir(model_id):
            return model_id
        # Download only the shards used by the model, not other weight formats of the repo
        try:
            index = hf_hub_download(model_id, "model.safetensors.index.json")
            with open(index, "r", encoding="utf-8") as f:
                files = sorted(set(json.load(f)["weight_map"].values()))
        except EntryNotFoundError:
            files = ["model.safetensors"]
        return snapshot_download(model_id, allow_patterns=["*.json", *files])

    def _handle(self, file):
        if file in self._handles:
            self._handles.move_to_end(file)
            return self._handles[file]
        while len(self._handles) >= self.MAX_OPEN_HANDLES:
            self._handles.popitem(last=False)
        path = os.path.join(self._directory, file)
        handle = safe_open(path, framework="pt", device="cpu")
        self._handles[file] = handle
        return handle

    def close(self):
        """Releases all open safetensors shard handles and mmap regions."""
        self._handles.clear()
        if self._lora is not None:
            self._lora.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def _weight_map(self):
        """The safetensors file of every key stored in the checkpoint."""
        index = os.path.join(self._directory, "model.safetensors.index.json")
        if os.path.isfile(index):
            with open(index, "r", encoding="utf-8") as f:
                return json.load(f)["weight_map"]
        if os.path.isfile(os.path.join(self._directory, "model.safetensors")):
            keys = self._handle("model.safetensors").keys()
            return {key: "model.safetensors" for key in keys}
        raise NotStreamable(f"no safetensors weights found for {self.model_id}")

    @staticmethod
    def _apply_key_transforms(name, fix_key, key_mapping):
        name, _ = fix_key(name)
        for pattern, replacement in key_mapping.items():
            name, n_replaced = re.subn(pattern, replacement, name)
            if n_replaced:
                break
        return name

    def _stored_tensors(self, model, expected_names=None):
        """
        This function maps the parameter names to their (file, key) in the checkpoint,
        renaming the keys as `from_pretrained` does.
        """
        weight_map = self._weight_map()
        expected_names = expected_names or set()

        key_mapping = getattr(model, "_checkpoint_conversion_mapping", None) or {}
        # A task model (e.g. a causal LM) loaded from a checkpoint that nests it under
        # the base model prefix, e.g. "language_model." in multimodal Gemma3 checkpoints
        prefix = getattr(model, "base_model_prefix", "")
        prefix_dot = f"{prefix}." if prefix else ""
        expects_prefix = bool(prefix) and hasattr(model, prefix)

        # Class specific key fixes (transformers < 5)
        fix_key = getattr(model, "_fix_state_dict_key_on_load", lambda key: (key, False))
        transformed = [
            (self._apply_key_transforms(key, fix_key, key_mapping), file, key)
            for key, file in weight_map.items()
        ]
        has_prefix = bool(prefix_dot) and any(
            name.startswith(prefix_dot) for name, _, _ in transformed
        )

        stored = {}
        for name, file, key in transformed:
            if not self.keep_multimodal:
                if expects_prefix and not has_prefix:
                    # Preserve top-level keys (e.g. lm_head.weight) that are already expected unprefixed
                    if name not in expected_names:
                        name = f"{prefix_dot}{name}"
                elif has_prefix and not expects_prefix:
                    if not name.startswith(prefix_dot):
                        continue
                    name = name[len(prefix_dot) :]
            stored[name] = (file, key)
        return stored

    # Where multimodal checkpoints store their language model, in the layout of a
    # text-only causal LM: transformers < 4.52, 5.4-5.5, then >= 4.52 (e.g. Gemma3, Mistral3)
    LANGUAGE_MODEL_PREFIXES = (
        ("language_model.model.", "model."),
        ("language_model.lm_head.", "lm_head."),
        ("model.language_model.model.", "model."),
        ("model.language_model.", "model."),
        ("language_model.", "model."),
    )

    def _language_model_tensors(self, model=None):
        """Maps the language model of a multimodal checkpoint to a text-only causal LM."""
        base_prefix = getattr(model, "base_model_prefix", "") if model is not None else ""
        model_target = f"{base_prefix}." if base_prefix else "model."
        key_mapping = (getattr(model, "_checkpoint_conversion_mapping", None) or {}) if model is not None else {}
        fix_key = (
            getattr(model, "_fix_state_dict_key_on_load", lambda key: (key, False))
            if model is not None
            else (lambda key: (key, False))
        )

        prefixes = tuple(
            (src, model_target if dst == "model." else dst)
            for src, dst in self.LANGUAGE_MODEL_PREFIXES
        )

        stored = {}
        for key, file in self._weight_map().items():
            mapped = None
            for prefix, replacement in prefixes:
                if key.startswith(prefix):
                    mapped = replacement + key[len(prefix) :]
                    break
            else:
                if key.startswith("lm_head."):
                    mapped = key
            if mapped is not None:
                mapped = self._apply_key_transforms(mapped, fix_key, key_mapping)
                stored[mapped] = (file, key)
        return stored

    def __contains__(self, name):
        return name in self._sources

    def names(self):
        return list(self._sources)

    def shape(self, name):
        return self._shapes[name]

    def dtype(self, name):
        """The datatype of the parameter once loaded with `torch_dtype`."""
        stored = self._stored_dtypes[name]
        return self.torch_dtype if stored.is_floating_point else stored

    def tensor(self, name):
        file, key = self._sources[name]
        tensor = self._handle(file).get_tensor(key)
        if tensor.is_floating_point():
            tensor = tensor.to(self.torch_dtype)
        if self._lora is not None:
            if self._lora.has_delta(name):
                tensor = self._lora.apply_delta(name, tensor)
            elif name in self.aliases:
                owner = self._owners[name]
                if self._lora.has_delta(owner):
                    tensor = self._lora.apply_delta(owner, tensor)
        return tensor


def _parse_size(size):
    """Converts "9GB" / "500MiB" / 1000 to a positive number of bytes."""
    if isinstance(size, bool):
        raise ValueError(f"Invalid shard size: {size!r}")
    if isinstance(size, int):
        if size <= 0:
            raise ValueError(f"Shard size must be positive: {size!r}")
        return size
    if not isinstance(size, str):
        raise ValueError(f"Invalid shard size: {size!r}")
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMGT]?)(I?)B\s*", size.upper())
    if match is None:
        raise ValueError(f"Invalid shard size: {size}")
    base = 1024 if match.group(3) else 1000
    limit = int(float(match.group(1)) * base ** " KMGT".index(match.group(2) or " "))
    if limit <= 0:
        raise ValueError(f"Shard size must be positive: {size!r}")
    return limit


def clean_safetensors_shards(directory):
    """Removes existing safetensors shards and index file from `directory`."""
    if not os.path.isdir(directory):
        return
    for file in os.listdir(directory):
        full_path = os.path.join(directory, file)
        if not os.path.isfile(full_path):
            continue
        if file == "model.safetensors.index.json" or file.endswith(".safetensors"):
            os.remove(full_path)


def write_safetensors(directory, entries, max_shard_size="9GB"):
    """
    This function writes the merged checkpoint without holding it in memory.
    The headers are built from the planned shapes, then each tensor is computed
    and written right away.

    Parameters
    ----------
    directory: str
        The output directory.
    entries: list
        Tuples (name, shape, dtype, compute) where compute() returns the tensor.
    max_shard_size: int or str, default="9GB"
        The largest size of a safetensors shard.
    """
    limit = _parse_size(max_shard_size)
    seen = set()
    for name, _, dtype, _ in entries:
        if name in seen:
            raise ValueError(f"Duplicate tensor name in safetensors entries: '{name}'")
        seen.add(name)
        if dtype not in _TO_SAFETENSORS:
            raise ValueError(f"Cannot write {dtype} tensors to safetensors")

    os.makedirs(directory, exist_ok=True)
    # The new shards are written apart and replace the previous ones once complete
    staging = os.path.join(directory, ".mixturekit-staging")
    shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging)
    nbytes = lambda shape, dtype: torch.Size(shape).numel() * dtype.itemsize

    try:
        shards, current, current_size = [], [], 0
        for entry in entries:
            size = nbytes(entry[1], entry[2])
            if current and current_size + size > limit:
                shards.append(current)
                current, current_size = [], 0
            current.append(entry)
            current_size += size
        shards.append(current)

        n_shards = len(shards)
        weight_map, total_size = {}, 0
        for shard_idx, shard in enumerate(shards, start=1):
            file = (
                "model.safetensors"
                if n_shards == 1
                else f"model-{shard_idx:05d}-of-{n_shards:05d}.safetensors"
            )
            header, offset = {"__metadata__": {"format": "pt"}}, 0
            for name, shape, dtype, _ in shard:
                size = nbytes(shape, dtype)
                header[name] = {
                    "dtype": _TO_SAFETENSORS[dtype],
                    "shape": list(shape),
                    "data_offsets": [offset, offset + size],
                }
                offset += size
                weight_map[name] = file
            total_size += offset

            header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
            header_bytes += b" " * (-len(header_bytes) % 8)

            with open(os.path.join(staging, file), "wb") as f:
                f.write(struct.pack("<Q", len(header_bytes)))
                f.write(header_bytes)
                for name, shape, dtype, compute in shard:
                    tensor = compute()
                    if tuple(tensor.shape) != tuple(shape) or tensor.dtype != dtype:
                        raise RuntimeError(
                            f"'{name}' was planned as {tuple(shape)} {dtype}, "
                            f"got {tuple(tensor.shape)} {tensor.dtype}"
                        )
                    data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
                    f.write(data.numpy().data)
                    del tensor, data

        if n_shards > 1:
            index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
            with open(os.path.join(staging, "model.safetensors.index.json"), "w") as f:
                json.dump(index, f, indent=2)

        # Shards of a previous build would be loaded instead of (or mixed with) the new ones
        clean_safetensors_shards(directory)
        for file in os.listdir(staging):
            os.replace(os.path.join(staging, file), os.path.join(directory, file))
        os.rmdir(staging)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
