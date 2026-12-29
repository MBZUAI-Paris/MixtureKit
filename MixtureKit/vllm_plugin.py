"""
Out-of-tree vLLM model registry plugin for MixtureKit::

    from MixtureKit.vllm_plugin import register, vllm_serve_command

    register()  # registers MixtureKitForCausalLM with vLLM's ModelRegistry

Follows vLLM's official general plugin protocol via the
``[project.entry-points."vllm.general_plugins"]`` entry point
(``mixturekit = "MixtureKit.vllm_plugin:register"``) without requiring ``vllm`` as
a hard dependency.

Enables non-exportable MixtureKit checkpoints—including **BTX**, **BTS**,
heterogeneous **Traditional** MoEs, and **VLM** MixtureKit checkpoints—to register
cleanly under vLLM's out-of-tree model registry while delegating execution to
MixtureKit's ``AutoModelForCausalLM`` (``trust_remote_code=True``) modeling code.
"""

from __future__ import annotations

import importlib.util
import os
import shlex
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

PLUGIN_NAME = "mixturekit"
PLUGIN_ARCHITECTURE = "MixtureKitForCausalLM"
PLUGIN_ENTRYPOINT = "MixtureKit.vllm_plugin:register"
PLUGIN_MODEL_CLASS = "MixtureKit.vllm_plugin:MixtureKitVllmForCausalLM"

__all__ = [
    "PLUGIN_NAME",
    "PLUGIN_ARCHITECTURE",
    "PLUGIN_ENTRYPOINT",
    "PLUGIN_MODEL_CLASS",
    "is_vllm_available",
    "get_supported_architectures",
    "register",
    "MixtureKitVllmForCausalLM",
    "vllm_serve_command",
]

_DTYPE_MAP: Dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
    "float": torch.float32,
}


def is_vllm_available() -> bool:
    """Return True if ``vllm`` is importable without importing it eagerly."""
    return importlib.util.find_spec("vllm") is not None


def get_supported_architectures() -> List[str]:
    """Return the list of model architectures registered by this vLLM plugin."""
    return [PLUGIN_ARCHITECTURE]


def _resolve_dtype(dtype: Optional[Union[str, torch.dtype]]) -> Optional[torch.dtype]:
    """Normalize a string or ``torch.dtype`` value into ``torch.dtype`` or ``None``."""
    if dtype is None:
        return None
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        cleaned = dtype.strip().removeprefix("torch.").lower()
        if not cleaned or cleaned == "auto":
            return None
        if cleaned in _DTYPE_MAP:
            return _DTYPE_MAP[cleaned]
        raise ValueError(
            f"Unsupported dtype {dtype!r}: expected one of "
            f"{sorted(_DTYPE_MAP)} or 'auto'."
        )
    raise TypeError(f"dtype must be a torch.dtype, str, or None; got {type(dtype).__name__}")


def _load_transformers_checkpoint(
    model_path: str,
    *,
    dtype: Optional[torch.dtype] = None,
    trust_remote_code: bool = True,
    **kwargs: Any,
) -> nn.Module:
    """Load a MixtureKit checkpoint via Transformers with v4/v5 dtype & VLM compatibility."""
    import transformers
    from transformers import AutoModelForCausalLM

    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        **kwargs,
    }

    def _call_from_pretrained(loader: Any) -> nn.Module:
        if dtype is None:
            return loader.from_pretrained(model_path, **load_kwargs)
        try:
            return loader.from_pretrained(model_path, dtype=dtype, **load_kwargs)
        except TypeError:
            return loader.from_pretrained(model_path, torch_dtype=dtype, **load_kwargs)

    try:
        return _call_from_pretrained(AutoModelForCausalLM)
    except ValueError:
        vlm_loader = getattr(transformers, "AutoModelForImageTextToText", None)
        if vlm_loader is not None:
            try:
                return _call_from_pretrained(vlm_loader)
            except Exception:
                pass
        raise


def _set_nested_param(module: nn.Module, param_name: str, new_param: nn.Parameter) -> None:
    """Replace a parameter on ``module`` given its dotted attribute path."""
    parts = param_name.split(".")
    parent = module
    for attr in parts[:-1]:
        parent = getattr(parent, attr)
    setattr(parent, parts[-1], new_param)


def _set_nested_buffer(module: nn.Module, buffer_name: str, new_tensor: torch.Tensor) -> None:
    """Replace a buffer on ``module`` given its dotted attribute path."""
    parts = buffer_name.split(".")
    parent = module
    for attr in parts[:-1]:
        parent = getattr(parent, attr)
    parent.register_buffer(parts[-1], new_tensor)


class MixtureKitVllmForCausalLM(nn.Module):
    """
    vLLM-compatible out-of-tree adapter wrapping a MixtureKit checkpoint.

    Allows non-exportable MixtureKit models (**BTX**, **BTS**, heterogeneous
    **Traditional** MoEs, and **VLM** MixtureKit checkpoints) loaded via
    ``AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`` to
    plug cleanly into vLLM's out-of-tree ``ModelRegistry``.
    """

    architecture: str = PLUGIN_ARCHITECTURE

    def __init__(
        self,
        vllm_config: Any = None,
        prefix: str = "",
        *,
        config: Any = None,
        model: Optional[nn.Module] = None,
        model_path: Optional[Union[str, os.PathLike[str]]] = None,
        dtype: Optional[Union[str, torch.dtype]] = None,
        device: Optional[Union[str, torch.device]] = None,
        trust_remote_code: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.prefix = prefix
        self.trust_remote_code = bool(trust_remote_code)

        model_config = getattr(vllm_config, "model_config", None) if vllm_config is not None else None
        if config is None and model_config is not None:
            config = getattr(model_config, "hf_config", None)
        if config is None and vllm_config is not None:
            config = getattr(vllm_config, "hf_config", None)
        if config is None and model is not None:
            config = getattr(model, "config", None)

        if model_path is None and model_config is not None:
            model_path = getattr(model_config, "model", None)
        self.model_path: Optional[str] = os.fspath(model_path) if model_path is not None else None

        if dtype is None and model_config is not None:
            dtype = getattr(model_config, "dtype", None)
        resolved_dtype = _resolve_dtype(dtype)
        self._dtype = resolved_dtype
        self._device = device

        if model is None and config is not None:
            model = self._build_model_from_config_or_path(
                config=config,
                model_path=self.model_path,
                dtype=resolved_dtype,
                trust_remote_code=self.trust_remote_code,
            )

        if model is not None:
            if resolved_dtype is not None or device is not None:
                move_kwargs: Dict[str, Any] = {}
                if resolved_dtype is not None:
                    move_kwargs["dtype"] = resolved_dtype
                if device is not None:
                    move_kwargs["device"] = device
                has_meta = any(p.device.type == "meta" for p in model.parameters())
                if not has_meta and move_kwargs:
                    model = model.to(**move_kwargs)

        self.model: Optional[nn.Module] = model
        self.config: Any = config if config is not None else getattr(model, "config", None)

    @staticmethod
    def _build_model_from_config_or_path(
        *,
        config: Any,
        model_path: Optional[str],
        dtype: Optional[torch.dtype],
        trust_remote_code: bool,
    ) -> Optional[nn.Module]:
        """Instantiate an underlying MixtureKit model for vLLM initialization when possible."""
        from transformers import AutoModelForCausalLM, PretrainedConfig

        if isinstance(config, PretrainedConfig):
            try:
                return AutoModelForCausalLM.from_config(
                    config,
                    trust_remote_code=trust_remote_code,
                )
            except Exception:
                pass

        if model_path and os.path.isdir(model_path) and os.path.isfile(
            os.path.join(model_path, "config.json")
        ):
            return _load_transformers_checkpoint(
                model_path,
                dtype=dtype,
                trust_remote_code=trust_remote_code,
            )
        return None

    @classmethod
    def from_pretrained_checkpoint(
        cls,
        model_path: Union[str, os.PathLike[str]],
        dtype: Optional[Union[str, torch.dtype]] = None,
        device: Optional[Union[str, torch.device]] = None,
        *,
        trust_remote_code: bool = True,
        **kwargs: Any,
    ) -> "MixtureKitVllmForCausalLM":
        """Load a MixtureKit checkpoint directly into a ``MixtureKitVllmForCausalLM`` adapter."""
        resolved_path = os.fspath(model_path)
        if not isinstance(resolved_path, str) or not resolved_path.strip():
            raise ValueError(f"model_path must be a non-empty path, got {model_path!r}")

        resolved_dtype = _resolve_dtype(dtype)
        model = _load_transformers_checkpoint(
            resolved_path,
            dtype=resolved_dtype,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )
        if device is not None:
            model = model.to(device)
        model.eval()
        return cls(
            model=model,
            config=getattr(model, "config", None),
            model_path=resolved_path,
            dtype=resolved_dtype,
            device=device,
            trust_remote_code=trust_remote_code,
        )

    def _require_model(self) -> nn.Module:
        if self.model is None:
            raise RuntimeError(
                "MixtureKitVllmForCausalLM has no loaded model. Instantiate via "
                "MixtureKitVllmForCausalLM.from_pretrained_checkpoint(model_path) "
                "or pass model=<nn.Module>."
            )
        return self.model

    def forward(
        self,
        input_ids: Optional[torch.Tensor],
        positions: Optional[torch.Tensor] = None,
        intermediate_tensors: Any = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Run a forward pass through the wrapped MixtureKit model and return final hidden states.

        Accepts either 1D packed token tensors ``(num_tokens,)`` (vLLM style) or 2D
        batched tensors ``(batch_size, seq_len)`` and returns hidden states with
        matching leading dimensions.
        """
        model = self._require_model()
        if input_ids is None and inputs_embeds is None:
            raise ValueError("Either input_ids or inputs_embeds must be provided.")

        was_1d = False
        forward_kwargs: Dict[str, Any] = dict(kwargs)
        forward_kwargs.setdefault("output_hidden_states", True)
        forward_kwargs.setdefault("use_cache", False)

        if input_ids is not None:
            was_1d = input_ids.ndim == 1
            forward_kwargs["input_ids"] = input_ids.unsqueeze(0) if was_1d else input_ids
        if inputs_embeds is not None:
            if input_ids is None:
                was_1d = inputs_embeds.ndim == 2
            forward_kwargs["inputs_embeds"] = (
                inputs_embeds.unsqueeze(0) if inputs_embeds.ndim == 2 else inputs_embeds
            )
        if positions is not None:
            forward_kwargs["position_ids"] = (
                positions.unsqueeze(0) if positions.ndim == 1 else positions
            )

        outputs = model(**forward_kwargs)

        if isinstance(outputs, torch.Tensor):
            hidden_states = outputs
        elif getattr(outputs, "hidden_states", None):
            hidden_states = outputs.hidden_states[-1]
        elif getattr(outputs, "last_hidden_state", None) is not None:
            hidden_states = outputs.last_hidden_state
        elif getattr(outputs, "logits", None) is not None:
            hidden_states = outputs.logits
        else:
            raise RuntimeError(
                f"Underlying MixtureKit model returned unsupported output type {type(outputs).__name__}"
            )

        if was_1d and hidden_states.ndim >= 3 and hidden_states.shape[0] == 1:
            hidden_states = hidden_states.squeeze(0)
        return hidden_states

    def _get_lm_head(self, model: nn.Module) -> Optional[nn.Module]:
        get_out = getattr(model, "get_output_embeddings", None)
        if callable(get_out):
            head = get_out()
            if head is not None:
                return head
        head = getattr(model, "lm_head", None)
        if head is not None:
            return head
        lang_model = getattr(model, "language_model", None)
        if lang_model is not None:
            return getattr(lang_model, "lm_head", None)
        return None

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        sampling_metadata: Any = None,
    ) -> torch.Tensor:
        """Project final hidden states to vocabulary logits using the model's output head."""
        model = self._require_model()
        lm_head = self._get_lm_head(model)

        if lm_head is not None:
            logits = lm_head(hidden_states)
        else:
            get_in = getattr(model, "get_input_embeddings", None)
            embed = get_in() if callable(get_in) else None
            if embed is not None and hasattr(embed, "weight"):
                logits = F.linear(hidden_states, embed.weight)
            else:
                raise AttributeError(
                    "Underlying MixtureKit model does not expose an lm_head or output embeddings layer."
                )

        if self.config is not None:
            logits_scaling = getattr(self.config, "logits_scaling", None)
            if logits_scaling is not None and logits_scaling != 1.0:
                logits = logits / logits_scaling
            softcap = getattr(self.config, "final_logit_softcapping", None)
            if softcap is not None and softcap > 0:
                logits = torch.tanh(logits / softcap) * softcap

        if sampling_metadata is not None:
            selected = getattr(sampling_metadata, "selected_token_indices", None)
            if selected is not None and logits.ndim == 2:
                logits = logits.index_select(0, selected)

        return logits

    def load_weights(
        self,
        weights: Iterable[Tuple[str, torch.Tensor]],
    ) -> Set[str]:
        """
        Stream ``(name, tensor)`` weight pairs into the underlying MixtureKit model.

        Returns the set of matched parameter/buffer names that were loaded.
        """
        model = self._require_model()
        params = dict(model.named_parameters())
        buffers = dict(model.named_buffers())
        loaded: Set[str] = set()
        prefix = self.prefix.rstrip(".") if self.prefix else ""

        def _resolve_key(raw_name: str) -> Optional[str]:
            candidates = [raw_name]
            if prefix and raw_name.startswith(f"{prefix}."):
                candidates.append(raw_name[len(prefix) + 1 :])
            if raw_name.startswith("model."):
                candidates.append(raw_name[len("model.") :])
            for candidate in candidates:
                if candidate in params or candidate in buffers:
                    return candidate
            return None

        embed_updated = False
        lm_head_updated = False

        with torch.no_grad():
            for name, loaded_weight in weights:
                target_name = _resolve_key(name)
                if target_name is None:
                    continue

                if target_name in params:
                    target = params[target_name]
                    if tuple(target.shape) != tuple(loaded_weight.shape):
                        raise ValueError(
                            f"Shape mismatch for weight {name!r}: expected "
                            f"{tuple(target.shape)}, got {tuple(loaded_weight.shape)}"
                        )
                    if target.device.type == "meta":
                        new_param = nn.Parameter(
                            loaded_weight.detach().clone(),
                            requires_grad=target.requires_grad,
                        )
                        _set_nested_param(model, target_name, new_param)
                        params[target_name] = new_param
                    else:
                        target.copy_(
                            loaded_weight.to(device=target.device, dtype=target.dtype)
                        )
                    loaded.add(target_name)
                    if target_name.endswith("embed_tokens.weight"):
                        embed_updated = True
                    if target_name.endswith("lm_head.weight"):
                        lm_head_updated = True
                elif target_name in buffers:
                    buf = buffers[target_name]
                    if tuple(buf.shape) != tuple(loaded_weight.shape):
                        raise ValueError(
                            f"Shape mismatch for buffer {name!r}: expected "
                            f"{tuple(buf.shape)}, got {tuple(loaded_weight.shape)}"
                        )
                    if buf.device.type == "meta":
                        new_buf = loaded_weight.detach().clone()
                        _set_nested_buffer(model, target_name, new_buf)
                        buffers[target_name] = new_buf
                    else:
                        buf.copy_(loaded_weight.to(device=buf.device, dtype=buf.dtype))
                    loaded.add(target_name)

        if (
            embed_updated
            and not lm_head_updated
            and getattr(self.config, "tie_word_embeddings", False)
            and callable(getattr(model, "tie_weights", None))
        ):
            model.tie_weights()

        return loaded

    def plugin_info(self) -> Dict[str, Any]:
        """Return structured metadata describing the plugin registration and wrapped checkpoint."""
        cfg = self.config
        moe_method = getattr(cfg, "moe_method", None) if cfg is not None else None
        architectures = (
            list(getattr(cfg, "architectures", None) or []) if cfg is not None else []
        )
        num_experts = (
            (
                getattr(cfg, "num_experts", None)
                or getattr(cfg, "num_local_experts", None)
                or getattr(cfg, "n_routed_experts", None)
            )
            if cfg is not None
            else None
        )
        num_experts_per_tok = (
            getattr(cfg, "num_experts_per_tok", None) if cfg is not None else None
        )
        base_model_class = (
            getattr(cfg, "base_model_class", None) if cfg is not None else None
        )
        return {
            "plugin": PLUGIN_NAME,
            "architecture": PLUGIN_ARCHITECTURE,
            "entrypoint": PLUGIN_ENTRYPOINT,
            "model_class": PLUGIN_MODEL_CLASS,
            "vllm_available": is_vllm_available(),
            "model_loaded": self.model is not None,
            "model_path": self.model_path,
            "moe_method": moe_method,
            "base_model_class": base_model_class,
            "architectures": architectures,
            "num_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "trust_remote_code": self.trust_remote_code,
        }


def register(model_registry: Any = None) -> Dict[str, Any]:
    """
    Register ``MixtureKitForCausalLM`` with vLLM's out-of-tree ``ModelRegistry``.

    Called automatically by vLLM when the ``vllm.general_plugins`` entry point
    (``mixturekit = "MixtureKit.vllm_plugin:register"``) is discovered, or
    invoked manually with an optional ``model_registry`` for testing.
    """
    if model_registry is None:
        try:
            from vllm import ModelRegistry
        except ImportError as exc:
            try:
                from vllm.model_executor.models.registry import ModelRegistry
            except ImportError:
                raise ImportError(
                    "vLLM is not installed. Install vllm to register MixtureKit's "
                    "out-of-tree serving plugin."
                ) from exc
        model_registry = ModelRegistry

    get_archs = getattr(model_registry, "get_supported_archs", None)
    supported_archs = get_archs() if callable(get_archs) else ()
    already_registered = PLUGIN_ARCHITECTURE in (supported_archs or ())

    if not already_registered:
        try:
            model_registry.register_model(PLUGIN_ARCHITECTURE, PLUGIN_MODEL_CLASS)
        except TypeError:
            model_registry.register_model(PLUGIN_ARCHITECTURE, MixtureKitVllmForCausalLM)

    return {
        "registered": True,
        "architecture": PLUGIN_ARCHITECTURE,
        "already_registered": already_registered,
    }


def vllm_serve_command(
    model_dir: Union[str, os.PathLike[str]],
    *,
    port: int = 8000,
    tensor_parallel_size: int = 1,
    trust_remote_code: bool = True,
) -> str:
    """Return a shell-safe ``vllm serve`` command enabling MixtureKit's out-of-tree plugin."""
    resolved_dir = os.fspath(model_dir)
    if not isinstance(resolved_dir, str) or not resolved_dir.strip():
        raise ValueError(f"model_dir must be a non-empty path, got {model_dir!r}")
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValueError(f"port must be an integer between 1 and 65535, got {port!r}")
    if (
        isinstance(tensor_parallel_size, bool)
        or not isinstance(tensor_parallel_size, int)
        or tensor_parallel_size < 1
    ):
        raise ValueError(
            f"tensor_parallel_size must be a positive integer, got {tensor_parallel_size!r}"
        )

    parts = [
        f"VLLM_PLUGINS={PLUGIN_NAME}",
        "vllm",
        "serve",
        shlex.quote(resolved_dir),
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(tensor_parallel_size),
    ]
    if trust_remote_code:
        parts.append("--trust-remote-code")
    return " ".join(parts)
