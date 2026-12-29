"""
Pure PyTorch / Safetensors streaming reader for PEFT LoRA adapters.

Applies LoRA low-rank deltas (and `modules_to_save` replacements) tensor-by-tensor
without requiring the `peft` library or writing merged intermediate checkpoints to disk.
"""

from dataclasses import dataclass
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError
from safetensors import safe_open

_QUANTIZED_SAFETENSORS_DTYPES = frozenset({"F8_E4M3", "F8_E5M2", "I8", "U8", "I4", "U4"})
_LORA_A_RE = re.compile(r"^(.+)\.lora_A(?:\.[^.]+)?\.weight$")
_LORA_B_RE = re.compile(r"^(.+)\.lora_B(?:\.[^.]+)?\.weight$")
_LORA_EMBED_A_RE = re.compile(r"^(.+)\.lora_embedding_A(?:\.[^.]+)?$")
_LORA_EMBED_B_RE = re.compile(r"^(.+)\.lora_embedding_B(?:\.[^.]+)?$")

_LANGUAGE_MODEL_PREFIXES = (
    ("language_model.model.", "model."),
    ("language_model.lm_head.", "lm_head."),
    ("model.language_model.model.", "model."),
    ("model.language_model.", "model."),
    ("language_model.", "model."),
)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _strip_peft_prefix(key: str) -> str:
    """Strips PEFT's outer `base_model.model.` (or `base_model.`) wrapper prefix once."""
    if key.startswith("base_model.model."):
        return key[len("base_model.model.") :]
    if key.startswith("base_model."):
        return key[len("base_model.") :]
    return key


def _strip_modules_to_save(key: str) -> Optional[str]:
    """Extracts the target parameter key from a `.modules_to_save.` PEFT key."""
    marker = ".modules_to_save."
    if marker not in key:
        return None
    before, after = key.split(marker, 1)
    parts = after.split(".", 1)
    if len(parts) == 2 and parts[0] not in ("weight", "bias"):
        param_rest = parts[1]
    else:
        param_rest = after
    return f"{before}.{param_rest}"


def _normalize_multimodal_key(key: str) -> Optional[str]:
    """Maps multimodal `language_model.` prefixes to text-only causal LM keys."""
    if key == "language_model.lm_head":
        return "lm_head"
    for src, dst in _LANGUAGE_MODEL_PREFIXES:
        if key.startswith(src):
            return dst + key[len(src) :]
    return None


def _resolve_pattern(
    pattern_map: Dict[str, Any],
    module_paths: Sequence[str],
    default: Any,
) -> Any:
    """Resolves PEFT `rank_pattern` / `alpha_pattern` overrides for a module path."""
    if not pattern_map:
        return default
    # 1. Exact match
    for path in module_paths:
        if path in pattern_map:
            return pattern_map[path]
    # 2. Longest dotted-suffix match (most specific wins)
    best_len = -1
    best_val = None
    for path in module_paths:
        for pat, val in pattern_map.items():
            if path.endswith(f".{pat}") and len(pat) > best_len:
                best_len = len(pat)
                best_val = val
    if best_val is not None:
        return best_val
    # 3. Regex match (PEFT compatible)
    for path in module_paths:
        for pat, val in pattern_map.items():
            try:
                if re.fullmatch(pat, path) or re.search(rf"(?:^|\.){pat}$", path):
                    return val
            except re.error:
                continue
    return default


@dataclass(frozen=True)
class _LoraPair:
    a_key: str
    b_key: str
    module_paths: Tuple[str, ...]
    is_embedding: bool = False


class LoraAdapter:
    """
    Lazy, read-only streaming reader for a PEFT LoRA adapter.

    Loads `adapter_config.json` and `adapter_model.safetensors` (with
    `adapter_model.bin` fallback via `torch.load(..., weights_only=True)`)
    from either a local directory or a Hugging Face Hub repository ID.
    """

    def __init__(self, adapter_id: str):
        if not isinstance(adapter_id, str) or not adapter_id.strip():
            raise ValueError(f"adapter_id must be a non-empty string, got {adapter_id!r}")
        self.adapter_id = adapter_id
        self._config_path, self._weights_path, self._is_safetensors = self._resolve_files(
            adapter_id
        )
        self._handle: Any = None
        self._bin_state: Optional[Dict[str, torch.Tensor]] = None

        with open(self._config_path, "r", encoding="utf-8") as f:
            self.config: Dict[str, Any] = json.load(f)

        self._validate_config(self.config)

        self.r: int = int(self.config.get("r", 8))
        raw_alpha = self.config.get("lora_alpha", self.r)
        self.lora_alpha: float = float(raw_alpha)
        self.use_rslora: bool = bool(self.config.get("use_rslora", False))
        self.fan_in_fan_out: bool = bool(self.config.get("fan_in_fan_out", False))
        self.rank_pattern: Dict[str, Any] = dict(self.config.get("rank_pattern") or {})
        self.alpha_pattern: Dict[str, Any] = dict(self.config.get("alpha_pattern") or {})
        self.modules_to_save: List[str] = list(self.config.get("modules_to_save") or [])

        self._lora_pairs: Dict[str, _LoraPair] = {}
        self._saved_modules: Dict[str, str] = {}

        try:
            self._index_weights()
        except Exception:
            self.close()
            raise

    @staticmethod
    def _resolve_files(adapter_id: str) -> Tuple[str, str, bool]:
        if os.path.isdir(adapter_id):
            config_path = os.path.join(adapter_id, "adapter_config.json")
            if not os.path.isfile(config_path):
                raise FileNotFoundError(
                    f"adapter_config.json not found in adapter directory: {adapter_id}"
                )
            st_path = os.path.join(adapter_id, "adapter_model.safetensors")
            if os.path.isfile(st_path):
                return config_path, st_path, True
            bin_path = os.path.join(adapter_id, "adapter_model.bin")
            if os.path.isfile(bin_path):
                return config_path, bin_path, False
            raise FileNotFoundError(
                f"Neither adapter_model.safetensors nor adapter_model.bin found in: {adapter_id}"
            )

        config_path = hf_hub_download(adapter_id, "adapter_config.json")
        try:
            st_path = hf_hub_download(adapter_id, "adapter_model.safetensors")
            return config_path, st_path, True
        except EntryNotFoundError:
            bin_path = hf_hub_download(adapter_id, "adapter_model.bin")
            return config_path, bin_path, False

    def _validate_config(self, cfg: Dict[str, Any]) -> None:
        if not isinstance(cfg, dict):
            raise ValueError(f"Invalid adapter_config.json in {self.adapter_id}: expected JSON object")

        peft_type = cfg.get("peft_type")
        if peft_type is not None and str(peft_type).upper() != "LORA":
            raise ValueError(
                f"Unsupported PEFT adapter type {peft_type!r} in {self.adapter_id}: "
                "only 'LORA' adapters are supported."
            )

        if bool(cfg.get("use_dora", False)):
            raise ValueError(
                f"DoRA adapters (use_dora=True) are not supported ({self.adapter_id})."
            )

        if (
            bool(cfg.get("use_qalora", False))
            or bool(cfg.get("load_in_4bit", False))
            or bool(cfg.get("load_in_8bit", False))
            or bool(cfg.get("quantization_config"))
        ):
            raise ValueError(
                f"Quantized LoRA adapters are not supported ({self.adapter_id})."
            )

        if cfg.get("layer_replication"):
            raise ValueError(
                f"LoRA adapters with layer_replication are not supported ({self.adapter_id})."
            )

        r = cfg.get("r")
        rank_pattern = cfg.get("rank_pattern") or {}
        if not isinstance(rank_pattern, dict):
            raise ValueError(f"rank_pattern must be a dict in {self.adapter_id}")
        alpha_pattern = cfg.get("alpha_pattern") or {}
        if not isinstance(alpha_pattern, dict):
            raise ValueError(f"alpha_pattern must be a dict in {self.adapter_id}")

        if r is None:
            if not rank_pattern:
                raise ValueError(f"adapter_config.json in {self.adapter_id} is missing 'r'")
        elif isinstance(r, bool) or not isinstance(r, int) or r <= 0:
            raise ValueError(f"Invalid LoRA rank r={r!r} in {self.adapter_id}: must be a positive int")

        if "lora_alpha" in cfg and cfg["lora_alpha"] is not None:
            if not _is_number(cfg["lora_alpha"]):
                raise ValueError(
                    f"Invalid lora_alpha={cfg['lora_alpha']!r} in {self.adapter_id}: must be finite"
                )

    def _ensure_open(self) -> None:
        if self._is_safetensors:
            if self._handle is None:
                self._handle = safe_open(self._weights_path, framework="pt", device="cpu")
        else:
            if self._bin_state is None:
                state = torch.load(self._weights_path, map_location="cpu", weights_only=True)
                if not isinstance(state, dict):
                    raise ValueError(
                        f"Expected a state_dict mapping in {self._weights_path}, got {type(state).__name__}"
                    )
                self._bin_state = state

    def _get_tensor(self, key: str) -> torch.Tensor:
        self._ensure_open()
        if self._is_safetensors:
            return self._handle.get_tensor(key)
        assert self._bin_state is not None
        return self._bin_state[key]

    def _index_weights(self) -> None:
        self._ensure_open()
        if self._is_safetensors:
            raw_keys = list(self._handle.keys())
        else:
            assert self._bin_state is not None
            raw_keys = list(self._bin_state.keys())

        lora_a: Dict[str, str] = {}
        lora_b: Dict[str, str] = {}
        embed_a: Dict[str, str] = {}
        embed_b: Dict[str, str] = {}

        for key in raw_keys:
            if ".lora_magnitude_vector" in key:
                raise ValueError(
                    f"DoRA adapter weight '{key}' is not supported ({self.adapter_id})."
                )
            if ".original_module." in key:
                continue

            m_a = _LORA_A_RE.match(key)
            if m_a is not None:
                self._check_lora_weight_dtype(key)
                lora_a[m_a.group(1)] = key
                continue

            m_b = _LORA_B_RE.match(key)
            if m_b is not None:
                self._check_lora_weight_dtype(key)
                lora_b[m_b.group(1)] = key
                continue

            m_ea = _LORA_EMBED_A_RE.match(key)
            if m_ea is not None:
                self._check_lora_weight_dtype(key)
                embed_a[m_ea.group(1)] = key
                continue

            m_eb = _LORA_EMBED_B_RE.match(key)
            if m_eb is not None:
                self._check_lora_weight_dtype(key)
                embed_b[m_eb.group(1)] = key
                continue

            if ".lora_" in key:
                # Never misclassify unrecognized auxiliary LoRA tensors as modules_to_save
                continue

            unwrapped = _strip_modules_to_save(key)
            target_key = unwrapped if unwrapped is not None else key
            self._register_canonical(self._saved_modules, _strip_peft_prefix(target_key), key)

        unmatched_a = set(lora_a) - set(lora_b)
        unmatched_b = set(lora_b) - set(lora_a)
        if unmatched_a or unmatched_b:
            raise ValueError(
                f"Mismatched lora_A/lora_B keys in {self.adapter_id}: "
                f"A-only={sorted(unmatched_a)[:3]}, B-only={sorted(unmatched_b)[:3]}"
            )

        for raw_mod, a_key in lora_a.items():
            b_key = lora_b[raw_mod]
            stripped_mod = _strip_peft_prefix(raw_mod)
            mm_mod = _normalize_multimodal_key(stripped_mod)
            mod_paths = tuple(
                dict.fromkeys(p for p in (mm_mod, stripped_mod, raw_mod) if p)
            )
            pair = _LoraPair(a_key=a_key, b_key=b_key, module_paths=mod_paths, is_embedding=False)
            self._register_canonical(self._lora_pairs, f"{stripped_mod}.weight", pair)

        unmatched_ea = set(embed_a) - set(embed_b)
        unmatched_eb = set(embed_b) - set(embed_a)
        if unmatched_ea or unmatched_eb:
            raise ValueError(
                f"Mismatched lora_embedding_A/B keys in {self.adapter_id}: "
                f"A-only={sorted(unmatched_ea)[:3]}, B-only={sorted(unmatched_eb)[:3]}"
            )

        for raw_mod, a_key in embed_a.items():
            b_key = embed_b[raw_mod]
            stripped_mod = _strip_peft_prefix(raw_mod)
            mm_mod = _normalize_multimodal_key(stripped_mod)
            mod_paths = tuple(
                dict.fromkeys(p for p in (mm_mod, stripped_mod, raw_mod) if p)
            )
            pair = _LoraPair(a_key=a_key, b_key=b_key, module_paths=mod_paths, is_embedding=True)
            self._register_canonical(self._lora_pairs, f"{stripped_mod}.weight", pair)

    def _check_lora_weight_dtype(self, key: str) -> None:
        if self._is_safetensors:
            dtype_name = self._handle.get_slice(key).get_dtype()
            if dtype_name in _QUANTIZED_SAFETENSORS_DTYPES:
                raise ValueError(
                    f"Quantized LoRA weight dtype {dtype_name} for '{key}' is not supported "
                    f"({self.adapter_id})."
                )
        else:
            assert self._bin_state is not None
            tensor = self._bin_state[key]
            if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
                raise ValueError(
                    f"Quantized or non-floating LoRA weight '{key}' is not supported "
                    f"({self.adapter_id})."
                )

    @staticmethod
    def _register_canonical(mapping: Dict[str, Any], stripped_key: str, value: Any) -> None:
        mapping[stripped_key] = value
        mm_key = _normalize_multimodal_key(stripped_key)
        if mm_key is not None:
            mapping.setdefault(mm_key, value)

    @staticmethod
    def _lookup(mapping: Dict[str, Any], base_key: str) -> Any:
        if base_key in mapping:
            return mapping[base_key]
        mm_key = _normalize_multimodal_key(base_key)
        if mm_key is not None and mm_key in mapping:
            return mapping[mm_key]
        if base_key.startswith("model."):
            short = base_key[len("model.") :]
            if short in mapping:
                return mapping[short]
        else:
            prefixed = f"model.{base_key}"
            if prefixed in mapping:
                return mapping[prefixed]
        return None

    def _scaling_for(self, pair: _LoraPair, tensor_rank: int) -> float:
        raw_r = _resolve_pattern(self.rank_pattern, pair.module_paths, default=self.r)
        if isinstance(raw_r, bool) or not isinstance(raw_r, (int, float)) or raw_r <= 0:
            raise ValueError(
                f"Invalid rank_pattern value {raw_r!r} for module '{pair.module_paths[0]}'"
            )
        r_val = float(raw_r)
        if int(r_val) != tensor_rank and not self.rank_pattern:
            r_val = float(tensor_rank)
        raw_alpha = _resolve_pattern(
            self.alpha_pattern, pair.module_paths, default=self.lora_alpha
        )
        if not _is_number(raw_alpha):
            raise ValueError(
                f"Invalid alpha_pattern value {raw_alpha!r} for module '{pair.module_paths[0]}'"
            )
        alpha_val = float(raw_alpha)
        return alpha_val / math.sqrt(r_val) if self.use_rslora else alpha_val / r_val

    def has_delta(self, base_key: str) -> bool:
        """Returns True if `base_key` has a `modules_to_save` weight or LoRA A/B pair."""
        return (
            self._lookup(self._saved_modules, base_key) is not None
            or self._lookup(self._lora_pairs, base_key) is not None
        )

    def apply_delta(self, base_key: str, base_tensor: torch.Tensor) -> torch.Tensor:
        """
        Applies `modules_to_save` replacement or LoRA delta to `base_tensor` for `base_key`.

        Returns `base_tensor` unchanged when the adapter does not modify `base_key`.
        """
        save_key = self._lookup(self._saved_modules, base_key)
        if save_key is not None:
            replacement = self._get_tensor(save_key)
            if tuple(replacement.shape) != tuple(base_tensor.shape):
                raise ValueError(
                    f"modules_to_save tensor '{save_key}' has shape {tuple(replacement.shape)}, "
                    f"expected {tuple(base_tensor.shape)} for '{base_key}'"
                )
            return replacement.to(device=base_tensor.device, dtype=base_tensor.dtype)

        pair: Optional[_LoraPair] = self._lookup(self._lora_pairs, base_key)
        if pair is None:
            return base_tensor

        lora_a = self._get_tensor(pair.a_key)
        lora_b = self._get_tensor(pair.b_key)
        if lora_a.ndim != 2 or lora_b.ndim != 2:
            raise ValueError(
                f"Expected 2D LoRA weights for '{base_key}', got "
                f"lora_A={tuple(lora_a.shape)} and lora_B={tuple(lora_b.shape)}"
            )
        if lora_a.shape[0] != lora_b.shape[1]:
            raise ValueError(
                f"Incompatible LoRA ranks for '{base_key}': "
                f"lora_A={tuple(lora_a.shape)}, lora_B={tuple(lora_b.shape)}"
            )

        scale = self._scaling_for(pair, int(lora_a.shape[0]))
        delta = (lora_b.float() @ lora_a.float()) * scale
        if pair.is_embedding or self.fan_in_fan_out:
            delta = delta.T

        if tuple(delta.shape) != tuple(base_tensor.shape):
            raise ValueError(
                f"LoRA delta shape {tuple(delta.shape)} for '{base_key}' "
                f"does not match base tensor shape {tuple(base_tensor.shape)}"
            )
        if base_tensor.device.type != "cpu":
            delta = delta.to(base_tensor.device)
        return (base_tensor.float() + delta).to(base_tensor.dtype)

    def close(self) -> None:
        """Releases any open safetensors handle or loaded state dict."""
        self._handle = None
        self._bin_state = None

    def __enter__(self) -> "LoraAdapter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False
