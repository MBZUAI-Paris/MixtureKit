"""
Production serving bundle generator for MixtureKit and native exported MoE models::

    from MixtureKit.serve import generate_serving_bundle

    bundle = generate_serving_bundle(
        "models_merge/llama3moe-mixtral",
        "deploy/llama3moe",
        quant="Q4_K_M",
        port=8000,
        tensor_parallel_size=1,
    )

Generates tailored, ready-to-run serving scripts for vLLM, SGLang, llama.cpp / Ollama
(with router-safe FP32 gate quantization), and a minimal OpenAI-compatible FastAPI
server with live token-routing metadata (`/v1/routing`) that works across all MixtureKit
architectures including BTX and BTS.
"""

from __future__ import annotations

import json
import os
import shlex
from typing import Any, Dict, List, Optional

from .export import (
    _NATIVE_MOE_ARCHS,
    _check_export_eligibility,
    gguf_quantization_plan,
)
from .vllm_plugin import PLUGIN_ENTRYPOINT, PLUGIN_NAME

# Recognize all native transformers MoE architectures (including OLMoE) as GGUF/vLLM/SGLang/MLX-ready
_SERVE_NATIVE_MOE_ARCHS = _NATIVE_MOE_ARCHS | frozenset(
    {"OlmoeForCausalLM", "OLMoEForCausalLM"}
)

__all__ = ["generate_serving_bundle"]


def _inspect_model_config(model_dir: str) -> Dict[str, Any]:
    """Read `config.json` and classify model kind, export eligibility, and serving metadata."""
    if not os.path.isdir(model_dir):
        raise ValueError(f"{model_dir}: directory does not exist")
    config_file = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_file):
        raise ValueError(f"{model_dir} is not a model directory (no config.json)")
    with open(config_file, encoding="utf-8") as f:
        config = json.load(f)

    moe_method = config.get("moe_method")
    if moe_method is None and config.get("router_layers") and config.get("num_experts"):
        moe_method = "btx"

    architectures = list(config.get("architectures") or [])
    base_model_class = config.get("base_model_class")
    num_experts = (
        config.get("num_experts")
        or config.get("num_local_experts")
        or config.get("n_routed_experts")
    )
    num_experts_per_tok = config.get("num_experts_per_tok")
    model_type = config.get("model_type")
    expert_names = list(config.get("expert_names") or [])

    export_target: Optional[str] = None
    export_reason: Optional[str] = None
    needs_export_first = False

    if moe_method == "traditional":
        model_kind = "traditional"
        needs_trust_remote_code = True
        try:
            _, export_target, _ = _check_export_eligibility(config)
            needs_export_first = True
        except ValueError as err:
            export_target = None
            export_reason = str(err)
    elif moe_method == "btx":
        model_kind = "btx"
        needs_trust_remote_code = True
        export_reason = (
            "BTX routes individual projections and has no native transformers / llama.cpp "
            "architecture; serve via FastAPI/Transformers or trust_remote_code."
        )
    elif moe_method == "bts":
        model_kind = "bts"
        needs_trust_remote_code = True
        export_reason = (
            "BTS runs experts in parallel with stitch layers and has no native transformers / "
            "llama.cpp architecture; serve via FastAPI/Transformers or trust_remote_code."
        )
    elif "auto_map" not in config and (set(architectures) & _SERVE_NATIVE_MOE_ARCHS):
        model_kind = "native_moe"
        needs_trust_remote_code = False
        export_target = next(
            arch for arch in architectures if arch in _SERVE_NATIVE_MOE_ARCHS
        )
    elif "auto_map" in config:
        model_kind = "custom"
        needs_trust_remote_code = True
        export_reason = "Checkpoint uses custom modeling code (auto_map)."
    else:
        model_kind = "native"
        needs_trust_remote_code = False
        export_target = architectures[0] if architectures else None

    gguf_eligible = model_kind == "native_moe" or (
        model_kind == "traditional" and export_target is not None
    )

    return {
        "config": config,
        "model_dir": model_dir,
        "model_kind": model_kind,
        "moe_method": moe_method,
        "model_type": model_type,
        "architectures": architectures,
        "base_model_class": base_model_class,
        "num_experts": num_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "expert_names": expert_names,
        "export_target": export_target,
        "export_reason": export_reason,
        "needs_trust_remote_code": needs_trust_remote_code,
        "needs_export_first": needs_export_first,
        "gguf_eligible": gguf_eligible,
    }


def _render_vllm_script(
    info: Dict[str, Any],
    *,
    port: int,
    tensor_parallel_size: int,
) -> str:
    model_dir = info["model_dir"]
    model_kind = info["model_kind"]
    needs_trc = info["needs_trust_remote_code"]
    export_target = info["export_target"]

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f"# vLLM serving script generated by MixtureKit ({model_kind})",
        'if [ -z "${MODEL_DIR:-}" ]; then',
        f"  MODEL_DIR={shlex.quote(model_dir)}",
        "fi",
        f'PORT="${{PORT:-{port}}}"',
        f'TENSOR_PARALLEL_SIZE="${{TENSOR_PARALLEL_SIZE:-{tensor_parallel_size}}}"',
        "",
    ]
    if model_kind == "traditional" and export_target:
        lines.extend([
            f"# Uses MixtureKit's built-in vLLM general plugin ({PLUGIN_ENTRYPOINT})",
            "# to serve unexported MixtureKitForCausalLM checkpoints out-of-tree.",
            f"# Tip: Export to native {export_target} first with `mixturekit export` to unlock",
            "# optimized fused MoE kernels in vLLM without --trust-remote-code.",
            'if [ -z "${VLLM_PLUGINS:-}" ]; then',
            f"  export VLLM_PLUGINS={PLUGIN_NAME}",
            "fi",
            "",
        ])
    elif model_kind == "traditional":
        lines.extend([
            "# Note: This heterogeneous/custom Traditional MoE uses MixtureKit's built-in",
            f"# vLLM general plugin ({PLUGIN_ENTRYPOINT}) with --trust-remote-code.",
            "# For guaranteed support and live /v1/routing metadata, use serve_fastapi.py",
            "# in this directory.",
            'if [ -z "${VLLM_PLUGINS:-}" ]; then',
            f"  export VLLM_PLUGINS={PLUGIN_NAME}",
            "fi",
            "",
        ])
    elif model_kind in ("btx", "bts"):
        lines.extend([
            f"# Note: {model_kind.upper()} uses custom MixtureKit modeling code and enables",
            f"# MixtureKit's built-in vLLM general plugin ({PLUGIN_ENTRYPOINT}) with",
            "# --trust-remote-code. For guaranteed support and live /v1/routing metadata,",
            "# use serve_fastapi.py in this directory.",
            'if [ -z "${VLLM_PLUGINS:-}" ]; then',
            f"  export VLLM_PLUGINS={PLUGIN_NAME}",
            "fi",
            "",
        ])
    elif needs_trc:
        lines.extend([
            "# Note: Uses custom MixtureKit modeling code and enables MixtureKit's built-in",
            f"# vLLM general plugin ({PLUGIN_ENTRYPOINT}) with --trust-remote-code.",
            'if [ -z "${VLLM_PLUGINS:-}" ]; then',
            f"  export VLLM_PLUGINS={PLUGIN_NAME}",
            "fi",
            "",
        ])

    cmd_parts = [
        'vllm serve "$MODEL_DIR"',
        '  --port "$PORT"',
        '  --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"',
    ]
    if needs_trc:
        cmd_parts.append("  --trust-remote-code")
    cmd_parts.append('  "$@"')
    lines.append(" \\\n".join(cmd_parts))
    lines.append("")
    return "\n".join(lines)


def _render_sglang_script(
    info: Dict[str, Any],
    *,
    port: int,
    tensor_parallel_size: int,
) -> str:
    model_dir = info["model_dir"]
    model_kind = info["model_kind"]
    needs_trc = info["needs_trust_remote_code"]
    export_target = info["export_target"]

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f"# SGLang serving script generated by MixtureKit ({model_kind})",
        'if [ -z "${MODEL_DIR:-}" ]; then',
        f"  MODEL_DIR={shlex.quote(model_dir)}",
        "fi",
        f'PORT="${{PORT:-{port}}}"',
        f'TENSOR_PARALLEL_SIZE="${{TENSOR_PARALLEL_SIZE:-{tensor_parallel_size}}}"',
        "",
    ]
    if model_kind == "traditional" and export_target:
        lines.extend([
            f"# Tip: Export to native {export_target} first with `mixturekit export` for",
            "# native SGLang MoE kernel acceleration without --trust-remote-code.",
            "",
        ])
    elif model_kind in ("btx", "bts"):
        lines.extend([
            f"# Note: {model_kind.upper()} uses custom MixtureKit modeling code; if SGLang",
            "# does not support this custom architecture, use serve_fastapi.py instead.",
            "",
        ])

    cmd_parts = [
        "python3 -m sglang.launch_server",
        '  --model-path "$MODEL_DIR"',
        '  --port "$PORT"',
        '  --tp "$TENSOR_PARALLEL_SIZE"',
    ]
    if needs_trc:
        cmd_parts.append("  --trust-remote-code")
    cmd_parts.append('  "$@"')
    lines.append(" \\\n".join(cmd_parts))
    lines.append("")
    return "\n".join(lines)


def _render_fastapi_server(info: Dict[str, Any], *, port: int) -> str:
    """Render a self-contained OpenAI-compatible FastAPI server with live `/v1/routing`."""
    default_model_lit = json.dumps(info["model_dir"], ensure_ascii=True)
    default_kind_lit = json.dumps(info["model_kind"], ensure_ascii=True)
    default_trc_lit = "True" if info["needs_trust_remote_code"] else "False"

    return f'''#!/usr/bin/env python3
"""
Minimal OpenAI-compatible FastAPI server generated by MixtureKit.

Supports all MixtureKit architectures (traditional, BTX, BTS) as well as native exported
MoE models (Mixtral, Qwen2-MoE, Qwen3-MoE, Granite-MoE, OLMoE), and exposes:
  - GET  /health
  - POST /v1/chat/completions
  - POST /v1/routing

Dependencies:
    pip install fastapi uvicorn torch transformers
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL_DIR = {default_model_lit}
DEFAULT_MODEL_KIND = {default_kind_lit}
DEFAULT_TRUST_REMOTE_CODE = {default_trc_lit}
DEFAULT_PORT = {port}

_MODEL_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {{
    "model": None,
    "tokenizer": None,
    "model_dir": os.environ.get("MIXTUREKIT_MODEL_DIR", DEFAULT_MODEL_DIR),
    "model_kind": DEFAULT_MODEL_KIND,
    "trust_remote_code": DEFAULT_TRUST_REMOTE_CODE,
    "gguf_file": os.environ.get("MIXTUREKIT_GGUF_FILE") or None,
    "device": os.environ.get("MIXTUREKIT_DEVICE") or None,
    "dtype": os.environ.get("MIXTUREKIT_DTYPE") or None,
}}


_DTYPE_MAP: Dict[str, torch.dtype] = {{
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}}


def _pick_device(requested: Optional[str] = None) -> str:
    if requested:
        cleaned = requested.strip().lower()
        if cleaned and cleaned != "auto":
            if cleaned.startswith("cuda") and not torch.cuda.is_available():
                raise ValueError(
                    f"Requested device {{requested!r}}, but CUDA is not available on this host"
                )
            if cleaned.startswith("mps") and not (
                getattr(torch.backends, "mps", None) is not None
                and torch.backends.mps.is_available()
            ):
                raise ValueError(
                    f"Requested device {{requested!r}}, but MPS is not available on this host"
                )
            return cleaned
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _pick_dtype(device: str, requested: Optional[str] = None) -> torch.dtype:
    if requested:
        cleaned = requested.strip().removeprefix("torch.").lower()
        if cleaned not in _DTYPE_MAP:
            raise ValueError(
                f"Invalid dtype {{requested!r}}: expected one of bfloat16, float16, float32"
            )
        return _DTYPE_MAP[cleaned]
    return torch.bfloat16 if device.startswith("cuda") else torch.float32


def _model_device(model: Any) -> torch.device:
    dev = getattr(model, "device", None)
    if isinstance(dev, torch.device) and dev.type != "meta":
        return dev
    param = next(model.parameters(), None)
    if param is not None and param.device.type != "meta":
        return param.device
    return torch.device(_pick_device(_STATE["device"]))


def _load_model() -> None:
    if _STATE["model"] is not None:
        return
    model_dir = _STATE["model_dir"]
    device = _pick_device(_STATE["device"])
    dtype = _pick_dtype(device, _STATE["dtype"])
    trust_remote_code = bool(_STATE["trust_remote_code"])
    gguf_file = _STATE["gguf_file"]

    extra_kwargs: Dict[str, Any] = {{}}
    if gguf_file:
        extra_kwargs["gguf_file"] = gguf_file

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, trust_remote_code=trust_remote_code, **extra_kwargs
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, trust_remote_code=trust_remote_code, dtype=dtype, **extra_kwargs
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, trust_remote_code=trust_remote_code, torch_dtype=dtype, **extra_kwargs
        )
    model = model.to(device).eval()

    _STATE["model"] = model
    _STATE["tokenizer"] = tokenizer
    _STATE["device"] = device
    _STATE["dtype"] = str(dtype).removeprefix("torch.")


def _ensure_loaded():
    if _STATE["model"] is None:
        with _MODEL_LOCK:
            _load_model()
    return _STATE["model"], _STATE["tokenizer"]


def _format_messages(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            pass
    parts = [f"{{m['role'].capitalize()}}: {{m['content']}}" for m in messages]
    parts.append("Assistant:")
    return "\\n".join(parts)


def _normalized_entropy(probs: torch.Tensor) -> torch.Tensor:
    k = probs.shape[-1]
    if k <= 1:
        return torch.zeros(probs.shape[:-1], dtype=torch.float, device=probs.device)
    p = probs.float().clamp(min=0.0)
    total = p.sum(dim=-1, keepdim=True)
    p = torch.where(total > 0, p / total.clamp(min=1e-12), torch.zeros_like(p))
    log_p = torch.where(p > 0, p.clamp(min=1e-12).log(), torch.zeros_like(p))
    return (-(p * log_p).sum(dim=-1) / math.log(k)).clamp(0.0, 1.0)


def _trace_native_moe_routing(
    model: Any,
    tokenizer: Any,
    text: str,
    max_length: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute live token-routing metadata for native exported MoEs via output_router_logits."""
    config = model.config
    num_experts = int(
        getattr(config, "num_local_experts", None)
        or getattr(config, "num_experts", None)
        or 0
    )
    top_k = int(getattr(config, "num_experts_per_tok", 1) or 1)
    experts = list(getattr(config, "expert_names", None) or [])
    if len(experts) < num_experts:
        experts = experts + [f"expert {{i}}" for i in range(len(experts), num_experts)]

    enc_kwargs: Dict[str, Any] = {{"return_tensors": "pt"}}
    if max_length is not None:
        enc_kwargs["truncation"] = True
        enc_kwargs["max_length"] = max_length
    encoded = tokenizer(text, **enc_kwargs)
    input_ids = encoded["input_ids"].to(_model_device(model))
    if input_ids.numel() == 0:
        raise ValueError("Input text tokenized to 0 tokens")
    token_ids = input_ids[0].tolist()
    tokens = [tokenizer.decode([tid], skip_special_tokens=False) for tid in token_ids]

    with _MODEL_LOCK, torch.inference_mode():
        outputs = model(input_ids=input_ids, output_router_logits=True)

    router_logits = getattr(outputs, "router_logits", None)
    if not router_logits:
        raise ValueError("Model did not return router_logits")

    n_tokens = len(token_ids)
    layer_weights: Dict[str, torch.Tensor] = {{}}
    for idx, logits in enumerate(router_logits):
        if logits is None:
            continue
        flat = logits.detach().float().reshape(-1, logits.shape[-1])
        if flat.shape[0] != n_tokens:
            flat = flat[:n_tokens]
        k = min(top_k, flat.shape[-1])
        top_vals, top_idx = flat.topk(k, dim=-1)
        weights = torch.zeros_like(flat)
        weights.scatter_(-1, top_idx, top_vals.softmax(dim=-1))
        layer_weights[f"layer {{idx}}"] = weights.cpu()

    if not layer_weights:
        raise ValueError("No router logits captured")

    if not experts:
        num_e = next(iter(layer_weights.values())).shape[-1]
        experts = [f"expert {{i}}" for i in range(num_e)]

    stacked = torch.stack(list(layer_weights.values()), dim=0)  # (L, T, E)
    mean_weights = stacked.mean(dim=0)  # (T, E)
    dominant = mean_weights.argmax(dim=-1).tolist() if n_tokens else []
    shares = [dominant.count(e) / max(len(dominant), 1) for e in range(len(experts))]
    layer_loads = stacked.mean(dim=1)  # (L, E)
    avg_load = layer_loads.mean(dim=0)
    mean_val = avg_load.mean().item()
    std_val = avg_load.std(unbiased=False).item()
    load_cv = float(std_val / mean_val) if mean_val > 0 else 0.0
    layer_entropy = {{
        name: float(_normalized_entropy(w.mean(dim=0)).item())
        for name, w in layer_weights.items()
    }}
    mean_entropy = sum(layer_entropy.values()) / max(len(layer_entropy), 1)
    dead_experts = [
        name for name, val in zip(experts, avg_load.tolist()) if val < 0.01
    ]
    tok_ent = _normalized_entropy(mean_weights).tolist()

    return {{
        "method": "native_moe",
        "num_tokens": n_tokens,
        "num_layers": len(layer_weights),
        "experts": experts,
        "expert_share": {{name: float(s) for name, s in zip(experts, shares)}},
        "expert_load": {{name: float(v) for name, v in zip(experts, avg_load.tolist())}},
        "mean_entropy": float(mean_entropy),
        "layer_entropy": layer_entropy,
        "load_imbalance_cv": load_cv,
        "dead_experts": dead_experts,
        "tokens": [
            {{
                "index": i,
                "token": tok,
                "dominant_expert": experts[dom],
                "entropy": float(ent),
                "weights": {{name: float(w) for name, w in zip(experts, row)}},
            }}
            for i, (tok, dom, ent, row) in enumerate(
                zip(tokens, dominant, tok_ent, mean_weights.tolist())
            )
        ],
        "layers": {{
            name: {{exp: float(val) for exp, val in zip(experts, row)}}
            for name, row in zip(layer_weights.keys(), layer_loads.tolist())
        }},
    }}


def _compute_routing(
    model: Any,
    tokenizer: Any,
    text: str,
    *,
    include_tokens: bool = True,
    max_length: Optional[int] = None,
) -> Dict[str, Any]:
    moe_method = getattr(model.config, "moe_method", None)
    if moe_method in ("btx", "traditional", "bts"):
        from MixtureKit.routing import trace_routing

        with _MODEL_LOCK:
            trace = trace_routing(model, tokenizer, text, max_length=max_length)
        payload = json.loads(trace.to_json())
    else:
        payload = _trace_native_moe_routing(model, tokenizer, text, max_length=max_length)

    if not include_tokens:
        payload.pop("tokens", None)
    return payload


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    _ensure_loaded()
    yield


app = FastAPI(title="MixtureKit Inference & Routing Server", lifespan=_lifespan)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    max_tokens: int = Field(default=256, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    include_routing: bool = False


class RoutingRequest(BaseModel):
    text: Optional[str] = None
    messages: Optional[List[ChatMessage]] = None
    include_tokens: bool = True
    max_length: Optional[int] = Field(default=None, ge=1)


@app.get("/health")
def health() -> Dict[str, Any]:
    model, _ = _ensure_loaded()
    cfg = model.config
    return {{
        "status": "ok",
        "model": _STATE["model_dir"],
        "model_kind": _STATE["model_kind"],
        "moe_method": getattr(cfg, "moe_method", None),
        "architectures": list(getattr(cfg, "architectures", None) or []),
        "num_experts": getattr(cfg, "num_experts", None)
        or getattr(cfg, "num_local_experts", None),
        "num_experts_per_tok": getattr(cfg, "num_experts_per_tok", None),
        "device": _STATE["device"],
    }}


@app.post("/v1/chat/completions")
def chat_completions(request: ChatCompletionRequest) -> Dict[str, Any]:
    if not request.messages:
        raise HTTPException(status_code=400, detail="messages must be non-empty")
    model, tokenizer = _ensure_loaded()
    prompt = _format_messages(
        tokenizer, [{{"role": m.role, "content": m.content}} for m in request.messages]
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(_model_device(model))
    prompt_tokens = int(inputs["input_ids"].shape[-1])
    if prompt_tokens == 0:
        raise HTTPException(status_code=400, detail="Formatted prompt tokenized to 0 tokens")

    gen_kwargs: Dict[str, Any] = {{
        "max_new_tokens": request.max_tokens,
        "do_sample": request.temperature > 0.0,
        "pad_token_id": tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id,
    }}
    if request.temperature > 0.0:
        gen_kwargs["temperature"] = request.temperature
        gen_kwargs["top_p"] = request.top_p

    with _MODEL_LOCK, torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)

    new_tokens = output_ids[0][prompt_tokens:]
    completion_tokens = int(new_tokens.shape[-1])
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    finish_reason = "length" if completion_tokens >= request.max_tokens else "stop"

    response: Dict[str, Any] = {{
        "id": f"chatcmpl-{{uuid.uuid4().hex}}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.model or _STATE["model_dir"],
        "choices": [
            {{
                "index": 0,
                "message": {{"role": "assistant", "content": text}},
                "finish_reason": finish_reason,
            }}
        ],
        "usage": {{
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }},
    }}
    if request.include_routing:
        try:
            response["routing"] = _compute_routing(
                model, tokenizer, prompt, include_tokens=False
            )
        except Exception as exc:
            response["routing_error"] = str(exc)
    return response


@app.post("/v1/routing")
def routing(request: RoutingRequest) -> Dict[str, Any]:
    model, tokenizer = _ensure_loaded()
    if request.text is not None:
        text = request.text
    elif request.messages:
        text = _format_messages(
            tokenizer, [{{"role": m.role, "content": m.content}} for m in request.messages]
        )
    else:
        raise HTTPException(
            status_code=400, detail="Provide either 'text' or 'messages' in the request body"
        )
    try:
        return _compute_routing(
            model,
            tokenizer,
            text,
            include_tokens=request.include_tokens,
            max_length=request.max_length,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve a MixtureKit / MoE model via FastAPI")
    parser.add_argument("--model", default=_STATE["model_dir"], help="Model directory or Hub ID")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Listen port")
    parser.add_argument("--device", default=None, help="Device override (cuda, mps, cpu)")
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["bfloat16", "float16", "float32"],
        help="Model weights dtype",
    )
    parser.add_argument(
        "--gguf-file",
        default=None,
        help="Optional packed GGUF filename for Transformers 5.x native GGUF loading",
    )
    args = parser.parse_args()
    _STATE["model_dir"] = args.model
    if args.device is not None:
        _STATE["device"] = args.device
    if args.dtype is not None:
        _STATE["dtype"] = args.dtype
    if args.gguf_file is not None:
        _STATE["gguf_file"] = args.gguf_file
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
'''


def _md_code_cell(text: Any) -> str:
    cleaned = str(text).replace("|", "\\|").replace("\r", " ").replace("\n", " ")
    if "`" in cleaned:
        return f"`` {cleaned} ``"
    return f"`{cleaned}`"


def _render_readme(
    info: Dict[str, Any],
    *,
    quant: str,
    port: int,
    tensor_parallel_size: int,
    files_written: List[str],
    gguf_plan: Optional[Dict[str, Any]],
) -> str:
    model_dir = info["model_dir"]
    model_kind = info["model_kind"]
    arch_str = ", ".join(info["architectures"]) if info["architectures"] else "unknown"
    base_cls = info["base_model_class"] or "n/a"
    num_experts = info["num_experts"] if info["num_experts"] is not None else "unknown"
    top_k = info["num_experts_per_tok"] if info["num_experts_per_tok"] is not None else "n/a"
    trc_str = "yes (`--trust-remote-code`)" if info["needs_trust_remote_code"] else "no (native)"
    export_str = info["export_target"] or "none"

    lines = [
        "# MixtureKit Production Serving Bundle",
        "",
        "## Model Summary",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Model directory | {_md_code_cell(model_dir)} |",
        f"| Model kind | {_md_code_cell(model_kind)} |",
        f"| Architectures | {_md_code_cell(arch_str)} |",
        f"| Base model class | {_md_code_cell(base_cls)} |",
        f"| Experts | `{num_experts}` (top-`{top_k}` per token) |",
        f"| Native export target | {_md_code_cell(export_str)} |",
        f"| Requires `trust_remote_code` | {trc_str} |",
        f"| Default port / TP | `{port}` / `TP={tensor_parallel_size}` |",
        "",
        "## Generated Files",
        "",
    ]
    for fname in files_written:
        lines.append(f"- `{fname}`")
    lines.append("")

    if model_kind == "native_moe":
        lines.extend([
            "## Deployment Mode: Native Exported MoE",
            "",
            f"This checkpoint is a native `{export_str}` model and loads **without** "
            "`trust_remote_code`. It is directly compatible with vLLM, SGLang, llama.cpp / GGUF, "
            "Ollama, MLX, and HuggingFace Transformers.",
            "",
        ])
    elif model_kind == "traditional" and info["export_target"]:
        lines.extend([
            "## Deployment Mode: MixtureKit Traditional MoE (Export-Eligible)",
            "",
            "This checkpoint currently uses MixtureKit's custom modeling code (`trust_remote_code=True`). "
            f"You can serve it immediately with `serve_fastapi.py`, or export it to native "
            f"`{export_str}` via `mixturekit export` for maximum vLLM/SGLang throughput and GGUF/Ollama/MLX "
            "deployment without `trust_remote_code`.",
            "",
        ])
    else:
        lines.extend([
            f"## Deployment Mode: Custom MixtureKit Architecture (`{model_kind}`)",
            "",
            info["export_reason"]
            or "This model uses custom MixtureKit modeling code (`trust_remote_code=True`).",
            "",
            "Use `serve_fastapi.py` for full compatibility across BTX, BTS, and custom traditional "
            "MoEs, including live per-token routing inspection via `/v1/routing`.",
            "",
        ])

    lines.extend([
        "## Serving Options",
        "",
        "### 1. vLLM",
        *(
            [
                f"Uses MixtureKit's built-in vLLM general plugin (`VLLM_PLUGINS={PLUGIN_NAME}`, "
                f"`{PLUGIN_ENTRYPOINT}`) with `--trust-remote-code`.",
                "",
            ]
            if info["needs_trust_remote_code"]
            else []
        ),
        "```bash",
        "./serve_vllm.sh",
        "```",
        "",
        "### 2. SGLang",
        "```bash",
        "./serve_sglang.sh",
        "```",
        "",
        "### 3. FastAPI + Transformers (OpenAI-compatible + Live Routing)",
        "",
        "Works for **all** MixtureKit architectures (traditional, BTX, BTS) and native MoEs:",
        "```bash",
        "pip install fastapi uvicorn",
        f"python3 serve_fastapi.py --port {port}",
        "```",
        "",
        "Endpoints:",
        f"- `GET http://localhost:{port}/health` — model and device metadata",
        f"- `POST http://localhost:{port}/v1/chat/completions` — OpenAI-compatible chat completions "
        "(pass `\"include_routing\": true` to attach routing summary)",
        f"- `POST http://localhost:{port}/v1/routing` — live token-routing weights, entropy, and "
        "load balance metadata",
        "",
        "```bash",
        f"curl -s http://localhost:{port}/v1/routing \\",
        "  -H 'Content-Type: application/json' \\",
        "  -d '{\"text\": \"Bonjour! The integral of x^2 is x^3 / 3.\"}' | jq .",
        "```",
        "",
    ])

    if gguf_plan is not None:
        cal_file = gguf_plan.get("calibration_file", "calibration.txt")
        lines.extend([
            f"### 4. Router-Safe GGUF (`{quant.upper()}`), 2-Stage `llama-imatrix`, Ollama & MLX",
            "",
            "MoE router gates are ALWAYS pinned to FP32 (`--tensor-type ffn_gate_inp=f32`) so "
            "quantization never collapses expert routing:",
            "```bash",
            "# Direct router-safe quantization:",
            "./convert_gguf.sh",
            "",
            "# Or 2-stage importance-matrix quantization (recommended for IQ4_NL / IQ4_XS / Q4_K_M):",
            f"CALIBRATION_FILE={shlex.quote(cal_file)} ./convert_gguf.sh",
            "",
            "# Ollama:",
            gguf_plan["ollama_commands"][0],
            gguf_plan["ollama_commands"][1],
            "```",
            "",
            "Transformers 5.x native packed GGUF loading:",
            "```python",
            gguf_plan["transformers_gguf_snippet"].rstrip("\n"),
            "```",
            "",
            "Apple Silicon (MLX):",
            "```bash",
            gguf_plan["mlx_command"],
            "```",
            "",
        ])
    else:
        lines.extend([
            "### 4. GGUF / llama.cpp",
            "",
            f"Not generated for `{model_kind}` models ({info['export_reason'] or 'no native GGUF architecture'}). "
            "Serve with `serve_fastapi.py` instead.",
            "",
        ])

    return "\n".join(lines)


def _write_text(path: str, content: str, *, executable: bool = False) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    if executable:
        os.chmod(path, 0o755)


def generate_serving_bundle(
    model_dir: str,
    output_dir: str,
    *,
    quant: str = "Q4_K_M",
    port: int = 8000,
    tensor_parallel_size: int = 1,
    calibration_file: str = "calibration.txt",
) -> Dict[str, Any]:
    """
    Generate a ready-to-run production serving directory tailored to `model_dir`.

    Inspects `config.json` (`moe_method`, `architectures`, `base_model_class`,
    `num_experts`, `num_experts_per_tok`) and writes:
      - `README.md`: deployment summary (native vs `trust_remote_code`)
      - `serve_vllm.sh`: `vllm serve` launcher (`--trust-remote-code` only when needed)
      - `serve_sglang.sh`: `python3 -m sglang.launch_server` launcher
      - `serve_fastapi.py`: OpenAI-compatible FastAPI server (`/v1/chat/completions`,
        `/v1/routing`, `/health`) working for all MixtureKit architectures (including BTX/BTS)
      - `convert_gguf.sh` & `Modelfile`: router-safe FP32-gate GGUF conversion + Ollama
        Modelfile (written for native-exported MoEs and export-eligible traditional MoEs)

    Returns
    -------
    dict
        `{"output_dir", "model_kind", "export_target", "files_written"}` where
        `files_written` lists the filenames written inside `output_dir`.
    """
    if not isinstance(output_dir, str) or not output_dir.strip():
        raise ValueError(f"output_dir must be a non-empty string, got {output_dir!r}")
    if os.path.exists(output_dir) and not os.path.isdir(output_dir):
        raise ValueError(f"{output_dir} exists and is not a directory")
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

    info = _inspect_model_config(model_dir)
    os.makedirs(output_dir, exist_ok=True)

    files_written: List[str] = []

    vllm_content = _render_vllm_script(
        info, port=port, tensor_parallel_size=tensor_parallel_size
    )
    _write_text(os.path.join(output_dir, "serve_vllm.sh"), vllm_content, executable=True)
    files_written.append("serve_vllm.sh")

    sglang_content = _render_sglang_script(
        info, port=port, tensor_parallel_size=tensor_parallel_size
    )
    _write_text(os.path.join(output_dir, "serve_sglang.sh"), sglang_content, executable=True)
    files_written.append("serve_sglang.sh")

    gguf_plan: Optional[Dict[str, Any]] = None
    if info["gguf_eligible"]:
        gguf_plan = gguf_quantization_plan(
            model_dir, quant=quant, calibration_file=calibration_file
        )
        _write_text(
            os.path.join(output_dir, "convert_gguf.sh"),
            gguf_plan["script"],
            executable=True,
        )
        files_written.append("convert_gguf.sh")
        _write_text(os.path.join(output_dir, "Modelfile"), gguf_plan["modelfile"])
        files_written.append("Modelfile")

    fastapi_content = _render_fastapi_server(info, port=port)
    _write_text(
        os.path.join(output_dir, "serve_fastapi.py"), fastapi_content, executable=True
    )
    files_written.append("serve_fastapi.py")

    readme_files = ["README.md", *files_written]
    readme_content = _render_readme(
        info,
        quant=quant,
        port=port,
        tensor_parallel_size=tensor_parallel_size,
        files_written=readme_files,
        gguf_plan=gguf_plan,
    )
    _write_text(os.path.join(output_dir, "README.md"), readme_content)
    files_written.insert(0, "README.md")

    return {
        "output_dir": output_dir,
        "model_kind": info["model_kind"],
        "export_target": info["export_target"],
        "files_written": files_written,
    }
