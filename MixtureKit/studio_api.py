"""
MixtureKit Studio — Production FastAPI backend for interactive MoE routing inspection,
before/after model comparison, corpus specialization analysis, and SteerMoE test-time
expert steering.

    mixturekit studio MODEL [--compare OTHER] [--device cpu] [--port 7860]
    uvicorn MixtureKit.studio_api:create_app --factory --host 0.0.0.0 --port 7860
"""

from __future__ import annotations

import gc
import importlib.metadata
import json
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

try:
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, HTMLResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel, ConfigDict, Field
except ImportError as exc:
    raise ImportError(
        "MixtureKit Studio requires FastAPI and Pydantic. "
        "Install with: pip install 'MixtureKit[studio]' (or pip install fastapi uvicorn)"
    ) from exc

from MixtureKit.inspect import inspect_checkpoint
from MixtureKit.routing import (
    RoutingTrace,
    _layer_order,
    available_devices,
    default_device,
    load_model,
    trace_corpus,
    trace_generation,
    trace_routing,
)
from MixtureKit.routing_adapters import list_routing_adapters
from MixtureKit.steer import (
    discover_behavioral_experts,
    expert_steering,
    steered_generate,
)

__all__ = [
    "DEFAULT_DEMO_PROMPTS",
    "DemoPrompt",
    "HealthResponse",
    "TraceRequest",
    "TraceSummary",
    "TraceResponse",
    "TraceGenerationRequest",
    "TraceGenerationResponse",
    "CompareRequest",
    "CompareDiff",
    "CompareResponse",
    "CorpusRequest",
    "CorpusPromptEntry",
    "CorpusSummary",
    "CorpusResponse",
    "SteerGenerateRequest",
    "SteerGenerateResponse",
    "SteerDiscoverRequest",
    "BehavioralExpertRecord",
    "SteerDiscoverResponse",
    "InspectResponse",
    "create_app",
    "run_studio",
]

DEFAULT_DEMO_PROMPTS: List[Dict[str, str]] = [
    {
        "label": "Arabizi + Arabic",
        "text": "Marhaba ya sahbi! Kifak elyoum? مرحبا كيف الحال، let's route every token to its best expert.",
    },
    {
        "label": "Code + Math",
        "text": (
            "Write a Python function to compute the integral of x^2 from 0 to n:\n"
            "def integrate_square(n: float) -> float:\n"
            "    return (n ** 3) / 3.0"
        ),
    },
    {
        "label": "Multilingual",
        "text": "Bonjour ! The integral of x^2 is x^3 / 3. صباح الخير يا صاحبي",
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _package_version() -> str:
    try:
        return importlib.metadata.version("MixtureKit")
    except importlib.metadata.PackageNotFoundError:
        return "dev"


def _clear_device_cache() -> None:
    """Reclaim CPU memory and GPU/MPS allocator caches after evicting a model."""
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        mps_backend = getattr(torch.backends, "mps", None)
        mps_mod = getattr(torch, "mps", None)
        if mps_backend is not None and mps_backend.is_available() and mps_mod is not None:
            mps_mod.empty_cache()
    except Exception:
        pass


def _load_model_and_tokenizer(model_id: str, device: str) -> Tuple[Any, Any]:
    """Load a MixtureKit or native HF MoE model and tokenizer onto ``device`` in eval mode."""
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    return load_model(model_id, device=device, dtype=dtype)


def _normalize_demo_prompts(raw_prompts: Any) -> List[Dict[str, str]]:
    if not isinstance(raw_prompts, list):
        return [dict(item) for item in DEFAULT_DEMO_PROMPTS]
    valid: List[Dict[str, str]] = []
    for item in raw_prompts:
        if (
            isinstance(item, dict)
            and isinstance(item.get("label"), str)
            and item["label"].strip()
            and isinstance(item.get("text"), str)
            and item["text"].strip()
        ):
            valid.append({"label": item["label"].strip(), "text": item["text"]})
    return valid or [dict(item) for item in DEFAULT_DEMO_PROMPTS]


def _resolve_demo_prompts(demo_prompts: Optional[List[Dict[str, str]]]) -> List[Dict[str, str]]:
    if demo_prompts is not None:
        return _normalize_demo_prompts(demo_prompts)
    raw_env = os.environ.get("MIXTUREKIT_DEMO_PROMPTS", "").strip()
    if not raw_env:
        return [dict(item) for item in DEFAULT_DEMO_PROMPTS]
    try:
        parsed = json.loads(raw_env)
    except (ValueError, TypeError):
        return [dict(item) for item in DEFAULT_DEMO_PROMPTS]
    return _normalize_demo_prompts(parsed)


def _find_static_dir() -> Optional[Path]:
    """Locate the built MixtureKit Studio SPA bundle if present."""
    pkg_dir = Path(__file__).resolve().parent
    candidates = (
        pkg_dir / "_studio_dist",
        pkg_dir.parent / "web" / "dist",
    )
    for candidate in candidates:
        if (candidate / "index.html").is_file():
            return candidate
    return None


def _round_matrix_2d(tensor: torch.Tensor, decimals: int = 4) -> List[List[float]]:
    raw = tensor.detach().cpu().float().tolist()
    return [[round(float(v), decimals) for v in row] for row in raw]


def _serialize_trace(
    trace: RoutingTrace,
    model_id: str,
    adapter: Optional[str] = None,
) -> "TraceResponse":
    layer_names = sorted(trace.layers.keys(), key=_layer_order)
    num_experts = len(trace.experts)

    layers_3d: List[List[List[float]]] = []
    layer_load_2d: List[List[float]] = []
    for name in layer_names:
        weights = trace.layers[name].detach().cpu().float()
        layers_3d.append(_round_matrix_2d(weights, decimals=4))
        if weights.shape[0] == 0:
            layer_load_2d.append([0.0] * num_experts)
        else:
            mean_row = weights.mean(dim=0).tolist()
            layer_load_2d.append([round(float(v), 4) for v in mean_row])

    mean_weights_2d = _round_matrix_2d(trace.mean_weights(layer_names), decimals=4)

    return TraceResponse(
        method=trace.method,
        tokens=list(trace.tokens),
        experts=list(trace.experts),
        layer_names=layer_names,
        layers=layers_3d,
        mean_weights=mean_weights_2d,
        layer_load=layer_load_2d,
        summary=TraceSummary(**trace.summary()),
        html=trace.to_html(title=f"Token routing · {model_id}"),
        adapter=adapter if adapter is not None else trace.adapter,
    )


# ---------------------------------------------------------------------------
# Bounded LRU Model Cache
# ---------------------------------------------------------------------------


class _ModelCache:
    """Thread-safe bounded LRU cache for ``(model, tokenizer)`` pairs keyed by ``(model_id, device)``."""

    def __init__(
        self,
        max_entries: int = 2,
        loader: Optional[Callable[[str, str], Tuple[Any, Any]]] = None,
    ) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError(f"max_entries must be a positive integer, got {max_entries!r}")
        self._max_entries = max_entries
        self._loader = loader or _load_model_and_tokenizer
        self._lock = threading.Lock()
        self._entries: "OrderedDict[Tuple[str, str], Tuple[Any, Any]]" = OrderedDict()
        self._inference_locks: Dict[Tuple[str, str], threading.Lock] = {}

    def _evict_oldest_locked(self) -> None:
        evicted_key, (evicted_model, evicted_tokenizer) = self._entries.popitem(last=False)
        self._inference_locks.pop(evicted_key, None)
        del evicted_model, evicted_tokenizer
        _clear_device_cache()

    def get_or_load(self, model_id: str, device: str) -> Tuple[Any, Any]:
        model, tokenizer, _ = self.get_with_lock(model_id, device)
        return model, tokenizer

    def get_with_lock(self, model_id: str, device: str) -> Tuple[Any, Any, threading.Lock]:
        key = (model_id, device)
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                model, tokenizer = self._entries[key]
                infer_lock = self._inference_locks.setdefault(key, threading.Lock())
                return model, tokenizer, infer_lock

            # Evict LRU entry before loading so multi-GB models do not spike memory past max_entries.
            while len(self._entries) >= self._max_entries:
                self._evict_oldest_locked()

            model, tokenizer = self._loader(model_id, device)
            self._entries[key] = (model, tokenizer)
            infer_lock = self._inference_locks.setdefault(key, threading.Lock())
            return model, tokenizer, infer_lock

    def loaded_models(self) -> List[str]:
        with self._lock:
            return list(dict.fromkeys(model_id for model_id, _ in self._entries.keys()))

    def keys(self) -> List[Tuple[str, str]]:
        with self._lock:
            return list(self._entries.keys())

    def clear(self) -> None:
        with self._lock:
            while self._entries:
                self._evict_oldest_locked()
            self._inference_locks.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


# ---------------------------------------------------------------------------
# Pydantic v2 Request / Response Schemas
# ---------------------------------------------------------------------------


class DemoPrompt(BaseModel):
    label: str
    text: str


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    default_model: Optional[str] = None
    compare_model: Optional[str] = None
    device: str
    available_devices: List[str]
    lock_model: bool
    demo_prompts: List[DemoPrompt]
    loaded_models: List[str]
    adapters: List[str] = Field(default_factory=list)


class TraceRequest(BaseModel):
    model_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    device: Optional[str] = None
    steering: Optional[Dict[int, float]] = None
    layer_steering: Optional[Dict[int, Dict[int, float]]] = None
    disabled_experts: Optional[List[int]] = None
    max_length: Optional[int] = Field(default=None, gt=0)


class TraceSummary(BaseModel):
    model_config = ConfigDict(extra="allow")

    method: str
    num_tokens: int
    num_layers: int
    experts: List[str]
    expert_share: Dict[str, float]
    expert_load: Dict[str, float]
    mean_entropy: float
    layer_entropy: Dict[str, float]
    load_imbalance_cv: float
    dead_experts: List[str]
    coactivation_matrix: List[List[float]]


class TraceResponse(BaseModel):
    method: str
    tokens: List[str]
    experts: List[str]
    layer_names: List[str]
    layers: List[List[List[float]]]
    mean_weights: List[List[float]]
    layer_load: List[List[float]]
    summary: TraceSummary
    html: str
    adapter: Optional[str] = None


class TraceGenerationRequest(BaseModel):
    model_id: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    max_new_tokens: int = Field(default=32, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    steering: Optional[Dict[int, float]] = None
    layer_steering: Optional[Dict[int, Dict[int, float]]] = None
    disabled_experts: Optional[List[int]] = None
    device: Optional[str] = None


class TraceGenerationResponse(BaseModel):
    prompt: str
    generated_text: str
    prompt_token_count: int
    generated_token_count: int
    trace: TraceResponse
    adapter: Optional[str] = None


class CompareRequest(BaseModel):
    model_a: str = Field(..., min_length=1)
    model_b: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    device: Optional[str] = None
    max_length: Optional[int] = Field(default=None, gt=0)


class CompareDiff(BaseModel):
    model_config = ConfigDict(extra="allow")

    num_tokens: int
    tokens: List[str]
    flipped_tokens: int
    flip_rate: float
    flipped_indices: List[int]
    entropy_before: float
    entropy_after: float
    entropy_delta: float
    load_imbalance_cv_before: float
    load_imbalance_cv_after: float
    load_imbalance_cv_delta: float
    dead_experts_before: List[str]
    dead_experts_after: List[str]
    recovered_experts: List[str]
    expert_share_before: Dict[str, float]
    expert_share_after: Dict[str, float]


class CompareResponse(BaseModel):
    trace_a: TraceResponse
    trace_b: TraceResponse
    diff: CompareDiff
    compare_html: str


class CorpusRequest(BaseModel):
    model_id: str = Field(..., min_length=1)
    prompts_by_domain: Dict[str, List[str]]
    device: Optional[str] = None
    max_length: Optional[int] = Field(default=None, gt=0)


class CorpusPromptEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    index: int
    label: str
    prompt: str
    num_tokens: int
    mean_entropy: float
    dominant_expert: str
    expert_share: Dict[str, float]


class CorpusSummary(BaseModel):
    model_config = ConfigDict(extra="allow")

    method: str
    num_prompts: int
    total_tokens: int
    experts: List[str]
    expert_share: Dict[str, float]
    mean_entropy: float
    domain_purity: float
    dead_experts: List[str]
    specialization_matrix: Dict[str, Dict[str, float]]
    coactivation_matrix: List[List[float]]
    per_prompt: List[CorpusPromptEntry]


class CorpusResponse(BaseModel):
    summary: CorpusSummary
    report_html: str


class SteerGenerateRequest(BaseModel):
    model_id: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    steering: Optional[Dict[int, float]] = None
    layer_steering: Optional[Dict[int, Dict[int, float]]] = None
    disabled_experts: Optional[List[int]] = None
    max_new_tokens: int = Field(default=32, ge=1, le=2048)
    device: Optional[str] = None


class SteerGenerateResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    prompt: str
    baseline_text: str
    steered_text: str
    routing_diff: CompareDiff
    baseline_share: List[float]
    steered_share: List[float]


class SteerDiscoverRequest(BaseModel):
    model_id: str = Field(..., min_length=1)
    positive_prompts: List[str] = Field(..., min_length=1)
    negative_prompts: List[str] = Field(..., min_length=1)
    top_n: int = Field(default=5, ge=1)
    device: Optional[str] = None


class BehavioralExpertRecord(BaseModel):
    model_config = ConfigDict(extra="allow")

    layer: str
    layer_index: int
    expert_index: int
    expert: str
    positive_mean: float
    negative_mean: float
    delta: float
    z_score: float


class SteerDiscoverResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    experts: List[str]
    num_layers: int
    num_positive: int
    num_negative: int
    top_positive_experts: List[BehavioralExpertRecord]
    top_negative_experts: List[BehavioralExpertRecord]
    global_disparity: Dict[str, float]
    suggested_steering: Dict[int, float]


class InspectResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    kind: str
    source: str
    is_mixturekit: bool
    is_native_moe: bool
    moe_method: Optional[str] = None
    model_type: Optional[str] = None
    architectures: List[str] = Field(default_factory=list)
    base_model: Optional[str] = None
    base_model_class: Optional[str] = None
    multimodal: bool = False
    preserve_vision: bool = False
    use_batched_experts: bool = False
    num_experts: Optional[int] = None
    num_experts_per_tok: Optional[int] = None
    experts: List[Dict[str, Any]] = Field(default_factory=list)
    dtype: str = "unknown"
    dtypes: List[str] = Field(default_factory=list)
    shard_count: int = 0
    tensor_count: int = 0
    disk_bytes: int = 0
    disk_gb: float = 0.0
    total_parameters: int = 0
    active_parameters: int = 0
    active_percent: float = 0.0
    has_stored_routers: bool = False
    router_count: int = 0
    has_stored_stitches: bool = False
    stitch_count: int = 0
    mixturekit_trained: bool = False
    portability: Dict[str, Any] = Field(default_factory=dict)
    export_target: str = "none"
    export_reason: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Fallback HTML when frontend assets are not built
# ---------------------------------------------------------------------------

_UI_NOT_BUILT_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MixtureKit Studio API</title>
  <style>
    body {
      margin: 0;
      min-height: 100vh;
      display: grid;
      place-items: center;
      background: #0d1117;
      color: #e6edf3;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    main {
      max-width: 560px;
      padding: 28px 32px;
      border-radius: 12px;
      background: #161b22;
      border: 1px solid #30363d;
      line-height: 1.6;
    }
    h1 { margin: 0 0 8px; font-size: 22px; }
    p { margin: 8px 0; color: #9da7b3; font-size: 14px; }
    pre {
      background: #0d1117;
      border: 1px solid #30363d;
      border-radius: 8px;
      padding: 12px 14px;
      font-size: 13px;
      color: #79c0ff;
      overflow-x: auto;
    }
    a { color: #58a6ff; text-decoration: none; }
    a:hover { text-decoration: underline; }
  </style>
</head>
<body>
  <main>
    <h1>MixtureKit Studio API is running</h1>
    <p>The Studio frontend bundle has not been built yet. Build the web UI to serve it here, or run Vite in dev mode against this backend.</p>
    <pre>cd web &amp;&amp; npm install &amp;&amp; npm run build</pre>
    <p>API status: <a href="/api/health">/api/health</a> &middot; Interactive docs: <a href="/docs">/docs</a></p>
  </main>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------


def create_app(
    default_model: Optional[str] = None,
    compare_model: Optional[str] = None,
    device: Optional[str] = None,
    lock_model: Optional[bool] = None,
    demo_prompts: Optional[List[Dict[str, str]]] = None,
    max_cached_models: int = 2,
) -> FastAPI:
    """
    Build and configure the MixtureKit Studio FastAPI application.

    Parameters
    ----------
    default_model: str, optional
        Default merged model path or Hub ID. Falls back to ``MIXTUREKIT_MODEL``.
    compare_model: str, optional
        Optional comparison model path or Hub ID. Falls back to ``MIXTUREKIT_COMPARE_MODEL``.
    device: str, optional
        Torch device (``"cuda"``, ``"mps"``, ``"cpu"``). Falls back to ``MIXTUREKIT_DEVICE``
        and then :func:`MixtureKit.routing.default_device`.
    lock_model: bool, optional
        When ``True``, restricts all requests to ``{default_model, compare_model}`` and pins
        the device to ``device`` (recommended for public Spaces). Defaults to
        ``MIXTUREKIT_LOCK_MODEL`` in ``("1", "true", "yes")``.
    demo_prompts: list of dict, optional
        List of ``{"label": str, "text": str}`` prompt chips. Falls back to
        ``MIXTUREKIT_DEMO_PROMPTS`` JSON or 3 built-in demo prompts.
    max_cached_models: int, default=2
        Maximum number of ``(model, tokenizer)`` pairs kept in the LRU cache.
    """
    resolved_default_model = (
        (default_model.strip() or None)
        if default_model is not None
        else (os.environ.get("MIXTUREKIT_MODEL", "").strip() or None)
    )
    resolved_compare_model = (
        (compare_model.strip() or None)
        if compare_model is not None
        else (os.environ.get("MIXTUREKIT_COMPARE_MODEL", "").strip() or None)
    )
    env_device = os.environ.get("MIXTUREKIT_DEVICE", "").strip() or None
    resolved_device = (
        (device.strip() if isinstance(device, str) and device.strip() else None)
        or env_device
        or default_device()
    )
    if lock_model is None:
        resolved_lock_model = os.environ.get("MIXTUREKIT_LOCK_MODEL", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
    else:
        resolved_lock_model = bool(lock_model)

    resolved_demo_prompts = _resolve_demo_prompts(demo_prompts)
    allowed_models = {m for m in (resolved_default_model, resolved_compare_model) if m}
    cache = _ModelCache(max_entries=max_cached_models)
    version = _package_version()

    app = FastAPI(
        title="MixtureKit Studio",
        version=version,
        description="Interactive Mixture-of-Experts routing studio, comparator, corpus analyzer, and SteerMoE workbench.",
    )
    app.state.model_cache = cache
    app.state.lock_model = resolved_lock_model
    app.state.default_model = resolved_default_model
    app.state.compare_model = resolved_compare_model
    app.state.device = resolved_device

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _validate_target(model_id: str, requested_device: Optional[str] = None) -> Tuple[str, str]:
        cleaned_model = model_id.strip()
        if not cleaned_model:
            raise HTTPException(status_code=400, detail="model_id must be a non-empty string.")
        if resolved_lock_model:
            if cleaned_model not in allowed_models:
                raise HTTPException(
                    status_code=403,
                    detail=f"Model '{cleaned_model}' is not allowed when lock_model is enabled.",
                )
            return cleaned_model, resolved_device
        effective_device = (
            requested_device.strip()
            if isinstance(requested_device, str) and requested_device.strip()
            else resolved_device
        )
        return cleaned_model, effective_device

    def _load_cached(model_id: str, effective_device: str) -> Tuple[Any, Any, threading.Lock]:
        try:
            return cache.get_with_lock(model_id, effective_device)
        except (ValueError, TypeError, OSError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to load model '{model_id}' on '{effective_device}': {exc}",
            ) from exc
        except RuntimeError as exc:
            _clear_device_cache()
            raise HTTPException(
                status_code=500,
                detail=f"Runtime error loading model '{model_id}' on '{effective_device}': {exc}",
            ) from exc

    # -----------------------------------------------------------------------
    # API Endpoints
    # -----------------------------------------------------------------------

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        devices = available_devices()
        if resolved_device not in devices:
            devices.insert(0, resolved_device)
        return HealthResponse(
            status="ok",
            version=version,
            default_model=resolved_default_model,
            compare_model=resolved_compare_model,
            device=resolved_device,
            available_devices=devices,
            lock_model=resolved_lock_model,
            demo_prompts=[DemoPrompt(**item) for item in resolved_demo_prompts],
            loaded_models=cache.loaded_models(),
            adapters=list_routing_adapters(),
        )

    @app.post("/api/trace", response_model=TraceResponse)
    def api_trace(req: TraceRequest) -> TraceResponse:
        model_id, effective_device = _validate_target(req.model_id, req.device)
        model, tokenizer, infer_lock = _load_cached(model_id, effective_device)

        has_steering = (
            bool(req.steering) or bool(req.layer_steering) or bool(req.disabled_experts)
        )
        try:
            with infer_lock:
                if has_steering:
                    with expert_steering(
                        model,
                        steering=req.steering or None,
                        layer_steering=req.layer_steering or None,
                        disabled_experts=req.disabled_experts or None,
                    ):
                        trace = trace_routing(
                            model,
                            tokenizer,
                            req.text,
                            max_length=req.max_length,
                        )
                else:
                    trace = trace_routing(
                        model,
                        tokenizer,
                        req.text,
                        max_length=req.max_length,
                    )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            _clear_device_cache()
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return _serialize_trace(trace, model_id)

    @app.post("/api/trace-generation", response_model=TraceGenerationResponse)
    def api_trace_generation(req: TraceGenerationRequest) -> TraceGenerationResponse:
        model_id, effective_device = _validate_target(req.model_id, req.device)
        model, tokenizer, infer_lock = _load_cached(model_id, effective_device)

        has_steering = (
            bool(req.steering) or bool(req.layer_steering) or bool(req.disabled_experts)
        )
        do_sample = req.temperature > 0.0
        eff_temp = req.temperature if do_sample else 1.0
        try:
            with infer_lock:
                if has_steering:
                    with expert_steering(
                        model,
                        steering=req.steering or None,
                        layer_steering=req.layer_steering or None,
                        disabled_experts=req.disabled_experts or None,
                    ):
                        gen_trace = trace_generation(
                            model,
                            tokenizer,
                            req.prompt,
                            max_new_tokens=req.max_new_tokens,
                            do_sample=do_sample,
                            temperature=eff_temp,
                        )
                else:
                    gen_trace = trace_generation(
                        model,
                        tokenizer,
                        req.prompt,
                        max_new_tokens=req.max_new_tokens,
                        do_sample=do_sample,
                        temperature=eff_temp,
                    )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            _clear_device_cache()
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return TraceGenerationResponse(
            prompt=gen_trace.prompt,
            generated_text=gen_trace.generated_text,
            prompt_token_count=gen_trace.prompt_token_count,
            generated_token_count=gen_trace.generated_token_count,
            trace=_serialize_trace(
                gen_trace.trace, model_id, adapter=gen_trace.adapter_name
            ),
            adapter=gen_trace.adapter_name,
        )

    @app.post("/api/compare", response_model=CompareResponse)
    def api_compare(req: CompareRequest) -> CompareResponse:
        model_a_id, effective_device = _validate_target(req.model_a, req.device)
        model_b_id, _ = _validate_target(req.model_b, req.device)

        model_a, tok_a, lock_a = _load_cached(model_a_id, effective_device)
        try:
            with lock_a:
                trace_a = trace_routing(model_a, tok_a, req.text, max_length=req.max_length)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            _clear_device_cache()
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        model_b, tok_b, lock_b = _load_cached(model_b_id, effective_device)
        try:
            with lock_b:
                trace_b = trace_routing(model_b, tok_b, req.text, max_length=req.max_length)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            _clear_device_cache()
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        try:
            diff = trace_a.compare(trace_b)
            compare_html = trace_a.compare_html(
                trace_b,
                title_before=model_a_id,
                title_after=model_b_id,
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return CompareResponse(
            trace_a=_serialize_trace(trace_a, model_a_id),
            trace_b=_serialize_trace(trace_b, model_b_id),
            diff=CompareDiff(**diff),
            compare_html=compare_html,
        )

    @app.post("/api/corpus", response_model=CorpusResponse)
    def api_corpus(req: CorpusRequest) -> CorpusResponse:
        model_id, effective_device = _validate_target(req.model_id, req.device)
        model, tokenizer, infer_lock = _load_cached(model_id, effective_device)

        try:
            with infer_lock:
                corpus = trace_corpus(
                    model,
                    tokenizer,
                    req.prompts_by_domain,
                    max_length=req.max_length,
                )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            _clear_device_cache()
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return CorpusResponse(
            summary=CorpusSummary(**corpus.summary()),
            report_html=corpus.to_report_html(title=f"Corpus Routing · {model_id}"),
        )

    @app.post("/api/steer/generate", response_model=SteerGenerateResponse)
    def api_steer_generate(req: SteerGenerateRequest) -> SteerGenerateResponse:
        model_id, effective_device = _validate_target(req.model_id, req.device)
        model, tokenizer, infer_lock = _load_cached(model_id, effective_device)

        try:
            with infer_lock:
                result = steered_generate(
                    model,
                    tokenizer,
                    req.prompt,
                    steering=req.steering or None,
                    layer_steering=req.layer_steering or None,
                    disabled_experts=req.disabled_experts or None,
                    max_new_tokens=req.max_new_tokens,
                )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            _clear_device_cache()
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return SteerGenerateResponse(**result)

    @app.post("/api/steer/discover", response_model=SteerDiscoverResponse)
    def api_steer_discover(req: SteerDiscoverRequest) -> SteerDiscoverResponse:
        model_id, effective_device = _validate_target(req.model_id, req.device)
        model, tokenizer, infer_lock = _load_cached(model_id, effective_device)

        try:
            with infer_lock:
                result = discover_behavioral_experts(
                    model,
                    tokenizer,
                    req.positive_prompts,
                    req.negative_prompts,
                    top_n=req.top_n,
                )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            _clear_device_cache()
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return SteerDiscoverResponse(**result)

    @app.get("/api/inspect", response_model=InspectResponse)
    def api_inspect(model_id: str = Query(..., min_length=1)) -> InspectResponse:
        cleaned_model, _ = _validate_target(model_id)
        if not os.path.isdir(cleaned_model):
            raise HTTPException(
                status_code=400,
                detail=f"'{cleaned_model}' is not a local checkpoint directory.",
            )
        try:
            report = inspect_checkpoint(cleaned_model)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return InspectResponse(**report)

    # -----------------------------------------------------------------------
    # Static SPA Serving
    # -----------------------------------------------------------------------

    static_dir = _find_static_dir()
    if static_dir is not None:
        static_root = static_dir.resolve()
        index_file = static_root / "index.html"
        assets_dir = static_root / "assets"
        if assets_dir.is_dir():
            app.mount(
                "/assets",
                StaticFiles(directory=str(assets_dir)),
                name="studio-assets",
            )

        @app.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(str(index_file))

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not Found")
            candidate = (static_root / full_path).resolve()
            if candidate.is_relative_to(static_root) and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(index_file))
    else:

        @app.get("/", include_in_schema=False)
        def serve_missing_ui_root() -> HTMLResponse:
            return HTMLResponse(content=_UI_NOT_BUILT_HTML, status_code=200)

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_missing_ui_fallback(full_path: str) -> HTMLResponse:
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not Found")
            return HTMLResponse(content=_UI_NOT_BUILT_HTML, status_code=200)

    return app


def run_studio(
    default_model: Optional[str] = None,
    *,
    compare_model: Optional[str] = None,
    device: Optional[str] = None,
    host: str = "127.0.0.1",
    port: int = 7860,
    lock_model: Optional[bool] = None,
    demo_prompts: Optional[List[Dict[str, str]]] = None,
    max_cached_models: int = 2,
    log_level: str = "info",
) -> None:
    """Launch MixtureKit Studio via Uvicorn."""
    try:
        import uvicorn
    except ImportError as exc:
        raise ImportError(
            "Running MixtureKit Studio requires uvicorn. "
            "Install with: pip install 'MixtureKit[studio]' (or pip install uvicorn)"
        ) from exc

    app = create_app(
        default_model=default_model,
        compare_model=compare_model,
        device=device,
        lock_model=lock_model,
        demo_prompts=demo_prompts,
        max_cached_models=max_cached_models,
    )
    uvicorn.run(app, host=host, port=port, log_level=log_level)


if __name__ == "__main__":
    run_studio(
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "7860")),
    )
