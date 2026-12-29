"""MixtureKit: compose, upcycle, train, calibrate, prune, ablate, export, serve, and visualize Mixture-of-Experts models."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "MoeExperts",
    "build_moe",
    "upgrade_checkpoint",
    "calibrate_routers",
    "analyze_experts",
    "prune_experts",
    "merge_redundant_experts",
    "audit_quantization",
    "fake_quantize_mxfp4",
    "discover_behavioral_experts",
    "expert_steering",
    "steered_generate",
    "compress_experts_svd",
    "expand_experts",
    "register_vllm_plugin",
    "upcycle_dense_to_moe",
    "run_ablation",
    "generate_serving_bundle",
    "gguf_quantization_plan",
    "RouterHealthCallback",
    "RoutingAdapter",
    "register_routing_adapter",
    "detect_routing_adapter",
    "list_routing_adapters",
    "GenerationRoutingTrace",
    "trace_generation",
    "RoutingCorpus",
    "trace_corpus",
    "create_studio_app",
]

_LAZY_EXPORTS = {
    "MoeExperts": (".MoeExperts", None),
    "build_moe": (".MoeExperts", "build_moe"),
    "upgrade_checkpoint": (".upgrade", "upgrade_checkpoint"),
    "calibrate_routers": (".calibrate", "calibrate_routers"),
    "analyze_experts": (".prune", "analyze_experts"),
    "prune_experts": (".prune", "prune_experts"),
    "merge_redundant_experts": (".prune", "merge_redundant_experts"),
    "audit_quantization": (".quant_audit", "audit_quantization"),
    "fake_quantize_mxfp4": (".quant_audit", "fake_quantize_mxfp4"),
    "discover_behavioral_experts": (".steer", "discover_behavioral_experts"),
    "expert_steering": (".steer", "expert_steering"),
    "steered_generate": (".steer", "steered_generate"),
    "compress_experts_svd": (".compress", "compress_experts_svd"),
    "expand_experts": (".expand", "expand_experts"),
    "register_vllm_plugin": (".vllm_plugin", "register"),
    "upcycle_dense_to_moe": (".upcycle", "upcycle_dense_to_moe"),
    "run_ablation": (".ablation", "run_ablation"),
    "generate_serving_bundle": (".serve", "generate_serving_bundle"),
    "gguf_quantization_plan": (".export", "gguf_quantization_plan"),
    "RouterHealthCallback": (".training", "RouterHealthCallback"),
    "RoutingAdapter": (".routing_adapters", "RoutingAdapter"),
    "register_routing_adapter": (".routing_adapters", "register_routing_adapter"),
    "detect_routing_adapter": (".routing_adapters", "detect_routing_adapter"),
    "list_routing_adapters": (".routing_adapters", "list_routing_adapters"),
    "GenerationRoutingTrace": (".routing", "GenerationRoutingTrace"),
    "trace_generation": (".routing", "trace_generation"),
    "RoutingCorpus": (".routing", "RoutingCorpus"),
    "trace_corpus": (".routing", "trace_corpus"),
    "create_studio_app": (".studio_api", "create_app"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name, __name__)
        value = module if attr_name is None else getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
