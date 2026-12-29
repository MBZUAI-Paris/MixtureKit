"""
Tests for universal MoE routing tracing, autoregressive generation tracing,
universal hook-based SteerMoE steering, Studio JSON roundtrip, and `/api/trace-generation`.
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest
import torch
import transformers

import MixtureKit
from MixtureKit.export import export_native
from MixtureKit.routing import (
    GenerationRoutingTrace,
    RoutingCorpus,
    RoutingTrace,
    _expert_color,
    expert_names,
    load_model,
    trace_generation,
    trace_routing,
)
from MixtureKit.routing_adapters import (
    NativeHFMoeAdapter,
    RoutingAdapter,
    detect_routing_adapter,
    list_routing_adapters,
)
from MixtureKit.steer import (
    discover_behavioral_experts,
    expert_steering,
    steered_generate,
)
from conftest import load, make_tokenizer

TEXT = "the quick brown fox jumps over lazy dog"


def _hook_count(model: torch.nn.Module) -> int:
    return sum(len(m._forward_hooks) for m in model.modules())


def _make_tiny_mixtral(vocab_size: int, num_experts: int = 4, top_k: int = 2):
    torch.manual_seed(123)
    cfg = transformers.MixtralConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_local_experts=num_experts,
        num_experts_per_tok=top_k,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
    )
    return transformers.MixtralForCausalLM(cfg).eval()


def _make_tiny_olmoe(vocab_size: int, num_experts: int = 4, top_k: int = 2):
    torch.manual_seed(456)
    cfg = transformers.OlmoeConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
    )
    return transformers.OlmoeForCausalLM(cfg).eval()


# =============================================================================
# 1. Top-level exports, dynamic palette, and expert_names
# =============================================================================


def test_top_level_universal_exports():
    expected = (
        "RoutingAdapter",
        "register_routing_adapter",
        "detect_routing_adapter",
        "list_routing_adapters",
        "trace_generation",
        "GenerationRoutingTrace",
    )
    for name in expected:
        assert name in MixtureKit.__all__
        assert getattr(MixtureKit, name) is not None


def test_dynamic_palette_distinct_beyond_8_experts():
    colors = [_expert_color(i) for i in range(32)]
    hex_re = re.compile(r"^#[0-9A-Fa-f]{6}$")
    assert all(hex_re.match(c) for c in colors)
    assert len(set(colors)) == 32

    # Standalone HTML reports render distinct expert colors for > 8 experts
    n_experts = 12
    weights = torch.zeros((2, n_experts), dtype=torch.float32)
    weights[0, 0] = 1.0
    weights[1, 10] = 1.0
    trace = RoutingTrace(
        tokens=["alpha", "beta"],
        experts=[f"expert {i}" for i in range(n_experts)],
        layers={"layer 0": weights},
        method="mixtral",
    )
    html_single = trace.to_html()
    assert colors[10] in html_single
    assert colors[10] != colors[10 % 8]

    html_compare = trace.compare_html(trace)
    assert colors[10] in html_compare

    corpus = RoutingCorpus(
        traces=[trace],
        labels=["demo"],
        prompts=["alpha beta"],
        experts=trace.experts,
        method="mixtral",
    )
    html_report = corpus.to_report_html()
    assert colors[10] in html_report


def test_expert_names_supports_configs_and_native_hf_models():
    tok = make_tokenizer()
    mixtral = _make_tiny_mixtral(len(tok), num_experts=5)

    assert expert_names(mixtral) == [f"expert {i}" for i in range(5)]
    assert expert_names(mixtral.config) == [f"expert {i}" for i in range(5)]

    ds_cfg = SimpleNamespace(n_routed_experts=4)
    assert expert_names(ds_cfg) == ["expert 0", "expert 1", "expert 2", "expert 3"]

    mk_cfg = SimpleNamespace(expert_names=["math", "math", "code"], num_experts=3, moe_method="btx")
    assert expert_names(mk_cfg) == ["math #0", "math #1", "code"]


# =============================================================================
# 2. Universal trace_routing on native HF MoEs & output_router_logits fallback
# =============================================================================


@pytest.mark.parametrize(
    "builder,expected_method",
    [
        (_make_tiny_mixtral, "mixtral"),
        (_make_tiny_olmoe, "olmoe"),
    ],
)
def test_trace_routing_native_hf_mixtral_and_olmoe(builder, expected_method):
    tokenizer = make_tokenizer()
    model = builder(len(tokenizer), num_experts=4, top_k=2)

    before_hooks = _hook_count(model)
    trace = trace_routing(model, tokenizer, TEXT)

    assert trace.method == expected_method
    assert trace.adapter == "native_hf_moe"
    assert trace.text == TEXT
    assert trace.experts == ["expert 0", "expert 1", "expert 2", "expert 3"]
    assert len(trace.layers) == 2

    for weights in trace.layers.values():
        assert weights.shape == (len(trace.tokens), 4)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(len(trace.tokens)), atol=1e-5)
        assert ((weights > 0).sum(dim=-1) == 2).all()

    assert _hook_count(model) == before_hooks


def test_trace_routing_custom_adapter_and_model_outputs_fallback():
    tokenizer = make_tokenizer()
    model = _make_tiny_mixtral(len(tokenizer), num_experts=4, top_k=2)

    class _OutputOnlyMixtralAdapter(NativeHFMoeAdapter):
        name = "output_only_mixtral"

        def find_router_modules(self, model: Any) -> List[Tuple[str, torch.nn.Module]]:
            # Force trace_routing() to exercise the trace_via_model_outputs() fallback
            return []

    adapter = _OutputOnlyMixtralAdapter()
    assert isinstance(adapter, RoutingAdapter)
    trace = trace_routing(model, tokenizer, TEXT, adapter=adapter)

    assert trace.adapter == "output_only_mixtral"
    assert trace.method == "mixtral"
    assert len(trace.layers) == 2
    for weights in trace.layers.values():
        assert weights.shape == (len(trace.tokens), 4)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(len(trace.tokens)), atol=1e-5)


# =============================================================================
# 3. Exported MixtureKit -> Mixtral checkpoint tracing + load_model
# =============================================================================


def test_trace_routing_exported_mixturekit_to_mixtral(experts, build, tmp_path):
    merged_dir = build("traditional", experts["llama"], "llamatraditional")
    merged = load(merged_dir).eval()
    torch.manual_seed(7)
    for name, param in merged.named_parameters():
        if name.endswith("mlp.gate.weight"):
            param.data.normal_(0.0, 0.5)

    trained_dir = tmp_path / "trained"
    merged.save_pretrained(trained_dir)
    make_tokenizer().save_pretrained(trained_dir)

    exported_dir = tmp_path / "exported_mixtral"
    export_native(str(trained_dir), str(exported_dir))

    # load_model cleanly loads native exported checkpoint without remote code
    native_model, tokenizer = load_model(str(exported_dir), device="cpu")
    assert type(native_model).__name__ == "MixtralForCausalLM"
    assert detect_routing_adapter(native_model).name == "native_hf_moe"

    trace = trace_routing(native_model, tokenizer, TEXT)
    assert trace.method == "mixtral"
    assert trace.adapter == "native_hf_moe"
    assert trace.text == TEXT
    assert len(trace.experts) == 3
    assert len(trace.layers) == 4
    for weights in trace.layers.values():
        assert weights.shape == (len(trace.tokens), 3)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(len(trace.tokens)), atol=1e-5)


# =============================================================================
# 4. Autoregressive Generation Routing Trace (MixtureKit + Native HF Mixtral)
# =============================================================================


@pytest.mark.parametrize("use_cache", [True, False])
def test_trace_generation_mixturekit_traditional(experts, build, use_cache):
    path = build("traditional", experts["qwen3"], "qwen3traditional")
    model = load(path).eval()
    tokenizer = make_tokenizer()
    prompt = "the quick brown fox"

    before_hooks = _hook_count(model)
    gen_trace = trace_generation(
        model,
        tokenizer,
        prompt,
        max_new_tokens=5,
        do_sample=False,
        use_cache=use_cache,
    )

    assert isinstance(gen_trace, GenerationRoutingTrace)
    assert gen_trace.prompt == prompt
    assert isinstance(gen_trace.generated_text, str)
    assert gen_trace.adapter_name == "mixturekit_btx_traditional"
    assert gen_trace.prompt_token_count == 4
    assert 0 <= gen_trace.generated_token_count <= 5
    assert len(gen_trace.trace.tokens) == (
        gen_trace.prompt_token_count + gen_trace.generated_token_count
    )
    assert len(gen_trace.trace.layers) == 4
    for weights in gen_trace.trace.layers.values():
        assert weights.shape == (len(gen_trace.trace.tokens), 3)
        assert torch.allclose(
            weights.sum(dim=-1), torch.ones(len(gen_trace.trace.tokens)), atol=1e-5
        )
    assert _hook_count(model) == before_hooks

    payload = gen_trace.to_studio_json(title="Gen Demo", include_html=True)
    assert payload["prompt"] == prompt
    assert payload["prompt_token_count"] == gen_trace.prompt_token_count
    assert payload["generated_token_count"] == gen_trace.generated_token_count
    assert payload["adapter"] == "mixturekit_btx_traditional"
    assert "html" in payload["trace"]
    assert gen_trace.to_dict()["prompt"] == prompt


@pytest.mark.parametrize("use_cache", [True, False])
def test_trace_generation_native_hf_mixtral(use_cache):
    tokenizer = make_tokenizer()
    model = _make_tiny_mixtral(len(tokenizer), num_experts=4, top_k=2)
    prompt = "the quick brown fox"

    # Suppress immediate EOS so multiple decode steps are reliably exercised
    before_hooks = _hook_count(model)
    gen_trace = trace_generation(
        model,
        tokenizer,
        prompt,
        max_new_tokens=6,
        min_new_tokens=4,
        do_sample=False,
        use_cache=use_cache,
    )

    assert gen_trace.adapter_name == "native_hf_moe"
    assert gen_trace.trace.method == "mixtral"
    assert gen_trace.prompt_token_count == 4
    assert gen_trace.generated_token_count >= 3
    assert len(gen_trace.trace.tokens) == (
        gen_trace.prompt_token_count + gen_trace.generated_token_count
    )
    assert len(gen_trace.trace.layers) == 2
    for weights in gen_trace.trace.layers.values():
        assert weights.shape == (len(gen_trace.trace.tokens), 4)
        assert torch.allclose(
            weights.sum(dim=-1), torch.ones(len(gen_trace.trace.tokens)), atol=1e-5
        )
    assert _hook_count(model) == before_hooks

    # Single-token generation edge case (prefill only, final token not fed back)
    one_step = trace_generation(model, tokenizer, prompt, max_new_tokens=1, do_sample=False)
    assert one_step.prompt_token_count == 4
    assert one_step.generated_token_count == 0
    assert len(one_step.trace.tokens) == 4
    for weights in one_step.trace.layers.values():
        assert weights.shape == (4, 4)


# =============================================================================
# 5. Universal Hook-Based SteerMoE on Native HF Mixtral
# =============================================================================


def test_universal_steer_and_steered_generate_on_native_mixtral():
    tokenizer = make_tokenizer()
    model = _make_tiny_mixtral(len(tokenizer), num_experts=4, top_k=2)

    assert not hasattr(model, "set_expert_steering")
    before_hooks = _hook_count(model)
    base_trace = trace_routing(model, tokenizer, TEXT)

    # Boosting expert 0 shifts expert share strongly toward expert 0
    with expert_steering(model, steering={0: 12.0}):
        steered_trace = trace_routing(model, tokenizer, TEXT)
        assert steered_trace.expert_share()[0] > 0.9
        assert steered_trace.expert_share()[0] >= base_trace.expert_share()[0]

        # Nested context overrides outer steering, then restores outer on exit
        with expert_steering(model, steering={3: 12.0}, disabled_experts=[0]):
            inner_trace = trace_routing(model, tokenizer, TEXT)
            assert inner_trace.expert_share()[3] > 0.9
            assert inner_trace.expert_share()[0] == 0.0
            for weights in inner_trace.layers.values():
                assert (weights[:, 0] == 0.0).all()

        restored_outer = trace_routing(model, tokenizer, TEXT)
        assert restored_outer.expert_share()[0] > 0.9

    # Exiting removes all hooks and restores exact baseline routing
    assert _hook_count(model) == before_hooks
    after_trace = trace_routing(model, tokenizer, TEXT)
    for layer_name in base_trace.layers:
        assert torch.allclose(after_trace.layers[layer_name], base_trace.layers[layer_name], atol=1e-6)

    # steered_generate works end-to-end on native Mixtral
    result = steered_generate(
        model,
        tokenizer,
        "the quick brown fox",
        steering={2: 12.0},
        disabled_experts=[1],
        max_new_tokens=5,
        do_sample=False,
    )
    assert result["prompt"] == "the quick brown fox"
    assert isinstance(result["baseline_text"], str)
    assert isinstance(result["steered_text"], str)
    assert len(result["baseline_share"]) == 4
    assert len(result["steered_share"]) == 4
    assert result["steered_share"][2] > 0.9
    assert result["steered_share"][1] == 0.0
    assert _hook_count(model) == before_hooks

    # discover_behavioral_experts works seamlessly on native Mixtral
    disc = discover_behavioral_experts(
        model,
        tokenizer,
        positive_prompts=["the quick brown fox", "brown fox jumps over"],
        negative_prompts=["one two three four", "what is plus answer"],
        top_n=3,
    )
    assert len(disc["experts"]) == 4
    assert disc["num_layers"] == 2
    assert len(disc["top_positive_experts"]) == 3
    assert set(disc["suggested_steering"].keys()) == {0, 1, 2, 3}


# =============================================================================
# 6. RoutingTrace.to_studio_json() & from_studio_json() roundtrip
# =============================================================================


def test_routing_trace_studio_json_and_legacy_json_roundtrip():
    tokenizer = make_tokenizer()
    model = _make_tiny_mixtral(len(tokenizer), num_experts=4, top_k=2)
    trace = trace_routing(model, tokenizer, TEXT)

    # Studio JSON dict roundtrip (with HTML)
    studio_dict = trace.to_studio_json(title="Mixtral Studio", include_html=True)
    for key in (
        "method",
        "tokens",
        "experts",
        "layer_names",
        "layers",
        "mean_weights",
        "layer_load",
        "summary",
        "html",
        "adapter",
    ):
        assert key in studio_dict
    assert studio_dict["adapter"] == "native_hf_moe"
    assert len(studio_dict["layers"]) == len(trace.layers)

    restored_from_dict = RoutingTrace.from_studio_json(studio_dict)
    assert restored_from_dict.tokens == trace.tokens
    assert restored_from_dict.experts == trace.experts
    assert restored_from_dict.method == trace.method
    assert restored_from_dict.adapter == trace.adapter
    assert list(restored_from_dict.layers.keys()) == studio_dict["layer_names"]
    for name in studio_dict["layer_names"]:
        assert torch.allclose(restored_from_dict.layers[name], trace.layers[name], atol=1e-3)

    # Studio JSON string roundtrip
    restored_from_str = RoutingTrace.from_studio_json(json.dumps(studio_dict))
    assert restored_from_str.tokens == trace.tokens
    assert restored_from_str.experts == trace.experts

    # Legacy to_json() string & dict roundtrip
    legacy_str = trace.to_json()
    restored_legacy_str = RoutingTrace.from_studio_json(legacy_str)
    assert restored_legacy_str.tokens == trace.tokens
    assert restored_legacy_str.experts == trace.experts
    assert restored_legacy_str.method == trace.method
    assert set(restored_legacy_str.layers.keys()) == set(trace.layers.keys())
    assert torch.allclose(restored_legacy_str.mean_weights(), trace.mean_weights(), atol=1e-5)

    restored_legacy_dict = RoutingTrace.from_studio_json(json.loads(legacy_str))
    assert restored_legacy_dict.tokens == trace.tokens
    assert torch.allclose(restored_legacy_dict.mean_weights(), trace.mean_weights(), atol=1e-5)


# =============================================================================
# 7. FastAPI Studio: POST /api/trace-generation, /api/health adapters, lock_model
# =============================================================================


def test_studio_api_trace_generation_and_native_mixtral(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from MixtureKit.studio_api import create_app

    tokenizer = make_tokenizer()
    mixtral = _make_tiny_mixtral(len(tokenizer), num_experts=4, top_k=2)
    mixtral_dir = tmp_path / "native_mixtral"
    mixtral.save_pretrained(mixtral_dir)
    tokenizer.save_pretrained(mixtral_dir)

    app = create_app(
        default_model=str(mixtral_dir),
        device="cpu",
        lock_model=True,
    )

    try:
        with TestClient(app) as client:
            # Health exposes registered adapters
            health = client.get("/api/health").json()
            assert health["adapters"] == list_routing_adapters()
            assert "native_hf_moe" in health["adapters"]

            # /api/trace works on native Mixtral and reports adapter
            trace_resp = client.post(
                "/api/trace",
                json={"model_id": str(mixtral_dir), "text": TEXT},
            )
            assert trace_resp.status_code == 200
            trace_data = trace_resp.json()
            assert trace_data["method"] == "mixtral"
            assert trace_data["adapter"] == "native_hf_moe"
            assert len(trace_data["experts"]) == 4

            # /api/trace-generation baseline
            gen_resp = client.post(
                "/api/trace-generation",
                json={
                    "model_id": str(mixtral_dir),
                    "prompt": "the quick brown fox",
                    "max_new_tokens": 5,
                    "temperature": 0.0,
                },
            )
            assert gen_resp.status_code == 200
            gen_data: Dict[str, Any] = gen_resp.json()
            assert gen_data["prompt"] == "the quick brown fox"
            assert isinstance(gen_data["generated_text"], str)
            assert gen_data["prompt_token_count"] == 4
            assert gen_data["adapter"] == "native_hf_moe"
            nested_trace = gen_data["trace"]
            assert nested_trace["adapter"] == "native_hf_moe"
            assert len(nested_trace["tokens"]) == (
                gen_data["prompt_token_count"] + gen_data["generated_token_count"]
            )
            assert len(nested_trace["layers"]) == 2
            for layer_mat in nested_trace["layers"]:
                assert len(layer_mat) == len(nested_trace["tokens"])
                assert all(len(row) == 4 for row in layer_mat)

            # /api/trace-generation with SteerMoE steering + disabled_experts
            steered_gen = client.post(
                "/api/trace-generation",
                json={
                    "model_id": str(mixtral_dir),
                    "prompt": "the quick brown fox",
                    "max_new_tokens": 5,
                    "temperature": 0.0,
                    "steering": {"0": 12.0},
                    "disabled_experts": [3],
                },
            )
            assert steered_gen.status_code == 200
            steered_data = steered_gen.json()
            assert steered_data["trace"]["summary"]["expert_share"]["expert 0"] > 0.9
            assert steered_data["trace"]["summary"]["expert_share"]["expert 3"] == 0.0
            assert all(
                row[3] == 0.0
                for layer in steered_data["trace"]["layers"]
                for row in layer
            )

            # lock_model=True rejects unauthorized model_id with HTTP 403
            forbidden = client.post(
                "/api/trace-generation",
                json={
                    "model_id": "/some/other/model",
                    "prompt": "the quick brown fox",
                },
            )
            assert forbidden.status_code == 403
    finally:
        app.state.model_cache.clear()
