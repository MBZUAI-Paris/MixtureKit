"""
Comprehensive CPU tests for MixtureKit Studio:
- FastAPI backend (`MixtureKit/studio_api.py`)
- Built React/TypeScript SPA serving (`MixtureKit/_studio_dist/`)
- SteerMoE steering, before/after comparison, corpus specialization, inspect, lock_model guard
- CLI wiring (`mixturekit studio --help`, `mixturekit visualize --help`)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
import torch

import MixtureKit
from MixtureKit.calibrate import calibrate_routers
from MixtureKit.cli import main as cli

TEXT = "the quick brown fox jumps over lazy dog"

CALIB_PROMPTS: Dict[str, List[str]] = {
    "expert_0": [
        "the quick brown fox",
        "brown fox jumps over lazy dog",
        "quick fox jumps over the dog",
    ],
    "expert_1": [
        "what is one plus two",
        "answer is three plus four",
        "one plus three answer four",
    ],
    "expert_2": [
        "hello world hello",
        "hello world quick hello",
        "world hello world",
    ],
}

CORPUS_PROMPTS: Dict[str, List[str]] = {
    "animals": [
        "the quick brown fox",
        "brown fox jumps over lazy dog",
    ],
    "math": [
        "what is one plus two",
        "answer is three plus four",
    ],
    "greeting": [
        "hello world hello",
    ],
}


def _import_studio():
    """Skip cleanly when FastAPI / httpx are not installed in the active environment."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    import MixtureKit.studio_api as studio_api

    return studio_api, TestClient


@pytest.fixture(scope="module")
def qwen3_traditional(build, experts) -> str:
    """Tiny Traditional Qwen3 MoE checkpoint with random routers (CPU-fast)."""
    return build(
        "traditional",
        experts["qwen3"],
        "studio_qwen3_traditional",
        router_init="random",
    )


@pytest.fixture(scope="module")
def qwen3_calibrated(qwen3_traditional, tmp_path_factory) -> str:
    """Ridge-calibrated copy of the tiny Traditional Qwen3 MoE checkpoint."""
    out_dir = tmp_path_factory.mktemp("studio_calibrated") / "qwen3_ridge"
    calibrate_routers(
        qwen3_traditional,
        CALIB_PROMPTS,
        method="ridge",
        output_dir=str(out_dir),
        device="cpu",
        dtype=torch.float32,
    )
    return str(out_dir)


@pytest.fixture(scope="module")
def studio_client(qwen3_traditional, qwen3_calibrated):
    """Shared TestClient for the default unlocked MixtureKit Studio app."""
    _, TestClient = _import_studio()
    app = MixtureKit.create_studio_app(
        default_model=qwen3_traditional,
        compare_model=qwen3_calibrated,
        device="cpu",
        lock_model=False,
        max_cached_models=2,
    )
    with TestClient(app) as client:
        yield client
    app.state.model_cache.clear()


# =============================================================================
# 1. Health & Lazy Top-Level Export
# =============================================================================


def test_health_endpoint(studio_client, qwen3_traditional, qwen3_calibrated):
    assert "create_studio_app" in MixtureKit.__all__
    assert callable(MixtureKit.create_studio_app)

    resp = studio_client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()

    assert data["status"] == "ok"
    assert isinstance(data["version"], str) and len(data["version"]) > 0
    assert data["default_model"] == qwen3_traditional
    assert data["compare_model"] == qwen3_calibrated
    assert data["device"] == "cpu"
    assert "cpu" in data["available_devices"]
    assert data["lock_model"] is False
    assert isinstance(data["demo_prompts"], list) and len(data["demo_prompts"]) == 3
    for prompt in data["demo_prompts"]:
        assert isinstance(prompt["label"], str) and prompt["label"].strip()
        assert isinstance(prompt["text"], str) and prompt["text"].strip()
    assert isinstance(data["loaded_models"], list)


# =============================================================================
# 2. Built React / TypeScript SPA Serving & /api/* 404 Isolation
# =============================================================================


def test_root_serves_built_spa_and_api_404(studio_client):
    dist_index = Path(MixtureKit.__file__).resolve().parent / "_studio_dist" / "index.html"
    assert dist_index.is_file(), f"Expected built Studio SPA at {dist_index}"

    resp = studio_client.get("/")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    body = resp.text
    assert "MixtureKit" in body
    assert '<div id="root">' in body

    # Bundled JS/CSS assets referenced by index.html are served under /assets (supports relative ./assets/)
    asset_paths = re.findall(r'(?:src|href)="(\.?/assets/[^"]+)"', body)
    assert asset_paths, "Expected at least one assets/* bundle reference in index.html"
    for asset_path in asset_paths:
        asset_resp = studio_client.get(asset_path.lstrip("."))
        assert asset_resp.status_code == 200
        assert len(asset_resp.content) > 0

    # Deep client-side SPA routes fall back to index.html
    spa_resp = studio_client.get("/compare/demo")
    assert spa_resp.status_code == 200
    assert '<div id="root">' in spa_resp.text

    # Unknown /api/* endpoints return 404 JSON rather than SPA index.html
    missing_api = studio_client.get("/api/does-not-exist")
    assert missing_api.status_code == 404
    assert "detail" in missing_api.json()


# =============================================================================
# 3. POST /api/trace (Baseline, SteerMoE Steering, Disabled Experts)
# =============================================================================


def test_trace_baseline_steering_and_disabled_experts(studio_client, qwen3_traditional):
    # 3a. Baseline trace
    base_resp = studio_client.post(
        "/api/trace",
        json={"model_id": qwen3_traditional, "text": TEXT, "device": "cpu"},
    )
    assert base_resp.status_code == 200
    base = base_resp.json()

    assert base["method"] == "traditional"
    tokens = base["tokens"]
    experts = base["experts"]
    layer_names = base["layer_names"]
    assert isinstance(tokens, list) and len(tokens) > 0
    assert experts == ["expert_0", "expert_1", "expert_2"]
    assert isinstance(layer_names, list) and len(layer_names) == 4

    L, T, E = len(layer_names), len(tokens), len(experts)
    assert len(base["layers"]) == L
    assert all(len(layer) == T and all(len(row) == E for row in layer) for layer in base["layers"])
    assert len(base["mean_weights"]) == T
    assert all(len(row) == E for row in base["mean_weights"])
    assert len(base["layer_load"]) == L
    assert all(len(row) == E for row in base["layer_load"])

    summary = base["summary"]
    assert summary["method"] == "traditional"
    assert summary["num_tokens"] == T
    assert summary["num_layers"] == L
    assert summary["experts"] == experts
    assert set(summary["expert_share"].keys()) == set(experts)
    assert set(summary["expert_load"].keys()) == set(experts)
    assert 0.0 <= summary["mean_entropy"] <= 1.0
    assert len(summary["layer_entropy"]) == L
    assert summary["load_imbalance_cv"] >= 0.0
    assert isinstance(summary["dead_experts"], list)
    assert len(summary["coactivation_matrix"]) == E
    assert all(len(row) == E for row in summary["coactivation_matrix"])

    assert isinstance(base["html"], str) and "<" in base["html"]

    # Model is now cached and listed in /api/health
    health = studio_client.get("/api/health").json()
    assert qwen3_traditional in health["loaded_models"]

    # 3b. Positive steering on expert 0 boosts its routing share cleanly
    steered_resp = studio_client.post(
        "/api/trace",
        json={
            "model_id": qwen3_traditional,
            "text": TEXT,
            "device": "cpu",
            "steering": {"0": 10.0},
        },
    )
    assert steered_resp.status_code == 200
    steered = steered_resp.json()
    assert steered["summary"]["expert_share"]["expert_0"] >= base["summary"]["expert_share"]["expert_0"]
    assert steered["summary"]["expert_share"]["expert_0"] > 0.9
    assert steered["summary"]["expert_load"]["expert_0"] > 0.95
    assert steered["summary"]["expert_load"]["expert_0"] > base["summary"]["expert_load"]["expert_0"]

    # 3c. Disabling expert 1 forces its share and every per-layer weight to 0.0
    disabled_resp = studio_client.post(
        "/api/trace",
        json={
            "model_id": qwen3_traditional,
            "text": TEXT,
            "device": "cpu",
            "disabled_experts": [1],
        },
    )
    assert disabled_resp.status_code == 200
    disabled = disabled_resp.json()
    assert disabled["summary"]["expert_share"]["expert_1"] == 0.0
    assert disabled["summary"]["expert_load"]["expert_1"] == 0.0
    assert all(
        row[1] == 0.0
        for layer in disabled["layers"]
        for row in layer
    )

    # 3d. Subsequent unsteered trace matches baseline exactly (no hook/bias leakage)
    after_resp = studio_client.post(
        "/api/trace",
        json={"model_id": qwen3_traditional, "text": TEXT, "device": "cpu"},
    )
    assert after_resp.status_code == 200
    after = after_resp.json()
    assert after["layers"] == base["layers"]
    assert after["summary"]["expert_share"] == base["summary"]["expert_share"]


# =============================================================================
# 4. POST /api/compare (Untrained vs Ridge-Calibrated)
# =============================================================================


def test_compare_untrained_vs_calibrated(studio_client, qwen3_traditional, qwen3_calibrated):
    resp = studio_client.post(
        "/api/compare",
        json={
            "model_a": qwen3_traditional,
            "model_b": qwen3_calibrated,
            "text": TEXT,
            "device": "cpu",
        },
    )
    assert resp.status_code == 200
    data = resp.json()

    trace_a = data["trace_a"]
    trace_b = data["trace_b"]
    diff = data["diff"]

    assert trace_a["tokens"] == trace_b["tokens"]
    assert trace_a["experts"] == trace_b["experts"] == ["expert_0", "expert_1", "expert_2"]
    assert len(trace_a["layers"]) == len(trace_b["layers"]) == 4

    assert diff["num_tokens"] == len(trace_a["tokens"])
    assert diff["tokens"] == trace_a["tokens"]
    assert 0.0 <= diff["flip_rate"] <= 1.0
    assert diff["flipped_tokens"] == len(diff["flipped_indices"])
    assert diff["entropy_delta"] == pytest.approx(
        diff["entropy_after"] - diff["entropy_before"], abs=1e-6
    )
    assert diff["load_imbalance_cv_delta"] == pytest.approx(
        diff["load_imbalance_cv_after"] - diff["load_imbalance_cv_before"], abs=1e-6
    )
    assert isinstance(diff["dead_experts_before"], list)
    assert isinstance(diff["dead_experts_after"], list)
    assert isinstance(diff["recovered_experts"], list)
    assert set(diff["expert_share_before"].keys()) == set(trace_a["experts"])
    assert set(diff["expert_share_after"].keys()) == set(trace_b["experts"])

    assert isinstance(data["compare_html"], str) and "<" in data["compare_html"]


# =============================================================================
# 5. POST /api/corpus (Multi-Domain Specialization Analysis)
# =============================================================================


def test_corpus_endpoint(studio_client, qwen3_calibrated):
    resp = studio_client.post(
        "/api/corpus",
        json={
            "model_id": qwen3_calibrated,
            "prompts_by_domain": CORPUS_PROMPTS,
            "device": "cpu",
        },
    )
    assert resp.status_code == 200
    data = resp.json()

    summary = data["summary"]
    assert summary["method"] == "traditional"
    assert summary["num_prompts"] == 5
    assert summary["total_tokens"] > 0
    assert summary["experts"] == ["expert_0", "expert_1", "expert_2"]
    assert 0.0 <= summary["mean_entropy"] <= 1.0
    assert 0.0 <= summary["domain_purity"] <= 1.0
    assert isinstance(summary["dead_experts"], list)
    assert len(summary["coactivation_matrix"]) == 3
    assert len(summary["per_prompt"]) == 5

    spec = summary["specialization_matrix"]
    assert set(spec.keys()) == {"animals", "math", "greeting"}
    for domain_row in spec.values():
        assert set(domain_row.keys()) == {"expert_0", "expert_1", "expert_2"}
        assert sum(domain_row.values()) == pytest.approx(1.0, abs=1e-3)

    report_html = data["report_html"]
    assert isinstance(report_html, str)
    assert "<!doctype html>" in report_html.lower()


# =============================================================================
# 6. POST /api/steer/generate & POST /api/steer/discover
# =============================================================================


def test_steer_generate_and_discover(studio_client, qwen3_traditional, qwen3_calibrated):
    # 6a. Steered generation
    gen_resp = studio_client.post(
        "/api/steer/generate",
        json={
            "model_id": qwen3_traditional,
            "prompt": "the quick brown fox",
            "steering": {"0": 8.0},
            "disabled_experts": [2],
            "max_new_tokens": 6,
            "device": "cpu",
        },
    )
    assert gen_resp.status_code == 200
    gen = gen_resp.json()

    assert gen["prompt"] == "the quick brown fox"
    assert isinstance(gen["baseline_text"], str) and len(gen["baseline_text"]) > 0
    assert isinstance(gen["steered_text"], str) and len(gen["steered_text"]) > 0
    assert len(gen["baseline_share"]) == 3
    assert len(gen["steered_share"]) == 3
    assert gen["steered_share"][0] > 0.9
    assert gen["steered_share"][2] == 0.0
    assert "flip_rate" in gen["routing_diff"]
    assert "entropy_delta" in gen["routing_diff"]
    assert "load_imbalance_cv_delta" in gen["routing_diff"]

    # 6b. Behavioral expert discovery
    disc_resp = studio_client.post(
        "/api/steer/discover",
        json={
            "model_id": qwen3_calibrated,
            "positive_prompts": ["the quick brown fox", "brown fox jumps over lazy dog"],
            "negative_prompts": ["what is one plus two", "answer is three plus four"],
            "top_n": 3,
            "device": "cpu",
        },
    )
    assert disc_resp.status_code == 200
    disc = disc_resp.json()

    assert disc["experts"] == ["expert_0", "expert_1", "expert_2"]
    assert disc["num_layers"] == 4
    assert disc["num_positive"] == 2
    assert disc["num_negative"] == 2
    assert 1 <= len(disc["top_positive_experts"]) <= 3
    assert 1 <= len(disc["top_negative_experts"]) <= 3
    for record in disc["top_positive_experts"] + disc["top_negative_experts"]:
        for key in (
            "layer",
            "layer_index",
            "expert_index",
            "expert",
            "positive_mean",
            "negative_mean",
            "delta",
            "z_score",
        ):
            assert key in record
    assert set(disc["global_disparity"].keys()) == {"expert_0", "expert_1", "expert_2"}
    assert set(disc["suggested_steering"].keys()) == {"0", "1", "2"}
    assert all(isinstance(v, (int, float)) for v in disc["suggested_steering"].values())


# =============================================================================
# 7. GET /api/inspect (Metadata Without Loading Weights)
# =============================================================================


def test_inspect_endpoint_without_loading_weights(qwen3_traditional):
    studio_api, TestClient = _import_studio()
    app = studio_api.create_app(default_model=qwen3_traditional, device="cpu", lock_model=False)

    with TestClient(app) as client:
        resp = client.get("/api/inspect", params={"model_id": qwen3_traditional})
        assert resp.status_code == 200
        info = resp.json()

        assert info["is_mixturekit"] is True
        assert info["moe_method"] == "traditional"
        assert info["num_experts"] == 3
        assert info["num_experts_per_tok"] == 2
        assert info["total_parameters"] > 0
        assert info["active_parameters"] > 0
        assert info["shard_count"] >= 1

        # Inspecting metadata must NOT load model weights into the LRU cache
        assert len(app.state.model_cache) == 0
        assert client.get("/api/health").json()["loaded_models"] == []


# =============================================================================
# 8. Security Test: lock_model=True
# =============================================================================


def test_lock_model_security_guard(qwen3_traditional, qwen3_calibrated):
    studio_api, TestClient = _import_studio()
    app = studio_api.create_app(
        default_model=qwen3_traditional,
        compare_model=None,
        device="cpu",
        lock_model=True,
    )

    try:
        with TestClient(app) as client:
            health = client.get("/api/health").json()
            assert health["lock_model"] is True
            assert health["default_model"] == qwen3_traditional

            # Default model is allowed (and requested device is pinned to cpu)
            ok_trace = client.post(
                "/api/trace",
                json={"model_id": qwen3_traditional, "text": TEXT, "device": "cuda"},
            )
            assert ok_trace.status_code == 200

            ok_inspect = client.get("/api/inspect", params={"model_id": qwen3_traditional})
            assert ok_inspect.status_code == 200

            # Any other model_id is rejected with HTTP 403 across all endpoints
            assert (
                client.post(
                    "/api/trace",
                    json={"model_id": qwen3_calibrated, "text": TEXT},
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/compare",
                    json={
                        "model_a": qwen3_traditional,
                        "model_b": qwen3_calibrated,
                        "text": TEXT,
                    },
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/corpus",
                    json={
                        "model_id": qwen3_calibrated,
                        "prompts_by_domain": CORPUS_PROMPTS,
                    },
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/steer/generate",
                    json={"model_id": qwen3_calibrated, "prompt": TEXT},
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/steer/discover",
                    json={
                        "model_id": qwen3_calibrated,
                        "positive_prompts": ["the quick brown fox"],
                        "negative_prompts": ["one two three four"],
                    },
                ).status_code
                == 403
            )
            assert (
                client.get("/api/inspect", params={"model_id": qwen3_calibrated}).status_code
                == 403
            )
    finally:
        app.state.model_cache.clear()


# =============================================================================
# 9. Error Handling (Empty/Whitespace Text, Missing Model, Invalid Steering)
# =============================================================================


def test_error_handling_empty_text_missing_model_and_invalid_steering(
    studio_client, qwen3_traditional
):
    # Whitespace-only text has no tokens -> HTTP 400 from trace_routing / steered_generate
    ws_trace = studio_client.post(
        "/api/trace",
        json={"model_id": qwen3_traditional, "text": "   ", "device": "cpu"},
    )
    assert ws_trace.status_code == 400

    ws_gen = studio_client.post(
        "/api/steer/generate",
        json={"model_id": qwen3_traditional, "prompt": "   ", "device": "cpu"},
    )
    assert ws_gen.status_code == 400

    # Empty string text rejected by Pydantic min_length=1 (422) or 400
    empty_trace = studio_client.post(
        "/api/trace",
        json={"model_id": qwen3_traditional, "text": "", "device": "cpu"},
    )
    assert empty_trace.status_code in (400, 422)

    # Empty corpus mapping -> HTTP 400
    empty_corpus = studio_client.post(
        "/api/corpus",
        json={"model_id": qwen3_traditional, "prompts_by_domain": {}, "device": "cpu"},
    )
    assert empty_corpus.status_code == 400

    # Missing model path -> HTTP 400/404
    missing_model = "/nonexistent/mixturekit/studio/model_dir"
    missing_trace = studio_client.post(
        "/api/trace",
        json={"model_id": missing_model, "text": TEXT, "device": "cpu"},
    )
    assert missing_trace.status_code in (400, 404)

    missing_inspect = studio_client.get("/api/inspect", params={"model_id": missing_model})
    assert missing_inspect.status_code in (400, 404)

    # Out-of-range steering index & disabling every expert -> HTTP 400
    bad_steer = studio_client.post(
        "/api/trace",
        json={
            "model_id": qwen3_traditional,
            "text": TEXT,
            "device": "cpu",
            "steering": {"99": 5.0},
        },
    )
    assert bad_steer.status_code == 400

    all_disabled = studio_client.post(
        "/api/trace",
        json={
            "model_id": qwen3_traditional,
            "text": TEXT,
            "device": "cpu",
            "disabled_experts": [0, 1, 2],
        },
    )
    assert all_disabled.status_code == 400


# =============================================================================
# 10. Bounded LRU _ModelCache Unit Test
# =============================================================================


def test_model_cache_lru_eviction():
    studio_api, _ = _import_studio()
    loads: List[Tuple[str, str]] = []

    def fake_loader(model_id: str, device: str):
        loads.append((model_id, device))
        return (f"model:{model_id}", f"tok:{model_id}")

    cache = studio_api._ModelCache(max_entries=2, loader=fake_loader)
    cache.get_or_load("m1", "cpu")
    cache.get_or_load("m2", "cpu")
    # Re-access m1 so m2 becomes least-recently used
    cache.get_or_load("m1", "cpu")
    assert loads == [("m1", "cpu"), ("m2", "cpu")]

    # Loading m3 evicts m2 and keeps m1 + m3
    cache.get_or_load("m3", "cpu")
    assert len(cache) == 2
    assert cache.loaded_models() == ["m1", "m3"]

    cache.clear()
    assert len(cache) == 0
    assert cache.loaded_models() == []


# =============================================================================
# 11. CLI Wiring (`mixturekit studio --help` and `mixturekit visualize --help`)
# =============================================================================


def test_cli_studio_and_visualize_help(capsys):
    with pytest.raises(SystemExit) as studio_exc:
        cli(["studio", "--help"])
    assert studio_exc.value.code == 0
    studio_help = capsys.readouterr().out
    for flag in ("--compare", "--device", "--host", "--port", "--lock-model"):
        assert flag in studio_help

    with pytest.raises(SystemExit) as vis_exc:
        cli(["visualize", "--help"])
    assert vis_exc.value.code == 0
    vis_help = capsys.readouterr().out
    assert "--backend" in vis_help
    for choice in ("auto", "studio", "streamlit"):
        assert choice in vis_help
