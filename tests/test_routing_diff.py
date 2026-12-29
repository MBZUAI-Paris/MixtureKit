"""Tests for RoutingTrace co-activation matrix, Before-vs-After routing diff, CLI --compare, and Streamlit AppTest."""

import csv
import io
import json
import os

import pytest
import torch

from MixtureKit.cli import main as cli
from MixtureKit.routing import RoutingTrace

TEXT = "the quick brown fox jumps over the lazy dog"


def _make_before_after_traces():
    """
    Handcrafted before/after traces on 4 tokens and 3 experts:
      - `before`: collapsed onto e0 for all 4 tokens; e2 is completely dead (<1% load).
      - `after`: balanced routing where tokens 1 and 2 flip to e1 and e2, recovering e2.
    """
    tokens = ["the", " quick", " brown", " fox"]
    experts = ["e0", "e1", "e2"]
    before = RoutingTrace(
        tokens=tokens,
        experts=experts,
        layers={
            "layer 0": torch.tensor(
                [
                    [0.95, 0.05, 0.0],
                    [0.90, 0.10, 0.0],
                    [0.95, 0.05, 0.0],
                    [0.90, 0.10, 0.0],
                ]
            ),
            "layer 1": torch.tensor(
                [
                    [0.95, 0.05, 0.0],
                    [0.90, 0.10, 0.0],
                    [0.95, 0.05, 0.0],
                    [0.90, 0.10, 0.0],
                ]
            ),
        },
        method="traditional",
    )
    after = RoutingTrace(
        tokens=tokens,
        experts=experts,
        layers={
            "layer 0": torch.tensor(
                [
                    [0.70, 0.30, 0.00],  # dominant: e0 (same)
                    [0.20, 0.80, 0.00],  # dominant: e1 (flipped)
                    [0.00, 0.25, 0.75],  # dominant: e2 (flipped)
                    [0.60, 0.00, 0.40],  # dominant: e0 (same)
                ]
            ),
            "layer 1": torch.tensor(
                [
                    [0.60, 0.40, 0.00],  # dominant: e0 (same)
                    [0.10, 0.90, 0.00],  # dominant: e1 (flipped)
                    [0.00, 0.20, 0.80],  # dominant: e2 (flipped)
                    [0.55, 0.00, 0.45],  # dominant: e0 (same)
                ]
            ),
        },
        method="traditional",
    )
    return before, after


def test_coactivation_matrix_exact_values_and_properties():
    """Verify exact co-activation fractions, symmetry, diagonal bounds, thresholds, and JSON export."""
    trace = RoutingTrace(
        tokens=["a", "b"],
        experts=["e0", "e1", "e2"],
        layers={
            # Active sets (> 0.0): (e0, e1), (e1, e2)
            "layer 0": torch.tensor([[0.7, 0.3, 0.0], [0.0, 0.6, 0.4]]),
            # Active sets (> 0.0): (e0, e1), (e0, e2)
            "layer 1": torch.tensor([[0.5, 0.5, 0.0], [0.8, 0.0, 0.2]]),
        },
        method="traditional",
    )

    mat = trace.coactivation_matrix()
    expected = [
        [0.75, 0.50, 0.25],
        [0.50, 0.75, 0.25],
        [0.25, 0.25, 0.50],
    ]
    assert len(mat) == 3 and all(len(row) == 3 for row in mat)
    for i in range(3):
        assert 0.0 <= mat[i][i] <= 1.0
        for j in range(3):
            assert mat[i][j] == mat[j][i]  # exact symmetry
            assert mat[i][j] <= min(mat[i][i], mat[j][j]) + 1e-12
            assert mat[i][j] == pytest.approx(expected[i][j], abs=1e-12)

    # Custom threshold=0.45: active sets become {e0}, {e1}, {e0, e1}, {e0}
    mat_hi = trace.coactivation_matrix(threshold=0.45)
    assert mat_hi == [
        [0.75, 0.25, 0.0],
        [0.25, 0.50, 0.0],
        [0.0, 0.0, 0.0],
    ]

    # Included in summary() and to_json()
    summary = trace.summary()
    assert summary["coactivation_matrix"] == expected
    payload = json.loads(trace.to_json())
    assert payload["coactivation_matrix"] == expected


def test_coactivation_matrix_edge_cases():
    """Empty experts, empty tokens, or empty layers return valid well-shaped zero matrices."""
    assert RoutingTrace(tokens=[], experts=[], layers={}).coactivation_matrix() == []
    assert RoutingTrace(tokens=[], experts=["e0", "e1"], layers={}).coactivation_matrix() == [
        [0.0, 0.0],
        [0.0, 0.0],
    ]
    empty_layer = RoutingTrace(
        tokens=[],
        experts=["e0", "e1"],
        layers={"layer 0": torch.zeros((0, 2))},
    )
    assert empty_layer.coactivation_matrix() == [[0.0, 0.0], [0.0, 0.0]]


def test_compare_metrics_and_error_handling():
    """Verify flip rate, flipped indices, entropy & CV deltas, dead expert recovery, and validation."""
    before, after = _make_before_after_traces()
    diff = before.compare(after)

    assert diff["num_tokens"] == 4
    assert diff["tokens"] == before.tokens
    assert diff["flipped_tokens"] == 2
    assert diff["flipped_indices"] == [1, 2]
    assert diff["flip_rate"] == pytest.approx(0.5, abs=1e-12)

    assert diff["entropy_after"] > diff["entropy_before"]
    assert diff["entropy_delta"] == pytest.approx(
        diff["entropy_after"] - diff["entropy_before"], abs=1e-12
    )
    assert diff["load_imbalance_cv_after"] < diff["load_imbalance_cv_before"]
    assert diff["load_imbalance_cv_delta"] == pytest.approx(
        diff["load_imbalance_cv_after"] - diff["load_imbalance_cv_before"], abs=1e-12
    )

    assert diff["dead_experts_before"] == ["e2"]
    assert diff["dead_experts_after"] == []
    assert diff["recovered_experts"] == ["e2"]
    assert diff["expert_share_before"] == {"e0": 1.0, "e1": 0.0, "e2": 0.0}
    assert diff["expert_share_after"] == {"e0": 0.5, "e1": 0.25, "e2": 0.25}

    # Comparing a trace to itself yields zero deltas and zero flips
    same = after.compare(after)
    assert same["flipped_tokens"] == 0
    assert same["flip_rate"] == 0.0
    assert same["flipped_indices"] == []
    assert same["entropy_delta"] == pytest.approx(0.0, abs=1e-12)
    assert same["load_imbalance_cv_delta"] == pytest.approx(0.0, abs=1e-12)
    assert same["recovered_experts"] == []

    # Reordered expert list still compares dominant experts by name
    reordered = RoutingTrace(
        tokens=after.tokens,
        experts=["e2", "e1", "e0"],
        layers={name: w.flip(dims=[-1]) for name, w in after.layers.items()},
        method="traditional",
    )
    assert after.compare(reordered)["flipped_tokens"] == 0

    # Validation errors on mismatched token count and non-RoutingTrace input
    shorter = RoutingTrace(
        tokens=["only", "two"],
        experts=["e0", "e1", "e2"],
        layers={"layer 0": torch.tensor([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]])},
    )
    with pytest.raises(ValueError, match="different token counts"):
        before.compare(shorter)
    with pytest.raises(TypeError, match="RoutingTrace"):
        before.compare({"not": "a trace"})  # type: ignore[arg-type]


def test_compare_html_content_and_xss_escaping():
    """Verify compare_html renders both labels & metrics and escapes all untrusted text/attributes."""
    before, after = _make_before_after_traces()
    card = before.compare_html(
        after,
        title_before="Uncalibrated Base",
        title_after="Calibrated MoE",
        title="Before vs After Check",
    )
    assert "Before vs After Check" in card
    assert "Uncalibrated Base" in card
    assert "Calibrated MoE" in card
    assert "Token Flip Rate" in card
    assert "50.0%" in card
    assert "2 / 4 tokens" in card
    assert "Dead Experts Recovered" in card
    assert "Per-expert mean load" in card
    assert "Flipped: e0 -&gt; e1" in card or "Flipped: e0 -&gt; e2" in card

    # Adversarial XSS payloads in titles, tokens, expert names, and method
    xss = "<script>alert('xss')</script>"
    attr_xss = "' onmouseover='alert(1)"
    t1 = RoutingTrace(
        tokens=[xss, attr_xss],
        experts=[f"exp<{xss}", "safe"],
        layers={"layer 0": torch.tensor([[0.9, 0.1], [0.8, 0.2]])},
        method=xss,
    )
    t2 = RoutingTrace(
        tokens=[xss, attr_xss],
        experts=[f"exp<{xss}", "safe"],
        layers={"layer 0": torch.tensor([[0.2, 0.8], [0.9, 0.1]])},
        method=attr_xss,
    )
    page = t1.compare_html(
        t2,
        title=f"Title {xss}",
        title_before=f"Before {attr_xss}",
        title_after=f"After {xss}",
    )
    assert "<script>" not in page
    assert "onmouseover='alert" not in page
    assert "&lt;script&gt;" in page
    assert "&#x27;" in page


def test_cli_visualize_compare_exports_html_json_and_csv(experts, build, tmp_path, capsys):
    """Test `mixturekit visualize MODEL_A --compare MODEL_B --text ... --html ... --json ... --csv ...`."""
    model_a = build(
        "traditional",
        experts["qwen3"],
        "qwen3cmp_a",
        router_init="random",
        router_seed=11,
    )
    model_b = build(
        "traditional",
        experts["qwen3"],
        "qwen3cmp_b",
        router_init="random",
        router_seed=99,
    )

    html_out = tmp_path / "diff" / "routing_diff.html"
    json_out = tmp_path / "diff" / "routing_diff.json"
    csv_out = tmp_path / "diff" / "routing_diff.csv"

    rc = cli(
        [
            "visualize",
            model_a,
            "--compare",
            model_b,
            "--text",
            TEXT,
            "--html",
            str(html_out),
            "--json",
            str(json_out),
            "--csv",
            str(csv_out),
            "--device",
            "cpu",
        ]
    )
    assert rc == 0

    stdout = capsys.readouterr().out
    assert "flip rate" in stdout.lower()
    assert "entropy" in stdout.lower()
    assert str(html_out) in stdout
    assert str(json_out) in stdout

    html_text = html_out.read_text(encoding="utf-8")
    assert html_text.lstrip().lower().startswith("<!doctype html>")
    assert "Token Flip Rate" in html_text
    assert model_a in html_text and model_b in html_text

    diff_data = json.loads(json_out.read_text(encoding="utf-8"))
    for key in (
        "num_tokens",
        "tokens",
        "flipped_tokens",
        "flip_rate",
        "flipped_indices",
        "entropy_before",
        "entropy_after",
        "entropy_delta",
        "load_imbalance_cv_before",
        "load_imbalance_cv_after",
        "load_imbalance_cv_delta",
        "dead_experts_before",
        "dead_experts_after",
        "recovered_experts",
    ):
        assert key in diff_data
    assert diff_data["num_tokens"] == len(TEXT.split())
    assert 0.0 <= diff_data["flip_rate"] <= 1.0

    rows = list(csv.reader(io.StringIO(csv_out.read_text(encoding="utf-8"))))
    assert len(rows) == diff_data["num_tokens"] + 1
    assert rows[0][0] == "token_index"


def test_streamlit_visualizer_compare_mode_and_coactivation(experts, build, monkeypatch):
    """Test `visualizer_app.py` with `MIXTUREKIT_COMPARE_MODEL` via Streamlit `AppTest`."""
    pytest.importorskip("streamlit")
    pytest.importorskip("pandas")
    from streamlit.testing.v1 import AppTest

    model_a = build(
        "traditional",
        experts["qwen3"],
        "qwen3cmp_a",
        router_init="random",
        router_seed=11,
    )
    model_b = build(
        "traditional",
        experts["qwen3"],
        "qwen3cmp_b",
        router_init="random",
        router_seed=99,
    )

    monkeypatch.setenv("MIXTUREKIT_MODEL", model_a)
    monkeypatch.setenv("MIXTUREKIT_COMPARE_MODEL", model_b)

    app_path = os.path.join(os.path.dirname(__file__), "..", "MixtureKit", "visualizer_app.py")
    at = AppTest.from_file(app_path, default_timeout=120).run()

    assert not at.exception, at.exception
    assert not at.error, at.error

    # Sidebar locks primary model in Space mode while keeping compare model populated & toggleable
    assert at.sidebar.text_input[0].disabled
    assert at.sidebar.text_input[1].value == model_b
    assert not at.sidebar.text_input[1].disabled

    # Co-activation matrix expander and Before-vs-After comparison section both rendered
    expander_labels = [exp.label for exp in at.expander]
    assert "Expert co-activation matrix" in expander_labels

    subheaders = [sh.value for sh in at.subheader]
    assert "Before vs. After comparison" in subheaders

    metric_labels = [m.label for m in at.metric]
    assert "Token flip rate" in metric_labels
    assert "Dead experts recovered" in metric_labels

    # Single-model Space mode (MIXTUREKIT_MODEL without MIXTUREKIT_COMPARE_MODEL) disables compare input
    monkeypatch.delenv("MIXTUREKIT_COMPARE_MODEL", raising=False)
    at_single = AppTest.from_file(app_path, default_timeout=120).run()
    assert not at_single.exception, at_single.exception
    assert not at_single.error, at_single.error
    assert at_single.sidebar.text_input[1].disabled
    assert "Before vs. After comparison" not in [sh.value for sh in at_single.subheader]
