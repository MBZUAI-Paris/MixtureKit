"""Tests for RoutingCorpus, trace_corpus, --prompts-file CLI, OLMoE export, and --verify-logits."""

from __future__ import annotations

import csv
import io
import json
import os
import warnings
from pathlib import Path

import pytest
import torch
import transformers
import yaml
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config

from MixtureKit import RoutingCorpus, build_moe, generate_serving_bundle, trace_corpus
from MixtureKit.calibrate import calibrate_routers
from MixtureKit.cli import main as cli
from MixtureKit.export import export_native, native_config
from MixtureKit.inspect import inspect_checkpoint
from MixtureKit.routing import RoutingTrace
from conftest import PROMPT, load, make_tokenizer, moe_config

CALIBRATION_PROMPTS = {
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

CORPUS_PROMPTS = {
    "domain_a": [
        "the quick brown fox jumps over lazy dog",
        "quick brown fox jumps over the dog",
    ],
    "domain_b": [
        "what is one plus two answer three",
        "one plus three answer is four",
    ],
}


def _has_olmoe() -> bool:
    has_cfg = bool(
        getattr(transformers, "OlmoeConfig", None)
        or getattr(transformers, "OLMoEConfig", None)
    )
    has_model = bool(
        getattr(transformers, "OlmoeForCausalLM", None)
        or getattr(transformers, "OLMoEForCausalLM", None)
    )
    return has_cfg and has_model


def _trained_traditional_dir(
    experts,
    tmp_path: Path,
    family: str,
    name: str,
    *,
    num_experts_per_tok: int = 2,
    **extra,
) -> str:
    """Build a traditional MoE with deterministic non-zero router weights saved on disk."""
    merged_dir = tmp_path / f"{name}_merged"
    build_moe(
        moe_config(
            "traditional",
            name,
            experts[family],
            num_experts_per_tok=num_experts_per_tok,
            **extra,
        ),
        torch_dtype=torch.float32,
        output_dir=str(merged_dir),
    )
    model = load(str(merged_dir)).eval()
    torch.manual_seed(17)
    for param_name, param in model.named_parameters():
        if param_name.endswith("mlp.gate.weight") or param_name.endswith(
            "mlp.shared_expert_gate.weight"
        ):
            param.data.normal_(0.0, 0.25)
    trained_dir = tmp_path / f"{name}_trained"
    model.save_pretrained(trained_dir)
    AutoTokenizer.from_pretrained(str(merged_dir)).save_pretrained(trained_dir)
    return str(trained_dir)


@pytest.fixture(scope="module")
def calibrated_qwen3_moe(experts, tmp_path_factory) -> str:
    """A calibrated Traditional Qwen3 MoE built once for corpus & CLI tests."""
    root = tmp_path_factory.mktemp("calibrated_qwen3_corpus")
    merged_dir = root / "merged"
    build_moe(
        moe_config("traditional", "qwen3_corpus_moe", experts["qwen3"]),
        torch_dtype=torch.float32,
        output_dir=str(merged_dir),
    )
    calibrated_dir = root / "calibrated"
    calibrate_routers(
        str(merged_dir),
        data=CALIBRATION_PROMPTS,
        method="ridge",
        output_dir=str(calibrated_dir),
        device="cpu",
    )
    return str(calibrated_dir)


@pytest.fixture(scope="module")
def single_head_qwen3_experts(tmp_path_factory) -> list[str]:
    """Tiny 1-head Qwen3 experts where per-head QK-norm == OLMoE full-projection QK-norm."""
    root = tmp_path_factory.mktemp("qwen3_1head")
    tokenizer = make_tokenizer()
    cfg = Qwen3Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
    )
    paths: list[str] = []
    for idx in range(3):
        torch.manual_seed(8100 + idx)
        ep = root / f"qwen3_1h_{idx}"
        AutoModelForCausalLM.from_config(cfg).save_pretrained(ep)
        tokenizer.save_pretrained(ep)
        paths.append(str(ep))
    return paths


# ---------------------------------------------------------------------------
# 1. RoutingCorpus, trace_corpus, and `mixturekit visualize --prompts-file`
# ---------------------------------------------------------------------------


def test_top_level_lazy_exports():
    import MixtureKit
    from MixtureKit import routing

    assert "RoutingCorpus" in MixtureKit.__all__
    assert "trace_corpus" in MixtureKit.__all__
    assert RoutingCorpus is routing.RoutingCorpus
    assert trace_corpus is routing.trace_corpus


def test_routing_corpus_domain_dict_analytics_and_exports(calibrated_qwen3_moe):
    model = load(calibrated_qwen3_moe).eval()
    tokenizer = AutoTokenizer.from_pretrained(calibrated_qwen3_moe)

    corpus = trace_corpus(model, tokenizer, CORPUS_PROMPTS)

    assert isinstance(corpus, RoutingCorpus)
    assert corpus.method == "traditional"
    assert corpus.experts == ["expert_0", "expert_1", "expert_2"]
    assert len(corpus.traces) == 4
    assert corpus.labels == ["domain_a", "domain_a", "domain_b", "domain_b"]
    assert corpus.prompts == CORPUS_PROMPTS["domain_a"] + CORPUS_PROMPTS["domain_b"]

    # specialization_matrix()
    spec = corpus.specialization_matrix()
    assert list(spec.keys()) == ["domain_a", "domain_b"]
    for domain, row in spec.items():
        assert list(row.keys()) == corpus.experts
        assert all(0.0 <= val <= 1.0 for val in row.values())
        assert sum(row.values()) == pytest.approx(1.0, abs=1e-5)

    # domain_purity(), mean_entropy(), expert_share(), dead_experts()
    purity = corpus.domain_purity()
    assert isinstance(purity, float)
    assert 0.0 <= purity <= 1.0

    entropy = corpus.mean_entropy()
    assert isinstance(entropy, float)
    assert 0.0 <= entropy <= 1.0

    shares = corpus.expert_share()
    assert list(shares.keys()) == corpus.experts
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-5)

    dead = corpus.dead_experts()
    assert isinstance(dead, list)
    assert all(name in corpus.experts for name in dead)
    assert corpus.dead_experts(threshold=0.0) == []
    assert corpus.dead_experts(threshold=1.1) == corpus.experts

    # coactivation_matrix()
    coact = corpus.coactivation_matrix()
    assert len(coact) == 3 and all(len(row) == 3 for row in coact)
    for i in range(3):
        for j in range(3):
            assert 0.0 <= coact[i][j] <= 1.0
            assert coact[i][j] == pytest.approx(coact[j][i], abs=1e-6)
            assert coact[i][i] >= coact[i][j] - 1e-6

    # summary()
    summary = corpus.summary()
    expected_keys = {
        "method",
        "num_prompts",
        "total_tokens",
        "experts",
        "expert_share",
        "mean_entropy",
        "domain_purity",
        "dead_experts",
        "specialization_matrix",
        "coactivation_matrix",
        "per_prompt",
    }
    assert expected_keys <= set(summary.keys())
    assert summary["method"] == "traditional"
    assert summary["num_prompts"] == 4
    assert summary["total_tokens"] == sum(len(t.tokens) for t in corpus.traces)
    assert summary["total_tokens"] > 0
    assert len(summary["per_prompt"]) == 4
    assert [row["label"] for row in summary["per_prompt"]] == corpus.labels

    # to_json()
    parsed_json = json.loads(corpus.to_json())
    assert parsed_json == summary

    # to_csv()
    rows = list(csv.reader(io.StringIO(corpus.to_csv())))
    assert rows[0] == [
        "row_type",
        "index",
        "domain",
        "prompt",
        "num_tokens",
        "mean_entropy",
        "dominant_expert",
        *corpus.experts,
    ]
    prompt_rows = [r for r in rows[1:] if r[0] == "prompt"]
    domain_rows = [r for r in rows[1:] if r[0] == "domain_summary"]
    assert len(prompt_rows) == 4
    assert [r[2] for r in domain_rows] == ["domain_a", "domain_b"]

    # to_report_html() & _repr_html_()
    report_html = corpus.to_report_html(title="Qwen3 Corpus Report")
    assert report_html.startswith("<!doctype html>")
    assert "<html" in report_html and "</html>" in report_html
    assert "Qwen3 Corpus Report" in report_html
    assert "Domain &times; Expert Specialization Heatmap" in report_html
    assert "domain_a" in report_html and "domain_b" in report_html
    assert "data-filter='all'" in report_html
    for idx in range(4):
        assert f"data-tab-idx='{idx}'" in report_html
        assert f"data-panel-idx='{idx}'" in report_html
    assert corpus._repr_html_().startswith("<!doctype html>")


def test_routing_corpus_exact_synthetic_metrics_and_xss_escaping():
    # Uniform routing across 3 experts -> domain_purity == 0.0, mean_entropy == 1.0
    t_uniform = RoutingTrace(
        tokens=["a", "b"],
        experts=["e0", "e1", "e2"],
        layers={"layer 0": torch.full((2, 3), 1.0 / 3.0)},
        method="traditional",
    )
    uniform_corpus = RoutingCorpus(
        traces=[t_uniform, t_uniform],
        labels=["d1", "d2"],
        prompts=["a b", "a b"],
        experts=["e0", "e1", "e2"],
        method="traditional",
    )
    assert uniform_corpus.domain_purity() == pytest.approx(0.0, abs=1e-6)
    assert uniform_corpus.mean_entropy() == pytest.approx(1.0, abs=1e-6)
    assert uniform_corpus.dead_experts() == []

    # Pure specialization: domain_0 -> e0 only, domain_1 -> e1 only, e2 dead
    t_e0 = RoutingTrace(
        tokens=["<script>alert('tok')</script>"],
        experts=["<b>e0</b>", "e1", "e2"],
        layers={"layer 0": torch.tensor([[1.0, 0.0, 0.0]])},
        method="traditional",
    )
    t_e1 = RoutingTrace(
        tokens=["<img src=x onerror=alert(1)>"],
        experts=["<b>e0</b>", "e1", "e2"],
        layers={"layer 0": torch.tensor([[0.0, 1.0, 0.0]])},
        method="traditional",
    )
    xss_domain = "<script>alert('domain')</script>"
    xss_prompt = "<img src=x onerror=alert('prompt')>"
    xss_title = "<svg onload=alert('title')>"
    specialized = RoutingCorpus(
        traces=[t_e0, t_e1],
        labels=[xss_domain, "safe_domain"],
        prompts=[xss_prompt, "hello"],
        experts=["<b>e0</b>", "e1", "e2"],
        method="traditional",
    )
    assert specialized.domain_purity() == pytest.approx(1.0, abs=1e-6)
    assert specialized.mean_entropy() == pytest.approx(0.0, abs=1e-6)
    assert specialized.dead_experts() == ["e2"]
    assert specialized.coactivation_matrix() == [
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.0],
    ]

    page = specialized.to_report_html(title=xss_title)
    # Exactly one <script> tag (the static internal tab/filter script); zero injected tags
    assert page.count("<script>") == 1
    assert xss_domain not in page
    assert xss_prompt not in page
    assert xss_title not in page
    assert "<b>e0</b>" not in page
    assert "&lt;script&gt;alert(&#x27;domain&#x27;)&lt;/script&gt;" in page
    assert "&lt;img src=x onerror=alert(&#x27;prompt&#x27;)&gt;" in page
    assert "&lt;svg onload=alert(&#x27;title&#x27;)&gt;" in page
    assert "&lt;b&gt;e0&lt;/b&gt;" in page


def test_trace_corpus_sequence_labels_train_mode_and_validation(calibrated_qwen3_moe):
    model = load(calibrated_qwen3_moe).train()
    tokenizer = AutoTokenizer.from_pretrained(calibrated_qwen3_moe)
    assert model.training is True

    # Sequence with default labels + max_length
    corpus_default = trace_corpus(
        model,
        tokenizer,
        ["the quick brown fox jumps", "what is one plus two"],
        max_length=3,
    )
    assert model.training is True
    assert corpus_default.labels == ["default", "default"]
    assert all(len(t.tokens) <= 3 for t in corpus_default.traces)

    # Sequence with explicit labels
    corpus_labeled = trace_corpus(
        model,
        tokenizer,
        ["the quick brown fox", "what is one plus two"],
        labels=["animals", "math"],
    )
    assert corpus_labeled.labels == ["animals", "math"]
    assert list(corpus_labeled.specialization_matrix()) == ["animals", "math"]

    # Validation errors & train-mode restoration
    with pytest.raises(ValueError, match="labels cannot be passed"):
        trace_corpus(model, tokenizer, CORPUS_PROMPTS, labels=["a", "b"])
    with pytest.raises(ValueError, match="labels length"):
        trace_corpus(model, tokenizer, ["the quick fox", "one plus two"], labels=["only_one"])
    with pytest.raises(ValueError, match="at least one prompt"):
        trace_corpus(model, tokenizer, [])
    with pytest.raises(TypeError, match="must be a string"):
        trace_corpus(model, tokenizer, [123])  # type: ignore[list-item]
    assert model.training is True


def test_cli_visualize_prompts_file_yaml_html_json_csv(
    calibrated_qwen3_moe, tmp_path, monkeypatch, capsys
):
    prompts_yaml = tmp_path / "corpus.yaml"
    prompts_yaml.write_text(yaml.safe_dump(CORPUS_PROMPTS), encoding="utf-8")

    html_out = tmp_path / "report.html"
    json_out = tmp_path / "report.json"
    csv_out = tmp_path / "report.csv"

    capsys.readouterr()
    rc = cli(
        [
            "visualize",
            calibrated_qwen3_moe,
            "--prompts-file",
            str(prompts_yaml),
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
    captured = capsys.readouterr()
    # With --json provided, incidental summary output is redirected to stderr
    assert "Domain purity" in captured.err
    assert "Mean entropy" in captured.err

    assert html_out.is_file()
    html_text = html_out.read_text(encoding="utf-8")
    assert html_text.startswith("<!doctype html>")
    assert "domain_a" in html_text and "domain_b" in html_text
    assert "data-tab-idx='0'" in html_text and "data-tab-idx='3'" in html_text

    assert json_out.is_file()
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["num_prompts"] == 4
    assert list(payload["specialization_matrix"].keys()) == ["domain_a", "domain_b"]
    assert 0.0 <= payload["domain_purity"] <= 1.0
    assert 0.0 <= payload["mean_entropy"] <= 1.0
    assert isinstance(payload["dead_experts"], list)

    assert csv_out.is_file()
    csv_rows = list(csv.reader(io.StringIO(csv_out.read_text(encoding="utf-8"))))
    assert csv_rows[0][:4] == ["row_type", "index", "domain", "prompt"]
    assert sum(1 for r in csv_rows[1:] if r[0] == "prompt") == 4
    assert sum(1 for r in csv_rows[1:] if r[0] == "domain_summary") == 2

    # `--json -` emits pure machine-readable JSON on stdout with no noise
    capsys.readouterr()
    rc_stdout = cli(
        [
            "visualize",
            calibrated_qwen3_moe,
            "--prompts-file",
            str(prompts_yaml),
            "--json",
            "-",
            "--device",
            "cpu",
        ]
    )
    assert rc_stdout == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["num_prompts"] == 4
    assert list(stdout_payload["specialization_matrix"].keys()) == ["domain_a", "domain_b"]

    # Default HTML filename (routing_report.html) when only --prompts-file is given
    default_dir = tmp_path / "default_html_cwd"
    default_dir.mkdir()
    monkeypatch.chdir(default_dir)
    rc_default = cli(
        [
            "visualize",
            calibrated_qwen3_moe,
            "--prompts-file",
            str(prompts_yaml),
            "--device",
            "cpu",
        ]
    )
    assert rc_default == 0
    assert (default_dir / "routing_report.html").is_file()


# ---------------------------------------------------------------------------
# 2. OLMoE Native Export, --verify-logits, Explicit --target, and Serving
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("top_k", [1, 2])
def test_olmoe_export_llama_top_k_1_and_2_portable_and_fused(experts, tmp_path, top_k):
    if not _has_olmoe():
        pytest.skip("OlmoeConfig / OlmoeForCausalLM not available in installed transformers")

    trained_dir = _trained_traditional_dir(
        experts,
        tmp_path,
        "llama",
        f"llama_olmoe_k{top_k}",
        num_experts_per_tok=top_k,
    )
    merged = load(trained_dir).eval()

    # 1. Portable export with verify=True
    out_dir = tmp_path / f"olmoe_llama_k{top_k}"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        export_native(trained_dir, str(out_dir), target="olmoe", verify=True)
    assert any("q_norm/k_norm" in str(w.message) for w in caught)

    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["architectures"] == ["OlmoeForCausalLM"]
    assert "auto_map" not in cfg
    assert not list(out_dir.glob("*.py"))
    assert cfg["num_experts"] == 3
    assert cfg["num_experts_per_tok"] == top_k
    assert cfg["norm_topk_prob"] is (top_k > 1)

    # Loads cleanly without trust_remote_code
    native = AutoModelForCausalLM.from_pretrained(
        str(out_dir), trust_remote_code=False, torch_dtype=torch.float32
    ).eval()
    assert type(native).__name__ in ("OlmoeForCausalLM", "OLMoEForCausalLM")

    # Synthesized unit q_norm / k_norm weights and exact MoE MLP parity (both top_k=1 and top_k=2)
    with safe_open(str(out_dir / "model.safetensors"), framework="pt") as handle:
        q_norm = handle.get_tensor("model.layers.0.self_attn.q_norm.weight")
        k_norm = handle.get_tensor("model.layers.0.self_attn.k_norm.weight")
        assert q_norm.shape == (32,) and torch.equal(q_norm, torch.ones(32))
        assert k_norm.shape == (16,) and torch.equal(k_norm, torch.ones(16))

    torch.manual_seed(99)
    hidden = torch.randn(1, 6, 32, dtype=torch.float32)
    with torch.no_grad():
        native_logits = native(input_ids=PROMPT).logits
        assert native_logits.shape == (1, PROMPT.shape[1], cfg["vocab_size"])
        assert torch.isfinite(native_logits).all()

        # MoE router + expert MLP math matches MixtureKit bit-for-bit (< 1e-5) for top_k=1 and top_k=2
        for layer_idx in range(cfg["num_hidden_layers"]):
            mk_out = merged.model.layers[layer_idx].mlp(hidden)
            ol_res = native.model.layers[layer_idx].mlp(hidden)
            ol_out = ol_res[0] if isinstance(ol_res, tuple) else ol_res
            assert (ol_out - mk_out).abs().max().item() < 1e-5

    # 2. Fused 3D export (`fused_experts=True`) with verify=True
    fused_dir = tmp_path / f"olmoe_llama_k{top_k}_fused"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        export_native(
            trained_dir,
            str(fused_dir),
            target="olmoe",
            verify=True,
            fused_experts=True,
        )
    with safe_open(str(fused_dir / "model.safetensors"), framework="pt") as fused_h:
        keys = set(fused_h.keys())
        assert not any(".experts.0." in k for k in keys)
        with safe_open(os.path.join(trained_dir, "model.safetensors"), framework="pt") as src_h:
            gu = fused_h.get_tensor("model.layers.0.mlp.experts.gate_up_proj")
            dn = fused_h.get_tensor("model.layers.0.mlp.experts.down_proj")
            rt = fused_h.get_tensor("model.layers.0.mlp.gate.weight")
            assert gu.shape == (3, 128, 32)
            assert dn.shape == (3, 32, 64)
            assert rt.shape == (3, 32)
            assert torch.equal(rt, src_h.get_tensor("model.layers.0.mlp.gate.weight"))
            for e in range(3):
                assert torch.equal(
                    gu[e, :64], src_h.get_tensor(f"model.layers.0.mlp.experts.{e}.gate_proj.weight")
                )
                assert torch.equal(
                    gu[e, 64:], src_h.get_tensor(f"model.layers.0.mlp.experts.{e}.up_proj.weight")
                )
                assert torch.equal(
                    dn[e], src_h.get_tensor(f"model.layers.0.mlp.experts.{e}.down_proj.weight")
                )
        assert torch.equal(
            fused_h.get_tensor("model.layers.0.self_attn.q_norm.weight"), torch.ones(32)
        )
        assert torch.equal(
            fused_h.get_tensor("model.layers.0.self_attn.k_norm.weight"), torch.ones(16)
        )


@pytest.mark.parametrize("top_k", [1, 2])
def test_olmoe_export_qwen3_exact_verify_logits_top_k_1_and_2(
    single_head_qwen3_experts, tmp_path, top_k, capsys
):
    if not _has_olmoe():
        pytest.skip("OlmoeConfig / OlmoeForCausalLM not available in installed transformers")

    merged_dir = tmp_path / f"q1h_merged_k{top_k}"
    build_moe(
        moe_config(
            "traditional",
            f"q1h_olmoe_k{top_k}",
            single_head_qwen3_experts,
            num_experts_per_tok=top_k,
        ),
        torch_dtype=torch.float32,
        output_dir=str(merged_dir),
    )
    merged = load(str(merged_dir)).eval()
    torch.manual_seed(31 + top_k)
    for name, param in merged.named_parameters():
        if name.endswith("mlp.gate.weight"):
            param.data.normal_(0.0, 0.25)
    trained_dir = tmp_path / f"q1h_trained_k{top_k}"
    merged.save_pretrained(trained_dir)
    AutoTokenizer.from_pretrained(str(merged_dir)).save_pretrained(trained_dir)

    out_dir = tmp_path / f"q1h_olmoe_out_k{top_k}"
    capsys.readouterr()
    export_native(
        str(trained_dir),
        str(out_dir),
        target="olmoe",
        verify=True,
        verify_logits=True,
    )
    stdout = capsys.readouterr().out
    assert "Verified logit parity:" in stdout

    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["architectures"] == ["OlmoeForCausalLM"]
    assert "auto_map" not in cfg
    assert cfg["num_experts_per_tok"] == top_k
    assert cfg["norm_topk_prob"] is (top_k > 1)

    native = AutoModelForCausalLM.from_pretrained(
        str(out_dir), trust_remote_code=False, torch_dtype=torch.float32
    ).eval()
    assert type(native).__name__ in ("OlmoeForCausalLM", "OLMoEForCausalLM")
    with torch.no_grad():
        diff = (native(input_ids=PROMPT).logits - merged(input_ids=PROMPT).logits).abs().max()
        assert diff.item() < 1e-4

    # Also check fused_experts=True on Qwen3 -> OLMoE
    fused_dir = tmp_path / f"q1h_olmoe_fused_k{top_k}"
    export_native(
        str(trained_dir),
        str(fused_dir),
        target="olmoe",
        verify=True,
        fused_experts=True,
    )
    with safe_open(str(fused_dir / "model.safetensors"), framework="pt") as h:
        assert h.get_tensor("model.layers.0.mlp.experts.gate_up_proj").shape == (3, 128, 32)
        assert h.get_tensor("model.layers.0.mlp.experts.down_proj").shape == (3, 32, 64)


def test_olmoe_export_qwen3_multihead_tiles_qk_norm(experts, tmp_path):
    if not _has_olmoe():
        pytest.skip("OlmoeConfig / OlmoeForCausalLM not available in installed transformers")

    trained_dir = _trained_traditional_dir(experts, tmp_path, "qwen3", "qwen3_mh_olmoe")
    out_dir = tmp_path / "qwen3_mh_olmoe_out"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        export_native(trained_dir, str(out_dir), target="olmoe", verify=True)
    assert any("tiled across heads" in str(w.message) for w in caught)

    with safe_open(os.path.join(trained_dir, "model.safetensors"), framework="pt") as src_h:
        src_q = src_h.get_tensor("model.layers.0.self_attn.q_norm.weight")
        src_k = src_h.get_tensor("model.layers.0.self_attn.k_norm.weight")
    with safe_open(str(out_dir / "model.safetensors"), framework="pt") as dst_h:
        dst_q = dst_h.get_tensor("model.layers.0.self_attn.q_norm.weight")
        dst_k = dst_h.get_tensor("model.layers.0.self_attn.k_norm.weight")
    assert src_q.shape == (16,) and dst_q.shape == (32,)
    assert torch.equal(dst_q, src_q.repeat(2))
    assert src_k.shape == (16,) and dst_k.shape == (16,)
    assert torch.equal(dst_k, src_k)

    native = AutoModelForCausalLM.from_pretrained(
        str(out_dir), trust_remote_code=False, torch_dtype=torch.float32
    ).eval()
    assert type(native).__name__ in ("OlmoeForCausalLM", "OLMoEForCausalLM")


def test_verify_logits_qwen3_native_and_cli(experts, tmp_path, capsys):
    trained_dir = _trained_traditional_dir(experts, tmp_path, "qwen3", "qwen3_vlogits")
    merged = load(trained_dir).eval()

    # 1. Python API: Qwen3 -> Qwen3MoeForCausalLM with verify=True, verify_logits=True
    api_out = tmp_path / "qwen3_native_api"
    capsys.readouterr()
    export_native(trained_dir, str(api_out), verify=True, verify_logits=True)
    assert "Verified logit parity:" in capsys.readouterr().out

    native = AutoModelForCausalLM.from_pretrained(
        str(api_out), trust_remote_code=False, torch_dtype=torch.float32
    ).eval()
    assert type(native).__name__ == "Qwen3MoeForCausalLM"
    with torch.no_grad():
        diff = (native(input_ids=PROMPT).logits - merged(input_ids=PROMPT).logits).abs().max()
        assert diff.item() < 1e-4

    # 2. CLI: `mixturekit export MODEL OUT --verify --verify-logits`
    cli_out = tmp_path / "qwen3_native_cli"
    capsys.readouterr()
    rc = cli(["export", trained_dir, str(cli_out), "--verify", "--verify-logits"])
    assert rc == 0
    cli_stdout = capsys.readouterr().out
    assert "Verified logit parity:" in cli_stdout
    assert "native model:" in cli_stdout
    assert (cli_out / "model.safetensors").is_file()
    cli_cfg = json.loads((cli_out / "config.json").read_text(encoding="utf-8"))
    assert cli_cfg["architectures"] == ["Qwen3MoeForCausalLM"]

    # 3. CLI with explicit `--target qwen3_moe --verify --verify-logits`
    cli_target_out = tmp_path / "qwen3_native_cli_target"
    rc_target = cli(
        [
            "export",
            trained_dir,
            str(cli_target_out),
            "--target",
            "qwen3_moe",
            "--verify",
            "--verify-logits",
        ]
    )
    assert rc_target == 0
    assert (cli_target_out / "config.json").is_file()


def test_verify_logits_mismatch_raises_and_rolls_back_staging(experts, tmp_path):
    # Llama top_k=1 -> Mixtral always renormalizes top-1 weight to 1.0, whereas MixtureKit
    # uses norm_topk_prob=False, so logits genuinely diverge -> verify_logits must fail cleanly
    # and NOT commit output_dir.
    trained_dir = _trained_traditional_dir(
        experts, tmp_path, "llama", "llama_k1_mismatch", num_experts_per_tok=1
    )
    out_dir = tmp_path / "uncommitted_mixtral"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(RuntimeError, match="Logit parity verification failed"):
            export_native(trained_dir, str(out_dir), verify=True, verify_logits=True)
    assert not out_dir.exists()

    # Similarly, Llama -> OLMoE diverges due to synthesized QK-norm -> fails & rolls back
    if _has_olmoe():
        olmoe_out = tmp_path / "uncommitted_olmoe"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with pytest.raises(RuntimeError, match="Logit parity verification failed"):
                export_native(
                    trained_dir,
                    str(olmoe_out),
                    target="olmoe",
                    verify=True,
                    verify_logits=True,
                )
        assert not olmoe_out.exists()


def test_explicit_target_validation_and_aliases():
    base_llama = {
        "moe_method": "traditional",
        "base_model_class": "LlamaForCausalLM",
        "num_experts": 3,
        "num_experts_per_tok": 2,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "vocab_size": 64,
    }
    with pytest.raises(ValueError, match="Unknown export target"):
        native_config(base_llama, target="nonexistent_moe")
    with pytest.raises(ValueError, match="incompatible"):
        native_config(base_llama, target="qwen3_moe")
    with pytest.raises(ValueError, match="incompatible"):
        native_config({**base_llama, "base_model_class": "Qwen2ForCausalLM"}, target="olmoe")
    with pytest.raises(ValueError, match="head_dim"):
        native_config({**base_llama, "head_dim": 8}, target="olmoe")
    with pytest.raises(ValueError, match="shared expert"):
        native_config({**base_llama, "has_shared_expert": True}, target="olmoe")

    # Alias normalization works for both mixtral and olmoe
    mixtral_cfg = native_config(base_llama, target="MixtralForCausalLM")
    assert mixtral_cfg.architectures == ["MixtralForCausalLM"]
    if _has_olmoe():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            olmoe_cfg = native_config(base_llama, target="OLMoEForCausalLM")
        assert olmoe_cfg.architectures == ["OlmoeForCausalLM"]


def test_generate_serving_bundle_recognizes_olmoe_as_native(experts, tmp_path):
    # 1. Synthetic checkpoint with `OLMoEForCausalLM` architecture spelling
    synthetic_dir = tmp_path / "synthetic_olmoe"
    synthetic_dir.mkdir()
    (synthetic_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["OLMoEForCausalLM"],
                "model_type": "olmoe",
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "max_position_embeddings": 4096,
            }
        ),
        encoding="utf-8",
    )

    bundle_syn = tmp_path / "bundle_synthetic_olmoe"
    res_syn = generate_serving_bundle(
        str(synthetic_dir), str(bundle_syn), quant="Q4_K_M", port=8090, tensor_parallel_size=1
    )
    assert res_syn["model_kind"] == "native_moe"
    assert res_syn["export_target"] == "OLMoEForCausalLM"
    assert {
        "README.md",
        "serve_vllm.sh",
        "serve_sglang.sh",
        "convert_gguf.sh",
        "Modelfile",
        "serve_fastapi.py",
    } == set(res_syn["files_written"])
    assert "--trust-remote-code" not in (bundle_syn / "serve_vllm.sh").read_text(encoding="utf-8")
    assert "--trust-remote-code" not in (bundle_syn / "serve_sglang.sh").read_text(encoding="utf-8")
    assert "--tensor-type ffn_gate_inp=f32" in (bundle_syn / "convert_gguf.sh").read_text(
        encoding="utf-8"
    )
    fastapi_code = (bundle_syn / "serve_fastapi.py").read_text(encoding="utf-8")
    compile(fastapi_code, str(bundle_syn / "serve_fastapi.py"), "exec")
    assert "DEFAULT_TRUST_REMOTE_CODE = False" in fastapi_code

    # 2. Real exported OlmoeForCausalLM checkpoint (when available in transformers)
    if _has_olmoe():
        trained_dir = _trained_traditional_dir(experts, tmp_path, "llama", "serve_olmoe_llama")
        native_dir = tmp_path / "serve_olmoe_native"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            export_native(trained_dir, str(native_dir), target="olmoe", verify=True)

        bundle_real = tmp_path / "bundle_real_olmoe"
        res_real = generate_serving_bundle(str(native_dir), str(bundle_real), quant="Q5_K_M")
        assert res_real["model_kind"] == "native_moe"
        assert res_real["export_target"] == "OlmoeForCausalLM"
        assert "convert_gguf.sh" in res_real["files_written"]
        assert "Modelfile" in res_real["files_written"]
        assert "--trust-remote-code" not in (bundle_real / "serve_vllm.sh").read_text(
            encoding="utf-8"
        )
        assert "mixturekit export" not in (bundle_real / "convert_gguf.sh").read_text(
            encoding="utf-8"
        )

        # inspect_checkpoint also recognizes OlmoeForCausalLM as native MoE
        report = inspect_checkpoint(str(native_dir))
        assert report["is_native_moe"] is True
