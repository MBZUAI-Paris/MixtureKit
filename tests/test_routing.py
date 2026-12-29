"""The routing traces behind the visualizer."""

import pytest
import torch

from MixtureKit.cli import main as cli
from MixtureKit.routing import trace_routing
from conftest import FAMILIES, load, make_tokenizer

TEXT = "the quick brown fox jumps over the lazy dog"


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("method", ["btx", "traditional"])
def test_router_weights_are_top_k_distributions(experts, build, family, method):
    path = build(method, experts[family], f"{family}{method}")
    model, tokenizer = load(path).eval(), make_tokenizer()
    trace = trace_routing(model, tokenizer, TEXT)
    assert trace.method == method
    assert trace.text == TEXT  # the tokens read back as the text, spaces included
    n_layers = len(model._routed_modules)  # one per routed projection (BTX) or block
    assert n_layers >= 4
    assert len(trace.layers) == n_layers
    for weights in trace.layers.values():
        assert weights.shape == (len(trace.tokens), 3)
        assert torch.allclose(weights.sum(-1), torch.ones(len(trace.tokens)), atol=1e-5)
        assert ((weights > 0).sum(-1) == model.config.num_experts_per_tok).all()
    assert len(trace.dominant_experts()) == len(trace.tokens)
    assert abs(sum(trace.expert_share()) - 1) < 1e-6
    assert trace.layer_load().shape == (n_layers, 3)


def test_traced_choices_match_the_router(experts, build):
    """The recorded experts are the router's top-k for the hidden states it received."""
    model = load(build("traditional", experts["qwen3"], "qwen3traditional")).eval()
    tokenizer = make_tokenizer()
    router = model.model.layers[2].mlp.gate
    seen = []
    hook = router.register_forward_hook(lambda m, i, o: seen.append(o.detach()))
    trace = trace_routing(model, tokenizer, TEXT)
    hook.remove()
    expected = seen[0].topk(2, dim=-1).indices.sort(dim=-1).values
    recorded = (trace.layers["layer 2 · mlp"] > 0).nonzero()[:, 1].reshape(-1, 2)
    special = len(seen[0]) - len(trace.tokens)
    assert torch.equal(recorded, expected[special:])


def test_bts_trace_shows_the_stream_shares(experts, build):
    model = load(build("bts", experts["llama"], "llamabts")).eval()
    trace = trace_routing(model, make_tokenizer(), TEXT)
    assert trace.method == "bts"
    assert list(trace.layers) == ["layer 3"]  # the last stitch merges into the hub
    weights = trace.layers["layer 3"]
    assert torch.allclose(weights.sum(-1), torch.ones(len(trace.tokens)), atol=1e-5)
    assert trace.experts[0].endswith("(hub)")


def test_expert_names_come_from_the_config(experts, build):
    model = load(build("btx", experts["llama"], "llamabtx"))
    trace = trace_routing(model, make_tokenizer(), TEXT)
    assert trace.experts == ["expert_0", "expert_1", "expert_2"]


def test_html_view(experts, build):
    model = load(build("btx", experts["llama"], "llamabtx"))
    page = trace_routing(model, make_tokenizer(), "fox <b>").to_html(title="demo")
    assert "fox" in page and "demo" in page and "expert_2" in page
    assert "<b>" not in page.split("demo", 1)[1]  # token text is escaped


def test_hooks_are_removed(experts, build):
    model = load(build("btx", experts["llama"], "llamabtx"))
    count = lambda: sum(len(m._forward_hooks) for m in model.modules())
    before = count()
    trace_routing(model, make_tokenizer(), TEXT)
    assert count() == before


def test_command_writes_an_html_view(experts, build, tmp_path, capsys):
    path = build("btx", experts["llama"], "llamabtx")
    out = tmp_path / "routing.html"
    assert cli(["visualize", path, "--text", TEXT, "--html", str(out), "--device", "cpu"]) == 0
    assert "Token routing" in out.read_text(encoding="utf-8")
    assert "expert_0" in capsys.readouterr().out


@pytest.mark.parametrize("app", ["MixtureKit/visualizer_app.py", "space/app.py"])
def test_streamlit_app_runs(experts, build, monkeypatch, app):
    pytest.importorskip("streamlit")
    pytest.importorskip("pandas")
    from streamlit.testing.v1 import AppTest
    import json
    import os

    path = build("btx", experts["llama"], "llamabtx")
    monkeypatch.setenv("MIXTUREKIT_MODEL", path)
    custom_chips = [
        {"label": "Fox Demo", "text": "the quick brown fox"},
        {"label": "Math Demo", "text": "what is one plus two"},
    ]
    monkeypatch.setenv("MIXTUREKIT_DEMO_PROMPTS", json.dumps(custom_chips))
    at = AppTest.from_file(os.path.join(os.path.dirname(__file__), "..", app), default_timeout=120).run()
    assert not at.exception, at.exception
    assert not at.error, at.error
    assert at.title[0].value.startswith("Which expert")
    # The model set by the environment cannot be changed by the visitors (it runs its own code)
    assert at.sidebar.text_input[0].disabled
    # Demo prompt chips render and clicking one updates the routing text input
    button_labels = [btn.label for btn in at.button]
    assert "Fox Demo" in button_labels and "Math Demo" in button_labels
    at.button(key="demo_prompt_1").click().run()
    assert not at.exception, at.exception
    assert at.session_state["routing_text"] == "what is one plus two"


def test_token_texts_keep_spaces_symbols_and_typed_special_tokens(experts, build):
    model = load(build("btx", experts["llama"], "llamabtx"))
    text = "the  fox 🫠 jumps <eos> over"
    trace = trace_routing(model, make_tokenizer(), text)
    assert trace.text == text
    assert any("<eos>" in token for token in trace.tokens)
    assert all(weights.shape[0] == len(trace.tokens) for weights in trace.layers.values())


def test_empty_or_invalid_text_leaves_no_hook(experts, build):
    model = load(build("btx", experts["llama"], "llamabtx"))
    count = lambda: sum(len(m._forward_hooks) for m in model.modules())
    before = count()
    with pytest.raises(ValueError):
        trace_routing(model, make_tokenizer(), "")
    with pytest.raises(TypeError):
        trace_routing(model, make_tokenizer(), None)
    assert count() == before


def test_concurrent_traces_do_not_mix(experts, build):
    from concurrent.futures import ThreadPoolExecutor

    model = load(build("btx", experts["llama"], "llamabtx")).eval()
    tokenizer = make_tokenizer()
    texts = ["the fox", "the quick brown fox jumps over the lazy dog"] * 6
    with ThreadPoolExecutor(4) as pool:
        traces = list(pool.map(lambda t: trace_routing(model, tokenizer, t), texts))
    reference = {t: trace_routing(model, tokenizer, t) for t in set(texts)}
    for text, trace in zip(texts, traces):
        assert trace.text == text
        for name, weights in trace.layers.items():
            assert torch.equal(weights, reference[text].layers[name])


def test_repeated_expert_names_are_numbered():
    from types import SimpleNamespace

    from MixtureKit.routing import expert_names

    config = SimpleNamespace(expert_names=["qwen", "qwen", "math"], num_experts=3, moe_method="btx")
    assert expert_names(config) == ["qwen #0", "qwen #1", "math"]
    config = SimpleNamespace(num_experts=2, moe_method="bts")
    assert expert_names(config) == ["expert 0 (hub)", "expert 1"]


def test_routing_health_metrics_and_exports(experts, build):
    import csv
    import io
    import json

    from MixtureKit.routing import RoutingTrace

    # Synthetic balanced vs collapsed traces verify exact entropy, CV, and dead_experts
    balanced = RoutingTrace(
        tokens=["a", "b"],
        experts=["e0", "e1", "e2"],
        layers={"layer 0": torch.full((2, 3), 1.0 / 3.0)},
        method="traditional",
    )
    assert balanced.layer_entropy()["layer 0"] == pytest.approx(1.0, abs=1e-5)
    assert balanced.mean_entropy() == pytest.approx(1.0, abs=1e-5)
    assert torch.allclose(balanced.token_entropy(), torch.ones(2), atol=1e-5)
    bal_summary = balanced.summary()
    assert bal_summary["load_imbalance_cv"] == pytest.approx(0.0, abs=1e-5)
    assert bal_summary["dead_experts"] == []

    collapsed = RoutingTrace(
        tokens=["a", "b"],
        experts=["e0", "e1", "e2"],
        layers={"layer 0": torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])},
        method="traditional",
    )
    assert collapsed.mean_entropy() == pytest.approx(0.0, abs=1e-5)
    assert torch.allclose(collapsed.token_entropy(), torch.zeros(2), atol=1e-5)
    col_summary = collapsed.summary(dead_threshold=0.01)
    assert col_summary["dead_experts"] == ["e1", "e2"]
    assert col_summary["load_imbalance_cv"] > 1.0

    # Real model trace JSON & CSV export roundtrip
    model = load(build("traditional", experts["llama"], "llamatraditional")).eval()
    trace = trace_routing(model, make_tokenizer(), TEXT)
    assert 0.0 <= trace.mean_entropy() <= 1.0
    assert trace.token_entropy().shape == (len(trace.tokens),)
    assert (trace.token_entropy() >= 0.0).all() and (trace.token_entropy() <= 1.0 + 1e-6).all()

    data = json.loads(trace.to_json())
    assert data["method"] == "traditional"
    assert data["num_tokens"] == len(trace.tokens)
    assert len(data["tokens"]) == len(trace.tokens)
    assert set(data["layers"]) == set(trace.layers)

    rows = list(csv.reader(io.StringIO(trace.to_csv())))
    assert rows[0] == ["token_index", "token", "dominant_expert", "token_entropy", *trace.experts]
    assert len(rows) == len(trace.tokens) + 1


def test_trace_routing_restores_train_mode_and_rejects_special_only(experts, build):
    model = load(build("btx", experts["llama"], "llamabtx")).train()
    tokenizer = make_tokenizer()
    assert model.training is True
    trace_routing(model, tokenizer, TEXT)
    assert model.training is True

    # Whitespace-only or special-token-only input raises ValueError and restores mode
    for bad_text in ("   ", ""):
        with pytest.raises(ValueError):
            trace_routing(model, tokenizer, bad_text)
        assert model.training is True


def test_to_html_escapes_method():
    from MixtureKit.routing import RoutingTrace

    trace = RoutingTrace(
        tokens=["hello"],
        experts=["e0", "e1"],
        layers={"layer 0": torch.tensor([[0.6, 0.4]])},
        method="<script>alert(1)</script>",
    )
    page = trace.to_html()
    assert "<script>" not in page and "&lt;SCRIPT&gt;" in page
