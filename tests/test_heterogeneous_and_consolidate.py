"""
Fast CPU tests for:
1. Heterogeneous Expert Widths (`expert_intermediate_sizes`, Traditional MoE)
2. Redundant Expert Consolidation (`MixtureKit.prune.merge_redundant_experts` & `mixturekit merge-experts`)
"""

import json
from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, Qwen3Config

from MixtureKit import build_moe
from MixtureKit import merge_redundant_experts as top_level_merge_redundant_experts
from MixtureKit.benchmark import count_parameters
from MixtureKit.cli import main as cli
from MixtureKit.export import export_native, native_config
from MixtureKit.inspect import inspect_checkpoint, inspect_config
from MixtureKit.prune import merge_redundant_experts
from conftest import PROMPT, load, make_tokenizer, moe_config

EVAL_PROMPTS = [
    "the quick brown fox jumps over lazy dog",
    "what is one plus two answer is three",
    "hello world quick brown fox four",
]

HETERO_WIDTHS = [32, 64, 96]


def _read_weights(path):
    weights = {}
    for file in sorted(Path(path).glob("*.safetensors")):
        weights.update(load_file(str(file)))
    return weights


def _make_qwen3_expert(out_dir: Path, tokenizer, *, intermediate_size: int, seed: int) -> str:
    cfg = Qwen3Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=intermediate_size,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
    )
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(cfg)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return str(out_dir)


def _slerp_expected(t0: torch.Tensor, t1: torch.Tensor) -> torch.Tensor:
    v0 = t0.detach().cpu().float()
    v1 = t1.detach().cpu().float()
    flat0 = v0.reshape(-1)
    flat1 = v1.reshape(-1)
    norm0 = torch.linalg.norm(flat0)
    norm1 = torch.linalg.norm(flat1)
    if norm0 == 0 or norm1 == 0:
        return (0.5 * (v0 + v1)).to(t0.dtype)
    dot = torch.clamp(torch.dot(flat0 / norm0, flat1 / norm1), -1.0, 1.0)
    if dot.abs().item() > 0.9995:
        return (0.5 * (v0 + v1)).to(t0.dtype)
    theta = torch.acos(dot)
    s = torch.sin(0.5 * theta) / torch.sin(theta)
    return (s * (v0 + v1)).to(t0.dtype)


@pytest.fixture(scope="module")
def hetero_qwen3_experts(tmp_path_factory):
    """Three tiny Qwen3 experts with hidden_size=32, num_hidden_layers=2, widths [32, 64, 96]."""
    root = tmp_path_factory.mktemp("hetero_qwen3")
    tokenizer = make_tokenizer()
    paths = []
    for idx, width in enumerate(HETERO_WIDTHS):
        paths.append(
            _make_qwen3_expert(
                root / f"qwen3_w{width}",
                tokenizer,
                intermediate_size=width,
                seed=7100 + idx,
            )
        )
    return paths


@pytest.fixture(scope="module")
def partial_hetero_qwen3_experts(tmp_path_factory):
    """Three tiny Qwen3 experts with widths [32, 32, 96] (equal-width pair + distinct third)."""
    root = tmp_path_factory.mktemp("partial_hetero_qwen3")
    tokenizer = make_tokenizer()
    widths = [32, 32, 96]
    return [
        _make_qwen3_expert(
            root / f"qwen3_w{w}_{idx}",
            tokenizer,
            intermediate_size=w,
            seed=7200 + idx,
        )
        for idx, w in enumerate(widths)
    ]


@pytest.fixture(scope="module")
def hetero_builds(tmp_path_factory, hetero_qwen3_experts):
    """Builds streaming, non-streaming, and shared_expert=0 heterogeneous Traditional MoEs once."""
    root = tmp_path_factory.mktemp("hetero_builds")
    base_cfg = {
        "moe_method": "traditional",
        "model_type": "hetero_qwen3_trad",
        "num_experts_per_tok": 2,
        "experts": [
            {"expert_name": f"e{i}", "model_id": path}
            for i, path in enumerate(hetero_qwen3_experts)
        ],
        "router_layers": [],
        "router_layers_index": [],
        "alpha": 0.01,
        "router_init": "random",
        "router_seed": 17,
    }

    out_stream = root / "stream"
    build_moe(
        config=dict(base_cfg, model_type="hetero_qwen3_stream"),
        torch_dtype=torch.float32,
        streaming=True,
        output_dir=str(out_stream),
    )

    out_full = root / "non_stream"
    build_moe(
        config=dict(base_cfg, model_type="hetero_qwen3_full"),
        torch_dtype=torch.float32,
        streaming=False,
        output_dir=str(out_full),
    )

    out_shared = root / "shared0"
    build_moe(
        config=dict(base_cfg, model_type="hetero_qwen3_shared0", shared_expert=0),
        torch_dtype=torch.float32,
        streaming=True,
        output_dir=str(out_shared),
    )

    return {
        "cfg": base_cfg,
        "stream": str(out_stream),
        "non_stream": str(out_full),
        "shared0": str(out_shared),
    }


# ========================================================================================
# 1. Heterogeneous Expert Widths
# ========================================================================================


def test_heterogeneous_streaming_non_streaming_parity_and_generation(hetero_builds):
    stream_dir = hetero_builds["stream"]
    full_dir = hetero_builds["non_stream"]

    # Exact weight parity between streaming and non-streaming builds
    w_stream = _read_weights(stream_dir)
    w_full = _read_weights(full_dir)
    assert w_stream.keys() == w_full.keys()
    for key in w_stream:
        assert torch.allclose(w_stream[key], w_full[key], atol=1e-6), f"Weight mismatch at {key}"

    # Verify per-expert MLP tensor shapes on disk
    for layer_idx in range(2):
        for exp_idx, width in enumerate(HETERO_WIDTHS):
            assert w_stream[f"model.layers.{layer_idx}.mlp.experts.{exp_idx}.gate_proj.weight"].shape == (
                width,
                32,
            )
            assert w_stream[f"model.layers.{layer_idx}.mlp.experts.{exp_idx}.up_proj.weight"].shape == (
                width,
                32,
            )
            assert w_stream[f"model.layers.{layer_idx}.mlp.experts.{exp_idx}.down_proj.weight"].shape == (
                32,
                width,
            )

    model_stream, info_stream = load(stream_dir, output_loading_info=True)
    model_full, info_full = load(full_dir, output_loading_info=True)
    assert not info_stream["missing_keys"] and not info_stream["unexpected_keys"]
    assert not info_full["missing_keys"] and not info_full["unexpected_keys"]

    assert model_stream.config.expert_intermediate_sizes == HETERO_WIDTHS
    assert model_full.config.expert_intermediate_sizes == HETERO_WIDTHS
    assert model_stream.config.intermediate_size == max(HETERO_WIDTHS)

    # Check runtime TraditionalMoE modules: is_heterogeneous=True and batched fast path disabled
    for layer in model_stream.model.layers:
        assert layer.mlp.is_heterogeneous is True
        assert layer.mlp.use_batched_experts is False
        assert [e.gate_proj.out_features for e in layer.mlp.experts] == HETERO_WIDTHS

    model_stream.eval()
    model_full.eval()
    with torch.no_grad():
        logits_stream = model_stream(input_ids=PROMPT).logits
        logits_full = model_full(input_ids=PROMPT).logits
    assert torch.isfinite(logits_stream).all()
    assert torch.allclose(logits_stream, logits_full, atol=1e-5)

    # Cached generation == uncached generation
    cached = model_stream.generate(PROMPT, max_new_tokens=6, do_sample=False, use_cache=True)
    uncached = model_stream.generate(PROMPT, max_new_tokens=6, do_sample=False, use_cache=False)
    assert torch.equal(cached, uncached)

    # Attempting to enable batched experts on heterogeneous model stays safe and matches logits
    if hasattr(model_stream, "set_use_batched_experts"):
        model_stream.set_use_batched_experts(True)
        for layer in model_stream.model.layers:
            assert layer.mlp.use_batched_experts is False
        with torch.no_grad():
            logits_after = model_stream(input_ids=PROMPT).logits
        assert torch.allclose(logits_stream, logits_after, atol=1e-5)


def test_heterogeneous_gradients_and_save_pretrained_roundtrip(hetero_builds, tmp_path):
    model = load(hetero_builds["stream"]).train()
    # Use top_k=3 on a copy in memory? Even better, keep top_k=2 and verify every expert & router
    # receives finite gradients across a multi-token batch that routes to all 3 experts.
    batch = torch.cat([PROMPT, PROMPT.flip(1)], dim=0)
    # Ensure diverse router weights so all 3 experts are selected on at least one token
    with torch.no_grad():
        for layer_idx, layer in enumerate(model.model.layers):
            g = torch.Generator().manual_seed(100 + layer_idx)
            layer.mlp.gate.weight.normal_(0.0, 0.5, generator=g)

    model.zero_grad()
    out = model(input_ids=batch, labels=batch)
    assert torch.isfinite(out.loss)
    out.loss.backward()

    for layer_idx, layer in enumerate(model.model.layers):
        gate_grad = layer.mlp.gate.weight.grad
        assert gate_grad is not None and torch.isfinite(gate_grad).all()
        assert gate_grad.abs().sum() > 0, f"Zero gate gradient at layer {layer_idx}"
        for exp_idx, width in enumerate(HETERO_WIDTHS):
            exp = layer.mlp.experts[exp_idx]
            assert exp.gate_proj.out_features == width
            for pname, param in exp.named_parameters():
                assert param.grad is not None, f"Missing grad on layer {layer_idx} expert {exp_idx} {pname}"
                assert torch.isfinite(param.grad).all()
                assert param.grad.abs().sum() > 0, (
                    f"Expected non-zero grad on layer {layer_idx} expert {exp_idx} {pname}"
                )

    # save_pretrained roundtrip preserves widths, config, and exact eval logits
    model.eval()
    with torch.no_grad():
        ref_logits = model(input_ids=PROMPT).logits

    roundtrip_dir = tmp_path / "hetero_roundtrip"
    model.save_pretrained(roundtrip_dir)
    reloaded, info = load(str(roundtrip_dir), output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert reloaded.config.expert_intermediate_sizes == HETERO_WIDTHS
    assert [e.gate_proj.out_features for e in reloaded.model.layers[0].mlp.experts] == HETERO_WIDTHS
    with torch.no_grad():
        rt_logits = reloaded.eval()(input_ids=PROMPT).logits
    assert torch.allclose(ref_logits, rt_logits, atol=1e-5)


def test_heterogeneous_shared_expert_indexed_and_average_rejection(
    hetero_builds, hetero_qwen3_experts, tmp_path
):
    shared_dir = hetero_builds["shared0"]
    cfg_json = json.loads((Path(shared_dir) / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["has_shared_expert"] is True
    assert cfg_json["expert_intermediate_sizes"] == HETERO_WIDTHS
    assert cfg_json["shared_expert_intermediate_size"] == HETERO_WIDTHS[0]

    # Non-streaming shared_expert=0 matches streaming shared_expert=0
    full_shared = tmp_path / "shared0_full"
    build_moe(
        config=dict(
            hetero_builds["cfg"],
            model_type="hetero_qwen3_shared0_full",
            shared_expert=0,
        ),
        torch_dtype=torch.float32,
        streaming=False,
        output_dir=str(full_shared),
    )

    m_stream, info_s = load(shared_dir, output_loading_info=True)
    m_full, info_f = load(str(full_shared), output_loading_info=True)
    assert not info_s["missing_keys"] and not info_s["unexpected_keys"]
    assert not info_f["missing_keys"] and not info_f["unexpected_keys"]

    for layer in m_stream.model.layers:
        assert layer.mlp.shared_expert.gate_proj.out_features == HETERO_WIDTHS[0]
        assert layer.mlp.shared_expert.down_proj.in_features == HETERO_WIDTHS[0]
        assert layer.mlp.shared_expert_gate.weight.shape == (1, 32)

    with torch.no_grad():
        logits_s = m_stream.eval()(input_ids=PROMPT).logits
        logits_f = m_full.eval()(input_ids=PROMPT).logits
    assert torch.isfinite(logits_s).all()
    assert torch.allclose(logits_s, logits_f, atol=1e-5)

    # shared_expert="average" must raise ValueError on heterogeneous widths
    for streaming in (True, False):
        with pytest.raises(ValueError, match="shared_expert='average'"):
            build_moe(
                config=dict(
                    hetero_builds["cfg"],
                    model_type=f"hetero_bad_avg_{int(streaming)}",
                    shared_expert="average",
                ),
                torch_dtype=torch.float32,
                streaming=streaming,
                output_dir=str(tmp_path / f"bad_avg_{int(streaming)}"),
            )


def test_heterogeneous_inspect_and_count_parameters_exact(hetero_builds):
    stream_dir = hetero_builds["stream"]
    shared_dir = hetero_builds["shared0"]

    # Ground truth parameter counts from instantiated models
    model = load(stream_dir)
    actual_total = sum(p.numel() for p in model.parameters())
    actual_routed = sum(p.numel() for n, p in model.named_parameters() if ".experts." in n)
    actual_shared = actual_total - actual_routed
    # 2 layers * 3 projections (gate, up, down) * hidden(32) * (32 + 64 + 96)
    expected_routed = 2 * 3 * 32 * sum(HETERO_WIDTHS)
    assert actual_routed == expected_routed
    expected_active = int(actual_shared + actual_routed * 2 / 3)

    cfg_report = inspect_config(hetero_builds["cfg"], dtype="float32")
    ckpt_report = inspect_checkpoint(stream_dir)
    bench_total, bench_active = count_parameters(stream_dir)

    assert cfg_report["expert_intermediate_sizes"] == HETERO_WIDTHS
    assert ckpt_report["expert_intermediate_sizes"] == HETERO_WIDTHS
    assert cfg_report["export_target"] == "none"
    assert ckpt_report["export_target"] == "none"
    assert "heterogeneous" in (cfg_report["export_reason"] or "").lower()
    assert "heterogeneous" in (ckpt_report["export_reason"] or "").lower()

    assert cfg_report["total_parameters"] == actual_total
    assert ckpt_report["total_parameters"] == actual_total
    assert bench_total == actual_total

    assert cfg_report["active_parameters"] == expected_active
    assert ckpt_report["active_parameters"] == expected_active
    assert bench_active == expected_active

    # Also verify exact counts when shared_expert=0 (width 32, NOT average width 64)
    model_sh = load(shared_dir)
    sh_total = sum(p.numel() for p in model_sh.parameters())
    sh_routed = sum(p.numel() for n, p in model_sh.named_parameters() if ".experts." in n)
    sh_expected_active = int((sh_total - sh_routed) + sh_routed * 2 / 3)

    cfg_sh_report = inspect_config(
        dict(hetero_builds["cfg"], shared_expert=0),
        dtype="float32",
    )
    ckpt_sh_report = inspect_checkpoint(shared_dir)
    bench_sh_total, bench_sh_active = count_parameters(shared_dir)

    assert ckpt_sh_report["total_parameters"] == sh_total
    assert ckpt_sh_report["active_parameters"] == sh_expected_active
    assert bench_sh_total == sh_total
    assert bench_sh_active == sh_expected_active
    # inspect_config omits shared_expert_gate (2 layers * 32 params = 64) or includes exact expert_0 MLP;
    # verify it accounts for expert 0 width (32), strictly smaller than average width (64)
    one_exp0_mlp = 2 * 3 * 32 * HETERO_WIDTHS[0]
    assert cfg_sh_report["total_parameters"] >= actual_total + one_exp0_mlp
    assert cfg_sh_report["total_parameters"] <= sh_total
    assert cfg_sh_report["export_target"] == "none"


def test_heterogeneous_export_and_btx_bts_rejections(
    hetero_builds, hetero_qwen3_experts, tmp_path
):
    stream_dir = hetero_builds["stream"]
    cfg_dict = json.loads((Path(stream_dir) / "config.json").read_text(encoding="utf-8"))

    # native_config and export_native must reject heterogeneous widths clearly
    with pytest.raises(ValueError, match="(?i)heterogeneous"):
        native_config(cfg_dict)
    with pytest.raises(ValueError, match="(?i)heterogeneous"):
        export_native(stream_dir, str(tmp_path / "native_out"))

    # BTX rejects mismatched expert widths in streaming, non-streaming, and inspect_config
    btx_cfg = moe_config("btx", "hetero_btx_bad", hetero_qwen3_experts)
    with pytest.raises(ValueError, match="intermediate_size"):
        inspect_config(btx_cfg, dtype="float32")
    for streaming in (True, False):
        with pytest.raises(ValueError):
            build_moe(
                config=dict(btx_cfg, model_type=f"hetero_btx_{int(streaming)}"),
                torch_dtype=torch.float32,
                streaming=streaming,
                output_dir=str(tmp_path / f"btx_fail_{int(streaming)}"),
            )

    # BTS rejects mismatched expert widths in both streaming and non-streaming modes
    bts_cfg = moe_config("bts", "hetero_bts_bad", hetero_qwen3_experts)
    for streaming in (True, False):
        with pytest.raises(ValueError):
            build_moe(
                config=dict(bts_cfg, model_type=f"hetero_bts_{int(streaming)}"),
                torch_dtype=torch.float32,
                streaming=streaming,
                output_dir=str(tmp_path / f"bts_fail_{int(streaming)}"),
            )


# ========================================================================================
# 2. Expert Consolidation (merge_redundant_experts)
# ========================================================================================


def _build_consolidation_checkpoint(
    experts,
    out_dir: Path,
    *,
    method: str,
    model_type: str,
    shared_expert=None,
    num_experts_per_tok: int = 2,
    router_bias_update_speed: float = 0.01,
) -> Path:
    cfg = moe_config(
        method,
        model_type,
        experts["qwen3"],
        num_experts_per_tok=num_experts_per_tok,
        router_init="random",
        router_seed=23,
        router_bias_update_speed=router_bias_update_speed,
    )
    cfg["experts"] = [
        {"expert_name": f"e{i}", "model_id": path}
        for i, path in enumerate(experts["qwen3"])
    ]
    if shared_expert is not None:
        cfg["shared_expert"] = shared_expert

    build_moe(cfg, torch_dtype=torch.float32, output_dir=str(out_dir))

    # Populate distinct e_score_correction_bias values so we verify exact row averaging
    weights = _read_weights(out_dir)
    for key in list(weights):
        if key.endswith(".e_score_correction_bias"):
            weights[key] = torch.tensor([0.2, 0.6, 1.0], dtype=torch.float32)
    save_file(weights, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    return out_dir


def _build_high_coactivation_checkpoint(experts, out_dir: Path, pair=(0, 2)) -> Path:
    """
    Builds a 3-expert top-2 Traditional MoE whose routers force `pair` to co-activate on
    every token (giving `pair=(0, 2)` co-activation = 1.0 while other pairs are 0.0).
    """
    _build_consolidation_checkpoint(
        experts,
        out_dir,
        method="traditional",
        model_type="coact_trad",
        num_experts_per_tok=2,
        router_bias_update_speed=0.0,
    )
    weights = _read_weights(out_dir)
    # Give coordinate 0 a positive bias in embeddings so RMSNorm(h)[..., 0] > 0 at every layer
    weights["model.embed_tokens.weight"][:, 0] = 5.0
    other = next(i for i in range(3) if i not in pair)
    for key in list(weights):
        if key.endswith(".gate.weight"):
            w = torch.zeros_like(weights[key])
            w[pair[0], 0] = 2.0
            w[pair[1], 0] = 1.5
            w[other, 0] = -2.0
            weights[key] = w
    save_file(weights, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    return out_dir


@pytest.mark.parametrize("moe_method", ["traditional", "btx"])
@pytest.mark.parametrize("merge_method", ["average", "slerp"])
def test_merge_redundant_experts_explicit_pairs_average_and_slerp(
    experts, tmp_path, moe_method, merge_method
):
    src = _build_consolidation_checkpoint(
        experts,
        tmp_path / f"src_{moe_method}_{merge_method}",
        method=moe_method,
        model_type=f"cons_{moe_method}_{merge_method}",
        shared_expert=0 if moe_method == "traditional" else None,
        num_experts_per_tok=3,  # Must clamp 3 -> 2 after merging 3 -> 2 experts
    )
    src_weights = _read_weights(src)

    out = tmp_path / f"merged_{moe_method}_{merge_method}"
    summary = merge_redundant_experts(
        str(src),
        str(out),
        pairs=[("e0", "e1")],
        method=merge_method,
    )

    assert summary == {
        "output_dir": str(out),
        "merged_pairs": [("e0", "e1")],
        "kept_experts": ["e0+e1", "e2"],
        "old_num_experts": 3,
        "new_num_experts": 2,
        "num_experts_per_tok": 2,
        "method": merge_method,
        "dry_run": False,
        "coactivation_scores": {},
    }

    # Config & mixturekit_config updates
    merged_cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert merged_cfg["num_experts"] == 2
    assert merged_cfg["num_experts_per_tok"] == 2
    assert merged_cfg["expert_names"] == ["e0+e1", "e2"]
    assert len(merged_cfg["expert_model_ids"]) == 2

    mk_cfg = json.loads((out / "mixturekit_config.json").read_text(encoding="utf-8"))
    assert [e["expert_name"] for e in mk_cfg["experts"]] == ["e0+e1", "e2"]
    assert mk_cfg["num_experts_per_tok"] == 2

    merged_weights = _read_weights(out)

    if moe_method == "traditional":
        e0_key = "model.layers.0.mlp.experts.0.up_proj.weight"
        e1_key = "model.layers.0.mlp.experts.1.up_proj.weight"
        e2_key = "model.layers.0.mlp.experts.2.up_proj.weight"
        gate_key = "model.layers.0.mlp.gate.weight"
        bias_key = "model.layers.0.mlp.e_score_correction_bias"
        # Old slot 2 removed, surviving expert 2 contiguously re-indexed to slot 1
        assert e2_key not in merged_weights
        assert torch.equal(merged_weights[e1_key], src_weights[e2_key])
        # shared_expert and shared_expert_gate preserved verbatim
        for skey in (
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.layers.0.mlp.shared_expert.up_proj.weight",
            "model.layers.0.mlp.shared_expert.down_proj.weight",
            "model.layers.0.mlp.shared_expert_gate.weight",
        ):
            assert torch.equal(merged_weights[skey], src_weights[skey])
    else:
        e0_key = "model.layers.0.mlp.up_proj.experts.expert_0.weight"
        e1_key = "model.layers.0.mlp.up_proj.experts.expert_1.weight"
        e2_key = "model.layers.0.mlp.up_proj.experts.expert_2.weight"
        gate_key = "model.layers.0.mlp.up_proj.gate.weight"
        bias_key = "model.layers.0.mlp.up_proj.e_score_correction_bias"
        assert e2_key not in merged_weights
        assert torch.equal(merged_weights[e1_key], src_weights[e2_key])

    # Verify exact merged weight tensor (average vs slerp)
    if merge_method == "average":
        expected_e0 = 0.5 * (src_weights[e0_key] + src_weights[e1_key])
    else:
        expected_e0 = _slerp_expected(src_weights[e0_key], src_weights[e1_key])
    assert torch.allclose(merged_weights[e0_key], expected_e0, atol=1e-6)

    # Verify router gate & e_score_correction_bias rows: keep_idx=0 averaged with drop_idx=1, slot 2 shifted to 1
    expected_gate = torch.stack(
        [0.5 * (src_weights[gate_key][0] + src_weights[gate_key][1]), src_weights[gate_key][2]],
        dim=0,
    )
    assert torch.allclose(merged_weights[gate_key], expected_gate, atol=1e-6)
    assert torch.allclose(
        merged_weights[bias_key],
        torch.tensor([0.4, 1.0], dtype=torch.float32),
        atol=1e-6,
    )

    # Reload cleanly with 0 missing/unexpected keys and run finite forward pass
    reloaded, info = load(str(out), output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert reloaded.config.num_experts == 2
    assert reloaded.config.num_experts_per_tok == 2
    with torch.no_grad():
        logits = reloaded.eval()(input_ids=PROMPT).logits
    assert torch.isfinite(logits).all()


def test_merge_redundant_experts_auto_coactivation_dry_run_and_cli(experts, tmp_path, capsys):
    assert top_level_merge_redundant_experts is merge_redundant_experts

    src = _build_high_coactivation_checkpoint(experts, tmp_path / "coact_src", pair=(0, 2))
    capsys.readouterr()  # discard build output

    # 1) Python API dry_run with output_dir=None and auto co-activation via prompts
    plan = merge_redundant_experts(
        str(src),
        None,
        prompts=EVAL_PROMPTS,
        num_merges=1,
        method="average",
        device="cpu",
        dry_run=True,
    )
    assert plan["dry_run"] is True
    assert plan["output_dir"] is None
    assert plan["merged_pairs"] == [("e0", "e2")]
    assert plan["kept_experts"] == ["e0+e2", "e1"]
    assert plan["old_num_experts"] == 3
    assert plan["new_num_experts"] == 2
    assert "e0+e2" in plan["coactivation_scores"]
    assert plan["coactivation_scores"]["e0+e2"] > 0.9

    # 2) CLI --prompts + --dry-run + --json
    capsys.readouterr()  # discard any stdout from step 1's Python API call
    prompts_yaml = tmp_path / "prompts.yaml"
    prompts_yaml.write_text(yaml.safe_dump({"prompts": EVAL_PROMPTS}), encoding="utf-8")

    assert (
        cli(
            [
                "merge-experts",
                str(src),
                "--prompts",
                str(prompts_yaml),
                "--num-merges",
                "1",
                "--device",
                "cpu",
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    cli_dry = json.loads(capsys.readouterr().out)
    assert cli_dry["dry_run"] is True
    assert cli_dry["merged_pairs"] == [["e0", "e2"]]
    assert cli_dry["kept_experts"] == ["e0+e2", "e1"]
    assert cli_dry["coactivation_scores"]["e0+e2"] > 0.9

    # 3) CLI --prompts + --output + --method slerp + --json
    out_auto = tmp_path / "cli_auto_merged"
    assert (
        cli(
            [
                "merge-experts",
                str(src),
                "--output",
                str(out_auto),
                "--prompts",
                str(prompts_yaml),
                "--num-merges",
                "1",
                "--method",
                "slerp",
                "--device",
                "cpu",
                "--json",
            ]
        )
        == 0
    )
    cli_res = json.loads(capsys.readouterr().out)
    assert cli_res["dry_run"] is False
    assert cli_res["method"] == "slerp"
    assert cli_res["new_num_experts"] == 2
    assert cli_res["kept_experts"] == ["e0+e2", "e1"]

    reloaded, info = load(str(out_auto), output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    with torch.no_grad():
        assert torch.isfinite(reloaded.eval()(input_ids=PROMPT).logits).all()

    # 4) CLI --pairs + --output + --json
    out_pairs = tmp_path / "cli_pairs_merged"
    assert (
        cli(
            [
                "merge-experts",
                str(src),
                "--output",
                str(out_pairs),
                "--pairs",
                "e0,e1",
                "--json",
            ]
        )
        == 0
    )
    pairs_res = json.loads(capsys.readouterr().out)
    assert pairs_res["merged_pairs"] == [["e0", "e1"]]
    assert pairs_res["kept_experts"] == ["e0+e1", "e2"]

    # 5) CLI missing --output without --dry-run exits cleanly
    with pytest.raises(SystemExit):
        cli(["merge-experts", str(src), "--pairs", "0,1"])


def test_merge_redundant_experts_validation_and_heterogeneous_width_checks(
    experts, build, hetero_builds, partial_hetero_qwen3_experts, tmp_path
):
    trad_3 = build("traditional", experts["llama"], "llamatrad_cons_val")
    bts_3 = build("bts", experts["llama"], "llamabts_cons_val")

    # Merging below 2 experts via pairs on a 2-expert checkpoint raises ValueError
    trad_2 = tmp_path / "trad_2_experts"
    merge_redundant_experts(trad_3, str(trad_2), pairs=[(0, 1)])
    with pytest.raises(ValueError, match="at least 2 experts"):
        merge_redundant_experts(str(trad_2), str(tmp_path / "too_few_out"), pairs=[(0, 1)])

    # Merging below 2 experts via prompts (num_merges=2 on 3 experts leaves 1)
    with pytest.raises(ValueError, match="at least 2 experts"):
        merge_redundant_experts(trad_3, str(tmp_path / "too_few_prompts"), prompts=EVAL_PROMPTS, num_merges=2)

    # Rejects merging two heterogeneous experts of different widths (both dry_run and full)
    hetero_dir = hetero_builds["stream"]
    for dry in (True, False):
        with pytest.raises(ValueError, match="different widths"):
            merge_redundant_experts(
                hetero_dir,
                None if dry else str(tmp_path / f"hetero_fail_{int(dry)}"),
                pairs=[("e0", "e1")],
                dry_run=dry,
            )

    # Allows merging two EQUAL-width experts in a [32, 32, 96] heterogeneous checkpoint
    # and slices expert_intermediate_sizes -> [32, 96]
    partial_dir = tmp_path / "partial_hetero_src"
    build_moe(
        config={
            "moe_method": "traditional",
            "model_type": "partial_hetero_qwen3",
            "num_experts_per_tok": 2,
            "experts": [
                {"expert_name": f"e{i}", "model_id": path}
                for i, path in enumerate(partial_hetero_qwen3_experts)
            ],
            "router_layers": [],
            "router_layers_index": [],
            "alpha": 0.01,
            "router_init": "random",
            "router_seed": 31,
        },
        torch_dtype=torch.float32,
        output_dir=str(partial_dir),
    )
    partial_merged = tmp_path / "partial_hetero_merged"
    res = merge_redundant_experts(str(partial_dir), str(partial_merged), pairs=[("e0", "e1")])
    assert res["kept_experts"] == ["e0+e1", "e2"]
    assert res["new_num_experts"] == 2
    merged_cfg = json.loads((partial_merged / "config.json").read_text(encoding="utf-8"))
    assert merged_cfg["expert_intermediate_sizes"] == [32, 96]
    reloaded, info = load(str(partial_merged), output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert [e.gate_proj.out_features for e in reloaded.model.layers[0].mlp.experts] == [32, 96]
    with torch.no_grad():
        assert torch.isfinite(reloaded.eval()(input_ids=PROMPT).logits).all()

    # Additional validation guards: BTS unsupported, self-merge, overlapping pairs, bad method
    with pytest.raises(ValueError, match="BTS"):
        merge_redundant_experts(bts_3, str(tmp_path / "bts_fail"), pairs=[(0, 1)])
    with pytest.raises(ValueError, match="self-merge"):
        merge_redundant_experts(trad_3, str(tmp_path / "self_fail"), pairs=[(0, 0)])
    with pytest.raises(ValueError, match="disjoint"):
        merge_redundant_experts(trad_3, str(tmp_path / "overlap_fail"), pairs=[(0, 1), (1, 2)])
    with pytest.raises(ValueError, match="Unsupported merge method"):
        merge_redundant_experts(trad_3, str(tmp_path / "bad_method"), pairs=[(0, 1)], method="bogus")
