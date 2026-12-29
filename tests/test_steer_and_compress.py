"""
Fast CPU dual-version (transformers 4.x / 5.x) tests for:
1. SteerMoE (ICLR 2026) test-time expert steering, discovery, steered_generate, and CLI
2. D^2-MoE / MoE-SVD Delta-SVD expert compression, runtime, inspect, and CLI
3. `routing_strategy="softmax_topk"` build, forward, gradients, batched parity, and save_pretrained roundtrip
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import List, Sequence

import pytest
import torch
from transformers import AutoModelForCausalLM

import MixtureKit
from MixtureKit import (
    build_moe,
    compress_experts_svd,
    discover_behavioral_experts,
    expert_steering,
    steered_generate,
)
from MixtureKit._streaming import dtype_kwargs
from MixtureKit.cli import main as cli
from MixtureKit.inspect import inspect_checkpoint, inspect_config
from MixtureKit.routing import trace_routing
from conftest import PROMPT, make_tokenizer, moe_config

TEXT = "the quick brown fox jumps over the lazy dog"
POS_PROMPTS = [
    "the quick brown fox",
    "quick brown fox jumps over",
]
NEG_PROMPTS = [
    "one two three four",
    "what is plus answer",
]


def _load_dual(path: str, **kwargs):
    """Loads a MixtureKit checkpoint with dual transformers 4.x/5.x dtype kwargs."""
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_pretrained(
        path,
        trust_remote_code=True,
        **dtype_kwargs(torch.float32),
        **kwargs,
    )


def _safetensors_disk_bytes(model_dir: Path) -> int:
    return sum(p.stat().st_size for p in model_dir.glob("*.safetensors"))


def _hook_count(model) -> int:
    return sum(len(m._forward_hooks) for m in model.modules())


def _plant_behavioral_experts(
    model,
    tokenizer,
    pos_prompts: Sequence[str],
    neg_prompts: Sequence[str],
    *,
    pos_expert: int = 2,
    neg_expert: int = 1,
) -> None:
    """
    Sets router gate weights sequentially per routed module using a ridge linear
    separator on token hidden states so `pos_expert` fires strongly on `pos_prompts`
    and `neg_expert` fires strongly on `neg_prompts`.
    """
    model.eval()
    pos_encoded = [tokenizer(p, return_tensors="pt") for p in pos_prompts]
    neg_encoded = [tokenizer(p, return_tensors="pt") for p in neg_prompts]

    for mod in model._routed_modules:
        pos_acts: List[torch.Tensor] = []
        neg_acts: List[torch.Tensor] = []
        bucket: List[torch.Tensor] = pos_acts

        def _capture(_m, args):
            bucket.append(args[0].detach().cpu().reshape(-1, args[0].shape[-1]).float())

        handle = mod.register_forward_pre_hook(_capture)
        try:
            with torch.no_grad():
                for enc in pos_encoded:
                    model(input_ids=enc["input_ids"].to(model.device), use_cache=False)
                bucket = neg_acts
                for enc in neg_encoded:
                    model(input_ids=enc["input_ids"].to(model.device), use_cache=False)
        finally:
            handle.remove()

        x_pos = torch.cat(pos_acts, dim=0)
        x_neg = torch.cat(neg_acts, dim=0)
        x_all = torch.cat([x_pos, x_neg], dim=0)
        y_all = torch.cat(
            [torch.ones(x_pos.shape[0]), -torch.ones(x_neg.shape[0])], dim=0
        )
        dim = x_all.shape[1]
        # Solve regularized linear separator: (X^T X + lambda I) w = X^T y
        gram = x_all.T @ x_all + 1e-2 * torch.eye(dim)
        rhs = x_all.T @ y_all
        w = torch.linalg.solve(gram, rhs)
        scale = (x_all @ w).abs().mean().clamp(min=1e-6)
        w = w / scale

        with torch.no_grad():
            mod.gate.weight.zero_()
            mod.gate.weight[pos_expert].copy_(
                (3.0 * w).to(device=mod.gate.weight.device, dtype=mod.gate.weight.dtype)
            )
            mod.gate.weight[neg_expert].copy_(
                (-3.0 * w).to(device=mod.gate.weight.device, dtype=mod.gate.weight.dtype)
            )


def _layer_index_from_trace_key(layer_key: str) -> int:
    # Keys look like "layer 3 · mlp" or "layer 3 · mlp.gate_proj"
    parts = layer_key.split()
    return int(parts[1])


# ========================================================================================
# 0. Top-level lazy API exports
# ========================================================================================


def test_phase8_top_level_exports():
    for name in (
        "expert_steering",
        "discover_behavioral_experts",
        "steered_generate",
        "compress_experts_svd",
    ):
        assert name in MixtureKit.__all__
        assert callable(getattr(MixtureKit, name))


# ========================================================================================
# 1. SteerMoE (ICLR 2026) Test-Time Steering
# ========================================================================================


@pytest.mark.parametrize("method", ["traditional", "btx"])
def test_expert_steering_boost_restore_and_nested_contexts(experts, build, method):
    path = build(method, experts["qwen3"], f"steer_{method}", router_init="random")
    model = _load_dual(path).eval()
    tokenizer = make_tokenizer()

    hooks_before = _hook_count(model)
    base_trace = trace_routing(model, tokenizer, TEXT)
    with torch.no_grad():
        base_logits = model(input_ids=PROMPT, use_cache=False).logits

    # Boosting expert 0 forces its routing share > 0.9
    with expert_steering(model, steering={0: 10.0}):
        steered_trace = trace_routing(model, tokenizer, TEXT)
        assert steered_trace.expert_share()[0] > 0.9
        with torch.no_grad():
            steered_logits = model(input_ids=PROMPT, use_cache=False).logits
        assert torch.isfinite(steered_logits).all()
        assert not torch.allclose(steered_logits, base_logits, atol=1e-5)

        # Nested context overrides outer steering, then restores outer on inner exit
        with expert_steering(model, steering={2: 10.0}):
            inner_trace = trace_routing(model, tokenizer, TEXT)
            assert inner_trace.expert_share()[2] > 0.9
            assert inner_trace.expert_share()[0] < 0.1

        restored_outer_trace = trace_routing(model, tokenizer, TEXT)
        assert restored_outer_trace.expert_share()[0] > 0.9

    # Exiting outer context restores baseline routing, logits, and hook state cleanly
    after_trace = trace_routing(model, tokenizer, TEXT)
    for layer_name in base_trace.layers:
        assert torch.equal(after_trace.layers[layer_name], base_trace.layers[layer_name])
    with torch.no_grad():
        after_logits = model(input_ids=PROMPT, use_cache=False).logits
    assert torch.allclose(after_logits, base_logits, atol=1e-6)
    assert _hook_count(model) == hooks_before
    assert all(
        m._steering_bias is None and m._disabled_experts is None
        for m in model._routed_modules
    )

    # Exception inside context still restores clean state
    with pytest.raises(RuntimeError, match="boom"):
        with expert_steering(model, steering={0: 10.0}):
            raise RuntimeError("boom")
    assert _hook_count(model) == hooks_before
    assert all(m._steering_bias is None for m in model._routed_modules)


def test_expert_steering_top1_exact_full_share(experts, build):
    path = build(
        "traditional",
        experts["qwen3"],
        "steer_top1_traditional",
        num_experts_per_tok=1,
        router_init="random",
    )
    model = _load_dual(path).eval()
    tokenizer = make_tokenizer()

    with expert_steering(model, steering={0: 10.0}):
        trace = trace_routing(model, tokenizer, TEXT)
        assert trace.expert_share()[0] == 1.0
        for weights in trace.layers.values():
            assert torch.allclose(weights[:, 0], torch.ones(weights.shape[0]), atol=1e-5)


@pytest.mark.parametrize("method", ["traditional", "btx"])
def test_expert_steering_disabled_experts(experts, build, method):
    path = build(method, experts["qwen3"], f"steer_{method}", router_init="random")
    model = _load_dual(path).eval()
    tokenizer = make_tokenizer()
    base_trace = trace_routing(model, tokenizer, TEXT)

    # Disabling expert 1 forces its routing share and per-layer weights to exactly 0.0
    with expert_steering(model, disabled_experts=[1]):
        trace = trace_routing(model, tokenizer, TEXT)
        assert trace.expert_share()[1] == 0.0
        for weights in trace.layers.values():
            assert (weights[:, 1] == 0.0).all()
        with torch.no_grad():
            logits = model(input_ids=PROMPT, use_cache=False).logits
        assert torch.isfinite(logits).all()

    # Disabling 2 of 3 experts leaves only expert 2 active (share == 1.0) with finite logits
    with expert_steering(model, disabled_experts=[0, 1]):
        trace_only_2 = trace_routing(model, tokenizer, TEXT)
        assert trace_only_2.expert_share()[0] == 0.0
        assert trace_only_2.expert_share()[1] == 0.0
        assert trace_only_2.expert_share()[2] == 1.0
        with torch.no_grad():
            logits_only_2 = model(input_ids=PROMPT, use_cache=False).logits
        assert torch.isfinite(logits_only_2).all()

    # Clean restoration after exit
    restored = trace_routing(model, tokenizer, TEXT)
    for layer_name in base_trace.layers:
        assert torch.equal(restored.layers[layer_name], base_trace.layers[layer_name])


@pytest.mark.parametrize("method", ["traditional", "btx"])
def test_expert_steering_per_layer_only_alters_targeted_layer(experts, build, method):
    path = build(method, experts["qwen3"], f"steer_{method}", router_init="random")
    model = _load_dual(path).eval()
    tokenizer = make_tokenizer()
    base_trace = trace_routing(model, tokenizer, TEXT)

    # Steering only the final layer (layer 3) leaves earlier layers' inputs and traces untouched
    with expert_steering(model, layer_steering={3: {0: 10.0}}):
        for m in model._routed_modules:
            if m._layer_idx == 3:
                assert m._steering_bias is not None
                assert m._steering_bias[0].item() == pytest.approx(10.0)
            else:
                assert m._steering_bias is None

        steered_trace = trace_routing(model, tokenizer, TEXT)
        layer3_keys = []
        for layer_name, weights in steered_trace.layers.items():
            idx = _layer_index_from_trace_key(layer_name)
            if idx < 3:
                assert torch.equal(weights, base_trace.layers[layer_name])
            else:
                layer3_keys.append(layer_name)
                # Every token in layer 3 is dominated by expert 0
                assert (weights.argmax(dim=-1) == 0).all()
                assert weights[:, 0].mean().item() > 0.9
        assert layer3_keys

    # Combining global steering with a per-layer override on layer 3
    with expert_steering(
        model,
        steering={2: 10.0},
        layer_steering={3: {2: -10.0, 0: 10.0}},
    ):
        combo_trace = trace_routing(model, tokenizer, TEXT)
        for layer_name, weights in combo_trace.layers.items():
            idx = _layer_index_from_trace_key(layer_name)
            if idx < 3:
                assert (weights.argmax(dim=-1) == 2).all()
            else:
                assert (weights.argmax(dim=-1) == 0).all()


@pytest.mark.parametrize("method", ["traditional", "btx"])
def test_discover_behavioral_experts_and_steered_generate(experts, build, method):
    path = build(method, experts["qwen3"], f"steer_{method}", router_init="random")
    model = _load_dual(path).eval()
    tokenizer = make_tokenizer()

    # Plant expert 2 as positive-behavior expert and expert 1 as negative-behavior expert
    _plant_behavioral_experts(
        model,
        tokenizer,
        POS_PROMPTS,
        NEG_PROMPTS,
        pos_expert=2,
        neg_expert=1,
    )

    report = discover_behavioral_experts(
        model,
        tokenizer,
        POS_PROMPTS,
        NEG_PROMPTS,
        top_n=3,
    )
    assert report["experts"] == ["expert_0", "expert_1", "expert_2"]
    assert report["num_layers"] == len(model._routed_modules)
    assert report["num_positive"] == len(POS_PROMPTS)
    assert report["num_negative"] == len(NEG_PROMPTS)
    assert len(report["top_positive_experts"]) == 3
    assert len(report["top_negative_experts"]) == 3

    top_pos = report["top_positive_experts"][0]
    top_neg = report["top_negative_experts"][0]
    assert top_pos["expert_index"] == 2
    assert top_pos["delta"] > 0.3
    assert top_pos["z_score"] > 0.0
    assert top_neg["expert_index"] == 1
    assert top_neg["delta"] < -0.3
    assert top_neg["z_score"] < 0.0

    assert report["global_disparity"]["expert_2"] > 0.3
    assert report["global_disparity"]["expert_1"] < -0.3
    assert report["suggested_steering"][2] > 0.0
    assert report["suggested_steering"][1] < 0.0

    # steered_generate returns baseline/steered text + routing diff and restores state
    gen = steered_generate(
        model,
        tokenizer,
        POS_PROMPTS[0],
        steering={0: 10.0},
        max_new_tokens=6,
        do_sample=False,
    )
    assert gen["prompt"] == POS_PROMPTS[0]
    assert isinstance(gen["baseline_text"], str) and len(gen["baseline_text"]) > 0
    assert isinstance(gen["steered_text"], str) and len(gen["steered_text"]) > 0
    assert gen["baseline_share"][2] > 0.5
    assert gen["steered_share"][0] > 0.9
    assert isinstance(gen["routing_diff"], dict)
    assert gen["routing_diff"]["flip_rate"] > 0.0
    assert all(
        m._steering_bias is None and m._disabled_experts is None
        for m in model._routed_modules
    )


def test_expert_steering_validation_and_bts_rejection(experts, build):
    trad_model = _load_dual(
        build("traditional", experts["qwen3"], "steer_traditional", router_init="random")
    ).eval()

    with pytest.raises(ValueError):
        trad_model.set_expert_steering({99: 1.0})
    with pytest.raises(ValueError):
        trad_model.set_expert_steering({0: float("nan")})
    with pytest.raises(ValueError):
        trad_model.set_expert_steering({0: float("inf")})
    with pytest.raises(ValueError):
        trad_model.set_expert_steering(disabled_experts=[0, 1, 2])
    with pytest.raises(ValueError):
        trad_model.set_expert_steering(disabled_experts=[-1])
    with pytest.raises(ValueError):
        trad_model.set_expert_steering(layer_steering={99: {0: 1.0}})

    bts_model = _load_dual(build("bts", experts["qwen3"], "steer_bts")).eval()
    with pytest.raises(ValueError, match="BTS"):
        bts_model.set_expert_steering({0: 2.0})


def test_cli_steer_json_and_summary(experts, build, tmp_path, capsys):
    model_path = build("traditional", experts["qwen3"], "steer_traditional", router_init="random")
    pos_file = tmp_path / "pos.txt"
    neg_file = tmp_path / "neg.txt"
    pos_file.write_text("\n".join(POS_PROMPTS) + "\n", encoding="utf-8")
    neg_file.write_text("\n".join(NEG_PROMPTS) + "\n", encoding="utf-8")

    # --json mode emits pure valid JSON to stdout
    rc = cli(
        [
            "steer",
            model_path,
            "--pos",
            str(pos_file),
            "--neg",
            str(neg_file),
            "--top-n",
            "3",
            "--device",
            "cpu",
            "--json",
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    payload = json.loads(stdout)
    assert payload["experts"] == ["expert_0", "expert_1", "expert_2"]
    assert payload["num_positive"] == len(POS_PROMPTS)
    assert payload["num_negative"] == len(NEG_PROMPTS)
    assert payload["num_layers"] == 4
    assert len(payload["top_positive_experts"]) == 3
    assert len(payload["top_negative_experts"]) == 3
    assert "global_disparity" in payload
    assert "suggested_steering" in payload

    # Human-readable summary mode
    rc_text = cli(
        [
            "steer",
            model_path,
            "--pos",
            str(pos_file),
            "--neg",
            str(neg_file),
            "--device",
            "cpu",
        ]
    )
    assert rc_text == 0
    text_out = capsys.readouterr().out
    assert "Behavioral expert discovery" in text_out


# ========================================================================================
# 2. Delta-SVD Expert Compression (compress_experts_svd)
# ========================================================================================


def test_delta_svd_compression_rank4_full_rank_parity_generation_and_inspect(
    experts, build, tmp_path
):
    # Traditional Qwen3 MoE: 3 experts, hidden_size=32, intermediate_size=64, stored routers
    src_dir = build(
        "traditional",
        experts["qwen3"],
        "qwen3_delta_svd_src",
        router_init="random",
    )
    orig_model = _load_dual(src_dir).eval()
    with torch.no_grad():
        orig_logits = orig_model(input_ids=PROMPT, use_cache=False).logits
        orig_gen = orig_model.generate(PROMPT, max_new_tokens=6, do_sample=False, use_cache=True)

    # --- Rank 4: real storage compression + runtime + cached == uncached + inspect ---
    out_r4 = tmp_path / "compressed_r4"
    stats_r4 = compress_experts_svd(src_dir, str(out_r4), rank=4, base_strategy="mean")
    assert stats_r4["rank"] == 4
    assert stats_r4["base_strategy"] == "mean"
    assert stats_r4["num_experts"] == 3
    assert stats_r4["num_layers"] == 4
    assert stats_r4["compressed_expert_bytes"] < stats_r4["original_expert_bytes"]
    assert stats_r4["expert_compression_ratio"] > 1.5
    assert _safetensors_disk_bytes(out_r4) < _safetensors_disk_bytes(Path(src_dir))

    model_r4 = _load_dual(str(out_r4)).eval()
    assert model_r4.config.expert_compression == "delta_svd"
    assert model_r4.config.expert_compression_rank == 4
    assert all(m.is_delta_svd for m in model_r4._routed_modules)
    assert all(not m.use_batched_experts for m in model_r4._routed_modules)

    # Batched mode is automatically bypassed for Delta-SVD modules
    model_r4.set_use_batched_experts(True)
    assert all(not m.use_batched_experts for m in model_r4._routed_modules)

    # Verify base_mlp deduplication and low-rank (u, v) shapes in state_dict
    sd_r4 = model_r4.state_dict()
    assert "model.layers.0.mlp.base_mlp.gate_proj.weight" in sd_r4
    assert not any(".experts." in k and "base_mlp" in k for k in sd_r4)
    assert sd_r4["model.layers.0.mlp.experts.0.gate_proj.u"].shape == (64, 4)
    assert sd_r4["model.layers.0.mlp.experts.0.gate_proj.v"].shape == (4, 32)
    assert sd_r4["model.layers.0.mlp.experts.0.down_proj.u"].shape == (32, 4)
    assert sd_r4["model.layers.0.mlp.experts.0.down_proj.v"].shape == (4, 64)

    with torch.no_grad():
        logits_r4 = model_r4(input_ids=PROMPT, use_cache=False).logits
    assert torch.isfinite(logits_r4).all()

    cached_r4 = model_r4.generate(PROMPT, max_new_tokens=6, do_sample=False, use_cache=True)
    uncached_r4 = model_r4.generate(PROMPT, max_new_tokens=6, do_sample=False, use_cache=False)
    assert torch.equal(cached_r4, uncached_r4)

    # SteerMoE works cleanly on a Delta-SVD compressed checkpoint
    tokenizer = make_tokenizer()
    with expert_steering(model_r4, steering={0: 10.0}):
        steered_trace = trace_routing(model_r4, tokenizer, TEXT)
        assert steered_trace.expert_share()[0] > 0.9

    # inspect_checkpoint detects delta_svd compression and disables native export
    inspected = inspect_checkpoint(str(out_r4))
    assert inspected["expert_compression"] == "delta_svd"
    assert inspected["expert_compression_rank"] == 4
    assert inspected["export_target"] == "none"
    assert "Delta-SVD" in (inspected["export_reason"] or "")

    # --- Full-rank (rank=32): near-exact logit parity with original checkpoint ---
    out_r32 = tmp_path / "compressed_r32"
    stats_r32 = compress_experts_svd(src_dir, str(out_r32), rank=32, base_strategy="mean")
    assert stats_r32["rank"] == 32
    assert stats_r32["mean_relative_error"] < 1e-5

    model_r32 = _load_dual(str(out_r32)).eval()
    with torch.no_grad():
        logits_r32 = model_r32(input_ids=PROMPT, use_cache=False).logits
    max_abs_diff = (logits_r32 - orig_logits).abs().max().item()
    assert max_abs_diff < 1e-4

    cached_r32 = model_r32.generate(PROMPT, max_new_tokens=6, do_sample=False, use_cache=True)
    uncached_r32 = model_r32.generate(PROMPT, max_new_tokens=6, do_sample=False, use_cache=False)
    assert torch.equal(cached_r32, uncached_r32)
    assert torch.equal(cached_r32, orig_gen)

    # --- base_strategy="expert_0" full-rank parity + zero delta for expert 0 ---
    out_e0 = tmp_path / "compressed_e0_r32"
    stats_e0 = compress_experts_svd(src_dir, str(out_e0), rank=32, base_strategy="expert_0")
    assert stats_e0["base_strategy"] == "expert_0"
    model_e0 = _load_dual(str(out_e0)).eval()
    assert model_e0.model.layers[0].mlp.experts[0].gate_proj.u.abs().max().item() < 1e-6
    with torch.no_grad():
        logits_e0 = model_e0(input_ids=PROMPT, use_cache=False).logits
    assert (logits_e0 - orig_logits).abs().max().item() < 1e-4


def test_delta_svd_compression_validation_errors(experts, build, tmp_path):
    trad_dir = build("traditional", experts["qwen3"], "qwen3_delta_svd_src", router_init="random")
    btx_dir = build("btx", experts["qwen3"], "steer_btx", router_init="random")
    bts_dir = build("bts", experts["qwen3"], "steer_bts")

    with pytest.raises(ValueError, match="Traditional"):
        compress_experts_svd(btx_dir, str(tmp_path / "bad_btx"), rank=4)
    with pytest.raises(ValueError, match="Traditional"):
        compress_experts_svd(bts_dir, str(tmp_path / "bad_bts"), rank=4)
    with pytest.raises(ValueError, match="rank"):
        compress_experts_svd(trad_dir, str(tmp_path / "bad_rank0"), rank=0)
    with pytest.raises(ValueError, match="rank"):
        compress_experts_svd(trad_dir, str(tmp_path / "bad_rank_bool"), rank=True)
    with pytest.raises(ValueError, match="base_strategy"):
        compress_experts_svd(trad_dir, str(tmp_path / "bad_strat"), rank=4, base_strategy="median")
    with pytest.raises(ValueError, match="different directory"):
        compress_experts_svd(trad_dir, trad_dir, rank=4)

    # Re-compressing an already compressed checkpoint is rejected
    comp_dir = tmp_path / "once_compressed"
    compress_experts_svd(trad_dir, str(comp_dir), rank=4)
    with pytest.raises(ValueError, match="already compressed"):
        compress_experts_svd(str(comp_dir), str(tmp_path / "twice_compressed"), rank=2)


def test_cli_compress_json_and_inspect(experts, build, tmp_path, capsys):
    src_dir = build("traditional", experts["qwen3"], "qwen3_delta_svd_src", router_init="random")
    out_dir = tmp_path / "cli_compressed_r4"

    rc = cli(["compress", src_dir, str(out_dir), "--rank", "4", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rank"] == 4
    assert payload["base_strategy"] == "mean"
    assert payload["compressed_expert_bytes"] < payload["original_expert_bytes"]
    assert payload["expert_compression_ratio"] > 1.5

    # CLI inspect also surfaces delta_svd cleanly in JSON
    rc_inspect = cli(["inspect", str(out_dir), "--json"])
    assert rc_inspect == 0
    inspect_payload = json.loads(capsys.readouterr().out)
    assert inspect_payload["expert_compression"] == "delta_svd"
    assert inspect_payload["expert_compression_rank"] == 4
    assert inspect_payload["export_target"] == "none"

    # Compressed checkpoint produced by CLI loads and runs cleanly
    model = _load_dual(str(out_dir)).eval()
    with torch.no_grad():
        logits = model(input_ids=PROMPT, use_cache=False).logits
    assert torch.isfinite(logits).all()


# ========================================================================================
# 3. `routing_strategy="softmax_topk"`
# ========================================================================================


def test_softmax_topk_build_forward_gradients_batched_and_save_roundtrip(experts, tmp_path):
    out_dir = tmp_path / "qwen3_softmax_topk"
    cfg = moe_config(
        "traditional",
        "qwen3_softmax_topk",
        experts["qwen3"],
        routing_strategy="softmax_topk",
        router_init="random",
    )
    build_moe(cfg, torch_dtype=torch.float32, streaming=True, output_dir=str(out_dir))

    # Config persistence in both config.json and mixturekit_config.json
    saved_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    mk_cfg = json.loads((out_dir / "mixturekit_config.json").read_text(encoding="utf-8"))
    assert saved_cfg["routing_strategy"] == "softmax_topk"
    assert mk_cfg["routing_strategy"] == "softmax_topk"

    inspected = inspect_checkpoint(str(out_dir))
    assert inspected["routing_strategy"] == "softmax_topk"

    # Load and verify module configuration + finite logits
    model = _load_dual(str(out_dir)).eval()
    assert model.config.routing_strategy == "softmax_topk"
    assert len(model._routed_modules) == 4
    assert all(m.routing_strategy == "softmax_topk" for m in model._routed_modules)
    assert all(m.norm_topk_prob is False for m in model._routed_modules)

    with torch.no_grad():
        logits_seq = model(input_ids=PROMPT, use_cache=False).logits
    assert torch.isfinite(logits_seq).all()

    # Exact softmax-before-topk semantics: top-k weights equal full softmax probabilities (sum < 1 for k < E)
    modeling = importlib.import_module(type(model).__module__)
    sample_logits = torch.tensor([[2.0, 1.0, 0.5], [-0.2, 0.3, 0.1]])
    top_ids, top_weights, _ = modeling._compute_topk_routing(
        sample_logits,
        top_k=2,
        out_dtype=torch.float32,
        norm_topk_prob=False,
        routing_strategy="softmax_topk",
    )
    expected_probs = torch.softmax(sample_logits, dim=-1)
    expected_w, expected_i = torch.topk(expected_probs, 2, dim=-1)
    assert torch.equal(top_ids, expected_i)
    assert torch.allclose(top_weights, expected_w, atol=1e-6)
    assert (top_weights.sum(dim=-1) < 1.0).all()

    # Batched dispatch matches sequential dispatch under softmax_topk
    model.set_use_batched_experts(True)
    with torch.no_grad():
        logits_batched = model(input_ids=PROMPT, use_cache=False).logits
    assert torch.allclose(logits_seq, logits_batched, atol=1e-5)
    model.set_use_batched_experts(False)

    # Cached generation == uncached generation
    cached = model.generate(PROMPT, max_new_tokens=6, do_sample=False, use_cache=True)
    uncached = model.generate(PROMPT, max_new_tokens=6, do_sample=False, use_cache=False)
    assert torch.equal(cached, uncached)

    # Save_pretrained roundtrip preserves routing_strategy and exact logits
    roundtrip_dir = tmp_path / "saved_softmax_topk"
    model.save_pretrained(str(roundtrip_dir))
    reloaded = _load_dual(str(roundtrip_dir)).eval()
    assert reloaded.config.routing_strategy == "softmax_topk"
    assert all(m.routing_strategy == "softmax_topk" for m in reloaded._routed_modules)
    assert all(m.norm_topk_prob is False for m in reloaded._routed_modules)
    with torch.no_grad():
        reloaded_logits = reloaded(input_ids=PROMPT, use_cache=False).logits
    assert torch.allclose(reloaded_logits, logits_seq, atol=1e-6)

    # Training pass: finite non-zero gradients flow to every router gate.weight
    reloaded.train()
    routers = [p for n, p in reloaded.named_parameters() if n.endswith(".gate.weight")]
    assert len(routers) == 4
    reloaded.zero_grad()
    loss = reloaded(input_ids=PROMPT, labels=PROMPT).loss
    assert torch.isfinite(loss)
    loss.backward()
    for p in routers:
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert p.grad.abs().sum().item() > 0.0


def test_invalid_routing_strategy_rejected(experts, tmp_path):
    bad_cfg = moe_config(
        "traditional",
        "qwen3_bad_routing_strategy",
        experts["qwen3"],
        routing_strategy="invalid_strategy",
    )
    with pytest.raises(ValueError, match="routing_strategy"):
        inspect_config(bad_cfg)
    with pytest.raises(ValueError, match="routing_strategy"):
        build_moe(
            bad_cfg,
            torch_dtype=torch.float32,
            streaming=True,
            output_dir=str(tmp_path / "bad_rs"),
        )
