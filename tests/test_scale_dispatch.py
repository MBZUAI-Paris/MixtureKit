"""Tests for scale dispatch: router_top_p, expert_capacity_factor, validation, and multi-shard streaming."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM

from MixtureKit import build_moe
from MixtureKit.MoeExperts import MoeExperts
from conftest import PROMPT, family_config, load, make_tokenizer, moe_config


def _build_in_tmp(tmp_path: Path, method: str, model_type: str, expert_paths, **extra) -> Path:
    out_dir = tmp_path / model_type
    cfg = moe_config(method, model_type, expert_paths, **extra)
    build_moe(cfg, torch_dtype=torch.float32, streaming=True, output_dir=str(out_dir))
    return out_dir


def _force_all_gates_to_expert0(model, input_ids: torch.Tensor) -> None:
    """
    Sets every routed module's gate so expert 0 receives softmax probability ~1.0
    on `input_ids`, layer by layer, guaranteeing `prob(expert_0) >= 0.999`.
    """
    hooks = []

    def _make_setup_hook(mod):
        def _pre_hook(_module, args):
            flat = args[0].detach().reshape(-1, args[0].shape[-1]).float()
            # Mean unit vector across tokens; if single token, exact alignment
            direction = flat.mean(dim=0)
            direction = direction / direction.norm().clamp(min=1e-6)
            # Ensure every token has strictly positive projection; fall back to token 0
            if (flat @ direction <= 0).any():
                direction = flat[0] / flat[0].norm().clamp(min=1e-6)
            with torch.no_grad():
                mod.gate.weight.zero_()
                mod.gate.weight[0].copy_((50.0 * direction).to(mod.gate.weight.dtype))

        return _pre_hook

    for mod in model._routed_modules:
        hooks.append(mod.register_forward_pre_hook(_make_setup_hook(mod)))
    try:
        with torch.no_grad():
            model(input_ids=input_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()


def _count_expert_calls(model):
    """Attach forward hooks to every routed expert and return (counts_per_expert_idx, remove_fn)."""
    counts = {}
    hooks = []
    for mod in model._routed_modules:
        if isinstance(mod.experts, torch.nn.ModuleDict):
            expert_items = list(enumerate(mod.experts.values()))
        else:
            expert_items = list(enumerate(mod.experts))
        for idx, exp in expert_items:
            counts.setdefault(idx, 0)

            def _make_hook(expert_idx):
                def _hook(_m, _inp, _out):
                    counts[expert_idx] += 1

                return _hook

            hooks.append(exp.register_forward_hook(_make_hook(idx)))

    def _remove():
        for h in hooks:
            h.remove()

    return counts, _remove


# ----------------------------------------------------------------------------------------
# 1. Adaptive Top-p Dynamic Routing (router_top_p)
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["traditional", "btx"])
def test_router_top_p_persistence_dynamic_skipping_and_exact_top1_parity(experts, tmp_path, method):
    out_dir = _build_in_tmp(
        tmp_path,
        method,
        f"scale_topp_{method}",
        experts["qwen3"],
        router_top_p=0.5,
        router_init="uniform",
    )

    # Config persistence in config.json and mixturekit_config.json
    saved_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    mk_cfg = json.loads((out_dir / "mixturekit_config.json").read_text(encoding="utf-8"))
    assert saved_cfg["router_top_p"] == pytest.approx(0.5)
    assert mk_cfg["router_top_p"] == pytest.approx(0.5)

    model = load(str(out_dir)).eval()
    assert model.config.router_top_p == pytest.approx(0.5)
    assert len(model._routed_modules) > 0
    assert all(m.router_top_p == pytest.approx(0.5) for m in model._routed_modules)

    # Finite logits with router_top_p=0.5 and 1.0
    with torch.no_grad():
        logits_half = model(input_ids=PROMPT, use_cache=False).logits
    assert logits_half.isfinite().all()

    model.set_router_top_p(1.0)
    assert model.config.router_top_p == pytest.approx(1.0)
    assert all(m.router_top_p == pytest.approx(1.0) for m in model._routed_modules)
    with torch.no_grad():
        logits_one = model(input_ids=PROMPT, use_cache=False).logits
    assert logits_one.isfinite().all()

    # With uniform zero gates, top-1 prob = 1/3 < 1.0, so router_top_p=1.0 equals disabled (None)
    model.set_router_top_p(None)
    assert model.config.router_top_p is None
    assert all(m.router_top_p is None for m in model._routed_modules)
    with torch.no_grad():
        logits_none = model(input_ids=PROMPT, use_cache=False).logits
    assert torch.allclose(logits_one, logits_none, atol=1e-5)

    # Force gates to strongly favor expert 0 on a single-token prompt (prob(expert_0) ~ 1.0 >= 0.5)
    single_tok = torch.tensor([[4]])
    _force_all_gates_to_expert0(model, single_tok)

    # Under router_top_p=0.5, ONLY expert 0 should be invoked (zero FLOPs on experts 1 & 2)
    model.set_router_top_p(0.5)
    counts_topp, remove_hooks = _count_expert_calls(model)
    try:
        with torch.no_grad():
            logits_dynamic = model(input_ids=single_tok, use_cache=False).logits
    finally:
        remove_hooks()
    assert logits_dynamic.isfinite().all()
    assert counts_topp[0] == len(model._routed_modules)
    assert counts_topp[1] == 0
    assert counts_topp[2] == 0

    # Compare against exact top-1 output (num_experts_per_tok=1 with norm_topk_prob=True,
    # i.e. weight 1.0 on expert 0, matching the renormalized single active slot)
    model.set_router_top_p(None)
    saved_k = [(m.num_experts_per_tok, m.norm_topk_prob) for m in model._routed_modules]
    for m in model._routed_modules:
        m.num_experts_per_tok = 1
        m.norm_topk_prob = True
    try:
        with torch.no_grad():
            logits_exact_top1 = model(input_ids=single_tok, use_cache=False).logits
    finally:
        for m, (k, norm) in zip(model._routed_modules, saved_k):
            m.num_experts_per_tok = k
            m.norm_topk_prob = norm

    assert torch.allclose(logits_dynamic, logits_exact_top1, atol=1e-5)

    # Under fixed top-k (router_top_p=None), a second expert IS invoked
    counts_fixed, remove_hooks = _count_expert_calls(model)
    try:
        with torch.no_grad():
            model(input_ids=single_tok, use_cache=False)
    finally:
        remove_hooks()
    assert counts_fixed[1] + counts_fixed[2] == len(model._routed_modules)

    # save_pretrained roundtrip preserves updated router_top_p
    model.set_router_top_p(0.75)
    resaved = tmp_path / f"resaved_topp_{method}"
    model.save_pretrained(resaved)
    reloaded = load(str(resaved)).eval()
    assert reloaded.config.router_top_p == pytest.approx(0.75)
    assert all(m.router_top_p == pytest.approx(0.75) for m in reloaded._routed_modules)

    # set_router_top_p rejects invalid values
    for bad in (0.0, -0.1, 1.5, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError):
            model.set_router_top_p(bad)


def test_router_top_p_with_deepseek_router_bias(experts, tmp_path):
    out_dir = _build_in_tmp(
        tmp_path,
        "traditional",
        "scale_topp_bias",
        experts["qwen3"],
        router_top_p=0.5,
        router_bias_update_speed=0.01,
        router_init="random",
    )
    model = load(str(out_dir)).train()
    out = model(input_ids=PROMPT, labels=PROMPT, use_cache=False)
    assert out.loss.isfinite()
    out.loss.backward()
    for mod in model._routed_modules:
        assert mod.gate.weight.grad is not None and mod.gate.weight.grad.isfinite().all()


# ----------------------------------------------------------------------------------------
# 2. Expert Capacity Factor & Deterministic Overflow Clipping
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["traditional", "btx"])
def test_expert_capacity_factor_overflow_and_training_gradients(experts, tmp_path, method):
    out_dir = _build_in_tmp(
        tmp_path,
        method,
        f"scale_cap_{method}",
        experts["qwen3"],
        expert_capacity_factor=0.5,
        router_init="random",
    )

    # Config persistence
    saved_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    mk_cfg = json.loads((out_dir / "mixturekit_config.json").read_text(encoding="utf-8"))
    assert saved_cfg["expert_capacity_factor"] == pytest.approx(0.5)
    assert mk_cfg["expert_capacity_factor"] == pytest.approx(0.5)

    model = load(str(out_dir)).eval()
    assert model.config.expert_capacity_factor == pytest.approx(0.5)
    assert all(m.expert_capacity_factor == pytest.approx(0.5) for m in model._routed_modules)

    # Tight capacity (0.5): 12 tokens * top-2 / 3 experts = 8 -> cap=4, total cap=12 < 24 slots => overflow > 0
    with torch.no_grad():
        out_tight = model(input_ids=PROMPT, use_cache=False)
    assert out_tight.logits.isfinite().all()
    assert "router_overflow_rate" in out_tight
    assert 0.0 < out_tight["router_overflow_rate"] <= 1.0
    assert all(m.last_overflow_rate > 0.0 for m in model._routed_modules)

    # Generous capacity (10.0): cap=80 >= 12 -> zero overflow, matches unlimited capacity exactly
    model.set_expert_capacity_factor(10.0)
    assert model.config.expert_capacity_factor == pytest.approx(10.0)
    with torch.no_grad():
        out_generous = model(input_ids=PROMPT, use_cache=False)
    assert out_generous.logits.isfinite().all()
    assert out_generous["router_overflow_rate"] == pytest.approx(0.0)
    assert all(m.last_overflow_rate == pytest.approx(0.0) for m in model._routed_modules)

    # Disabling capacity factor resets last_overflow_rate and omits router_overflow_rate
    model.set_expert_capacity_factor(None)
    assert model.config.expert_capacity_factor is None
    assert all(m.last_overflow_rate == 0.0 for m in model._routed_modules)
    with torch.no_grad():
        out_unlimited = model(input_ids=PROMPT, use_cache=False)
    assert "router_overflow_rate" not in out_unlimited
    assert torch.allclose(out_generous.logits, out_unlimited.logits, atol=1e-5)

    # Training pass under tight capacity (0.5) produces finite loss, overflow rate, and finite gradients
    model.set_expert_capacity_factor(0.5)
    model.train()
    model.zero_grad()
    train_out = model(input_ids=PROMPT, labels=PROMPT, use_cache=False)
    assert train_out.loss.isfinite()
    assert train_out["router_overflow_rate"] > 0.0
    train_out.loss.backward()

    for mod in model._routed_modules:
        assert mod.gate.weight.grad is not None
        assert mod.gate.weight.grad.isfinite().all()
    for p in model.parameters():
        if p.grad is not None:
            assert p.grad.isfinite().all()

    # set_expert_capacity_factor rejects invalid values
    for bad in (0.0, -1.0, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError):
            model.set_expert_capacity_factor(bad)


def test_deterministic_highest_weight_overflow_clipping(experts, tmp_path):
    """Verify _dispatch retains the highest-weight tokens deterministically when overflowing."""
    out_dir = _build_in_tmp(
        tmp_path,
        "traditional",
        "scale_det_clip",
        experts["qwen3"],
        router_init="uniform",
    )
    model = load(str(out_dir)).eval()
    modeling_mod = importlib.import_module(type(model).__module__)
    assert isinstance(modeling_mod.has_grouped_gemm(), bool)

    # 4 tokens, 2 experts, top_k=1, capacity_factor=0.5 -> cap = ceil(0.5 * 4 * 1 / 2) = 1
    # All 4 tokens pick expert 0, with token 2 having the highest probability for expert 0.
    x = torch.arange(1, 5, dtype=torch.float32).unsqueeze(-1).repeat(1, 4)  # [4, 4]
    logits = torch.tensor(
        [
            [1.0, 0.0],  # prob_0 ~ 0.731
            [2.0, 0.0],  # prob_0 ~ 0.881
            [5.0, 0.0],  # prob_0 ~ 0.993 (highest -> kept)
            [3.0, 0.0],  # prob_0 ~ 0.953
        ],
        dtype=torch.float32,
    )
    expert_0 = torch.nn.Identity()
    expert_1 = torch.nn.Identity()

    out, top_ids, overflow_rate = modeling_mod._dispatch(
        x,
        logits,
        top_k=1,
        experts=[expert_0, expert_1],
        out_features=4,
        norm_topk_prob=False,
        expert_capacity_factor=0.5,
        return_overflow_rate=True,
    )
    assert overflow_rate == pytest.approx(3.0 / 4.0)
    assert (top_ids == 0).all()
    probs = logits.softmax(dim=-1)
    # Token 2 is kept; tokens 0, 1, 3 are dropped (zero output)
    assert torch.allclose(out[2], x[2] * probs[2, 0], atol=1e-6)
    assert torch.allclose(out[0], torch.zeros(4))
    assert torch.allclose(out[1], torch.zeros(4))
    assert torch.allclose(out[3], torch.zeros(4))


# ----------------------------------------------------------------------------------------
# 3. MoeExperts Config Validation
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad_top_p", [0.0, -0.5, 1.5, float("nan"), float("inf"), True, False, "0.5"])
def test_moe_experts_rejects_invalid_router_top_p(experts, bad_top_p):
    cfg = moe_config("traditional", "invalid_topp_test", experts["qwen3"], router_top_p=bad_top_p)
    with pytest.raises(ValueError, match="router_top_p"):
        MoeExperts(cfg, torch_dtype=torch.float32)


@pytest.mark.parametrize(
    "bad_factor", [0.0, -1.0, -0.01, float("nan"), float("inf"), True, False, "1.0"]
)
def test_moe_experts_rejects_invalid_expert_capacity_factor(experts, bad_factor):
    cfg = moe_config(
        "traditional",
        "invalid_cap_test",
        experts["qwen3"],
        expert_capacity_factor=bad_factor,
    )
    with pytest.raises(ValueError, match="expert_capacity_factor"):
        MoeExperts(cfg, torch_dtype=torch.float32)


def test_moe_experts_accepts_valid_scale_dispatch_params(experts):
    cfg = moe_config(
        "traditional",
        "valid_scale_params",
        experts["qwen3"],
        router_top_p=1.0,
        expert_capacity_factor=1.25,
    )
    merger = MoeExperts(cfg, torch_dtype=torch.float32)
    assert merger.config["router_top_p"] == 1.0
    assert merger.config["expert_capacity_factor"] == 1.25


# ----------------------------------------------------------------------------------------
# 4. Streaming Multi-Shard Stress Test (6 Experts, Small max_shard_size)
# ----------------------------------------------------------------------------------------


def test_streaming_six_experts_multi_shard_roundtrip(tmp_path):
    tokenizer = make_tokenizer()
    cfg_dense = family_config("qwen3", len(tokenizer))
    expert_dirs = []
    for idx in range(6):
        torch.manual_seed(9000 + idx)
        d = tmp_path / f"qwen3_six_{idx}"
        AutoModelForCausalLM.from_config(cfg_dense).save_pretrained(d)
        tokenizer.save_pretrained(d)
        expert_dirs.append(str(d))

    moe_cfg = moe_config(
        "traditional",
        "qwen3_six_sharded",
        expert_dirs,
        num_experts_per_tok=2,
        router_init="random",
        router_top_p=0.8,
        expert_capacity_factor=1.25,
    )
    out_dir = tmp_path / "merged_six_sharded"
    merger = MoeExperts(
        moe_cfg,
        torch_dtype=torch.float32,
        max_shard_size="128KB",
        streaming=True,
    )
    merger.compose()
    merger.save_checkpoint(str(out_dir))

    # Must produce multiple safetensors shards + index (not a single unsharded file)
    index_path = out_dir / "model.safetensors.index.json"
    assert index_path.is_file()
    assert not (out_dir / "model.safetensors").exists()
    shard_files = sorted(out_dir.glob("model-*-of-*.safetensors"))
    assert len(shard_files) >= 3

    index = json.loads(index_path.read_text(encoding="utf-8"))
    assert set(index["weight_map"].values()) == {p.name for p in shard_files}

    # Reload with zero missing / unexpected keys
    model, loading_info = load(str(out_dir), output_loading_info=True)
    assert not loading_info["missing_keys"]
    assert not loading_info["unexpected_keys"]
    assert model.config.num_experts == 6
    assert model.config.router_top_p == pytest.approx(0.8)
    assert model.config.expert_capacity_factor == pytest.approx(1.25)

    model.eval()
    with torch.no_grad():
        outputs = model(input_ids=PROMPT, use_cache=False)
    assert outputs.logits.isfinite().all()
    assert "router_overflow_rate" in outputs
    assert 0.0 <= outputs["router_overflow_rate"] <= 1.0

    # Verify all 6 experts' routed MLP weights match their source checkpoints exactly
    for idx, exp_dir in enumerate(expert_dirs):
        src = AutoModelForCausalLM.from_pretrained(exp_dir, torch_dtype=torch.float32)
        for layer_idx in range(cfg_dense.num_hidden_layers):
            dst_mlp = model.model.layers[layer_idx].mlp.experts[idx]
            src_mlp = src.model.layers[layer_idx].mlp
            assert torch.allclose(dst_mlp.gate_proj.weight, src_mlp.gate_proj.weight)
            assert torch.allclose(dst_mlp.up_proj.weight, src_mlp.up_proj.weight)
            assert torch.allclose(dst_mlp.down_proj.weight, src_mlp.down_proj.weight)

    # Roundtrip via save_pretrained produces identical logits
    roundtrip_dir = tmp_path / "roundtrip_six"
    model.save_pretrained(roundtrip_dir)
    reloaded = load(str(roundtrip_dir)).eval()
    with torch.no_grad():
        reloaded_out = reloaded(input_ids=PROMPT, use_cache=False)
    assert torch.allclose(outputs.logits, reloaded_out.logits, atol=1e-5)
