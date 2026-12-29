"""
CPU tests for Phase 6 features:
1. Multimodal VLM preservation (`preserve_vision=True`)
2. Activation-aware shared-weight merging (`shared_weights="activation"`)
3. Vectorized eval-mode batched expert execution (`use_batched_experts=True`)
"""

import glob
import json
import os

import pytest
import torch
import transformers
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from MixtureKit import build_moe
from MixtureKit._activation import (
    collect_activation_energies,
    collect_activation_energies_from_model,
    merge_activation_weighted,
)
from MixtureKit.hub import model_card
from MixtureKit.inspect import inspect_checkpoint, inspect_config
from conftest import PROMPT, load, moe_config


def _read_weights(path):
    weights = {}
    for file in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        weights.update(load_file(file))
    return weights


def _load_vlm(path, use_image_text_auto=True, **kwargs):
    torch.manual_seed(0)
    auto_cls = (
        getattr(transformers, "AutoModelForImageTextToText", AutoModelForCausalLM)
        if use_image_text_auto
        else AutoModelForCausalLM
    )
    return auto_cls.from_pretrained(
        path, trust_remote_code=True, torch_dtype=torch.float32, **kwargs
    )


def _gemma3_multimodal_inputs(config):
    """Build tiny dummy text+image inputs matching the conftest Gemma3Config."""
    image_size = int(config.vision_config.image_size)
    mm_tokens = int(config.mm_tokens_per_image)
    boi = int(
        getattr(config, "boi_token_index", None)
        if getattr(config, "boi_token_index", None) is not None
        else config.boi_token_id
    )
    eoi = int(
        getattr(config, "eoi_token_index", None)
        if getattr(config, "eoi_token_index", None) is not None
        else config.eoi_token_id
    )
    img = int(
        getattr(config, "image_token_index", None)
        if getattr(config, "image_token_index", None) is not None
        else config.image_token_id
    )

    # Sequence: <bos>, <boi>, <img_token> * mm_tokens, <eoi>, text tokens...
    seq = [2, boi] + [img] * mm_tokens + [eoi, 4, 5, 6]
    input_ids = torch.tensor([seq], dtype=torch.long)
    # Gemma3 uses token_type_ids=1 for image placeholder tokens, 0 for text tokens
    token_type_ids = torch.zeros_like(input_ids)
    token_type_ids[0, 2 : 2 + mm_tokens] = 1
    attention_mask = torch.ones_like(input_ids)
    pixel_values = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
        "pixel_values": pixel_values,
    }


# ======================================================================================
# 1. Multimodal VLM Preservation (`preserve_vision=True`)
# ======================================================================================


@pytest.mark.parametrize("method", ["traditional", "btx"])
def test_preserve_vision_build_load_and_multimodal_forward(experts, build, tmp_path, method):
    vlm_dir = build(
        method,
        experts["gemma3mm"],
        f"gemma3vlm{method}",
        preserve_vision=True,
    )
    text_only_dir = build(
        method,
        experts["gemma3mm"],
        f"gemma3text{method}",
        preserve_vision=False,
    )

    # Vision weights are preserved when preserve_vision=True and stripped when False
    vlm_weights = _read_weights(vlm_dir)
    text_only_weights = _read_weights(text_only_dir)

    assert any("vision_tower" in k for k in vlm_weights)
    assert any("multi_modal_projector" in k for k in vlm_weights)
    assert not any("vision_tower" in k for k in text_only_weights)
    assert not any("multi_modal_projector" in k for k in text_only_weights)

    # Vision modules must never be converted into routed MoE experts
    assert not any(
        ("vision_tower" in k or "multi_modal_projector" in k) and ".experts." in k
        for k in vlm_weights
    )
    # Language decoder blocks ARE routed
    assert any(".experts." in k for k in vlm_weights)

    # config.json retains full multimodal structure and dual auto_map entries
    with open(os.path.join(vlm_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    assert cfg["preserve_vision"] is True
    assert "vision_config" in cfg
    assert "text_config" in cfg
    assert cfg["base_model_class"] == "Gemma3ForConditionalGeneration"
    assert "AutoModelForCausalLM" in cfg["auto_map"]
    assert "AutoModelForImageTextToText" in cfg["auto_map"]
    assert cfg["auto_map"]["AutoModelForImageTextToText"] == cfg["auto_map"]["AutoModelForCausalLM"]

    # Loads cleanly via AutoModelForImageTextToText (or AutoModelForCausalLM fallback)
    model, loading_info = _load_vlm(vlm_dir, use_image_text_auto=True, output_loading_info=True)
    model.eval()
    assert not loading_info["unexpected_keys"]
    # Untrained routers are the only expected missing keys
    assert all(k.endswith(".gate.weight") for k in loading_info["missing_keys"])

    # Text-only forward pass produces finite logits
    with torch.no_grad():
        text_logits = model(input_ids=PROMPT).logits
    assert text_logits.shape[:2] == PROMPT.shape
    assert torch.isfinite(text_logits).all()

    # Multimodal forward pass with dummy pixel_values produces finite logits
    # and differs from text-only forward on the same input_ids (proving vision path ran)
    mm_inputs = _gemma3_multimodal_inputs(model.config)
    with torch.no_grad():
        mm_logits = model(**mm_inputs).logits
        mm_no_img_logits = model(
            input_ids=mm_inputs["input_ids"],
            attention_mask=mm_inputs["attention_mask"],
        ).logits
    assert mm_logits.shape[:2] == mm_inputs["input_ids"].shape
    assert torch.isfinite(mm_logits).all()
    assert not torch.allclose(mm_logits, mm_no_img_logits, atol=1e-5)

    # Also loads cleanly via AutoModelForCausalLM
    model_clm = _load_vlm(vlm_dir, use_image_text_auto=False).eval()
    with torch.no_grad():
        clm_logits = model_clm(input_ids=PROMPT).logits
    assert torch.isfinite(clm_logits).all()

    # save_pretrained preserves both auto_map entries on multimodal checkpoints
    resaved_dir = str(tmp_path / f"resaved_{method}")
    model.save_pretrained(resaved_dir)
    with open(os.path.join(resaved_dir, "config.json"), encoding="utf-8") as f:
        resaved_cfg = json.load(f)
    assert "AutoModelForImageTextToText" in resaved_cfg.get("auto_map", {})
    assert "AutoModelForCausalLM" in resaved_cfg.get("auto_map", {})

    # inspect_checkpoint reports preserve_vision=True and multimodal=True
    report = inspect_checkpoint(vlm_dir)
    assert report["preserve_vision"] is True
    assert report["multimodal"] is True
    assert report["base_model_class"] == "Gemma3ForConditionalGeneration"
    assert report["export_target"] == "none"

    # model_card() includes multimodal and vlm tags and vision preservation metadata
    card = model_card(vlm_dir)
    assert "- multimodal" in card
    assert "- vlm" in card
    assert "preserve_vision" in card


def test_preserve_vision_streaming_matches_non_streaming(experts, tmp_path):
    cfg_stream = moe_config(
        "traditional",
        "gemma3vlmstream",
        experts["gemma3mm"],
        preserve_vision=True,
    )
    cfg_full = moe_config(
        "traditional",
        "gemma3vlmfull",
        experts["gemma3mm"],
        preserve_vision=True,
    )
    dir_stream = build_moe(
        config=cfg_stream,
        torch_dtype=torch.float32,
        streaming=True,
        output_dir=str(tmp_path / "stream"),
    )
    dir_full = build_moe(
        config=cfg_full,
        torch_dtype=torch.float32,
        streaming=False,
        output_dir=str(tmp_path / "full"),
    )

    w_stream = _read_weights(dir_stream)
    w_full = _read_weights(dir_full)
    assert w_stream.keys() == w_full.keys()
    for key in w_stream:
        assert torch.allclose(w_stream[key], w_full[key], atol=1e-5), f"Mismatch in {key}"


def test_preserve_vision_inspect_config_and_bts_rejected(experts, tmp_path):
    cfg = moe_config("traditional", "gemma3vlminsp", experts["gemma3mm"], preserve_vision=True)
    report = inspect_config(cfg, dtype="float32")
    assert report["preserve_vision"] is True
    assert report["multimodal"] is True
    assert report["base_model_class"] == "Gemma3ForConditionalGeneration"

    # preserve_vision=True is not supported with BTS
    bts_cfg = moe_config("bts", "gemma3vlmbts", experts["gemma3mm"], preserve_vision=True)
    with pytest.raises(ValueError, match="bts"):
        build_moe(
            config=bts_cfg,
            torch_dtype=torch.float32,
            output_dir=str(tmp_path / "bts_invalid"),
        )


# ======================================================================================
# 2. Activation-Aware Shared Merging (`shared_weights="activation"`)
# ======================================================================================


def test_activation_merging_streaming_equals_non_streaming(experts, tmp_path):
    prompts = [
        "the quick brown fox jumps over lazy dog",
        "hello world what is one plus two",
    ]
    cfg_stream = moe_config(
        "traditional",
        "qwen3actstream",
        experts["qwen3"],
        shared_weights="activation",
        calibration_prompts=prompts,
        activation_max_length=32,
        activation_eps=1e-6,
    )
    cfg_full = moe_config(
        "traditional",
        "qwen3actfull",
        experts["qwen3"],
        shared_weights="activation",
        calibration_prompts=prompts,
        activation_max_length=32,
        activation_eps=1e-6,
    )

    dir_stream = build_moe(
        config=cfg_stream,
        torch_dtype=torch.float32,
        streaming=True,
        output_dir=str(tmp_path / "act_stream"),
    )
    dir_full = build_moe(
        config=cfg_full,
        torch_dtype=torch.float32,
        streaming=False,
        output_dir=str(tmp_path / "act_full"),
    )

    w_stream = _read_weights(dir_stream)
    w_full = _read_weights(dir_full)
    assert w_stream.keys() == w_full.keys()
    for key in w_stream:
        max_diff = (w_stream[key] - w_full[key]).abs().max().item()
        assert max_diff <= 1e-5, f"Streaming vs non-streaming mismatch in {key}: {max_diff}"

    # Verify built checkpoint loads cleanly and produces finite logits
    model = load(dir_stream).eval()
    with torch.no_grad():
        logits = model(input_ids=PROMPT).logits
    assert torch.isfinite(logits).all()

    # Activation-weighted shared linear projections differ from plain unweighted averaging
    dir_avg = build_moe(
        config=moe_config(
            "traditional",
            "qwen3actavgcmp",
            experts["qwen3"],
            shared_weights="average",
        ),
        torch_dtype=torch.float32,
        streaming=True,
        output_dir=str(tmp_path / "act_avg_cmp"),
    )
    w_avg = _read_weights(dir_avg)
    q_proj_key = "model.layers.0.self_attn.q_proj.weight"
    assert q_proj_key in w_stream and q_proj_key in w_avg
    assert not torch.allclose(w_stream[q_proj_key], w_avg[q_proj_key], atol=1e-6)

    # Verify inspect_checkpoint and model_card record shared_weights='activation'
    ckpt_report = inspect_checkpoint(dir_stream)
    assert ckpt_report["shared_weights"] == "activation"
    assert "activation" in model_card(dir_stream)

    # Also verify inspect_config accepts shared_weights='activation'
    cfg_report = inspect_config(cfg_stream, dtype="float32")
    assert cfg_report["shared_weights"] == "activation"


def test_activation_merging_requires_prompts_and_supports_positive_prompts_fallback(
    experts, tmp_path
):
    # Neither calibration_prompts nor positive_prompts -> ValueError
    cfg_missing = moe_config(
        "traditional",
        "qwen3actmissing",
        experts["qwen3"],
        shared_weights="activation",
    )
    with pytest.raises(ValueError, match="calibration_prompts"):
        build_moe(
            config=cfg_missing,
            torch_dtype=torch.float32,
            output_dir=str(tmp_path / "act_missing"),
        )

    # Empty calibration_prompts -> ValueError
    cfg_empty = moe_config(
        "traditional",
        "qwen3actempty",
        experts["qwen3"],
        shared_weights="activation",
        calibration_prompts=[],
    )
    with pytest.raises(ValueError, match="calibration_prompts"):
        build_moe(
            config=cfg_empty,
            torch_dtype=torch.float32,
            output_dir=str(tmp_path / "act_empty"),
        )

    # Fallback to per-expert positive_prompts succeeds
    cfg_fallback = moe_config(
        "traditional",
        "qwen3actpos",
        experts["qwen3"],
        shared_weights="activation",
    )
    cfg_fallback["experts"][0]["positive_prompts"] = ["the quick brown fox"]
    cfg_fallback["experts"][1]["positive_prompts"] = ["hello world"]
    cfg_fallback["experts"][2]["positive_prompts"] = ["one two three four"]

    out_dir = build_moe(
        config=cfg_fallback,
        torch_dtype=torch.float32,
        streaming=True,
        output_dir=str(tmp_path / "act_pos_fallback"),
    )
    model = load(out_dir).eval()
    with torch.no_grad():
        assert torch.isfinite(model(input_ids=PROMPT).logits).all()


def test_merge_activation_weighted_prefers_stronger_energy_and_fallbacks():
    # Two 2D linear weights: expert 0 has all 1.0, expert 1 has all 5.0
    w0 = torch.full((4, 3), 1.0)
    w1 = torch.full((4, 3), 5.0)
    # Column 0: expert 0 has much stronger energy (9.0 vs 1.0) -> merged closer to 1.0
    # Column 1: equal energy (2.0 vs 2.0) -> merged == 3.0
    # Column 2: expert 1 has much stronger energy (1.0 vs 9.0) -> merged closer to 5.0
    e0 = torch.tensor([9.0, 2.0, 1.0])
    e1 = torch.tensor([1.0, 2.0, 9.0])

    merged = merge_activation_weighted([w0, w1], [e0, e1], [1.0, 1.0], eps=1e-6)
    assert merged.dtype == torch.float32
    assert merged.shape == (4, 3)

    # Exact RegMean column weights check
    expected_col0 = (9.0 * 1.0 + 1.0 * 5.0) / 10.0  # 1.4
    expected_col1 = 3.0
    expected_col2 = (1.0 * 1.0 + 9.0 * 5.0) / 10.0  # 4.6
    assert torch.allclose(merged[:, 0], torch.full((4,), expected_col0), atol=1e-5)
    assert torch.allclose(merged[:, 1], torch.full((4,), expected_col1), atol=1e-5)
    assert torch.allclose(merged[:, 2], torch.full((4,), expected_col2), atol=1e-5)

    # Expert with higher energy strictly dominates column
    assert (merged[:, 0] - w0[:, 0]).abs().max() < (merged[:, 0] - w1[:, 0]).abs().max()
    assert (merged[:, 2] - w1[:, 2]).abs().max() < (merged[:, 2] - w0[:, 2]).abs().max()

    # Non-2D tensor (e.g., LayerNorm/RMSNorm weight or bias) falls back to weighted average
    v0 = torch.tensor([1.0, 2.0, 3.0])
    v1 = torch.tensor([5.0, 6.0, 7.0])
    avg_1d = merge_activation_weighted([v0, v1], [None, None], [1.0, 3.0])
    assert torch.allclose(avg_1d, (1.0 * v0 + 3.0 * v1) / 4.0, atol=1e-6)

    # Missing activation energy for one expert falls back to weighted average
    avg_missing = merge_activation_weighted([w0, w1], [e0, None], [1.0, 1.0])
    assert torch.allclose(avg_missing, torch.full((4, 3), 3.0), atol=1e-6)

    # Extended dim-0 rows (e.g., extended lm_head vocab) handled cleanly
    w0_ext = torch.full((3, 2), 2.0)
    w1_ext = torch.full((5, 2), 6.0)
    e0_ext = torch.tensor([3.0, 1.0])
    e1_ext = torch.tensor([1.0, 3.0])
    merged_ext = merge_activation_weighted([w0_ext, w1_ext], [e0_ext, e1_ext], [1.0, 1.0], eps=1e-6)
    assert merged_ext.shape == (5, 2)
    assert torch.allclose(merged_ext[:3, 0], torch.full((3,), 3.0), atol=1e-5)
    assert torch.allclose(merged_ext[:3, 1], torch.full((3,), 5.0), atol=1e-5)
    # Extra rows only present in expert 1 take expert 1's values
    assert torch.allclose(merged_ext[3:, :], torch.full((2, 2), 6.0), atol=1e-5)

    # Validation errors on invalid inputs
    with pytest.raises(ValueError):
        merge_activation_weighted([], [], [])
    with pytest.raises(ValueError):
        merge_activation_weighted([w0, w1], [e0], [1.0, 1.0])
    with pytest.raises(ValueError):
        merge_activation_weighted([w0, w1], [e0, e1], [1.0, 1.0], eps=0.0)
    with pytest.raises(ValueError):
        merge_activation_weighted([w0, w1], [e0, e1], [0.0, 0.0])


def test_collect_activation_energies_hooks_and_stats(experts):
    expert_dir = experts["qwen3"][0]
    prompts = ["the quick brown fox", "hello world"]

    # Standalone collector
    energies = collect_activation_energies(
        expert_dir, prompts, max_length=32, device="cpu", torch_dtype=torch.float32
    )
    assert energies
    assert "model.layers.0.self_attn.q_proj.weight" in energies
    for key, vec in energies.items():
        assert key.endswith(".weight")
        assert vec.dtype == torch.float32
        assert vec.ndim == 1
        assert torch.isfinite(vec).all()
        assert (vec >= 0.0).all()

    # In-memory collector restores training mode and leaves no lingering forward pre-hooks
    model = AutoModelForCausalLM.from_pretrained(expert_dir, torch_dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(expert_dir)
    model.train()
    energies_mem = collect_activation_energies_from_model(
        model, tokenizer, prompts, max_length=32
    )
    assert model.training is True
    for mod in model.modules():
        assert not getattr(mod, "_forward_pre_hooks", None)
    assert energies_mem.keys() == energies.keys()
    for key in energies:
        assert torch.allclose(energies_mem[key], energies[key], atol=1e-6)


# ======================================================================================
# 3. Batched Expert Execution (`use_batched_experts=True`)
# ======================================================================================


@pytest.mark.parametrize("method", ["traditional", "btx"])
def test_batched_experts_numerical_parity_and_cache_lifecycle(experts, build, tmp_path, method):
    ckpt_dir = build(method, experts["qwen3"], f"qwen3batched{method}")
    model = load(ckpt_dir).eval()
    assert model._routed_modules

    # Reference logits with unbatched loop dispatch
    model.set_use_batched_experts(False)
    with torch.no_grad():
        logits_unbatched = model(input_ids=PROMPT).logits

    # Enable vectorized batched experts in eval mode
    model.set_use_batched_experts(True)
    assert model.config.use_batched_experts is True
    with torch.no_grad():
        logits_batched = model(input_ids=PROMPT).logits

    max_diff = (logits_unbatched - logits_batched).abs().max().item()
    assert max_diff < 1e-4, f"{method} batched vs unbatched max_abs_diff={max_diff}"

    # Verify stacked caches were populated during eval batched forward
    for mod in model._routed_modules:
        if method == "traditional":
            assert mod._stacked_gate_up is not None
            assert mod._stacked_down is not None
        else:
            assert mod._stacked_weight is not None

    # Cache invalidation on switching back to .train()
    model.train()
    for mod in model._routed_modules:
        if method == "traditional":
            assert mod._stacked_gate_up is None
            assert mod._stacked_down is None
        else:
            assert mod._stacked_weight is None

    # Training forward + backward works cleanly (falls back to unbatched dispatch)
    model.zero_grad()
    loss = model(input_ids=PROMPT, labels=PROMPT).loss
    assert torch.isfinite(loss)
    loss.backward()
    routers = [p for n, p in model.named_parameters() if n.endswith(".gate.weight")]
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in routers)

    # Re-enter eval mode -> populates cache again -> mutate state_dict & reload -> invalidates cache
    model.eval()
    with torch.no_grad():
        logits_before_reload = model(input_ids=PROMPT).logits

    sd = {k: v.clone() for k, v in model.state_dict().items()}
    mutated_keys = []
    for k in sd:
        if ".experts." in k and k.endswith(".weight"):
            sd[k] = sd[k] * 1.75 + 0.05
            mutated_keys.append(k)
    assert mutated_keys
    model.load_state_dict(sd)

    # load_state_dict must invalidate caches immediately
    for mod in model._routed_modules:
        if method == "traditional":
            assert mod._stacked_gate_up is None
            assert mod._stacked_down is None
        else:
            assert mod._stacked_weight is None

    # After reload, batched output must reflect the mutated weights and match unbatched
    with torch.no_grad():
        logits_after_reload_batched = model(input_ids=PROMPT).logits
    assert not torch.allclose(logits_before_reload, logits_after_reload_batched, atol=1e-4)

    model.set_use_batched_experts(False)
    for mod in model._routed_modules:
        if method == "traditional":
            assert mod._stacked_gate_up is None
            assert mod._stacked_down is None
        else:
            assert mod._stacked_weight is None

    with torch.no_grad():
        logits_after_reload_unbatched = model(input_ids=PROMPT).logits
    reload_diff = (logits_after_reload_batched - logits_after_reload_unbatched).abs().max().item()
    assert reload_diff < 1e-4, f"{method} post-reload batched vs unbatched diff={reload_diff}"

    # Non-bool argument to set_use_batched_experts raises ValueError
    with pytest.raises(ValueError, match="bool"):
        model.set_use_batched_experts(1)  # type: ignore[arg-type]

    # Persisting use_batched_experts=True across save_pretrained -> reload
    model.set_use_batched_experts(True)
    saved_dir = str(tmp_path / f"saved_batched_{method}")
    model.save_pretrained(saved_dir)
    reloaded = load(saved_dir).eval()
    assert reloaded.config.use_batched_experts is True
    assert all(m.use_batched_experts for m in reloaded._routed_modules)
    with torch.no_grad():
        reloaded_logits = reloaded(input_ids=PROMPT).logits
    assert (reloaded_logits - logits_after_reload_unbatched).abs().max().item() < 1e-4


@pytest.mark.parametrize("method", ["traditional", "btx"])
def test_batched_experts_router_top_p_capacity_and_bias_parity(experts, build, method):
    ckpt_dir = build(method, experts["qwen3"], f"qwen3batchedopts{method}")
    model = load(ckpt_dir).eval()

    # 1. Adaptive top-p routing compatibility
    model.set_router_top_p(0.6)
    model.set_use_batched_experts(False)
    with torch.no_grad():
        logits_unbatched_top_p = model(input_ids=PROMPT).logits

    model.set_use_batched_experts(True)
    with torch.no_grad():
        logits_batched_top_p = model(input_ids=PROMPT).logits

    top_p_diff = (logits_unbatched_top_p - logits_batched_top_p).abs().max().item()
    assert top_p_diff < 1e-4, f"{method} router_top_p batched diff={top_p_diff}"

    # 2. Combined router_top_p + expert_capacity_factor + e_score_correction_bias
    model.set_expert_capacity_factor(0.75)
    model.set_router_bias_update_speed(0.01)
    with torch.no_grad():
        for idx, mod in enumerate(model._routed_modules):
            mod.e_score_correction_bias.copy_(
                torch.tensor([0.15, -0.05, -0.10], dtype=torch.float32) * (1.0 + 0.1 * idx)
            )

    model.set_use_batched_experts(False)
    with torch.no_grad():
        out_unbatched = model(input_ids=PROMPT)

    model.set_use_batched_experts(True)
    with torch.no_grad():
        out_batched = model(input_ids=PROMPT)

    combo_diff = (out_unbatched.logits - out_batched.logits).abs().max().item()
    assert combo_diff < 1e-4, f"{method} combined routing options batched diff={combo_diff}"
    assert out_batched["router_overflow_rate"] == pytest.approx(
        out_unbatched["router_overflow_rate"], abs=1e-6
    )


def test_batched_experts_traditional_shared_expert_and_btx_with_bias(experts, tmp_path):
    # Traditional MoE with shared_expert
    shared_dir = build_moe(
        config=moe_config(
            "traditional",
            "qwen3sharedbatched",
            experts["qwen3"],
            shared_expert=0,
        ),
        torch_dtype=torch.float32,
        output_dir=str(tmp_path / "qwen3_shared_batched"),
    )
    model_shared = load(shared_dir).eval()
    model_shared.set_use_batched_experts(False)
    with torch.no_grad():
        logits_u = model_shared(input_ids=PROMPT).logits
    model_shared.set_use_batched_experts(True)
    with torch.no_grad():
        logits_b = model_shared(input_ids=PROMPT).logits
    assert (logits_u - logits_b).abs().max().item() < 1e-4

    # BTX on Qwen2 where attention projections (q_proj) have bias=True
    btx_bias_dir = build_moe(
        config=moe_config(
            "btx",
            "qwen2biasbatched",
            experts["qwen2"],
            router_layers=["self_attn.q_proj", "mlp.up_proj"],
        ),
        torch_dtype=torch.float32,
        output_dir=str(tmp_path / "qwen2_bias_batched"),
    )
    model_bias = load(btx_bias_dir).eval()
    model_bias.set_use_batched_experts(False)
    with torch.no_grad():
        bias_u = model_bias(input_ids=PROMPT).logits
    model_bias.set_use_batched_experts(True)
    with torch.no_grad():
        bias_b = model_bias(input_ids=PROMPT).logits
    assert (bias_u - bias_b).abs().max().item() < 1e-4
    # Confirm _stacked_bias was populated for the biased q_proj RoutedExperts
    assert any(getattr(m, "_stacked_bias", None) is not None for m in model_bias._routed_modules)


def test_flagship_vlm_activation_and_batched_experts_end_to_end(experts, tmp_path):
    """End-to-end synergy: preserve_vision=True + shared_weights='activation' + batched experts."""
    vlm_dir = build_moe(
        config=moe_config(
            "traditional",
            "gemma3flagship",
            experts["gemma3mm"],
            preserve_vision=True,
            shared_weights="activation",
            calibration_prompts=["the quick brown fox", "hello world one two"],
            activation_max_length=32,
        ),
        torch_dtype=torch.float32,
        streaming=True,
        output_dir=str(tmp_path / "gemma3_flagship"),
    )
    model = _load_vlm(vlm_dir, use_image_text_auto=True).eval()
    mm_inputs = _gemma3_multimodal_inputs(model.config)

    model.set_use_batched_experts(False)
    with torch.no_grad():
        logits_unbatched = model(**mm_inputs).logits

    model.set_use_batched_experts(True)
    with torch.no_grad():
        logits_batched = model(**mm_inputs).logits

    assert torch.isfinite(logits_batched).all()
    assert (logits_unbatched - logits_batched).abs().max().item() < 1e-4

