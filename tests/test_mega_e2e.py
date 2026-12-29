"""
Full end-to-end chained pipeline integration tests and RouterHealthCallback tests.

Covers:
1. Full lifecycle chain: upcycle_dense_to_moe -> calibrate_routers (ridge) ->
   prune_experts (preserving shared_expert) -> export_native (portable + fused 3D,
   verify=True, logit parity < 1e-4) -> generate_serving_bundle (ast.parse on
   serve_fastapi.py) -> write_model_card.
2. All-features-simultaneous stress test: Traditional Qwen3 with router_top_p,
   expert_capacity_factor, router_bias_update_speed, router_z_loss_coef,
   shared_weights="dare_ties", router_init="random", shared_expert=0, and
   gradient_checkpointing_enable() -> forward + backward + save_pretrained roundtrip.
3. RouterHealthCallback unit & Trainer integration tests with moe_loss_function(model).
4. Multi-variant run_ablation matrix combining dare_ties and upcycle variants.
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
from typing import Dict, List

import pytest
import torch
import transformers
from safetensors import safe_open
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    Qwen2Config,
    Qwen3Config,
    Trainer,
    TrainerState,
    TrainingArguments,
)

import MixtureKit
from MixtureKit import build_moe, upcycle_dense_to_moe
from MixtureKit.ablation import run_ablation
from MixtureKit.calibrate import calibrate_routers
from MixtureKit.export import export_native
from MixtureKit.hub import write_model_card
from MixtureKit.prune import prune_experts
from MixtureKit.serve import generate_serving_bundle
from MixtureKit.training import RouterHealthCallback, moe_loss_function
from conftest import PROMPT, load, make_tokenizer, moe_config

_TRANSFORMERS_MAJOR = int(transformers.__version__.split(".")[0])

_CAL_PROMPTS_4: Dict[str, List[str]] = {
    "split_0": ["the quick brown fox", "fox jumps over lazy dog"],
    "split_1": ["hello world one two", "three four hello world"],
    "split_2": ["what is plus answer", "one plus two answer three"],
    "split_3": ["lazy dog quick brown", "answer four three two one"],
}


def _make_dense_model(
    tmp_path: Path,
    family: str,
    *,
    intermediate_size: int = 80,
    num_hidden_layers: int = 2,
    seed: int = 123,
) -> Path:
    """Create a tiny dense Qwen2 or Qwen3 checkpoint on CPU with configurable intermediate_size."""
    tokenizer = make_tokenizer()
    common = dict(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
    )
    if family == "qwen2":
        cfg = Qwen2Config(**common)
    elif family == "qwen3":
        cfg = Qwen3Config(head_dim=16, **common)
    else:
        raise ValueError(f"Unsupported family: {family}")

    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(cfg)
    out = tmp_path / f"dense_{family}_i{intermediate_size}"
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return out


def _read_all_safetensors(model_dir: Path) -> Dict[str, torch.Tensor]:
    tensors: Dict[str, torch.Tensor] = {}
    for sf in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as h:
            for key in h.keys():
                tensors[key] = h.get_tensor(key)
    return tensors


def _load_fused_native_for_parity(
    fused_dir: Path,
    portable_dir: Path,
    expected_arch: str,
) -> torch.nn.Module:
    """
    Loads a fused 3D native export for logit parity comparison.

    - On transformers >= 5.x: loads `fused_dir` directly with `AutoModelForCausalLM.from_pretrained`.
    - On transformers 4.x (where native Qwen2Moe/Qwen3Moe state_dicts use per-expert keys):
      verifies exact 3D fused tensor layout & bit-for-bit equivalence with the portable export,
      then reconstructs the native model from the fused 3D checkpoint tensors (`strict=True`)
      so forward logits are directly computed from the fused safetensors weights.
    """
    fused_sd = _read_all_safetensors(fused_dir)
    portable_sd = _read_all_safetensors(portable_dir)

    gate_up_keys = sorted(k for k in fused_sd if k.endswith(".experts.gate_up_proj"))
    down_keys = sorted(k for k in fused_sd if k.endswith(".experts.down_proj"))
    assert gate_up_keys and len(gate_up_keys) == len(down_keys)

    # Verify fused 3D tensors exactly equal stacked per-expert projections
    for gu_key in gate_up_keys:
        prefix = gu_key[: -len(".experts.gate_up_proj")]
        dn_key = f"{prefix}.experts.down_proj"
        gu = fused_sd[gu_key]
        dn = fused_sd[dn_key]
        num_e, two_i, _ = gu.shape
        inter = two_i // 2
        for e in range(num_e):
            assert torch.equal(gu[e, :inter], portable_sd[f"{prefix}.experts.{e}.gate_proj.weight"])
            assert torch.equal(gu[e, inter:], portable_sd[f"{prefix}.experts.{e}.up_proj.weight"])
            assert torch.equal(dn[e], portable_sd[f"{prefix}.experts.{e}.down_proj.weight"])

    if _TRANSFORMERS_MAJOR >= 5:
        model = AutoModelForCausalLM.from_pretrained(
            str(fused_dir), torch_dtype=torch.float32
        ).eval()
        assert type(model).__name__ == expected_arch
        return model

    # transformers 4.x: unpack fused 3D checkpoint tensors directly into native model state_dict
    unpacked: Dict[str, torch.Tensor] = {}
    for key, tensor in fused_sd.items():
        if key.endswith(".experts.gate_up_proj"):
            prefix = key[: -len(".experts.gate_up_proj")]
            inter = tensor.shape[1] // 2
            for e in range(tensor.shape[0]):
                unpacked[f"{prefix}.experts.{e}.gate_proj.weight"] = tensor[e, :inter].contiguous()
                unpacked[f"{prefix}.experts.{e}.up_proj.weight"] = tensor[e, inter:].contiguous()
        elif key.endswith(".experts.down_proj"):
            prefix = key[: -len(".experts.down_proj")]
            for e in range(tensor.shape[0]):
                unpacked[f"{prefix}.experts.{e}.down_proj.weight"] = tensor[e].contiguous()
        else:
            unpacked[key] = tensor

    cfg = AutoConfig.from_pretrained(str(fused_dir))
    model = AutoModelForCausalLM.from_config(cfg).to(dtype=torch.float32).eval()
    assert type(model).__name__ == expected_arch
    # Restore tied lm_head if omitted from safetensors when tie_word_embeddings=True
    if getattr(cfg, "tie_word_embeddings", False) and "lm_head.weight" not in unpacked:
        if "model.embed_tokens.weight" in unpacked:
            unpacked["lm_head.weight"] = unpacked["model.embed_tokens.weight"]
    missing, unexpected = model.load_state_dict(unpacked, strict=False)
    assert not missing and not unexpected, f"missing={missing}, unexpected={unexpected}"
    return model


def _assert_serving_bundle_valid(bundle: Dict[str, object], serve_dir: Path, expect_gguf: bool) -> None:
    assert Path(str(bundle["output_dir"])) == serve_dir
    fastapi_path = serve_dir / "serve_fastapi.py"
    assert fastapi_path.is_file()
    assert (serve_dir / "serve_vllm.sh").is_file()
    assert (serve_dir / "serve_sglang.sh").is_file()
    assert (serve_dir / "README.md").is_file()
    if expect_gguf:
        assert (serve_dir / "convert_gguf.sh").is_file()
        assert (serve_dir / "Modelfile").is_file()

    # Generated FastAPI server must parse cleanly with zero syntax errors
    source = fastapi_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(fastapi_path))
    fn_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert {"health", "chat_completions", "routing", "main"} <= fn_names


# ----------------------------------------------------------------------------------------
# 1. Full Lifecycle Chain Tests
# ----------------------------------------------------------------------------------------


def test_full_lifecycle_chain_qwen2_shared_expert_to_native_export_serve_and_card(tmp_path):
    """
    End-to-end chain with shared_expert_splits=1 (Qwen2 -> Qwen2MoeForCausalLM natively
    supports shared_expert in both portable and fused 3D exports):
      upcycle (4 routed + 1 shared) -> calibrate (ridge) -> prune (4 -> 3, preserving
      shared_expert) -> export_native (portable + verify) -> export_native (fused + verify)
      -> logit parity < 1e-4 -> generate_serving_bundle (ast.parse) -> write_model_card.
    """
    dense_dir = _make_dense_model(tmp_path, "qwen2", intermediate_size=80, num_hidden_layers=2, seed=11)

    # 1. Upcycle dense -> 4 routed experts + 1 always-active shared expert (80 / 5 = 16)
    upcycled_dir = tmp_path / "qwen2_upcycled"
    upcycle_dense_to_moe(
        str(dense_dir),
        "e2e_qwen2_up",
        num_splits=4,
        num_experts_per_tok=2,
        split_strategy="importance",
        shared_expert_splits=1,
        router_init="random",
        router_seed=42,
        torch_dtype=torch.float32,
        output_dir=str(upcycled_dir),
    )
    up_cfg = json.loads((upcycled_dir / "config.json").read_text(encoding="utf-8"))
    assert up_cfg["num_experts"] == 4
    assert up_cfg["intermediate_size"] == 16
    assert up_cfg["has_shared_expert"] is True

    # 2. Closed-form ridge router calibration
    cal_summary = calibrate_routers(
        str(upcycled_dir),
        _CAL_PROMPTS_4,
        method="ridge",
        ridge_alpha=1.0,
        device="cpu",
        dtype="float32",
    )
    assert cal_summary["method"] == "ridge"
    assert cal_summary["num_layers_calibrated"] == 2
    assert cal_summary["num_experts"] == 4
    cal_cfg = json.loads((upcycled_dir / "config.json").read_text(encoding="utf-8"))
    assert cal_cfg["router_init"] == "calibrated_ridge"
    assert cal_cfg["mixturekit_trained"] is True

    # 3. Prune 1 routed expert (4 -> 3) while preserving shared_expert intact
    pruned_dir = tmp_path / "qwen2_pruned"
    prune_summary = prune_experts(
        str(upcycled_dir),
        str(pruned_dir),
        drop_experts=[3],
    )
    assert prune_summary["old_num_experts"] == 4
    assert prune_summary["new_num_experts"] == 3
    assert prune_summary["dropped_experts"] == ["split_3"]
    assert prune_summary["kept_experts"] == ["split_0", "split_1", "split_2"]

    pruned_cfg = json.loads((pruned_dir / "config.json").read_text(encoding="utf-8"))
    assert pruned_cfg["num_experts"] == 3
    assert pruned_cfg["has_shared_expert"] is True
    pruned_mk_cfg = json.loads((pruned_dir / "mixturekit_config.json").read_text(encoding="utf-8"))
    assert pruned_mk_cfg["num_experts"] == 3
    assert pruned_mk_cfg["num_splits"] == 3

    pruned_tensors = _read_all_safetensors(pruned_dir)
    assert "model.layers.0.mlp.shared_expert.gate_proj.weight" in pruned_tensors
    assert "model.layers.0.mlp.shared_expert_gate.weight" in pruned_tensors
    assert pruned_tensors["model.layers.0.mlp.gate.weight"].shape == (3, 32)
    assert "model.layers.0.mlp.experts.3.gate_proj.weight" not in pruned_tensors

    # Reference forward from pruned MixtureKit checkpoint
    pruned_model = load(str(pruned_dir)).eval()
    with torch.no_grad():
        ref_logits = pruned_model(input_ids=PROMPT, use_cache=False).logits
        assert ref_logits.isfinite().all()

    # 4. Native export: portable (verify=True)
    portable_dir = tmp_path / "qwen2_native_portable"
    export_native(str(pruned_dir), str(portable_dir), verify=True, fused_experts=False)
    portable_cfg = json.loads((portable_dir / "config.json").read_text(encoding="utf-8"))
    assert portable_cfg["architectures"] == ["Qwen2MoeForCausalLM"]
    assert "auto_map" not in portable_cfg
    assert portable_cfg["num_experts"] == 3
    assert portable_cfg["shared_expert_intermediate_size"] == 16

    # 5. Native export: fused 3D (verify=True)
    fused_dir = tmp_path / "qwen2_native_fused"
    export_native(str(pruned_dir), str(fused_dir), verify=True, fused_experts=True)
    fused_cfg = json.loads((fused_dir / "config.json").read_text(encoding="utf-8"))
    assert fused_cfg["architectures"] == ["Qwen2MoeForCausalLM"]
    assert fused_cfg["num_experts"] == 3
    assert fused_cfg["shared_expert_intermediate_size"] == 16

    # 6. Verify BOTH portable and fused exports produce matching logits (< 1e-4)
    portable_model = AutoModelForCausalLM.from_pretrained(
        str(portable_dir), torch_dtype=torch.float32
    ).eval()
    assert type(portable_model).__name__ == "Qwen2MoeForCausalLM"
    fused_model = _load_fused_native_for_parity(fused_dir, portable_dir, "Qwen2MoeForCausalLM")

    with torch.no_grad():
        portable_logits = portable_model(input_ids=PROMPT, use_cache=False).logits
        fused_logits = fused_model(input_ids=PROMPT, use_cache=False).logits
        assert (portable_logits - ref_logits).abs().max().item() < 1e-4
        assert (fused_logits - ref_logits).abs().max().item() < 1e-4
        assert (portable_logits - fused_logits).abs().max().item() < 1e-4

        gen_kwargs = dict(max_new_tokens=5, do_sample=False, pad_token_id=0)
        assert torch.equal(
            portable_model.generate(PROMPT, **gen_kwargs),
            fused_model.generate(PROMPT, **gen_kwargs),
        )

    # 7. Generate serving bundle and ast.parse serve_fastapi.py
    serve_dir = tmp_path / "qwen2_serve_bundle"
    bundle = generate_serving_bundle(
        str(portable_dir),
        str(serve_dir),
        quant="Q4_K_M",
        port=8000,
        tensor_parallel_size=1,
    )
    _assert_serving_bundle_valid(bundle, serve_dir, expect_gguf=True)

    # 8. Write model card on the pruned MixtureKit checkpoint
    card_path = Path(write_model_card(str(pruned_dir), repo_id="test-org/qwen2-upcycled-pruned"))
    assert card_path == pruned_dir / "README.md" and card_path.is_file()
    card_text = card_path.read_text(encoding="utf-8")
    assert "test-org/qwen2-upcycled-pruned" in card_text
    assert "Shared expert: enabled" in card_text
    assert "## Deploy" in card_text
    assert "split_2" in card_text and "split_3" not in card_text


def test_full_lifecycle_chain_qwen3_upcycle_calibrate_prune_export_serve_and_card(tmp_path):
    """
    End-to-end Qwen3 lifecycle chain covering BOTH:
    (a) shared_expert_splits=0: full chain through portable & fused 3D Qwen3MoeForCausalLM
        native exports (diff < 1e-4), serving bundle (ast.parse), and model card;
    (b) shared_expert_splits=1: upcycle -> calibrate -> prune preserving shared_expert ->
        verify Qwen3MoeForCausalLM rejects shared_expert cleanly on native export ->
        serving bundle (ast.parse) + model card.
    """
    # --- (a) Qwen3 shared_expert_splits=0 -> full native portable + fused 3D export ---
    dense_q3 = _make_dense_model(tmp_path, "qwen3", intermediate_size=64, num_hidden_layers=2, seed=21)
    up_dir = tmp_path / "qwen3_up"
    upcycle_dense_to_moe(
        str(dense_q3),
        "e2e_qwen3_up",
        num_splits=4,
        num_experts_per_tok=2,
        split_strategy="importance",
        shared_expert_splits=0,
        router_init="random",
        router_seed=7,
        torch_dtype=torch.float32,
        output_dir=str(up_dir),
    )
    calibrate_routers(str(up_dir), _CAL_PROMPTS_4, method="ridge", device="cpu", dtype="float32")

    pruned_dir = tmp_path / "qwen3_pruned"
    prune_summary = prune_experts(str(up_dir), str(pruned_dir), drop_experts=[2])
    assert prune_summary["new_num_experts"] == 3
    assert prune_summary["kept_experts"] == ["split_0", "split_1", "split_3"]

    pruned_model = load(str(pruned_dir)).eval()
    with torch.no_grad():
        ref_logits = pruned_model(input_ids=PROMPT, use_cache=False).logits
        assert ref_logits.isfinite().all()

    portable_dir = tmp_path / "qwen3_native_portable"
    fused_dir = tmp_path / "qwen3_native_fused"
    export_native(str(pruned_dir), str(portable_dir), verify=True, fused_experts=False)
    export_native(str(pruned_dir), str(fused_dir), verify=True, fused_experts=True)

    portable_model = AutoModelForCausalLM.from_pretrained(
        str(portable_dir), torch_dtype=torch.float32
    ).eval()
    assert type(portable_model).__name__ == "Qwen3MoeForCausalLM"
    fused_model = _load_fused_native_for_parity(fused_dir, portable_dir, "Qwen3MoeForCausalLM")

    with torch.no_grad():
        p_logits = portable_model(input_ids=PROMPT, use_cache=False).logits
        f_logits = fused_model(input_ids=PROMPT, use_cache=False).logits
        assert (p_logits - ref_logits).abs().max().item() < 1e-4
        assert (f_logits - ref_logits).abs().max().item() < 1e-4
        assert (p_logits - f_logits).abs().max().item() < 1e-4

    serve_dir = tmp_path / "qwen3_serve"
    bundle = generate_serving_bundle(str(portable_dir), str(serve_dir), port=8001)
    _assert_serving_bundle_valid(bundle, serve_dir, expect_gguf=True)

    card_path = Path(write_model_card(str(pruned_dir), repo_id="test-org/qwen3-pruned-moe"))
    assert card_path.is_file()
    assert "Qwen3-MoE" in card_path.read_text(encoding="utf-8")

    # --- (b) Qwen3 shared_expert_splits=1 -> upcycle -> calibrate -> prune -> serve -> card ---
    dense_q3_80 = _make_dense_model(tmp_path, "qwen3", intermediate_size=80, num_hidden_layers=2, seed=22)
    up_sh_dir = tmp_path / "qwen3_up_shared"
    upcycle_dense_to_moe(
        str(dense_q3_80),
        "e2e_qwen3_up_shared",
        num_splits=4,
        num_experts_per_tok=2,
        split_strategy="importance",
        shared_expert_splits=1,
        router_init="random",
        torch_dtype=torch.float32,
        output_dir=str(up_sh_dir),
    )
    calibrate_routers(str(up_sh_dir), _CAL_PROMPTS_4, method="ridge", device="cpu", dtype="float32")

    pruned_sh_dir = tmp_path / "qwen3_pruned_shared"
    prune_sh = prune_experts(str(up_sh_dir), str(pruned_sh_dir), drop_experts=[1])
    assert prune_sh["new_num_experts"] == 3
    sh_cfg = json.loads((pruned_sh_dir / "config.json").read_text(encoding="utf-8"))
    assert sh_cfg["has_shared_expert"] is True
    sh_tensors = _read_all_safetensors(pruned_sh_dir)
    assert "model.layers.0.mlp.shared_expert.gate_proj.weight" in sh_tensors
    assert "model.layers.0.mlp.shared_expert_gate.weight" in sh_tensors

    sh_model = load(str(pruned_sh_dir)).eval()
    with torch.no_grad():
        assert sh_model(input_ids=PROMPT, use_cache=False).logits.isfinite().all()

    # Qwen3MoeForCausalLM natively does not support a shared expert
    with pytest.raises(ValueError, match="shared expert"):
        export_native(str(pruned_sh_dir), str(tmp_path / "qwen3_sh_native"), verify=True)

    # Serving bundle & model card still work seamlessly on the custom MixtureKit checkpoint
    sh_serve_dir = tmp_path / "qwen3_sh_serve"
    sh_bundle = generate_serving_bundle(str(pruned_sh_dir), str(sh_serve_dir), port=8002)
    _assert_serving_bundle_valid(sh_bundle, sh_serve_dir, expect_gguf=False)

    sh_card = Path(write_model_card(str(pruned_sh_dir), repo_id="test-org/qwen3-shared-pruned"))
    assert sh_card.is_file()
    assert "Shared expert: enabled" in sh_card.read_text(encoding="utf-8")


# ----------------------------------------------------------------------------------------
# 2. All-Features-Simultaneous Stress Test
# ----------------------------------------------------------------------------------------


def test_all_features_simultaneous_stress_and_save_roundtrip(experts, tmp_path):
    """
    Simultaneously enables every advanced MixtureKit feature on Traditional Qwen3:
      router_top_p=0.85, expert_capacity_factor=1.25, router_bias_update_speed=0.01,
      router_z_loss_coef=0.001, shared_weights="dare_ties", router_init="random",
      shared_expert=0 (has_shared_expert=True), and gradient_checkpointing_enable().
    Verifies forward/backward finite gradients, aux_loss, z_loss, router_overflow_rate,
    single-step float32 bias update without recompute drift, and save_pretrained roundtrip.
    """
    out_dir = tmp_path / "qwen3_mega_stress"
    cfg = moe_config(
        "traditional",
        "e2e_mega_stress",
        experts["qwen3"],
        num_experts_per_tok=2,
        router_top_p=0.85,
        expert_capacity_factor=1.25,
        router_bias_update_speed=0.01,
        router_z_loss_coef=0.001,
        shared_weights="dare_ties",
        base_expert=0,
        dare_drop_rate=0.3,
        ties_density=0.5,
        merge_seed=42,
        router_init="random",
        shared_expert=0,
        alpha=0.01,
    )
    build_moe(cfg, torch_dtype=torch.float32, streaming=True, output_dir=str(out_dir))

    saved_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["router_top_p"] == pytest.approx(0.85)
    assert saved_cfg["expert_capacity_factor"] == pytest.approx(1.25)
    assert saved_cfg["router_bias_update_speed"] == pytest.approx(0.01)
    assert saved_cfg["use_router_bias"] is True
    assert saved_cfg["router_z_loss_coef"] == pytest.approx(0.001)
    assert saved_cfg["shared_weights"] == "dare_ties"
    assert saved_cfg["has_shared_expert"] is True

    model = load(str(out_dir))
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()

    assert len(model._routed_modules) > 0
    initial_biases = []
    for mod in model._routed_modules:
        assert hasattr(mod, "shared_expert") and hasattr(mod, "shared_expert_gate")
        assert mod.e_score_correction_bias.dtype == torch.float32
        assert mod.e_score_correction_bias.requires_grad is False
        initial_biases.append(mod.e_score_correction_bias.detach().clone())

    model.zero_grad()
    out = model(input_ids=PROMPT, labels=PROMPT, use_cache=False)

    assert out.loss is not None and out.loss.isfinite()
    assert out.logits.isfinite().all()
    assert "aux_loss" in out and out["aux_loss"].isfinite()
    assert "z_loss" in out and out["z_loss"].isfinite()
    assert "router_overflow_rate" in out
    assert 0.0 <= float(out["router_overflow_rate"]) <= 1.0

    out.loss.backward()

    # Every computed gradient must be finite, and router/shared_expert gates must receive grads
    gate_grads_found = 0
    shared_gate_grads_found = 0
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert param.grad.isfinite().all(), f"Non-finite gradient in {name}"
        if name.endswith(".mlp.gate.weight"):
            assert param.grad is not None
            gate_grads_found += 1
        if name.endswith(".mlp.shared_expert_gate.weight"):
            assert param.grad is not None
            shared_gate_grads_found += 1
    assert gate_grads_found == len(model._routed_modules)
    assert shared_gate_grads_found == len(model._routed_modules)

    # Verify DeepSeek-V3 bias buffers updated cleanly (once, not double-updated during recompute)
    any_bias_changed = False
    updated_biases = []
    for mod, before in zip(model._routed_modules, initial_biases):
        after = mod.e_score_correction_bias.detach().clone()
        assert after.dtype == torch.float32
        assert after.requires_grad is False
        assert after.isfinite().all()
        delta = (after - before).abs().max().item()
        assert delta <= 0.01 + 1e-6, f"Bias delta {delta} exceeded single-step gamma=0.01"
        if delta > 0.0:
            any_bias_changed = True
        updated_biases.append(after)
    assert any_bias_changed, "Expected at least one routed module to update e_score_correction_bias"

    # save_pretrained roundtrip preserves config, updated bias buffers, and eval logits
    model.eval()
    with torch.no_grad():
        logits_before_save = model(input_ids=PROMPT, use_cache=False).logits

    resaved_dir = tmp_path / "qwen3_mega_stress_resaved"
    model.save_pretrained(resaved_dir)

    reloaded = load(str(resaved_dir)).eval()
    assert reloaded.config.router_top_p == pytest.approx(0.85)
    assert reloaded.config.expert_capacity_factor == pytest.approx(1.25)
    assert reloaded.config.router_bias_update_speed == pytest.approx(0.01)
    assert reloaded.config.use_router_bias is True
    assert reloaded.config.router_z_loss_coef == pytest.approx(0.001)
    assert reloaded.config.has_shared_expert is True

    for mod, expected_bias in zip(reloaded._routed_modules, updated_biases):
        assert mod.e_score_correction_bias.dtype == torch.float32
        assert torch.equal(mod.e_score_correction_bias, expected_bias)

    with torch.no_grad():
        logits_after_reload = reloaded(input_ids=PROMPT, use_cache=False).logits
    assert torch.allclose(logits_before_save, logits_after_reload, atol=1e-5)


# ----------------------------------------------------------------------------------------
# 3. RouterHealthCallback Unit & Trainer Integration Tests
# ----------------------------------------------------------------------------------------


def test_router_health_callback_unit(experts, tmp_path):
    """
    Verifies:
    - Top-level lazy export `MixtureKit.RouterHealthCallback`
    - `moe_loss_function(model)` attaches detached Python floats in `_last_router_metrics`
    - `RouterHealthCallback(model).on_log(...)` injects `aux_loss`, `z_loss`,
      `router_overflow_rate`, `bias_min`, `bias_max`, `bias_std` into both `logs`
      and `state.log_history[-1]`, averages across substeps, and ignores eval/summary logs.
    """
    assert MixtureKit.RouterHealthCallback is RouterHealthCallback

    out_dir = tmp_path / "qwen3_router_health"
    cfg = moe_config(
        "traditional",
        "e2e_router_health",
        experts["qwen3"],
        num_experts_per_tok=2,
        alpha=0.05,
        router_z_loss_coef=0.002,
        router_bias_update_speed=0.01,
        expert_capacity_factor=0.5,
        router_init="random",
    )
    build_moe(cfg, torch_dtype=torch.float32, streaming=True, output_dir=str(out_dir))

    model = load(str(out_dir)).train()
    loss_fn = moe_loss_function(model)
    cb = RouterHealthCallback(model)

    # Step 1: forward + moe_loss_function attaches detached scalar telemetry
    outputs1 = model(input_ids=PROMPT, use_cache=False)
    loss1 = loss_fn(outputs1, PROMPT)
    assert loss1.isfinite()

    metrics1 = getattr(model, "_last_router_metrics", None)
    assert isinstance(metrics1, dict)
    for key in ("aux_loss", "z_loss", "router_overflow_rate"):
        assert key in metrics1
        assert isinstance(metrics1[key], float)
        assert not torch.is_tensor(metrics1[key])
    seq1 = model._router_metrics_seq
    assert seq1 >= 1

    # Duplicate on_substep_end with same seq must be deduplicated
    cb.on_substep_end(None, None, None, model=model)
    cb.on_substep_end(None, None, None, model=model)
    assert cb._counts["aux_loss"] == 1

    # Step 2: second distinct forward increments seq and gets averaged by callback
    outputs2 = model(input_ids=PROMPT.flip(1), use_cache=False)
    loss2 = loss_fn(outputs2, PROMPT.flip(1))
    assert loss2.isfinite()
    metrics2 = dict(model._last_router_metrics)
    assert model._router_metrics_seq > seq1
    cb.on_step_end(None, None, None, model=model)
    assert cb._counts["aux_loss"] == 2

    # on_log injects averaged router metrics + DeepSeek-V3 bias stats into logs & log_history
    state = TrainerState(global_step=1)
    logs = {"loss": float(loss2.detach().item())}
    state.log_history = [{**logs, "step": 1}]
    cb.on_log(None, state, None, logs=logs, model=model)

    expected_keys = {
        "aux_loss",
        "z_loss",
        "router_overflow_rate",
        "bias_min",
        "bias_max",
        "bias_std",
    }
    assert expected_keys <= set(logs.keys())
    assert expected_keys <= set(state.log_history[-1].keys())
    assert logs["aux_loss"] == pytest.approx(0.5 * (metrics1["aux_loss"] + metrics2["aux_loss"]))
    assert logs["z_loss"] == pytest.approx(0.5 * (metrics1["z_loss"] + metrics2["z_loss"]))
    assert logs["router_overflow_rate"] > 0.0
    assert logs["bias_min"] <= logs["bias_max"]
    assert logs["bias_std"] >= 0.0
    assert all(isinstance(logs[k], float) for k in expected_keys)

    # Eval-only and final summary logs must be skipped cleanly
    eval_logs = {"eval_loss": 1.23}
    cb.on_log(None, state, None, logs=eval_logs, model=model)
    assert set(eval_logs.keys()) == {"eval_loss"}

    summary_logs = {"train_runtime": 0.42}
    cb.on_log(None, state, None, logs=summary_logs, model=model)
    assert set(summary_logs.keys()) == {"train_runtime"}


def test_router_health_callback_trainer_integration(experts, tmp_path):
    """End-to-end HuggingFace Trainer loop with RouterHealthCallback + moe_loss_function."""
    pytest.importorskip("accelerate")

    out_dir = tmp_path / "qwen3_router_health_trainer"
    cfg = moe_config(
        "traditional",
        "e2e_router_health_trainer",
        experts["qwen3"],
        num_experts_per_tok=2,
        alpha=0.05,
        router_z_loss_coef=0.002,
        router_bias_update_speed=0.01,
        expert_capacity_factor=0.5,
        router_init="random",
    )
    build_moe(cfg, torch_dtype=torch.float32, streaming=True, output_dir=str(out_dir))

    trainer_model = load(str(out_dir))
    for name, param in trainer_model.named_parameters():
        param.requires_grad_(name.endswith(".gate.weight"))
    samples = [
        {"input_ids": PROMPT[0], "labels": PROMPT[0]},
        {"input_ids": PROMPT[0].flip(0), "labels": PROMPT[0].flip(0)},
    ]
    train_args = TrainingArguments(
        output_dir=str(tmp_path / "trainer_router_health_run"),
        per_device_train_batch_size=2,
        max_steps=1,
        learning_rate=1e-3,
        use_cpu=True,
        logging_strategy="steps",
        logging_steps=1,
        report_to="none",
        save_strategy="no",
    )
    trainer = Trainer(
        model=trainer_model,
        args=train_args,
        train_dataset=samples,
        callbacks=[RouterHealthCallback(trainer_model)],
        compute_loss_func=moe_loss_function(trainer_model),
    )
    trainer.train()

    expected_keys = {
        "aux_loss",
        "z_loss",
        "router_overflow_rate",
        "bias_min",
        "bias_max",
        "bias_std",
    }
    train_log_entries = [entry for entry in trainer.state.log_history if "loss" in entry]
    assert train_log_entries, "Expected at least one training log entry"
    last_entry = train_log_entries[-1]
    assert expected_keys <= set(last_entry.keys())
    assert all(isinstance(last_entry[k], float) for k in expected_keys)


# ----------------------------------------------------------------------------------------
# 4. Ablation Matrix with Upcycle & DARE-TIES
# ----------------------------------------------------------------------------------------


def test_ablation_matrix_with_upcycle_and_dare_ties(experts, tmp_path):
    """
    Runs a single multi-variant `run_ablation` study combining:
      - `dare_ties` shared-weight merge with ridge router calibration
      - dense-to-MoE `upcycle` variant (importance splitting, 4 splits x top-2)
      - `average` traditional baseline
    Verifies ablation.json, ablation.csv, and ablation.md report all variants accurately.
    """
    prompt_sets = [
        ["the quick brown fox", "fox jumps over lazy dog"],
        ["hello world one two", "three four hello world"],
        ["what is plus answer", "one plus two answer three"],
    ]
    expert_specs = [
        {
            "expert_name": f"specialist_{idx}",
            "model_id": path,
            "positive_prompts": prompt_sets[idx],
        }
        for idx, path in enumerate(experts["qwen3"])
    ]
    eval_prompts = [
        "the quick brown fox",
        "hello world one two",
        "what is plus answer",
    ]

    ablation_cfg = {
        "experts": expert_specs,
        "prompts": eval_prompts,
        "dtype": "float32",
        "device": "cpu",
        "variants": [
            {
                "name": "trad_dare_ties_cal",
                "moe_method": "traditional",
                "num_experts_per_tok": 2,
                "shared_weights": "dare_ties",
                "base_expert": 0,
                "dare_drop_rate": 0.3,
                "ties_density": 0.5,
                "merge_seed": 42,
                "router_init": "random",
                "calibrate": "ridge",
                "ridge_alpha": 1.0,
            },
            {
                "name": "upcycle_qwen3_4x2",
                "upcycle": True,
                "model_id": experts["qwen3"][0],
                "num_splits": 4,
                "num_experts_per_tok": 2,
                "split_strategy": "importance",
                "shared_expert_splits": 0,
                "router_init": "random",
            },
            {
                "name": "trad_avg_base",
                "moe_method": "traditional",
                "num_experts_per_tok": 2,
                "shared_weights": "average",
                "router_init": "uniform",
            },
        ],
    }

    out_dir = tmp_path / "ablation_upcycle_dare_ties"
    report = run_ablation(ablation_cfg, output_dir=str(out_dir), device="cpu")

    json_path = Path(report["json_path"])
    csv_path = Path(report["csv_path"])
    md_path = Path(report["md_path"])
    assert json_path.is_file() and csv_path.is_file() and md_path.is_file()

    by_name = {v["name"]: v for v in report["variants"]}
    assert list(by_name.keys()) == [
        "trad_dare_ties_cal",
        "upcycle_qwen3_4x2",
        "trad_avg_base",
    ]

    for v in report["variants"]:
        assert Path(v["model_dir"]).is_dir()
        assert v["total_parameters"] > 0
        assert 0 < v["active_parameters"] < v["total_parameters"]
        assert v["disk_bytes"] > 0
        assert v["export_target"] == "Qwen3-MoE"
        assert 0.0 <= v["mean_entropy"] <= 1.0
        assert v["load_imbalance_cv"] >= 0.0
        assert v["tokens_per_sec"] > 0.0

    # DARE-TIES + ridge calibration variant checks
    dt = by_name["trad_dare_ties_cal"]
    assert dt["shared_weights"] == "dare_ties"
    assert dt["calibrate"] == "ridge"
    assert dt["router_init"] == "calibrated_ridge"
    assert isinstance(dt["calibration"], dict)
    dt_cfg = json.loads((Path(dt["model_dir"]) / "config.json").read_text(encoding="utf-8"))
    assert dt_cfg["shared_weights"] == "dare_ties"
    assert dt_cfg["router_init"] == "calibrated_ridge"

    # Upcycle variant checks
    up = by_name["upcycle_qwen3_4x2"]
    assert up["moe_method"] == "upcycle"
    assert up["num_experts"] == 4
    assert up["num_splits"] == 4
    assert up["num_experts_per_tok"] == 2
    assert up["split_strategy"] == "importance"
    up_cfg = json.loads((Path(up["model_dir"]) / "config.json").read_text(encoding="utf-8"))
    assert up_cfg["moe_method"] == "traditional"
    assert up_cfg["num_experts"] == 4
    assert up_cfg["upcycle_split_strategy"] == "importance"

    # JSON / CSV / Markdown report verification
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert [v["name"] for v in payload["variants"]] == list(by_name.keys())

    with open(csv_path, encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert [r["name"] for r in csv_rows] == list(by_name.keys())
    csv_by_name = {r["name"]: r for r in csv_rows}
    assert csv_by_name["trad_dare_ties_cal"]["shared_weights"] == "dare_ties"
    assert csv_by_name["upcycle_qwen3_4x2"]["moe_method"] == "upcycle"

    md_text = md_path.read_text(encoding="utf-8")
    assert "| trad_dare_ties_cal |" in md_text
    assert "| upcycle_qwen3_4x2 |" in md_text
    assert "dare_ties / cal:ridge" in md_text
    assert "importance (4x2)" in md_text
