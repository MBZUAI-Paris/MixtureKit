"""Tests for fine-grained dense-to-MoE sparse upcycling (MixtureKit.upcycle)."""

import json
import os

import pytest
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM

from MixtureKit import upcycle_dense_to_moe
from MixtureKit.cli import main as cli
from MixtureKit.export import export_native
from MixtureKit.upcycle import _partition_neurons, _score_mlp_neurons
from conftest import PROMPT, load


@pytest.mark.parametrize("family, native_arch", [("qwen3", "Qwen3MoeForCausalLM"), ("qwen2", "Qwen2MoeForCausalLM")])
@pytest.mark.parametrize("split_strategy", ["contiguous", "importance"])
@pytest.mark.parametrize("shared_expert_splits", [0, 1])
def test_upcycle_dense_to_moe_end_to_end(
    experts, tmp_path, family, native_arch, split_strategy, shared_expert_splits
):
    src_dir = experts[family][0]
    src_cfg = json.load(open(os.path.join(src_dir, "config.json"), encoding="utf-8"))
    orig_inter = src_cfg["intermediate_size"]  # 64 in conftest tiny experts

    # Keep orig_inter (64) evenly divisible by num_splits + shared_expert_splits (both == 4 -> sub_I = 16)
    num_splits = 4 if shared_expert_splits == 0 else 3
    top_k = 2
    expected_sub_i = orig_inter // (num_splits + shared_expert_splits)
    model_type = f"up_{family}_{split_strategy}_sh{shared_expert_splits}"
    out_dir = tmp_path / model_type

    returned = upcycle_dense_to_moe(
        src_dir,
        model_type,
        num_splits=num_splits,
        num_experts_per_tok=top_k,
        split_strategy=split_strategy,
        shared_expert_splits=shared_expert_splits,
        router_init="random",
        router_seed=17,
        torch_dtype=torch.float32,
        output_dir=str(out_dir),
    )
    assert returned == str(out_dir)

    # Checkpoint metadata and artifact contract
    assert (out_dir / "model.safetensors").is_file()
    assert (out_dir / f"modeling_{model_type}.py").is_file()
    assert (out_dir / f"configuration_{model_type}.py").is_file()
    assert (out_dir / "tokenizer.json").is_file()
    assert (out_dir / "generation_config.json").is_file()
    assert (out_dir / "mixturekit_config.json").is_file()

    cfg = json.load(open(out_dir / "config.json", encoding="utf-8"))
    assert cfg["moe_method"] == "traditional"
    assert cfg["model_type"] == model_type
    assert cfg["architectures"] == ["MixtureKitForCausalLM"]
    assert cfg["num_experts"] == num_splits
    assert cfg["num_experts_per_tok"] == top_k
    assert cfg["intermediate_size"] == expected_sub_i
    assert cfg["has_shared_expert"] is (shared_expert_splits == 1)
    assert cfg["expert_names"] == [f"split_{i}" for i in range(num_splits)]
    assert cfg["upcycle_split_strategy"] == split_strategy
    assert cfg["upcycle_source_intermediate_size"] == orig_inter

    mk_cfg = json.load(open(out_dir / "mixturekit_config.json", encoding="utf-8"))
    assert mk_cfg["num_splits"] == num_splits
    assert mk_cfg["intermediate_size"] == expected_sub_i
    assert mk_cfg["has_shared_expert"] is (shared_expert_splits == 1)

    # Load, verify finite logits, and verify cached generation == uncached generation
    model = load(str(out_dir)).eval()
    with torch.no_grad():
        logits = model(input_ids=PROMPT).logits
        assert logits.shape == (1, PROMPT.shape[1], src_cfg["vocab_size"])
        assert logits.isfinite().all()

        gen_kwargs = dict(max_new_tokens=6, do_sample=False, pad_token_id=0)
        cached_ids = model.generate(PROMPT, use_cache=True, **gen_kwargs)
        uncached_ids = model.generate(PROMPT, use_cache=False, **gen_kwargs)
        assert torch.equal(cached_ids, uncached_ids)

    # Native export verification
    native_dir = tmp_path / f"{model_type}_native"
    if family == "qwen3" and shared_expert_splits == 1:
        # Qwen3MoeForCausalLM does not support a shared expert (only Qwen2MoeForCausalLM does)
        with pytest.raises(ValueError, match="shared expert"):
            export_native(str(out_dir), str(native_dir), verify=True)
    else:
        exported = export_native(str(out_dir), str(native_dir), verify=True)
        assert exported == str(native_dir)

        native_cfg = json.load(open(native_dir / "config.json", encoding="utf-8"))
        assert native_cfg["architectures"] == [native_arch]
        assert "auto_map" not in native_cfg
        assert native_cfg["num_experts"] == num_splits
        assert native_cfg["moe_intermediate_size"] == expected_sub_i

        native_model = AutoModelForCausalLM.from_pretrained(
            str(native_dir), torch_dtype=torch.float32
        ).eval()
        assert type(native_model).__name__ == native_arch
        with torch.no_grad():
            native_logits = native_model(input_ids=PROMPT).logits
            assert (native_logits - logits).abs().max() < 1e-5
            assert torch.equal(
                native_model.generate(PROMPT, use_cache=True, **gen_kwargs),
                cached_ids,
            )


def test_partition_neurons_invariants_and_contiguous_reconstruction(experts, tmp_path):
    # Direct unit test of importance scoring + partitioning invariants
    torch.manual_seed(0)
    inter, hidden = 16, 8
    gate_w = torch.randn(inter, hidden)
    up_w = torch.randn(inter, hidden)
    down_w = torch.randn(hidden, inter)
    # Amplify neurons 3, 7, 11, 15 so they are strictly top-4
    top4 = torch.tensor([3, 7, 11, 15])
    gate_w[top4] *= 20.0

    scores = _score_mlp_neurons(gate_w, up_w, down_w)
    assert scores.shape == (inter,) and scores.dtype == torch.float32

    shared_idx, routed = _partition_neurons(
        intermediate_size=inter,
        num_splits=3,
        shared_expert_splits=1,
        split_strategy="importance",
        importance_scores=scores,
    )
    assert shared_idx is not None
    assert torch.equal(shared_idx, top4)
    all_idx = torch.cat([shared_idx, *routed])
    assert torch.equal(torch.sort(all_idx).values, torch.arange(inter))
    assert all(idx.shape == (4,) for idx in routed)

    # Contiguous slicing preserves exact source weights across experts
    src_dir = experts["qwen3"][0]
    out_dir = tmp_path / "up_contig_check"
    upcycle_dense_to_moe(
        src_dir,
        "up_contig_check",
        num_splits=4,
        num_experts_per_tok=2,
        split_strategy="contiguous",
        shared_expert_splits=0,
        torch_dtype=torch.float32,
        output_dir=str(out_dir),
    )
    with safe_open(os.path.join(src_dir, "model.safetensors"), framework="pt") as src_h:
        src_gate = src_h.get_tensor("model.layers.0.mlp.gate_proj.weight").float()
        src_down = src_h.get_tensor("model.layers.0.mlp.down_proj.weight").float()
    with safe_open(str(out_dir / "model.safetensors"), framework="pt") as dst_h:
        reconstructed_gate = torch.cat(
            [dst_h.get_tensor(f"model.layers.0.mlp.experts.{e}.gate_proj.weight") for e in range(4)],
            dim=0,
        )
        reconstructed_down = torch.cat(
            [dst_h.get_tensor(f"model.layers.0.mlp.experts.{e}.down_proj.weight") for e in range(4)],
            dim=1,
        )
    assert torch.equal(reconstructed_gate, src_gate)
    assert torch.equal(reconstructed_down, src_down)


def test_upcycle_router_init_modes_and_bias_buffer(experts, tmp_path):
    src_dir = experts["qwen3"][0]

    # router_init="uniform" + router_bias_update_speed > 0
    uniform_dir = tmp_path / "up_uniform_bias"
    upcycle_dense_to_moe(
        src_dir,
        "up_uniform_bias",
        num_splits=4,
        num_experts_per_tok=2,
        router_init="uniform",
        router_bias_update_speed=0.001,
        router_z_loss_coef=0.002,
        torch_dtype=torch.float32,
        output_dir=str(uniform_dir),
    )
    cfg = json.load(open(uniform_dir / "config.json", encoding="utf-8"))
    assert cfg["use_router_bias"] is True
    assert cfg["router_bias_update_speed"] == pytest.approx(0.001)
    assert cfg["router_z_loss_coef"] == pytest.approx(0.002)

    with safe_open(str(uniform_dir / "model.safetensors"), framework="pt") as h:
        gate = h.get_tensor("model.layers.0.mlp.gate.weight")
        bias = h.get_tensor("model.layers.0.mlp.e_score_correction_bias")
        assert gate.shape == (4, 32) and torch.count_nonzero(gate) == 0
        assert bias.shape == (4,) and bias.dtype == torch.float32 and torch.count_nonzero(bias) == 0

    model = load(str(uniform_dir)).eval()
    with torch.no_grad():
        assert model(input_ids=PROMPT).logits.isfinite().all()

    # router_init="none" omits gate.weight from safetensors
    none_dir = tmp_path / "up_none"
    upcycle_dense_to_moe(
        src_dir,
        "up_none",
        num_splits=4,
        num_experts_per_tok=2,
        router_init="none",
        torch_dtype=torch.float32,
        output_dir=str(none_dir),
    )
    with safe_open(str(none_dir / "model.safetensors"), framework="pt") as h:
        assert not any(k.endswith(".mlp.gate.weight") for k in h.keys())


def test_upcycle_validation_errors(experts, build, tmp_path):
    src_dir = experts["qwen3"][0]  # intermediate_size == 64

    # Non-divisible intermediate_size (64 % 3 != 0) with helpful suggestions
    with pytest.raises(ValueError, match="not divisible"):
        upcycle_dense_to_moe(
            src_dir,
            "bad_div_3",
            num_splits=3,
            num_experts_per_tok=2,
            shared_expert_splits=0,
            output_dir=str(tmp_path / "bad_div_3"),
        )

    # Non-divisible when shared_expert_splits=1 (64 % (4 + 1) != 0)
    with pytest.raises(ValueError, match="not divisible"):
        upcycle_dense_to_moe(
            src_dir,
            "bad_div_5",
            num_splits=4,
            num_experts_per_tok=2,
            shared_expert_splits=1,
            output_dir=str(tmp_path / "bad_div_5"),
        )

    # Invalid split_strategy
    with pytest.raises(ValueError, match="split_strategy"):
        upcycle_dense_to_moe(
            src_dir,
            "bad_strat",
            num_splits=4,
            split_strategy="unsupported_strategy",
            output_dir=str(tmp_path / "bad_strat"),
        )

    # num_splits < 2 (and bool rejected)
    for bad_splits in (1, 0, -2, True):
        with pytest.raises(ValueError, match="num_splits"):
            upcycle_dense_to_moe(
                src_dir,
                "bad_splits",
                num_splits=bad_splits,
                num_experts_per_tok=1,
                output_dir=str(tmp_path / "bad_splits"),
            )

    # shared_expert_splits > 1 (and negative / bool rejected)
    for bad_shared in (2, 3, -1, True):
        with pytest.raises(ValueError, match="shared_expert_splits"):
            upcycle_dense_to_moe(
                src_dir,
                "bad_shared",
                num_splits=4,
                num_experts_per_tok=2,
                shared_expert_splits=bad_shared,
                output_dir=str(tmp_path / "bad_shared"),
            )

    # num_experts_per_tok out of range
    with pytest.raises(ValueError, match="num_experts_per_tok"):
        upcycle_dense_to_moe(
            src_dir,
            "bad_topk",
            num_splits=4,
            num_experts_per_tok=5,
            output_dir=str(tmp_path / "bad_topk"),
        )

    # In-place overwrite protection
    with pytest.raises(ValueError, match="output_dir"):
        upcycle_dense_to_moe(
            src_dir,
            "bad_inplace",
            num_splits=4,
            num_experts_per_tok=2,
            output_dir=src_dir,
        )

    # Collision with built-in transformers model_type
    with pytest.raises(ValueError):
        upcycle_dense_to_moe(
            src_dir,
            "qwen3",
            num_splits=4,
            num_experts_per_tok=2,
            output_dir=str(tmp_path / "bad_collision"),
        )

    # Already-MoE checkpoint rejected
    moe_dir = build("traditional", experts["qwen3"], "qwen3trad_already")
    with pytest.raises(ValueError, match="already a MixtureKit MoE"):
        upcycle_dense_to_moe(
            moe_dir,
            "bad_reupcycle",
            num_splits=4,
            num_experts_per_tok=2,
            output_dir=str(tmp_path / "bad_reupcycle"),
        )


def test_upcycle_cli_json_and_shared_expert(experts, tmp_path, capsys):
    # 1. Standard upcycle via CLI with --json
    out_qwen3 = tmp_path / "cli_up_qwen3"
    capsys.readouterr()
    rc = cli([
        "upcycle",
        experts["qwen3"][0],
        "cli_up_qwen3",
        "--num-splits", "4",
        "--top-k", "2",
        "--strategy", "importance",
        "--router-init", "random",
        "--dtype", "float32",
        "--output", str(out_qwen3),
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["output_dir"] == str(out_qwen3)
    assert payload["model_type"] == "cli_up_qwen3"

    cfg = json.load(open(out_qwen3 / "config.json", encoding="utf-8"))
    assert cfg["num_experts"] == 4
    assert cfg["intermediate_size"] == 16
    assert cfg["has_shared_expert"] is False
    model = load(str(out_qwen3)).eval()
    with torch.no_grad():
        assert model(input_ids=PROMPT).logits.isfinite().all()

    # 2. Shared-expert upcycle via CLI with --json on Qwen2
    out_qwen2 = tmp_path / "cli_up_qwen2_shared"
    capsys.readouterr()
    rc = cli([
        "upcycle",
        experts["qwen2"][0],
        "cli_up_qwen2_shared",
        "--num-splits", "3",
        "--top-k", "2",
        "--strategy", "contiguous",
        "--shared-expert",
        "--dtype", "float32",
        "--output", str(out_qwen2),
        "--json",
    ])
    assert rc == 0
    payload2 = json.loads(capsys.readouterr().out)
    assert payload2["output_dir"] == str(out_qwen2)
    cfg2 = json.load(open(out_qwen2 / "config.json", encoding="utf-8"))
    assert cfg2["num_experts"] == 3
    assert cfg2["intermediate_size"] == 16
    assert cfg2["has_shared_expert"] is True

    # 3. Invalid non-divisible split exits non-zero
    with pytest.raises(SystemExit):
        cli([
            "upcycle",
            experts["qwen3"][0],
            "cli_up_bad_div",
            "--num-splits", "3",
            "--top-k", "2",
            "--dtype", "float32",
            "--output", str(tmp_path / "cli_up_bad_div"),
        ])
