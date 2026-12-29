"""Tests for expert utilization analysis and dead-expert pruning (MixtureKit.prune & `mixturekit prune`)."""

import json

import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file

from MixtureKit import build_moe
from MixtureKit.cli import main as cli
from MixtureKit.prune import analyze_experts, prune_experts
from conftest import PROMPT, load, moe_config

EVAL_PROMPTS = [
    "the quick brown fox jumps over lazy dog",
    "what is one plus two answer is three",
    "hello world quick brown fox four",
]


def _read_weights(path):
    weights = {}
    for file in sorted(path.glob("*.safetensors")):
        weights.update(load_file(str(file)))
    return weights


def _build_dead_expert_checkpoint(experts, out_dir, method="traditional", dead_idx=1):
    """
    Builds a 3-expert top-1 MoE checkpoint whose routers mathematically guarantee
    `dead_idx` receives 0% routing load on non-degenerate inputs:
    row_a = +v, row_dead = 0, row_b = -v => max(x@v, -x@v) = |x@v| > 0 = x@0.
    """
    cfg = moe_config(
        method,
        f"dead_{method}",
        experts["llama"],
        num_experts_per_tok=1,
        router_init="uniform",
    )
    build_moe(cfg, torch_dtype=torch.float32, output_dir=str(out_dir))

    weights = _read_weights(out_dir)
    live = [i for i in range(3) if i != dead_idx]
    for key in list(weights):
        if key.endswith(".gate.weight"):
            w = torch.zeros_like(weights[key])
            v = torch.linspace(1.0, 2.0, w.shape[1], dtype=w.dtype)
            w[live[0]] = v
            w[dead_idx] = 0.0
            w[live[1]] = -v
            weights[key] = w
    save_file(weights, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    return out_dir


def test_analyze_experts_metrics_and_dead_detection(experts, tmp_path):
    src = _build_dead_expert_checkpoint(experts, tmp_path / "dead_trad", method="traditional", dead_idx=1)

    report = analyze_experts(str(src), EVAL_PROMPTS, threshold=0.01, device="cpu")
    assert report["model_dir"] == str(src)
    assert report["moe_method"] == "traditional"
    assert report["experts"] == ["expert_0", "expert_1", "expert_2"]
    assert report["num_prompts"] == len(EVAL_PROMPTS)
    assert report["threshold"] == pytest.approx(0.01)
    assert sum(report["expert_load"].values()) == pytest.approx(1.0, abs=1e-5)
    assert 0.0 <= report["mean_entropy"] <= 1.0
    assert report["expert_load"]["expert_1"] == pytest.approx(0.0, abs=1e-6)
    assert report["dead_experts"] == ["expert_1"]

    # Validation errors
    with pytest.raises(ValueError, match="prompts"):
        analyze_experts(str(src), [], device="cpu")
    with pytest.raises(ValueError, match="threshold"):
        analyze_experts(str(src), EVAL_PROMPTS, threshold=1.5, device="cpu")
    with pytest.raises(ValueError, match="max_length"):
        analyze_experts(str(src), EVAL_PROMPTS, max_length=0, device="cpu")


@pytest.mark.parametrize("method,drop_spec", [("traditional", ["expert_1"]), ("btx", [1])])
def test_prune_experts_explicit_drop_reindexes_slices_and_clamps_topk(experts, tmp_path, method, drop_spec):
    src = tmp_path / f"src_{method}"
    # num_experts_per_tok=3 on 3 experts -> pruning 1 expert must clamp num_experts_per_tok to 2
    # Also enable router_bias_update_speed > 0 so e_score_correction_bias is stored and sliced too.
    cfg = moe_config(
        method,
        f"prune_{method}",
        experts["qwen3"],
        num_experts_per_tok=3,
        router_init="random",
        router_seed=42,
        router_bias_update_speed=0.01,
    )
    build_moe(cfg, torch_dtype=torch.float32, output_dir=str(src))

    # Stamp distinct bias values so we can verify exact row slicing [0, 2]
    src_weights = _read_weights(src)
    for key in list(src_weights):
        if key.endswith(".e_score_correction_bias"):
            src_weights[key] = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
    save_file(src_weights, str(src / "model.safetensors"), metadata={"format": "pt"})

    out = tmp_path / f"pruned_{method}"
    summary = prune_experts(str(src), str(out), drop_experts=drop_spec)
    assert summary == {
        "output_dir": str(out),
        "kept_experts": ["expert_0", "expert_2"],
        "dropped_experts": ["expert_1"],
        "old_num_experts": 3,
        "new_num_experts": 2,
        "num_experts_per_tok": 2,
        "dry_run": False,
    }

    # Check updated configs
    pruned_cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert pruned_cfg["num_experts"] == 2
    assert pruned_cfg["num_experts_per_tok"] == 2
    assert pruned_cfg["expert_names"] == ["expert_0", "expert_2"]
    assert len(pruned_cfg["expert_model_ids"]) == 2

    mk_cfg = json.loads((out / "mixturekit_config.json").read_text(encoding="utf-8"))
    assert [e["expert_name"] for e in mk_cfg["experts"]] == ["expert_0", "expert_2"]
    assert mk_cfg["num_experts_per_tok"] == 2

    # Check weight slicing and contiguous re-indexing
    pruned_weights = _read_weights(out)
    if method == "traditional":
        assert "model.layers.0.mlp.experts.2.up_proj.weight" not in pruned_weights
        assert torch.equal(
            pruned_weights["model.layers.0.mlp.experts.0.up_proj.weight"],
            src_weights["model.layers.0.mlp.experts.0.up_proj.weight"],
        )
        assert torch.equal(
            pruned_weights["model.layers.0.mlp.experts.1.up_proj.weight"],
            src_weights["model.layers.0.mlp.experts.2.up_proj.weight"],
        )
        gate_key = "model.layers.0.mlp.gate.weight"
        bias_key = "model.layers.0.mlp.e_score_correction_bias"
    else:
        assert "model.layers.0.mlp.up_proj.experts.expert_2.weight" not in pruned_weights
        assert torch.equal(
            pruned_weights["model.layers.0.mlp.up_proj.experts.expert_0.weight"],
            src_weights["model.layers.0.mlp.up_proj.experts.expert_0.weight"],
        )
        assert torch.equal(
            pruned_weights["model.layers.0.mlp.up_proj.experts.expert_1.weight"],
            src_weights["model.layers.0.mlp.up_proj.experts.expert_2.weight"],
        )
        gate_key = "model.layers.0.mlp.up_proj.gate.weight"
        bias_key = "model.layers.0.mlp.up_proj.e_score_correction_bias"

    assert torch.equal(pruned_weights[gate_key], src_weights[gate_key][[0, 2]])
    assert torch.allclose(pruned_weights[bias_key], torch.tensor([0.1, 0.3], dtype=torch.float32))

    # Pruned model reloads cleanly with 0 missing / 0 unexpected keys and runs forward pass
    model, info = load(str(out), output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert model.config.num_experts == 2
    assert model.config.num_experts_per_tok == 2
    with torch.no_grad():
        logits = model.eval()(input_ids=PROMPT).logits
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("method", ["traditional", "btx"])
def test_prune_experts_auto_dead_detection_and_dry_run(experts, tmp_path, method):
    src = _build_dead_expert_checkpoint(experts, tmp_path / f"auto_{method}", method=method, dead_idx=1)
    out = tmp_path / f"auto_pruned_{method}"

    # Dry-run computes plan without writing files
    plan = prune_experts(
        str(src),
        str(out),
        prompts=EVAL_PROMPTS,
        threshold=0.01,
        device="cpu",
        dry_run=True,
    )
    assert plan["dry_run"] is True
    assert plan["dropped_experts"] == ["expert_1"]
    assert plan["kept_experts"] == ["expert_0", "expert_2"]
    assert plan["old_num_experts"] == 3 and plan["new_num_experts"] == 2
    assert not out.exists()

    # Actual execution writes a valid, reloadable 2-expert checkpoint
    result = prune_experts(
        str(src),
        str(out),
        prompts=EVAL_PROMPTS,
        threshold=0.01,
        device="cpu",
        dry_run=False,
    )
    assert result["dry_run"] is False
    assert result["dropped_experts"] == ["expert_1"]
    model, info = load(str(out), output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    with torch.no_grad():
        assert torch.isfinite(model.eval()(input_ids=PROMPT).logits).all()


def test_prune_experts_validation_errors(experts, build, tmp_path):
    trad = build("traditional", experts["llama"], "llamatraditional")
    bts = build("bts", experts["llama"], "llamabts")

    # Dropping below 2 experts must raise ValueError
    with pytest.raises(ValueError, match="at least 2 experts"):
        prune_experts(trad, str(tmp_path / "too_few"), drop_experts=[0, 1])

    # BTS unsupported
    with pytest.raises(ValueError, match="BTS"):
        prune_experts(bts, str(tmp_path / "bts_out"), drop_experts=[1])

    # Neither / both of drop_experts and prompts
    with pytest.raises(ValueError, match="either drop_experts or prompts"):
        prune_experts(trad, str(tmp_path / "neither"))
    with pytest.raises(ValueError, match="not both"):
        prune_experts(trad, str(tmp_path / "both"), drop_experts=[0], prompts=EVAL_PROMPTS)

    # Same directory as source
    with pytest.raises(ValueError, match="different directory"):
        prune_experts(trad, trad, drop_experts=[0])

    # Unknown expert or out-of-range index
    with pytest.raises(ValueError, match="Unknown expert"):
        prune_experts(trad, str(tmp_path / "bad_name"), drop_experts=["nonexistent"])
    with pytest.raises(ValueError, match="out of range"):
        prune_experts(trad, str(tmp_path / "bad_idx"), drop_experts=[9])


def test_prune_cli_and_top_level_exports(experts, tmp_path, capsys):
    from MixtureKit import analyze_experts as top_analyze
    from MixtureKit import prune_experts as top_prune

    assert top_analyze is analyze_experts
    assert top_prune is prune_experts

    src = _build_dead_expert_checkpoint(experts, tmp_path / "cli_dead", method="traditional", dead_idx=1)
    capsys.readouterr()  # discard build_moe progress output

    prompts_txt = tmp_path / "prompts.txt"
    prompts_txt.write_text("\n".join(EVAL_PROMPTS) + "\n", encoding="utf-8")
    prompts_yaml = tmp_path / "prompts.yaml"
    prompts_yaml.write_text(yaml.safe_dump({"prompts": EVAL_PROMPTS}), encoding="utf-8")

    # 1) Analyze-only mode (no --output, with --prompts)
    assert cli(["prune", str(src), "--prompts", str(prompts_txt), "--device", "cpu", "--json"]) == 0
    analysis = json.loads(capsys.readouterr().out)
    assert analysis["dead_experts"] == ["expert_1"]
    assert analysis["num_prompts"] == len(EVAL_PROMPTS)

    # 2) Dry-run mode with explicit --drop
    assert cli(["prune", str(src), "--drop", "1", "--dry-run"]) == 0
    dry_stdout = capsys.readouterr().out
    assert "dry-run" in dry_stdout and "expert_1" in dry_stdout

    # 3) Auto-prune via --prompts YAML + --output + --json
    out_auto = tmp_path / "cli_pruned_auto"
    assert (
        cli(
            [
                "prune",
                str(src),
                "--prompts",
                str(prompts_yaml),
                "--threshold",
                "0.01",
                "--output",
                str(out_auto),
                "--device",
                "cpu",
                "--json",
            ]
        )
        == 0
    )
    auto_res = json.loads(capsys.readouterr().out)
    assert auto_res["new_num_experts"] == 2
    assert auto_res["dropped_experts"] == ["expert_1"]
    reloaded, info = load(str(out_auto), output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    with torch.no_grad():
        assert torch.isfinite(reloaded.eval()(input_ids=PROMPT).logits).all()

    # 4) Explicit --drop by name + --output
    out_drop = tmp_path / "cli_pruned_drop"
    assert cli(["prune", str(src), "--output", str(out_drop), "--drop", "expert_1"]) == 0
    drop_stdout = capsys.readouterr().out
    assert "pruned model:" in drop_stdout and "3 -> 2" in drop_stdout

    # 5) Error exits cleanly
    with pytest.raises(SystemExit):
        cli(["prune", str(src), "--drop", "0"])  # missing --output without --dry-run
    with pytest.raises(SystemExit):
        cli(["prune", str(src), "--output", str(tmp_path / "fail"), "--drop", "0", "1"])  # < 2 left
