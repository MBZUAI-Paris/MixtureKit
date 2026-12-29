"""Tests for MixtureKit.ablation (run_ablation, CLI ablate) and benchmark.profile_throughput."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml

import MixtureKit
from MixtureKit.ablation import default_variants, format_ablation_markdown, run_ablation
from MixtureKit.benchmark import count_parameters, profile_throughput, run as run_benchmark
from MixtureKit.cli import main as cli

PROMPTS = [
    "the quick brown fox",
    "hello world one two",
    "what is plus answer",
]


def _qwen3_experts_with_prompts(expert_paths):
    prompt_sets = [
        ["the quick brown fox", "fox jumps over lazy dog"],
        ["hello world one two", "three four hello world"],
        ["what is plus answer", "one plus two answer three"],
    ]
    return [
        {
            "expert_name": f"specialist_{idx}",
            "model_id": path,
            "positive_prompts": prompt_sets[idx],
        }
        for idx, path in enumerate(expert_paths)
    ]


def test_top_level_lazy_export_run_ablation():
    assert MixtureKit.run_ablation is run_ablation


def test_default_variants_helper():
    two = default_variants(2)
    assert [v["moe_method"] for v in two] == ["traditional", "btx", "bts"]
    assert two[0]["num_experts_per_tok"] == 2
    assert two[1]["num_experts_per_tok"] == 2

    one = default_variants(1, btx_router_layers=["mlp.gate_proj"])
    assert [v["moe_method"] for v in one] == ["traditional", "btx"]
    assert one[0]["num_experts_per_tok"] == 1
    assert one[1]["router_layers"] == ["mlp.gate_proj"]


def test_run_ablation_traditional_btx_bts_and_reports(experts, tmp_path):
    out_dir = tmp_path / "ablation_out"
    config = {
        "experts": _qwen3_experts_with_prompts(experts["qwen3"]),
        "prompts": PROMPTS,
        "dtype": "float32",
        "device": "cpu",
        "variants": [
            {
                "name": "trad_avg",
                "moe_method": "traditional",
                "num_experts_per_tok": 2,
                "shared_weights": "average",
                "router_init": "uniform",
            },
            {
                "name": "trad_ties_ridge",
                "moe_method": "traditional",
                "num_experts_per_tok": 2,
                "shared_weights": "ties",
                "base_expert": 0,
                "router_init": "random",
                "calibrate": "ridge",
                "ridge_alpha": 1.0,
            },
            {
                "name": "btx_short_layers",
                "moe_method": "btx",
                "num_experts_per_tok": 2,
                "router_layers": ["q_proj", "gate_proj", "up_proj", "down_proj"],
                "shared_weights": "average",
                "router_init": "uniform",
            },
            {
                "name": "bts_merge",
                "moe_method": "bts",
                "stitch_freq": 2,
            },
        ],
    }

    report = run_ablation(config, output_dir=str(out_dir), device="cpu")

    assert Path(report["output_dir"]) == out_dir
    json_path = Path(report["json_path"])
    csv_path = Path(report["csv_path"])
    md_path = Path(report["md_path"])
    assert json_path == out_dir / "ablation.json" and json_path.is_file()
    assert csv_path == out_dir / "ablation.csv" and csv_path.is_file()
    assert md_path == out_dir / "ablation.md" and md_path.is_file()

    variants = report["variants"]
    assert [v["name"] for v in variants] == [
        "trad_avg",
        "trad_ties_ridge",
        "btx_short_layers",
        "bts_merge",
    ]
    by_name = {v["name"]: v for v in variants}

    # Verify per-variant parameter counts, routing metrics, latency, and export eligibility
    for v in variants:
        assert Path(v["model_dir"]).is_dir()
        assert v["reused_checkpoint"] is False
        expected_total, expected_active = count_parameters(v["model_dir"])
        assert v["total_parameters"] == expected_total
        assert v["active_parameters"] == expected_active
        assert v["disk_bytes"] > 0
        assert 0.0 <= v["mean_entropy"] <= 1.0
        assert v["load_imbalance_cv"] >= 0.0
        assert isinstance(v["dead_experts"], list)
        assert v["num_dead_experts"] == len(v["dead_experts"])
        assert v["num_prompts"] == len(PROMPTS)
        assert v["num_tokens_profiled"] > 0
        assert v["latency_ms"] > 0.0
        assert v["ms_per_token"] > 0.0
        assert v["tokens_per_sec"] > 0.0

    # Traditional MoE on Qwen3: active < total, eligible for Qwen3-MoE export
    for name in ("trad_avg", "trad_ties_ridge"):
        v = by_name[name]
        assert v["active_parameters"] < v["total_parameters"]
        assert 0.0 < v["active_percent"] < 100.0
        assert v["export_target"] == "Qwen3-MoE"

    # Ridge-calibrated TIES variant records calibration summary and updated router_init
    ties_v = by_name["trad_ties_ridge"]
    assert ties_v["shared_weights"] == "ties"
    assert ties_v["calibrate"] == "ridge"
    assert isinstance(ties_v["calibration"], dict)
    assert ties_v["router_init"] == "calibrated_ridge"
    ties_cfg = json.loads((Path(ties_v["model_dir"]) / "config.json").read_text(encoding="utf-8"))
    assert ties_cfg["router_init"] == "calibrated_ridge"

    # BTX variant: short router_layers resolved to block-relative paths; active < total; no native export
    btx_v = by_name["btx_short_layers"]
    assert btx_v["active_parameters"] < btx_v["total_parameters"]
    assert btx_v["export_target"] == "none"
    btx_cfg = json.loads((Path(btx_v["model_dir"]) / "config.json").read_text(encoding="utf-8"))
    assert set(btx_cfg["router_layers"]) == {
        "self_attn.q_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    }

    # BTS variant: all parameters active; no native export
    bts_v = by_name["bts_merge"]
    assert bts_v["active_parameters"] == bts_v["total_parameters"]
    assert bts_v["active_percent"] == pytest.approx(100.0)
    assert bts_v["export_target"] == "none"

    # Verify ablation.json contents
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["device"] == "cpu"
    assert payload["dtype"] == "float32"
    assert payload["prompts"] == PROMPTS
    assert len(payload["variants"]) == 4
    assert [v["name"] for v in payload["variants"]] == [v["name"] for v in variants]

    # Verify ablation.csv contents
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    expected_csv_cols = {
        "name",
        "moe_method",
        "total_parameters",
        "active_parameters",
        "mean_entropy",
        "tokens_per_sec",
        "export_target",
    }
    assert expected_csv_cols <= set(rows[0].keys())
    csv_by_name = {r["name"]: r for r in rows}
    assert csv_by_name["trad_avg"]["export_target"] == "Qwen3-MoE"
    assert csv_by_name["trad_ties_ridge"]["calibrate"] == "ridge"
    assert int(csv_by_name["bts_merge"]["total_parameters"]) == bts_v["total_parameters"]
    assert float(csv_by_name["trad_avg"]["tokens_per_sec"]) == pytest.approx(
        by_name["trad_avg"]["tokens_per_sec"]
    )

    # Verify ablation.md contents
    md_text = md_path.read_text(encoding="utf-8")
    assert md_text == report["markdown"]
    assert "# MixtureKit Ablation Study" in md_text
    for name in ("trad_avg", "trad_ties_ridge", "btx_short_layers", "bts_merge"):
        assert f"| {name} |" in md_text
    assert "Qwen3-MoE" in md_text
    assert "cal:ridge" in md_text
    assert "tok/s" in md_text

    # Re-running on the same output_dir reuses built (and already-calibrated) checkpoints
    resumed = run_ablation(config, output_dir=str(out_dir), device="cpu")
    assert all(v["reused_checkpoint"] is True for v in resumed["variants"])
    assert resumed["variants"][1]["calibration"] is None

    # Passing force=True rebuilds from scratch
    forced_cfg = {**config, "force": True, "variants": [config["variants"][0]]}
    forced = run_ablation(forced_cfg, output_dir=str(out_dir), device="cpu")
    assert forced["variants"][0]["reused_checkpoint"] is False


def test_format_ablation_markdown_escaping():
    md = format_ablation_markdown(
        [
            {
                "name": "var|1",
                "moe_method": "traditional",
                "shared_weights": "average",
                "router_init": "uniform",
                "calibrate": None,
                "total_parameters": 2_000_000,
                "active_parameters": 1_500_000,
                "active_percent": 75.0,
                "disk_bytes": 4_000_000,
                "export_target": "Qwen3-MoE",
                "mean_entropy": 0.912,
                "load_imbalance_cv": 0.05,
                "dead_experts": ["expert_2"],
                "ms_per_token": 1.25,
                "tokens_per_sec": 800.0,
            }
        ],
        num_prompts=3,
        device="cpu",
        dtype="float32",
    )
    assert "| var\\|1 |" in md
    assert "1 (expert_2)" in md
    assert "3 prompts" in md


def test_cli_ablate_json_and_default_variants(experts, tmp_path, capsys):
    # Omit `variants` in YAML to also verify automatic Traditional + BTX + BTS defaults
    cfg = {
        "experts": _qwen3_experts_with_prompts(experts["qwen3"]),
        "prompts": PROMPTS[:2],
        "dtype": "float32",
    }
    yaml_path = tmp_path / "ablation.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out_dir = tmp_path / "cli_out"

    rc = cli(["ablate", str(yaml_path), "--output", str(out_dir), "--device", "cpu", "--json"])
    assert rc == 0

    captured = capsys.readouterr()
    # Stdout must be clean JSON (build progress logs redirected to stderr)
    parsed = json.loads(captured.out)
    assert Path(parsed["output_dir"]) == out_dir
    assert [v["name"] for v in parsed["variants"]] == ["traditional", "btx", "bts"]
    assert Path(parsed["json_path"]).is_file()
    assert Path(parsed["csv_path"]).is_file()
    assert Path(parsed["md_path"]).is_file()
    assert parsed["variants"][0]["export_target"] == "Qwen3-MoE"
    assert all(v["tokens_per_sec"] > 0 for v in parsed["variants"])

    # Non-JSON mode prints the Markdown report (reusing checkpoints just built)
    rc_md = cli(["ablate", str(yaml_path), "--output", str(out_dir), "--device", "cpu"])
    assert rc_md == 0
    md_stdout = capsys.readouterr().out
    assert "# MixtureKit Ablation Study" in md_stdout
    assert "| traditional |" in md_stdout


def test_profile_throughput_dense_and_moe(experts, build):
    dense_path = experts["qwen3"][0]
    moe_path = build("traditional", experts["qwen3"], "qwen3_tp_trad")

    dense_tp = profile_throughput(
        dense_path,
        prompt="the quick brown fox",
        num_tokens=6,
        device="cpu",
        dtype="float32",
    )
    assert set(dense_tp.keys()) == {
        "tokens_per_sec",
        "latency_ms",
        "ms_per_token",
        "num_tokens",
        "device",
    }
    assert dense_tp["tokens_per_sec"] > 0.0
    assert dense_tp["latency_ms"] > 0.0
    assert dense_tp["ms_per_token"] > 0.0
    assert dense_tp["num_tokens"] == 6
    assert dense_tp["device"] == "cpu"

    moe_tp = profile_throughput(
        moe_path,
        prompt="hello world",
        num_tokens=4,
        device="cpu",
        dtype="float32",
    )
    assert moe_tp["tokens_per_sec"] > 0.0
    assert moe_tp["latency_ms"] > 0.0
    assert moe_tp["ms_per_token"] > 0.0
    assert moe_tp["num_tokens"] == 4
    assert moe_tp["device"] == "cpu"

    # Validation errors on bad inputs
    with pytest.raises(ValueError):
        profile_throughput("", device="cpu")
    with pytest.raises(ValueError):
        profile_throughput(dense_path, prompt="   ", device="cpu")
    with pytest.raises(ValueError):
        profile_throughput(dense_path, num_tokens=0, device="cpu")
    with pytest.raises(ValueError):
        profile_throughput(dense_path, num_tokens=True, device="cpu")


def test_benchmark_run_with_profile_throughput_column_and_cache(experts, tmp_path):
    tp_calls = []

    def fake_eval(model_id, settings):
        return {"arc": {"acc_norm,none": 0.6}}

    def real_or_tracked_tp(model_id, **kwargs):
        tp_calls.append(model_id)
        return profile_throughput(
            model_id,
            prompt=kwargs.get("prompt", "the quick"),
            num_tokens=kwargs.get("num_tokens", 4),
            device="cpu",
            dtype="float32",
        )

    cfg = {
        "models": [{"name": "qwen3_0", "model_id": experts["qwen3"][0]}],
        "tasks": ["arc"],
        "profile_throughput": True,
        "throughput_prompt": "the quick brown",
        "throughput_tokens": 4,
        "device": "cpu",
        "output": str(tmp_path / "bench_tp.md"),
    }
    md = run_benchmark(
        cfg,
        evaluate=fake_eval,
        parameters=lambda _: (1_000_000, 1_000_000),
        throughput=real_or_tracked_tp,
    )
    assert "| Model | Parameters | Active | arc (acc_norm) | tok/s |" in md
    cached = json.loads((tmp_path / "bench_tp.json").read_text(encoding="utf-8"))
    assert cached["qwen3_0"]["throughput"]["tokens_per_sec"] > 0.0
    assert tp_calls == [experts["qwen3"][0]]

    # Second run reuses cached throughput without re-profiling
    run_benchmark(
        cfg,
        evaluate=fake_eval,
        parameters=lambda _: (1_000_000, 1_000_000),
        throughput=real_or_tracked_tp,
    )
    assert tp_calls == [experts["qwen3"][0]]
