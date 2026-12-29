"""Tests for MixtureKit.inspect: dry-run config inspection, checkpoint inspection, and doctor."""

import json
import shutil

import pytest
import torch
import yaml

from MixtureKit import build_moe
from MixtureKit.cli import main as cli
from MixtureKit.export import export_native
from MixtureKit.inspect import (
    doctor_report,
    format_doctor_report,
    format_inspect_report,
    inspect_checkpoint,
    inspect_config,
    inspect_target,
)
from conftest import load, moe_config


@pytest.mark.parametrize("method", ["btx", "traditional", "bts"])
def test_inspect_config_on_dict_and_yaml(experts, tmp_path, method):
    cfg = moe_config(method, f"insp_{method}", experts["llama"])
    report = inspect_config(cfg, dtype="float32")
    assert report["kind"] == "config"
    assert report["moe_method"] == method
    assert report["base_model_class"] == "LlamaForCausalLM"
    assert report["total_parameters"] > 0
    assert report["estimated_disk_bytes"] > 0
    assert report["estimated_shards"] >= 1
    assert report["estimated_peak_streaming_ram_bytes"] > 0
    if method == "bts":
        assert report["active_parameters"] == report["total_parameters"]
        assert report["export_target"] == "none"
    else:
        assert report["active_parameters"] < report["total_parameters"]
        assert report["export_target"] == ("Mixtral" if method == "traditional" else "none")

    yaml_path = tmp_path / f"{method}.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    via_target = inspect_target(str(yaml_path), dtype="float32")
    assert via_target["total_parameters"] == report["total_parameters"]
    formatted = format_inspect_report(via_target)
    assert "dry-run" in formatted and method in formatted


def test_inspect_config_qwen2_and_new_options(experts):
    cfg = {
        "moe_method": "traditional",
        "model_type": "inspq2",
        "num_experts_per_tok": 2,
        "experts": [
            {"expert_name": "e0", "model_id": experts["qwen2"][0], "positive_prompts": ["hello"]},
            {"expert_name": "e1", "model_id": experts["qwen2"][1], "positive_prompts": ["world"]},
        ],
        "shared_weights": "slerp",
        "router_init": "cheap_embed",
        "shared_expert": 0,
    }
    report = inspect_config(cfg, dtype="bfloat16")
    assert report["export_target"] == "Qwen2-MoE"
    assert report["shared_weights"] == "slerp"
    assert report["router_init"] == "cheap_embed"
    assert report["has_shared_expert"] is True


def test_inspect_checkpoint_states_and_native_export(experts, build, tmp_path):
    # 1) Fresh BTX merge (no stored routers)
    btx_dir = build("btx", experts["llama"], "llamabtx")
    rep = inspect_checkpoint(btx_dir)
    assert rep["kind"] == "checkpoint"
    assert rep["is_mixturekit"] is True
    assert rep["moe_method"] == "btx"
    assert rep["has_stored_routers"] is False
    assert rep["mixturekit_trained"] is False
    assert rep["active_parameters"] < rep["total_parameters"]
    assert rep["portability"]["needs_upgrade"] is False
    assert "Checkpoint:" in format_inspect_report(rep)

    # 2) Pre-1.1 checkpoint flags needs_upgrade=True
    old = tmp_path / "pre11"
    shutil.copytree(btx_dir, old)
    cfg = json.loads((old / "config.json").read_text(encoding="utf-8"))
    cfg.pop("base_model_class")
    (old / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    old_rep = inspect_checkpoint(str(old))
    assert old_rep["portability"]["needs_upgrade"] is True
    assert any("upgrade" in w for w in old_rep["warnings"])

    # 3) Native exported Mixtral checkpoint
    trad_dir = build("traditional", experts["llama"], "llamatraditional")
    trained = tmp_path / "trained"
    load(trad_dir).save_pretrained(trained)
    native = tmp_path / "mixtral"
    export_native(str(trained), str(native))
    nat_rep = inspect_checkpoint(str(native))
    assert nat_rep["is_mixturekit"] is False
    assert nat_rep["active_parameters"] < nat_rep["total_parameters"]

    # 4) LoRA adapter dir and missing dir raise clear ValueErrors
    lora_dir = tmp_path / "lora"
    lora_dir.mkdir()
    (lora_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="LoRA"):
        inspect_checkpoint(str(lora_dir))
    with pytest.raises(ValueError, match="does not exist"):
        inspect_checkpoint(str(tmp_path / "nonexistent"))


def test_doctor_report_and_cli_json(monkeypatch, capsys):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    diag = doctor_report()
    assert diag["hf_hub"]["status"] == "offline"
    assert diag["devices"]["cpu"] is True
    assert set(diag["extras"]) == {"train", "bench", "vis"}
    formatted = format_doctor_report(diag)
    assert "MixtureKit environment diagnostics:" in formatted

    assert cli(["doctor", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["python_version"] == diag["python_version"]
    assert parsed["hf_hub"]["status"] == "offline"


def test_cli_build_dry_run_inspect_and_upgrade(experts, tmp_path, capsys):
    cfg = moe_config("traditional", "clidry", experts["qwen2"])
    cfg_file = tmp_path / "qwen2.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out_dir = tmp_path / "should_not_exist"

    assert cli(["build", str(cfg_file), "--output", str(out_dir), "--dtype", "float32", "--dry-run"]) == 0
    assert not out_dir.exists()
    assert "Qwen2-MoE" in capsys.readouterr().out

    # Build for real, then inspect checkpoint via CLI --json and run upgrade
    real_out = tmp_path / "built"
    build_moe(cfg, torch_dtype=torch.float32, output_dir=str(real_out))
    capsys.readouterr()  # flush build_moe stdout before capturing JSON output
    assert cli(["inspect", str(real_out), "--json"]) == 0
    ckpt_json = json.loads(capsys.readouterr().out)
    assert ckpt_json["kind"] == "checkpoint"
    assert ckpt_json["export_target"] == "Qwen2-MoE"
    assert cli(["upgrade", str(real_out)]) == 0
