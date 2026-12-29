"""Tests for closed-form router calibration (MixtureKit.calibrate and `mixturekit calibrate`)."""

import json
import shutil

import pytest
import torch
import yaml
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

from MixtureKit import build_moe
from MixtureKit.calibrate import calibrate_routers, load_calibration_prompts
from MixtureKit.cli import main as cli
from MixtureKit.export import export_native
from conftest import PROMPT, load, moe_config

# Distinct synthetic prompts composed from the tiny local tokenizer vocabulary (conftest.WORDS)
DOMAIN_PROMPTS = {
    "expert_0": [
        "the quick brown fox",
        "brown fox jumps over lazy dog",
        "quick fox jumps over the dog",
    ],
    "expert_1": [
        "what is one plus two",
        "answer is three plus four",
        "one plus three answer four",
    ],
    "expert_2": [
        "hello world hello",
        "hello world quick hello",
        "world hello world",
    ],
}


def _read_weights(path):
    weights = {}
    for file in sorted(path.glob("*.safetensors")):
        weights.update(load_file(str(file)))
    return weights


def test_load_calibration_prompts_all_formats_and_validation(tmp_path):
    names = ["math", "code", "chat"]

    # 1) Direct dict with expert names (ignores empty/whitespace prompts)
    from_dict = load_calibration_prompts(
        {"math": ["1+1", "   "], "code": ["def f(): pass"], "chat": ["hello"]},
        names,
    )
    assert from_dict == {"math": ["1+1"], "code": ["def f(): pass"], "chat": ["hello"]}

    # 2) Dict keyed by integer indices and numeric strings
    from_idx = load_calibration_prompts(
        {0: ["1+1"], "1": ["def f(): pass"], 2: ["hello"]},
        names,
    )
    assert from_idx == from_dict

    # 3) YAML mapping
    yaml_map = tmp_path / "prompts.yaml"
    yaml_map.write_text(yaml.safe_dump(from_dict), encoding="utf-8")
    assert load_calibration_prompts(yaml_map, names) == from_dict

    # 4) YML MixtureKit build config with positive_prompts
    yml_cfg = tmp_path / "build.yml"
    yml_cfg.write_text(
        yaml.safe_dump(
            {
                "moe_method": "traditional",
                "model_type": "demo",
                "experts": [
                    {"expert_name": "math", "model_id": "a", "positive_prompts": ["1+1"]},
                    {"expert_name": "code", "model_id": "b", "positive_prompts": ["def f(): pass"]},
                    {"expert_name": "chat", "model_id": "c", "positive_prompts": ["hello"]},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert load_calibration_prompts(yml_cfg, names) == from_dict

    # 5) JSON mapping
    json_file = tmp_path / "prompts.json"
    json_file.write_text(json.dumps(from_dict), encoding="utf-8")
    assert load_calibration_prompts(json_file, names) == from_dict

    # 6) JSONL (supports names, indices, and blank lines)
    jsonl_file = tmp_path / "prompts.jsonl"
    jsonl_file.write_text(
        "\n".join(
            [
                json.dumps({"expert": "math", "text": "1+1"}),
                "",
                json.dumps({"expert": 1, "text": "def f(): pass"}),
                json.dumps({"expert": "2", "text": "hello"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert load_calibration_prompts(jsonl_file, names) == from_dict

    # Validation errors
    with pytest.raises(ValueError, match="Missing non-empty calibration prompts"):
        load_calibration_prompts({"math": ["1+1"], "code": ["   "], "chat": ["hi"]}, names)
    with pytest.raises(ValueError, match="Unknown expert"):
        load_calibration_prompts({"unknown": ["x"]}, names)
    bad_ext = tmp_path / "prompts.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported calibration data format"):
        load_calibration_prompts(bad_ext, names)
    with pytest.raises(ValueError, match="not found"):
        load_calibration_prompts(tmp_path / "missing.yaml", names)


@pytest.mark.parametrize("moe_method", ["traditional", "btx"])
@pytest.mark.parametrize("calib_method", ["ridge", "prototype"])
def test_calibrate_routers_output_dir_and_in_place(experts, build, tmp_path, moe_method, calib_method):
    src = tmp_path / f"src_{moe_method}_{calib_method}"
    shutil.copytree(build(moe_method, experts["qwen3"], f"qwen3{moe_method}"), src)
    out = tmp_path / f"out_{moe_method}_{calib_method}"

    # 1) Calibration into a separate output_dir leaves source untouched
    summary = calibrate_routers(
        str(src),
        DOMAIN_PROMPTS,
        method=calib_method,
        ridge_alpha=1.0,
        output_dir=str(out),
        device="cpu",
        dtype=torch.float32,
    )
    assert summary["output_dir"] == str(out)
    assert summary["method"] == calib_method
    assert summary["num_experts"] == 3
    assert summary["prompts_per_expert"] == {"expert_0": 3, "expert_1": 3, "expert_2": 3}
    expected_layers = 4 if moe_method == "traditional" else 16
    assert summary["num_layers_calibrated"] == expected_layers
    assert summary["mean_train_accuracy"] >= 0.85

    # Source checkpoint still unmarked
    src_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    assert not src_cfg.get("mixturekit_trained")

    # Calibrated checkpoint metadata and saved gates
    out_cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert out_cfg["mixturekit_trained"] is True
    assert out_cfg["router_init"] == f"calibrated_{calib_method}"

    weights = _read_weights(out)
    gate_keys = [k for k in weights if k.endswith(".gate.weight")]
    assert len(gate_keys) == expected_layers
    for key in gate_keys:
        assert torch.isfinite(weights[key]).all()

    model, info = load(str(out), output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    with torch.no_grad():
        assert torch.isfinite(model.eval()(input_ids=PROMPT).logits).all()

    # 2) In-place calibration updates src atomically
    inplace_summary = calibrate_routers(
        str(src),
        DOMAIN_PROMPTS,
        method=calib_method,
        output_dir=None,
        device="cpu",
        dtype=torch.float32,
    )
    assert inplace_summary["output_dir"] == str(src)
    assert inplace_summary["num_layers_calibrated"] == expected_layers
    updated_src_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    assert updated_src_cfg["mixturekit_trained"] is True
    assert updated_src_cfg["router_init"] == f"calibrated_{calib_method}"

    reloaded_src, src_info = load(str(src), output_loading_info=True)
    assert not src_info["missing_keys"] and not src_info["unexpected_keys"]
    with torch.no_grad():
        assert torch.isfinite(reloaded_src.eval()(input_ids=PROMPT).logits).all()


def test_calibrate_routers_defaults_to_mixturekit_config_positive_prompts(experts, tmp_path):
    model_dir = tmp_path / "built_with_prompts"
    cfg = moe_config("traditional", "caldefault", experts["llama"])
    for idx, entry in enumerate(cfg["experts"]):
        entry["positive_prompts"] = DOMAIN_PROMPTS[f"expert_{idx}"]
    build_moe(cfg, torch_dtype=torch.float32, output_dir=str(model_dir))

    summary = calibrate_routers(str(model_dir), data=None, method="ridge", device="cpu", dtype=torch.float32)
    assert summary["num_layers_calibrated"] == 4
    assert summary["mean_train_accuracy"] >= 0.85
    saved_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["mixturekit_trained"] is True
    assert saved_cfg["router_init"] == "calibrated_ridge"


def test_calibrated_traditional_moe_exports_cleanly_without_untrained_warning(experts, build, tmp_path, capsys):
    src = tmp_path / "qwen3_src"
    shutil.copytree(build("traditional", experts["qwen3"], "qwen3traditional"), src)
    cal_dir = tmp_path / "qwen3_calibrated"
    native_dir = tmp_path / "qwen3_native"

    calibrate_routers(
        str(src),
        DOMAIN_PROMPTS,
        method="ridge",
        output_dir=str(cal_dir),
        device="cpu",
        dtype=torch.float32,
    )
    capsys.readouterr()  # clear any prior output

    export_native(str(cal_dir), str(native_dir), verify=True)
    stdout = capsys.readouterr().out
    assert "not marked as trained" not in stdout
    assert "Verified native Qwen3MoeForCausalLM export" in stdout

    merged = load(str(cal_dir)).eval()
    native = AutoModelForCausalLM.from_pretrained(str(native_dir), torch_dtype=torch.float32).eval()
    assert type(native).__name__ == "Qwen3MoeForCausalLM"
    with torch.no_grad():
        diff = (native(input_ids=PROMPT).logits - merged(input_ids=PROMPT).logits).abs().max()
        assert diff < 1e-5


def test_calibrate_rejects_bts_and_invalid_arguments(experts, build, tmp_path):
    bts_dir = build("bts", experts["llama"], "llamabts")
    with pytest.raises(ValueError, match="BTS"):
        calibrate_routers(bts_dir, DOMAIN_PROMPTS, device="cpu")

    trad_dir = build("traditional", experts["llama"], "llamatraditional")
    with pytest.raises(ValueError, match="Invalid calibration method"):
        calibrate_routers(trad_dir, DOMAIN_PROMPTS, method="lasso", device="cpu")
    with pytest.raises(ValueError, match="ridge_alpha"):
        calibrate_routers(trad_dir, DOMAIN_PROMPTS, ridge_alpha=-1.0, device="cpu")
    with pytest.raises(ValueError, match="max_length"):
        calibrate_routers(trad_dir, DOMAIN_PROMPTS, max_length=0, device="cpu")


def test_calibrate_cli_and_top_level_export(experts, build, tmp_path, capsys):
    from MixtureKit import calibrate_routers as top_level_calibrate

    assert top_level_calibrate is calibrate_routers

    src = tmp_path / "cli_src"
    shutil.copytree(build("traditional", experts["llama"], "llamatraditional"), src)
    prompts_file = tmp_path / "prompts.yaml"
    prompts_file.write_text(yaml.safe_dump(DOMAIN_PROMPTS), encoding="utf-8")

    # --json mode with ridge
    out_ridge = tmp_path / "cli_ridge"
    assert (
        cli(
            [
                "calibrate",
                str(src),
                "--data",
                str(prompts_file),
                "--method",
                "ridge",
                "--ridge-alpha",
                "0.5",
                "--output",
                str(out_ridge),
                "--device",
                "cpu",
                "--max-length",
                "64",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["output_dir"] == str(out_ridge)
    assert payload["method"] == "ridge"
    assert payload["num_layers_calibrated"] == 4
    assert payload["num_experts"] == 3
    assert payload["mean_train_accuracy"] >= 0.85

    # Human-readable mode with prototype
    out_proto = tmp_path / "cli_proto"
    assert (
        cli(
            [
                "calibrate",
                str(src),
                "--data",
                str(prompts_file),
                "--method",
                "prototype",
                "--output",
                str(out_proto),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    text_out = capsys.readouterr().out
    assert "calibrated model (prototype)" in text_out
    assert "router fit accuracy:" in text_out

    # BTS exits cleanly via CLI
    with pytest.raises(SystemExit):
        cli(["calibrate", build("bts", experts["llama"], "llamabts"), "--data", str(prompts_file), "--device", "cpu"])
