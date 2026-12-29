"""Tests for ``mixturekit init`` starter configuration scaffolding."""

from __future__ import annotations

import json

import pytest
import yaml

from MixtureKit.cli import main as cli
from MixtureKit.init_cmd import PRESETS, list_presets, render_preset, write_preset_config


def test_all_presets_render_valid_yaml():
    presets = list_presets()
    assert {"traditional", "lora-moe", "della", "btx", "bts", "vlm", "heterogeneous", "ablation"} <= set(presets)
    for name in presets:
        rendered = render_preset(name)
        parsed = yaml.safe_load(rendered)
        assert isinstance(parsed, dict)
        assert "experts" in parsed and len(parsed["experts"]) >= 2


def test_write_preset_config_and_overwrite_guard(tmp_path):
    out = tmp_path / "starter.yaml"
    res = write_preset_config("lora-moe", str(out))
    assert res["preset"] == "lora-moe"
    assert res["path"] == str(out)
    assert out.is_file()
    parsed = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert parsed["base_model"] and parsed["shared_weights"] == "dare_ties"

    with pytest.raises(FileExistsError):
        write_preset_config("lora-moe", str(out))

    res2 = write_preset_config("vlm", str(out), force=True)
    assert res2["preset"] == "vlm"
    assert yaml.safe_load(out.read_text(encoding="utf-8"))["preserve_vision"] is True


def test_init_cli_list_and_json(tmp_path, capsys):
    assert cli(["init", "--list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert set(listed) == set(PRESETS)

    out = tmp_path / "my_moe.yaml"
    assert cli(["init", "--preset", "della", "--output", str(out), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["preset"] == "della"
    assert payload["path"] == str(out)
    assert payload["next_steps"]
    assert out.is_file()

    # Refuses to clobber without --force
    with pytest.raises(SystemExit):
        cli(["init", "--preset", "traditional", "--output", str(out)])

    assert cli(["init", "--preset", "traditional", "--output", str(out), "--force"]) == 0
    assert "Next steps:" in capsys.readouterr().out
