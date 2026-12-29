"""Tests for MixtureKit.upgrade: atomic in-place checkpoint upgrades and edge cases."""

import json
import os
import re
import shutil

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from MixtureKit import upgrade_checkpoint
from conftest import PROMPT, load


def _make_pre_1_1_copy(src, dst):
    """Copies a current checkpoint and strips 1.1 fields/modeling files to simulate pre-1.1."""
    shutil.copytree(src, dst)
    for name in os.listdir(dst):
        if name.endswith(".py"):
            os.remove(dst / name)
    cfg_path = dst / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    for key in ("auto_map", "base_model_class", "architectures"):
        cfg.pop(key, None)
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    return cfg


def _read_all_weights(path):
    weights = {}
    for name in sorted(os.listdir(path)):
        if name.endswith(".safetensors"):
            weights.update(load_file(os.path.join(path, name)))
    return weights


def test_upgrade_btx_does_not_rewrite_shards(experts, build, tmp_path):
    dst = tmp_path / "old_btx"
    _make_pre_1_1_copy(build("btx", experts["llama"], "llamabtx"), dst)
    shard = dst / "model.safetensors"
    stat_before = (shard.stat().st_ino, shard.stat().st_mtime_ns, shard.read_bytes())

    upgrade_checkpoint(str(dst), "LlamaForCausalLM")

    stat_after = (shard.stat().st_ino, shard.stat().st_mtime_ns, shard.read_bytes())
    assert stat_before == stat_after
    cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert cfg["base_model_class"] == "LlamaForCausalLM"
    assert (dst / f"modeling_{cfg['model_type']}.py").is_file()
    model = load(str(dst)).eval()
    assert model(input_ids=PROMPT).logits.isfinite().all()


def test_upgrade_traditional_renames_weights_and_updates_single_shard_index(experts, build, tmp_path):
    """Covers both traditional weight renaming and the 1-shard-with-index regression."""
    dst = tmp_path / "old_trad_indexed"
    _make_pre_1_1_copy(build("traditional", experts["llama"], "llamatraditional"), dst)

    weights = _read_all_weights(str(dst))
    old_weights = {}
    for key, val in weights.items():
        m = re.match(r"(.*\.layers\.\d+)\.mlp\.experts\.(\d+)\.([^.]+)\.(weight|bias)$", key)
        if m:
            old_weights[f"{m[1]}.mlp.{m[3]}.experts.expert_{m[2]}.{m[4]}"] = val
        else:
            old_weights[key] = val
    for layer in range(4):
        old_weights[f"model.layers.{layer}.gate.weight"] = torch.randn(3, 32)

    os.remove(dst / "model.safetensors")
    shard_name = "model-00001-of-00001.safetensors"
    save_file(old_weights, str(dst / shard_name), metadata={"format": "pt"})
    index_path = dst / "model.safetensors.index.json"
    index_path.write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": {k: shard_name for k in old_weights}}),
        encoding="utf-8",
    )

    upgrade_checkpoint(str(dst), "LlamaForCausalLM")

    # Index must have been regenerated with renamed keys (no stale old keys)
    new_index = json.loads(index_path.read_text(encoding="utf-8"))
    assert new_index["metadata"]["total_size"] > 0
    assert "model.layers.0.mlp.gate.weight" in new_index["weight_map"]
    assert "model.layers.0.gate.weight" not in new_index["weight_map"]
    assert "model.layers.0.mlp.experts.0.up_proj.weight" in new_index["weight_map"]

    model, info = load(str(dst), output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert model(input_ids=PROMPT).logits.isfinite().all()


def test_upgrade_bts_injects_stitches_single_file_and_sharded(experts, build, tmp_path):
    src = build("bts", experts["llama"], "llamabts")

    # 1) Single-file BTS checkpoint missing stitches
    single = tmp_path / "bts_single"
    _make_pre_1_1_copy(src, single)
    weights = {k: v for k, v in _read_all_weights(str(single)).items() if ".stitches." not in k}
    save_file(weights, str(single / "model.safetensors"), metadata={"format": "pt"})

    upgrade_checkpoint(str(single), "LlamaForCausalLM")
    assert not (single / "model-stitches.safetensors").exists()
    with safe_open(str(single / "model.safetensors"), framework="pt") as h:
        assert any(".stitches." in k for k in h.keys())
    _, info = load(str(single), output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]

    # 2) Sharded BTS checkpoint missing stitches -> writes model-stitches.safetensors + index
    sharded = tmp_path / "bts_sharded"
    _make_pre_1_1_copy(src, sharded)
    os.remove(sharded / "model.safetensors")
    items = list(weights.items())
    mid = len(items) // 2
    s1, s2 = dict(items[:mid]), dict(items[mid:])
    save_file(s1, str(sharded / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
    save_file(s2, str(sharded / "model-00002-of-00002.safetensors"), metadata={"format": "pt"})
    wmap = {k: "model-00001-of-00002.safetensors" for k in s1}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in s2})
    (sharded / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": wmap}), encoding="utf-8"
    )

    upgrade_checkpoint(str(sharded), "LlamaForCausalLM")
    assert (sharded / "model-stitches.safetensors").is_file()
    new_index = json.loads((sharded / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert any(v == "model-stitches.safetensors" for v in new_index["weight_map"].values())
    _, info = load(str(sharded), output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]


def test_upgrade_strips_text_suffix_and_avoids_config_mapping_collision(experts, build, tmp_path):
    dst = tmp_path / "llama_text_collision"
    cfg = _make_pre_1_1_copy(build("btx", experts["llama"], "llamabtx"), dst)
    # After stripping "_text", "llama" collides with transformers CONFIG_MAPPING -> must become "llama_moe"
    cfg["model_type"] = "llama_text"
    (dst / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    upgrade_checkpoint(str(dst), "LlamaForCausalLM")

    new_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert new_cfg["model_type"] == "llama_moe"
    assert (dst / "modeling_llama_moe.py").is_file()
    assert (dst / "configuration_llama_moe.py").is_file()
    assert load(str(dst))(input_ids=PROMPT).logits.isfinite().all()


def test_upgrade_validation_errors_and_rollback_safety(experts, build, tmp_path):
    # Non-existent dir
    with pytest.raises(ValueError, match="not an existing local directory"):
        upgrade_checkpoint(str(tmp_path / "missing"), "LlamaForCausalLM")

    # Missing config.json
    empty_dir = tmp_path / "no_cfg"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="no config.json"):
        upgrade_checkpoint(str(empty_dir), "LlamaForCausalLM")

    # Wrong base_model_class leaves checkpoint untouched (no leftover temp files or partial edits)
    dst = tmp_path / "wrong_base"
    _make_pre_1_1_copy(build("btx", experts["llama"], "llamabtx"), dst)
    (dst / "modeling_legacy.py").write_text("# legacy\n", encoding="utf-8")
    before_files = sorted(os.listdir(dst))
    before_cfg = (dst / "config.json").read_text(encoding="utf-8")

    with pytest.raises(ValueError):
        upgrade_checkpoint(str(dst), "Qwen3ForCausalLM")

    assert sorted(os.listdir(dst)) == before_files
    assert (dst / "config.json").read_text(encoding="utf-8") == before_cfg


def test_upgrade_is_idempotent_and_warns_on_mismatched_base_class(experts, build, tmp_path):
    dst = tmp_path / "idempotent"
    _make_pre_1_1_copy(build("btx", experts["llama"], "llamabtx"), dst)

    upgrade_checkpoint(str(dst), "LlamaForCausalLM")
    cfg_first = (dst / "config.json").read_text(encoding="utf-8")
    # Second call with same base_model_class succeeds without warning
    upgrade_checkpoint(str(dst), "LlamaForCausalLM")
    assert (dst / "config.json").read_text(encoding="utf-8") == cfg_first

    # Calling with a different base_model_class warns and preserves the current one
    with pytest.warns(UserWarning, match="already has base_model_class"):
        upgrade_checkpoint(str(dst), "Qwen3ForCausalLM")
    assert json.loads((dst / "config.json").read_text(encoding="utf-8"))["base_model_class"] == "LlamaForCausalLM"
