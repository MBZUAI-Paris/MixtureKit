"""Export of traditional MoE models to Mixtral and Qwen3-MoE."""

import json

import pytest
import torch
from transformers import AutoModelForCausalLM

from MixtureKit.export import export_native
from conftest import PROMPT, load


@pytest.mark.parametrize("family, architecture", [("llama", "MixtralForCausalLM"), ("qwen3", "Qwen3MoeForCausalLM")])
def test_native_model_computes_the_same(experts, build, tmp_path, family, architecture):
    merged_dir = build("traditional", experts[family], f"{family}traditional")
    merged = load(merged_dir).eval()
    # Trained routers: not the ones of a fresh merge
    torch.manual_seed(1)
    for name, param in merged.named_parameters():
        if name.endswith("mlp.gate.weight"):
            param.data.normal_()
    merged.save_pretrained(tmp_path / "trained")
    out = export_native(str(tmp_path / "trained"), str(tmp_path / "native"))

    config = json.load(open(tmp_path / "native" / "config.json"))
    assert config["architectures"] == [architecture] and "auto_map" not in config
    assert not list((tmp_path / "native").glob("*.py"))  # no remote code
    native = AutoModelForCausalLM.from_pretrained(out, torch_dtype=torch.float32).eval()
    assert type(native).__name__ == architecture
    with torch.no_grad():
        diff = (native(input_ids=PROMPT).logits - merged(input_ids=PROMPT).logits).abs().max()
        assert diff < 1e-5
        same = dict(max_new_tokens=6, do_sample=False, pad_token_id=0)
        assert torch.equal(native.generate(PROMPT, **same), merged.generate(PROMPT, **same))


@pytest.mark.parametrize("method", ["btx", "bts"])
def test_other_methods_cannot_be_exported(experts, build, tmp_path, method):
    with pytest.raises(ValueError, match="traditional"):
        export_native(build(method, experts["llama"], f"llama{method}"), str(tmp_path / "out"))


def test_unsupported_family_is_explained(experts, build, tmp_path):
    with pytest.raises(ValueError, match="Gemma3ForCausalLM"):
        export_native(build("traditional", experts["gemma3"], "gemma3traditional"), str(tmp_path / "out"))


def _with_routers(experts, build, tmp_path, family="qwen3"):
    """A merged model with its routers saved, as after training."""
    from transformers import AutoTokenizer

    merged = build("traditional", experts[family], f"{family}traditional")
    load(merged).save_pretrained(tmp_path / "trained")
    AutoTokenizer.from_pretrained(merged).save_pretrained(tmp_path / "trained")
    return str(tmp_path / "trained")


def test_export_command(experts, build, tmp_path):
    from MixtureKit.cli import main as cli

    assert cli(["export", _with_routers(experts, build, tmp_path), str(tmp_path / "n")]) == 0
    assert (tmp_path / "n" / "model.safetensors").exists() and (tmp_path / "n" / "tokenizer.json").exists()
    with pytest.raises(SystemExit):
        cli(["export", build("btx", experts["qwen3"], "qwen3btx"), str(tmp_path / "m")])


def test_a_fresh_merge_has_no_routers_to_export(experts, build, tmp_path):
    with pytest.raises(ValueError, match="routers"):
        export_native(build("traditional", experts["qwen3"], "qwen3traditional"), str(tmp_path / "out"))


def test_output_directory_checks(experts, build, tmp_path):
    model = _with_routers(experts, build, tmp_path)
    (tmp_path / "link").symlink_to(model)
    with pytest.raises(ValueError, match="another directory"):
        export_native(model, str(tmp_path / "link"))
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "notes.txt").write_text("keep me")
    with pytest.raises(ValueError, match="not empty"):
        export_native(model, str(tmp_path / "busy"))
    # A previous export is replaced, with its stale files
    export_native(model, str(tmp_path / "native"))
    (tmp_path / "native" / "chat_template.jinja").write_text("stale")
    export_native(model, str(tmp_path / "native"))
    assert not (tmp_path / "native" / "chat_template.jinja").exists()


def test_config_is_readable_by_older_transformers(experts, build, tmp_path):
    export_native(_with_routers(experts, build, tmp_path), str(tmp_path / "native"))
    config = json.load(open(tmp_path / "native" / "config.json"))
    assert config["num_experts"] == 3 and "rope_theta" in config
    assert config["router_aux_loss_coef"] == pytest.approx(0.01 / 2)


@pytest.mark.parametrize("shared_expert", [None, 0])
def test_qwen2_native_export_parity_and_verify(experts, tmp_path, shared_expert):
    from MixtureKit import build_moe
    from MixtureKit.cli import main as cli
    from conftest import moe_config

    extra = {"shared_expert": shared_expert} if shared_expert is not None else {}
    merged_dir = tmp_path / f"qwen2_merged_{shared_expert}"
    build_moe(
        moe_config("traditional", f"qwen2trad_{shared_expert}", experts["qwen2"], **extra),
        torch_dtype=torch.float32,
        output_dir=str(merged_dir),
    )
    merged = load(str(merged_dir)).eval()
    torch.manual_seed(7)
    for name, param in merged.named_parameters():
        if name.endswith("mlp.gate.weight") or name.endswith("mlp.shared_expert_gate.weight"):
            param.data.normal_(0, 0.2)
    trained_dir = tmp_path / f"qwen2_trained_{shared_expert}"
    merged.save_pretrained(trained_dir)

    out_dir = tmp_path / f"qwen2_native_{shared_expert}"
    assert cli(["export", str(trained_dir), str(out_dir), "--verify"]) == 0

    cfg = json.load(open(out_dir / "config.json"))
    assert cfg["architectures"] == ["Qwen2MoeForCausalLM"] and "auto_map" not in cfg
    expected_shared_size = 64 if shared_expert is not None else 1
    assert cfg["shared_expert_intermediate_size"] == expected_shared_size

    native = AutoModelForCausalLM.from_pretrained(str(out_dir), torch_dtype=torch.float32).eval()
    assert type(native).__name__ == "Qwen2MoeForCausalLM"
    with torch.no_grad():
        diff = (native(input_ids=PROMPT).logits - merged(input_ids=PROMPT).logits).abs().max()
        assert diff < 1e-5
        same = dict(max_new_tokens=6, do_sample=False, pad_token_id=0)
        assert torch.equal(native.generate(PROMPT, **same), merged.generate(PROMPT, **same))


def test_granite_native_export_parity_and_verify(tmp_path):
    import transformers
    from MixtureKit import build_moe
    from conftest import make_tokenizer, moe_config

    if not (hasattr(transformers, "GraniteConfig") and hasattr(transformers, "GraniteMoeForCausalLM")):
        pytest.skip("Granite / GraniteMoe not available in this transformers version")

    tokenizer = make_tokenizer()
    g_cfg = transformers.GraniteConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
    )
    expert_dirs = []
    for idx in range(3):
        torch.manual_seed(6000 + idx)
        ep = tmp_path / f"granite_{idx}"
        AutoModelForCausalLM.from_config(g_cfg).save_pretrained(ep)
        tokenizer.save_pretrained(ep)
        expert_dirs.append(str(ep))

    merged_dir = tmp_path / "granite_merged"
    build_moe(
        moe_config("traditional", "granitetrad", expert_dirs),
        torch_dtype=torch.float32,
        output_dir=str(merged_dir),
    )
    merged = load(str(merged_dir)).eval()
    torch.manual_seed(3)
    for name, param in merged.named_parameters():
        if name.endswith("mlp.gate.weight"):
            param.data.normal_(0, 0.2)
    trained_dir = tmp_path / "granite_trained"
    merged.save_pretrained(trained_dir)

    out_dir = tmp_path / "granite_native"
    export_native(str(trained_dir), str(out_dir), verify=True)

    cfg = json.load(open(out_dir / "config.json"))
    assert cfg["architectures"] == ["GraniteMoeForCausalLM"] and "auto_map" not in cfg
    native = AutoModelForCausalLM.from_pretrained(str(out_dir), torch_dtype=torch.float32).eval()
    assert type(native).__name__ == "GraniteMoeForCausalLM"
    moe_block = native.model.layers[0].block_sparse_moe
    if hasattr(moe_block, "input_linear"):
        assert moe_block.input_linear.weight.shape == (3, 128, 32)
        assert moe_block.output_linear.weight.shape == (3, 32, 64)
    else:
        assert moe_block.experts.gate_up_proj.shape == (3, 128, 32)
        assert moe_block.experts.down_proj.shape == (3, 32, 64)
    with torch.no_grad():
        diff = (native(input_ids=PROMPT).logits - merged(input_ids=PROMPT).logits).abs().max()
        assert diff < 1e-5


def test_native_config_handles_alpha_none_and_rope_parameters():
    from MixtureKit.export import native_config

    cfg = {
        "moe_method": "traditional",
        "base_model_class": "LlamaForCausalLM",
        "num_experts": 3,
        "num_experts_per_tok": 2,
        "alpha": None,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "vocab_size": 64,
        "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0},
    }
    native = native_config(cfg)
    assert native.router_aux_loss_coef == 0.0
    rope_theta = getattr(native, "rope_theta", None)
    if rope_theta is None:
        rope_theta = (getattr(native, "rope_parameters", None) or {}).get("rope_theta")
    assert rope_theta == pytest.approx(500000.0)
