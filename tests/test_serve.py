"""Tests for fused-3D native export, router-safe GGUF plans, and production serving bundles."""

import json
import os
from pathlib import Path

import pytest
import torch
import transformers
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from MixtureKit import build_moe, generate_serving_bundle, gguf_quantization_plan
from MixtureKit.cli import main as cli
from MixtureKit.export import export_native
from conftest import load, make_tokenizer, moe_config


def _trained_traditional_dir(experts, tmp_path: Path, family: str, name: str, **extra) -> str:
    """Build a traditional MoE with saved non-zero router weights ready for native export."""
    merged_dir = tmp_path / f"{name}_merged"
    build_moe(
        moe_config("traditional", name, experts[family], **extra),
        torch_dtype=torch.float32,
        output_dir=str(merged_dir),
    )
    model = load(str(merged_dir)).eval()
    torch.manual_seed(11)
    for param_name, param in model.named_parameters():
        if param_name.endswith("mlp.gate.weight") or param_name.endswith("mlp.shared_expert_gate.weight"):
            param.data.normal_(0.0, 0.2)
    trained_dir = tmp_path / f"{name}_trained"
    model.save_pretrained(trained_dir)
    AutoTokenizer.from_pretrained(str(merged_dir)).save_pretrained(trained_dir)
    return str(trained_dir)


def _assert_fused_3d_weights_and_gguf_script(
    trained_dir: str,
    out_dir: Path,
    expected_arch: str,
    block_attr: str,
    router_suffix: str,
    num_layers: int,
    num_experts: int = 3,
    intermediate_size: int = 64,
    hidden_size: int = 32,
) -> None:
    cfg = json.load(open(out_dir / "config.json", encoding="utf-8"))
    assert cfg["architectures"] == [expected_arch]
    assert "auto_map" not in cfg
    assert not list(out_dir.glob("*.py"))

    with safe_open(str(out_dir / "model.safetensors"), framework="pt") as fused_h:
        keys = set(fused_h.keys())
        # No leftover per-expert 2D keys
        assert not any(".experts.0." in k for k in keys)

        with safe_open(os.path.join(trained_dir, "model.safetensors"), framework="pt") as src_h:
            for layer_idx in range(num_layers):
                prefix = f"model.layers.{layer_idx}"
                gu_key = f"{prefix}.{block_attr}.experts.gate_up_proj"
                dn_key = f"{prefix}.{block_attr}.experts.down_proj"
                rt_key = f"{prefix}.{router_suffix}"

                assert gu_key in keys
                assert dn_key in keys
                assert rt_key in keys

                gu = fused_h.get_tensor(gu_key)
                dn = fused_h.get_tensor(dn_key)
                rt = fused_h.get_tensor(rt_key)

                assert gu.shape == (num_experts, 2 * intermediate_size, hidden_size)
                assert dn.shape == (num_experts, hidden_size, intermediate_size)
                assert rt.shape == (num_experts, hidden_size)

                # Check exact mathematical equivalence with source per-expert tensors on layer 0
                if layer_idx == 0:
                    assert torch.equal(rt, src_h.get_tensor(f"{prefix}.mlp.gate.weight"))
                    for e in range(num_experts):
                        src_g = src_h.get_tensor(f"{prefix}.mlp.experts.{e}.gate_proj.weight")
                        src_u = src_h.get_tensor(f"{prefix}.mlp.experts.{e}.up_proj.weight")
                        src_d = src_h.get_tensor(f"{prefix}.mlp.experts.{e}.down_proj.weight")
                        assert torch.equal(gu[e, :intermediate_size], src_g)
                        assert torch.equal(gu[e, intermediate_size:], src_u)
                        assert torch.equal(dn[e], src_d)

    # Verify write_gguf_script=True outputs
    script_path = out_dir / "convert_to_gguf.sh"
    modelfile_path = out_dir / "Modelfile"
    assert script_path.is_file()
    assert os.access(script_path, os.X_OK)
    assert modelfile_path.is_file()

    script_text = script_path.read_text(encoding="utf-8")
    assert script_text.startswith("#!/usr/bin/env bash")
    assert "--tensor-type ffn_gate_inp=f32" in script_text
    assert "convert_hf_to_gguf.py" in script_text
    assert "llama-quantize" in script_text
    assert "fused 3D" in script_text

    modelfile_text = modelfile_path.read_text(encoding="utf-8")
    assert "FROM ./" in modelfile_text
    assert "PARAMETER num_ctx" in modelfile_text
    assert "ollama create" in modelfile_text


@pytest.mark.parametrize(
    "family, expected_arch",
    [
        ("llama", "MixtralForCausalLM"),
        ("qwen2", "Qwen2MoeForCausalLM"),
        ("qwen3", "Qwen3MoeForCausalLM"),
    ],
)
def test_export_fused_3d_and_gguf_script(experts, tmp_path, family, expected_arch):
    trained_dir = _trained_traditional_dir(experts, tmp_path, family, f"fused_{family}")
    out_dir = tmp_path / f"native_fused_{family}"

    exported = export_native(
        trained_dir,
        str(out_dir),
        verify=True,
        fused_experts=True,
        write_gguf_script=True,
    )
    assert exported == str(out_dir)

    _assert_fused_3d_weights_and_gguf_script(
        trained_dir=trained_dir,
        out_dir=out_dir,
        expected_arch=expected_arch,
        block_attr="mlp",
        router_suffix="mlp.gate.weight",
        num_layers=4,
    )


def test_export_fused_3d_qwen2_with_shared_expert(experts, tmp_path):
    trained_dir = _trained_traditional_dir(
        experts, tmp_path, "qwen2", "fused_qwen2_shared", shared_expert=0
    )
    out_dir = tmp_path / "native_fused_qwen2_shared"

    export_native(
        trained_dir,
        str(out_dir),
        verify=True,
        fused_experts=True,
        write_gguf_script=True,
    )
    _assert_fused_3d_weights_and_gguf_script(
        trained_dir=trained_dir,
        out_dir=out_dir,
        expected_arch="Qwen2MoeForCausalLM",
        block_attr="mlp",
        router_suffix="mlp.gate.weight",
        num_layers=4,
    )
    cfg = json.load(open(out_dir / "config.json", encoding="utf-8"))
    assert cfg["shared_expert_intermediate_size"] == 64
    with safe_open(str(out_dir / "model.safetensors"), framework="pt") as h:
        assert h.get_tensor("model.layers.0.mlp.shared_expert.gate_proj.weight").shape == (64, 32)
        assert h.get_tensor("model.layers.0.mlp.shared_expert_gate.weight").shape == (1, 32)


def test_export_fused_3d_granite_and_gguf_script(tmp_path):
    if not (
        hasattr(transformers, "GraniteConfig")
        and hasattr(transformers, "GraniteMoeForCausalLM")
    ):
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
        torch.manual_seed(7000 + idx)
        ep = tmp_path / f"granite_fused_{idx}"
        AutoModelForCausalLM.from_config(g_cfg).save_pretrained(ep)
        tokenizer.save_pretrained(ep)
        expert_dirs.append(str(ep))

    merged_dir = tmp_path / "granite_fused_merged"
    build_moe(
        moe_config("traditional", "granitefused", expert_dirs),
        torch_dtype=torch.float32,
        output_dir=str(merged_dir),
    )
    merged = load(str(merged_dir)).eval()
    torch.manual_seed(5)
    for name, param in merged.named_parameters():
        if name.endswith("mlp.gate.weight"):
            param.data.normal_(0.0, 0.2)
    trained_dir = tmp_path / "granite_fused_trained"
    merged.save_pretrained(trained_dir)
    tokenizer.save_pretrained(trained_dir)

    out_dir = tmp_path / "granite_native_fused"
    export_native(
        str(trained_dir),
        str(out_dir),
        verify=True,
        fused_experts=True,
        write_gguf_script=True,
    )
    _assert_fused_3d_weights_and_gguf_script(
        trained_dir=str(trained_dir),
        out_dir=out_dir,
        expected_arch="GraniteMoeForCausalLM",
        block_attr="block_sparse_moe",
        router_suffix="block_sparse_moe.router.weight",
        num_layers=2,
    )


def test_export_cli_fused_experts_and_gguf_script(experts, tmp_path):
    trained_dir = _trained_traditional_dir(experts, tmp_path, "llama", "cli_fused_llama")
    out_dir = tmp_path / "cli_fused_out"

    rc = cli([
        "export",
        trained_dir,
        str(out_dir),
        "--verify",
        "--fused-experts",
        "--gguf-script",
    ])
    assert rc == 0
    _assert_fused_3d_weights_and_gguf_script(
        trained_dir=trained_dir,
        out_dir=out_dir,
        expected_arch="MixtralForCausalLM",
        block_attr="mlp",
        router_suffix="mlp.gate.weight",
        num_layers=4,
    )


def test_gguf_quantization_plan_native_traditional_and_errors(experts, build, tmp_path):
    trained_dir = _trained_traditional_dir(experts, tmp_path, "qwen3", "gguf_qwen3")

    # 1. Export-eligible traditional MixtureKit MoE -> prepends mixturekit export
    trad_plan = gguf_quantization_plan(trained_dir, quant="Q5_K_M", output_prefix="my-qwen3-moe")
    assert trad_plan["needs_export"] is True
    assert trad_plan["architecture"] == "Qwen3MoeForCausalLM"
    assert trad_plan["quant"] == "Q5_K_M"
    assert trad_plan["output_prefix"] == "my-qwen3-moe"
    assert trad_plan["f16_gguf"] == "my-qwen3-moe-f16.gguf"
    assert trad_plan["quantized_gguf"] == "my-qwen3-moe-q5_k_m.gguf"
    assert trad_plan["router_tensor_flag"] == "--tensor-type ffn_gate_inp=f32"
    assert trad_plan["export_command"] is not None and "mixturekit export" in trad_plan["export_command"]
    assert len(trad_plan["commands"]) == 3
    assert "--tensor-type ffn_gate_inp=f32" in trad_plan["quantize_command"]
    assert "--tensor-type ffn_gate_inp=f32" in trad_plan["script"]
    assert "mixturekit export" in trad_plan["script"]
    assert "FROM ./my-qwen3-moe-q5_k_m.gguf" in trad_plan["modelfile"]
    assert len(trad_plan["ollama_commands"]) == 2
    assert "mlx_lm convert" in trad_plan["mlx_command"]
    assert trad_plan["notes"]

    # 2. Native portable exported MoE -> no export pre-step
    native_dir = tmp_path / "gguf_native_portable"
    export_native(trained_dir, str(native_dir), verify=True)
    native_plan = gguf_quantization_plan(str(native_dir), quant="q4_k_m")
    assert native_plan["needs_export"] is False
    assert native_plan["export_command"] is None
    assert native_plan["architecture"] == "Qwen3MoeForCausalLM"
    assert native_plan["quant"] == "Q4_K_M"
    assert len(native_plan["commands"]) == 2
    assert "mixturekit export" not in native_plan["script"]
    assert "--tensor-type ffn_gate_inp=f32" in native_plan["script"]

    # 3. Native fused-3D exported MoE -> includes fused 3D compatibility note
    fused_dir = tmp_path / "gguf_native_fused"
    export_native(trained_dir, str(fused_dir), verify=True, fused_experts=True)
    fused_plan = gguf_quantization_plan(str(fused_dir))
    assert any("fused 3D" in note for note in fused_plan["notes"])

    # 4. Unsupported models and invalid args raise ValueError
    btx_dir = build("btx", experts["llama"], "gguf_btx")
    with pytest.raises(ValueError, match="BTX"):
        gguf_quantization_plan(btx_dir)

    bts_dir = build("bts", experts["llama"], "gguf_bts")
    with pytest.raises(ValueError, match="BTS"):
        gguf_quantization_plan(bts_dir)

    gemma_trad = build("traditional", experts["gemma3"], "gguf_gemma3")
    with pytest.raises(ValueError, match="Gemma3ForCausalLM"):
        gguf_quantization_plan(gemma_trad)

    with pytest.raises(ValueError, match="quant"):
        gguf_quantization_plan(str(native_dir), quant="   ")

    with pytest.raises(ValueError, match="config.json"):
        gguf_quantization_plan(str(tmp_path / "missing_dir"))


def test_generate_serving_bundle_native_moe(experts, tmp_path):
    trained_dir = _trained_traditional_dir(experts, tmp_path, "llama", "serve_llama")
    native_dir = tmp_path / "serve_mixtral_native"
    export_native(trained_dir, str(native_dir), verify=True)

    bundle_dir = tmp_path / "bundle_native"
    result = generate_serving_bundle(
        str(native_dir),
        str(bundle_dir),
        quant="Q6_K",
        port=8123,
        tensor_parallel_size=2,
    )
    assert result["output_dir"] == str(bundle_dir)
    assert result["model_kind"] == "native_moe"
    assert result["export_target"] == "MixtralForCausalLM"
    expected_files = {
        "README.md",
        "serve_vllm.sh",
        "serve_sglang.sh",
        "convert_gguf.sh",
        "Modelfile",
        "serve_fastapi.py",
    }
    assert set(result["files_written"]) == expected_files
    for fname in expected_files:
        assert (bundle_dir / fname).is_file()

    # Executables
    for exe in ("serve_vllm.sh", "serve_sglang.sh", "convert_gguf.sh", "serve_fastapi.py"):
        assert os.access(bundle_dir / exe, os.X_OK)

    # Native MoE omits --trust-remote-code
    vllm = (bundle_dir / "serve_vllm.sh").read_text(encoding="utf-8")
    assert "--trust-remote-code" not in vllm
    assert 'PORT="${PORT:-8123}"' in vllm
    assert 'TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"' in vllm
    assert "vllm serve" in vllm

    sglang = (bundle_dir / "serve_sglang.sh").read_text(encoding="utf-8")
    assert "--trust-remote-code" not in sglang
    assert 'PORT="${PORT:-8123}"' in sglang
    assert "sglang.launch_server" in sglang

    gguf = (bundle_dir / "convert_gguf.sh").read_text(encoding="utf-8")
    assert "--tensor-type ffn_gate_inp=f32" in gguf
    assert "Q6_K" in gguf
    assert "mixturekit export" not in gguf

    modelfile = (bundle_dir / "Modelfile").read_text(encoding="utf-8")
    assert "q6_k.gguf" in modelfile

    fastapi = (bundle_dir / "serve_fastapi.py").read_text(encoding="utf-8")
    compile(fastapi, str(bundle_dir / "serve_fastapi.py"), "exec")
    assert "DEFAULT_TRUST_REMOTE_CODE = False" in fastapi
    assert "/v1/chat/completions" in fastapi
    assert "/v1/routing" in fastapi
    assert "/health" in fastapi

    readme = (bundle_dir / "README.md").read_text(encoding="utf-8")
    assert "MixtralForCausalLM" in readme
    assert "--tensor-type ffn_gate_inp=f32" in readme
    for fname in expected_files:
        assert fname in readme


def test_generate_serving_bundle_traditional_moe(experts, tmp_path):
    trained_dir = _trained_traditional_dir(experts, tmp_path, "qwen3", "serve_qwen3_trad")
    bundle_dir = tmp_path / "bundle_traditional"

    result = generate_serving_bundle(str(trained_dir), str(bundle_dir), quant="Q4_K_M", port=8000)
    assert result["model_kind"] == "traditional"
    assert result["export_target"] == "Qwen3MoeForCausalLM"
    assert "convert_gguf.sh" in result["files_written"]
    assert "Modelfile" in result["files_written"]

    # Traditional (unexported) requires --trust-remote-code and prepends mixturekit export in GGUF script
    assert "--trust-remote-code" in (bundle_dir / "serve_vllm.sh").read_text(encoding="utf-8")
    assert "--trust-remote-code" in (bundle_dir / "serve_sglang.sh").read_text(encoding="utf-8")
    gguf = (bundle_dir / "convert_gguf.sh").read_text(encoding="utf-8")
    assert "mixturekit export" in gguf
    assert "--tensor-type ffn_gate_inp=f32" in gguf
    fastapi = (bundle_dir / "serve_fastapi.py").read_text(encoding="utf-8")
    compile(fastapi, str(bundle_dir / "serve_fastapi.py"), "exec")
    assert "DEFAULT_TRUST_REMOTE_CODE = True" in fastapi


@pytest.mark.parametrize("method", ["btx", "bts"])
def test_generate_serving_bundle_custom_btx_and_bts(experts, build, tmp_path, method):
    model_dir = build(method, experts["qwen3"], f"serve_{method}_qwen3")
    bundle_dir = tmp_path / f"bundle_{method}"

    result = generate_serving_bundle(
        model_dir,
        str(bundle_dir),
        port=8088,
        tensor_parallel_size=1,
    )
    assert result["output_dir"] == str(bundle_dir)
    assert result["model_kind"] == method
    assert result["export_target"] is None
    assert set(result["files_written"]) == {
        "README.md",
        "serve_vllm.sh",
        "serve_sglang.sh",
        "serve_fastapi.py",
    }
    assert not (bundle_dir / "convert_gguf.sh").exists()
    assert not (bundle_dir / "Modelfile").exists()

    vllm = (bundle_dir / "serve_vllm.sh").read_text(encoding="utf-8")
    assert "--trust-remote-code" in vllm
    assert 'PORT="${PORT:-8088}"' in vllm

    sglang = (bundle_dir / "serve_sglang.sh").read_text(encoding="utf-8")
    assert "--trust-remote-code" in sglang

    fastapi = (bundle_dir / "serve_fastapi.py").read_text(encoding="utf-8")
    compile(fastapi, str(bundle_dir / "serve_fastapi.py"), "exec")
    assert "DEFAULT_TRUST_REMOTE_CODE = True" in fastapi
    assert f'DEFAULT_MODEL_KIND = "{method}"' in fastapi
    assert "/v1/chat/completions" in fastapi
    assert "/v1/routing" in fastapi
    assert "/health" in fastapi

    readme = (bundle_dir / "README.md").read_text(encoding="utf-8")
    assert method in readme
    assert "serve_fastapi.py" in readme
    assert "Not generated" in readme


def test_generate_serving_bundle_validation_errors(experts, build, tmp_path):
    btx_dir = build("btx", experts["llama"], "serve_err_btx")
    for bad_port in (0, -1, 70000, True):
        with pytest.raises(ValueError, match="port"):
            generate_serving_bundle(btx_dir, str(tmp_path / "b"), port=bad_port)
    for bad_tp in (0, -2, True):
        with pytest.raises(ValueError, match="tensor_parallel_size"):
            generate_serving_bundle(btx_dir, str(tmp_path / "b"), tensor_parallel_size=bad_tp)
    with pytest.raises(ValueError, match="does not exist"):
        generate_serving_bundle(str(tmp_path / "nonexistent"), str(tmp_path / "b"))


def test_serve_config_cli_json(experts, build, tmp_path, capsys):
    # 1. Native exported MoE via `mixturekit serve-config ... --json`
    trained_dir = _trained_traditional_dir(experts, tmp_path, "qwen3", "cli_serve_qwen3")
    native_dir = tmp_path / "cli_serve_native"
    export_native(trained_dir, str(native_dir), verify=True)

    bundle_native = tmp_path / "cli_bundle_native"
    capsys.readouterr()
    rc = cli([
        "serve-config",
        str(native_dir),
        str(bundle_native),
        "--quant", "Q5_K_M",
        "--port", "9100",
        "--tp", "2",
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["output_dir"] == str(bundle_native)
    assert payload["model_kind"] == "native_moe"
    assert payload["export_target"] == "Qwen3MoeForCausalLM"
    assert "convert_gguf.sh" in payload["files_written"]
    assert "Modelfile" in payload["files_written"]
    assert 'PORT="${PORT:-9100}"' in (bundle_native / "serve_vllm.sh").read_text(encoding="utf-8")
    assert 'TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"' in (
        bundle_native / "serve_vllm.sh"
    ).read_text(encoding="utf-8")

    # 2. Custom BTX checkpoint via `mixturekit serve-config ... --json`
    btx_dir = build("btx", experts["llama"], "cli_serve_btx")
    bundle_btx = tmp_path / "cli_bundle_btx"
    capsys.readouterr()
    rc = cli([
        "serve-config",
        btx_dir,
        str(bundle_btx),
        "--port", "9200",
        "--json",
    ])
    assert rc == 0
    payload_btx = json.loads(capsys.readouterr().out)
    assert payload_btx["model_kind"] == "btx"
    assert payload_btx["export_target"] is None
    assert "convert_gguf.sh" not in payload_btx["files_written"]
    assert (bundle_btx / "serve_fastapi.py").is_file()
