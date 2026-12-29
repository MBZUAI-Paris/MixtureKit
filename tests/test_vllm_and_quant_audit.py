"""Fast CPU tests for MixtureKit's out-of-tree vLLM plugin and router quantization auditor."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import MixtureKit
from MixtureKit import audit_quantization, calibrate_routers, generate_serving_bundle, register_vllm_plugin
from MixtureKit.cli import main as cli
from MixtureKit.quant_audit import fake_quantize_tensor, format_quant_audit_markdown
from MixtureKit.vllm_plugin import (
    PLUGIN_ARCHITECTURE,
    PLUGIN_ENTRYPOINT,
    PLUGIN_MODEL_CLASS,
    PLUGIN_NAME,
    MixtureKitVllmForCausalLM,
    get_supported_architectures,
    is_vllm_available,
    register,
    vllm_serve_command,
)
from conftest import PROMPT, load

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_toml(path: Path) -> dict:
    try:
        import tomllib  # Python 3.11+
    except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
        import tomli as tomllib  # type: ignore[no-redef]
    with open(path, "rb") as f:
        return tomllib.load(f)


class _FakeModelRegistry:
    """Minimal stand-in for vLLM's ModelRegistry supporting lazy string registration."""

    def __init__(self) -> None:
        self.models: dict[str, object] = {}
        self.register_calls: list[tuple[str, object]] = []

    def get_supported_archs(self) -> list[str]:
        return list(self.models.keys())

    def register_model(self, arch: str, model_cls: object) -> None:
        self.register_calls.append((arch, model_cls))
        self.models[arch] = model_cls


class _ClassOnlyModelRegistry(_FakeModelRegistry):
    """Stand-in for older vLLM registries that only accept class objects, not lazy strings."""

    def register_model(self, arch: str, model_cls: object) -> None:
        if isinstance(model_cls, str):
            raise TypeError("lazy string registration not supported")
        super().register_model(arch, model_cls)


@pytest.fixture(scope="module")
def calibrated_qwen3_traditional(experts, build, tmp_path_factory) -> str:
    """Build and ridge-calibrate a tiny Traditional Qwen3 MoE on CPU once for the module."""
    base_dir = build("traditional", experts["qwen3"], "quant_audit_qwen3_trad")
    out_dir = tmp_path_factory.mktemp("quant_audit_calibrated") / "qwen3_calibrated"
    cal_data = {
        "expert_0": [
            "the quick brown fox jumps over lazy dog",
            "brown fox jumps over the lazy dog",
        ],
        "expert_1": [
            "hello world what is the answer",
            "hello world one two three four",
        ],
        "expert_2": [
            "what is one plus two answer three",
            "one plus three answer four",
        ],
    }
    calibrate_routers(
        base_dir,
        data=cal_data,
        method="ridge",
        output_dir=str(out_dir),
        device="cpu",
        dtype=torch.float32,
    )
    return str(out_dir)


# ---------------------------------------------------------------------------
# 1. Out-of-Tree vLLM Plugin (MixtureKit/vllm_plugin.py)
# ---------------------------------------------------------------------------


def test_pyproject_declares_vllm_general_plugin_entrypoint():
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file()

    try:
        parsed = _parse_toml(pyproject_path)
        entry_points = parsed["project"]["entry-points"]["vllm.general_plugins"]
        assert entry_points[PLUGIN_NAME] == PLUGIN_ENTRYPOINT
    except ModuleNotFoundError:  # pragma: no cover - if neither tomllib nor tomli is present
        text = pyproject_path.read_text(encoding="utf-8")
        assert '[project.entry-points."vllm.general_plugins"]' in text
        assert re.search(
            r'mixturekit\s*=\s*"MixtureKit\.vllm_plugin:register"',
            text,
        )

    assert register_vllm_plugin is register
    assert MixtureKit.register_vllm_plugin is register
    assert get_supported_architectures() == [PLUGIN_ARCHITECTURE]
    assert isinstance(is_vllm_available(), bool)


def test_vllm_plugin_register_idempotent_and_class_fallback():
    registry = _FakeModelRegistry()

    first = register(model_registry=registry)
    assert first == {
        "registered": True,
        "architecture": PLUGIN_ARCHITECTURE,
        "already_registered": False,
    }
    assert registry.models[PLUGIN_ARCHITECTURE] == PLUGIN_MODEL_CLASS
    assert len(registry.register_calls) == 1

    second = register(model_registry=registry)
    assert second == {
        "registered": True,
        "architecture": PLUGIN_ARCHITECTURE,
        "already_registered": True,
    }
    # Second call must not invoke register_model again
    assert len(registry.register_calls) == 1

    # Fallback to direct class registration if registry rejects lazy string specs
    class_only = _ClassOnlyModelRegistry()
    res = register(model_registry=class_only)
    assert res == {
        "registered": True,
        "architecture": PLUGIN_ARCHITECTURE,
        "already_registered": False,
    }
    assert class_only.models[PLUGIN_ARCHITECTURE] is MixtureKitVllmForCausalLM


def test_vllm_serve_command_and_validation():
    cmd = vllm_serve_command("/tmp/my moe/model", port=8090, tensor_parallel_size=2)
    assert cmd.startswith("VLLM_PLUGINS=mixturekit vllm serve ")
    assert "'/tmp/my moe/model'" in cmd
    assert "--port 8090" in cmd
    assert "--tensor-parallel-size 2" in cmd
    assert "--trust-remote-code" in cmd

    cmd_no_trc = vllm_serve_command("/tmp/native_moe", trust_remote_code=False)
    assert "--trust-remote-code" not in cmd_no_trc

    with pytest.raises(ValueError, match="model_dir"):
        vllm_serve_command("   ")
    for bad_port in (0, 70000, True):
        with pytest.raises(ValueError, match="port"):
            vllm_serve_command("/tmp/model", port=bad_port)
    for bad_tp in (0, -1, True):
        with pytest.raises(ValueError, match="tensor_parallel_size"):
            vllm_serve_command("/tmp/model", tensor_parallel_size=bad_tp)


@pytest.mark.parametrize("method", ["btx", "traditional"])
def test_vllm_adapter_checkpoint_forward_logits_load_weights_and_info(experts, build, method):
    model_dir = build(method, experts["qwen3"], f"vllm_plugin_{method}_qwen3")

    adapter = MixtureKitVllmForCausalLM.from_pretrained_checkpoint(
        model_dir,
        dtype=torch.float32,
        device="cpu",
    )
    assert adapter.model is not None

    # 1. plugin_info()
    info = adapter.plugin_info()
    assert info["plugin"] == PLUGIN_NAME
    assert info["architecture"] == PLUGIN_ARCHITECTURE
    assert info["entrypoint"] == PLUGIN_ENTRYPOINT
    assert info["model_class"] == PLUGIN_MODEL_CLASS
    assert info["model_loaded"] is True
    assert info["model_path"] == model_dir
    assert info["moe_method"] == method
    assert info["num_experts"] == 3
    assert info["num_experts_per_tok"] == 2
    assert info["trust_remote_code"] is True

    # 2. forward() + compute_logits() for 2D batched inputs
    vocab_size = adapter.config.vocab_size
    hidden_size = adapter.config.hidden_size
    seq_len = PROMPT.shape[1]

    with torch.no_grad():
        hidden_2d = adapter.forward(PROMPT)
        assert hidden_2d.shape == (1, seq_len, hidden_size)
        logits_2d = adapter.compute_logits(hidden_2d)
        assert logits_2d.shape == (1, seq_len, vocab_size)

        # Must match direct underlying model logits numerically
        direct_logits = adapter.model(input_ids=PROMPT, use_cache=False).logits
        assert torch.allclose(logits_2d, direct_logits, atol=1e-5, rtol=1e-4)

        # 3. forward() + compute_logits() for 1D packed vLLM-style inputs + selected_token_indices
        ids_1d = PROMPT.squeeze(0)
        positions_1d = torch.arange(seq_len, dtype=torch.long)
        hidden_1d = adapter.forward(ids_1d, positions=positions_1d)
        assert hidden_1d.shape == (seq_len, hidden_size)
        assert torch.allclose(hidden_1d, hidden_2d.squeeze(0), atol=1e-5)

        logits_1d = adapter.compute_logits(hidden_1d)
        assert logits_1d.shape == (seq_len, vocab_size)
        assert torch.allclose(logits_1d, logits_2d.squeeze(0), atol=1e-5)

        sampling_meta = SimpleNamespace(selected_token_indices=torch.tensor([0, seq_len - 1]))
        selected_logits = adapter.compute_logits(hidden_1d, sampling_metadata=sampling_meta)
        assert selected_logits.shape == (2, vocab_size)
        assert torch.allclose(selected_logits[0], logits_1d[0], atol=1e-5)
        assert torch.allclose(selected_logits[1], logits_1d[-1], atol=1e-5)

    # 4. load_weights() streaming update, unknown key ignore, and shape validation
    param_name, orig_param = next(iter(adapter.model.named_parameters()))
    replacement = orig_param.detach().clone() + 0.25
    loaded = adapter.load_weights([
        (param_name, replacement),
        ("nonexistent.weight.key", torch.zeros(2, 2)),
    ])
    assert loaded == {param_name}
    assert torch.allclose(dict(adapter.model.named_parameters())[param_name], replacement)

    with pytest.raises(ValueError, match="Shape mismatch"):
        adapter.load_weights([(param_name, torch.zeros(1))])


def test_serving_bundle_btx_includes_vllm_plugin_env(experts, build, tmp_path):
    btx_dir = build("btx", experts["qwen3"], "vllm_bundle_btx_qwen3")
    bundle_dir = tmp_path / "btx_serving_bundle"

    result = generate_serving_bundle(btx_dir, str(bundle_dir), port=8091, tensor_parallel_size=1)
    assert result["model_kind"] == "btx"
    assert "serve_vllm.sh" in result["files_written"]

    vllm_script = (bundle_dir / "serve_vllm.sh").read_text(encoding="utf-8")
    assert "VLLM_PLUGINS=mixturekit" in vllm_script
    assert "--trust-remote-code" in vllm_script
    assert "vllm serve" in vllm_script

    readme = (bundle_dir / "README.md").read_text(encoding="utf-8")
    assert "VLLM_PLUGINS=mixturekit" in readme


# ---------------------------------------------------------------------------
# 2. Router Quantization Sensitivity Auditor (MixtureKit/quant_audit.py)
# ---------------------------------------------------------------------------


def test_fake_quantize_tensor_accuracy_zeros_dtypes_and_errors():
    torch.manual_seed(42)
    weight = torch.randn(16, 80, dtype=torch.float32)  # 80 not divisible by 64 -> exercises padding
    original_copy = weight.clone()

    q4 = fake_quantize_tensor(weight, bits=4, group_size=64)
    q8 = fake_quantize_tensor(weight, bits=8, group_size=64)

    # Does not mutate input; preserves shape & dtype
    assert torch.equal(weight, original_copy)
    assert q4.shape == weight.shape and q4.dtype == weight.dtype
    assert q8.shape == weight.shape and q8.dtype == weight.dtype
    assert torch.isfinite(q4).all() and torch.isfinite(q8).all()

    # 8-bit must have strictly lower quantization error than 4-bit
    mse_4 = float((weight - q4).pow(2).mean().item())
    mse_8 = float((weight - q8).pow(2).mean().item())
    assert mse_8 < mse_4
    assert mse_8 > 0.0

    # Exact zero preservation (both all-zero tensors and sparse zeros)
    zeros = torch.zeros(8, 32, dtype=torch.float32)
    for bits in (2, 3, 4, 8):
        qz = fake_quantize_tensor(zeros, bits=bits, group_size=16)
        assert torch.equal(qz, zeros)

    mixed = weight.clone()
    mixed[:, 0] = 0.0
    mixed[3, :] = 0.0
    q_mixed = fake_quantize_tensor(mixed, bits=4, group_size=32)
    assert torch.all(q_mixed[:, 0] == 0.0)
    assert torch.all(q_mixed[3, :] == 0.0)

    # Per-row fallback (group_size <= 0) & dtype preservation (bfloat16 / float16)
    for dtype in (torch.bfloat16, torch.float16):
        w_low = weight.to(dtype)
        q_low = fake_quantize_tensor(w_low, bits=4, group_size=0)
        assert q_low.dtype == dtype
        assert q_low.shape == w_low.shape

    # Validation errors
    for bad_bits in (0, 1, 5, 6, 16, -4, True, "4"):
        with pytest.raises(ValueError, match="bits"):
            fake_quantize_tensor(weight, bits=bad_bits)  # type: ignore[arg-type]

    for bad_group in (True, 1.5, "64"):
        with pytest.raises(ValueError, match="group_size"):
            fake_quantize_tensor(weight, bits=4, group_size=bad_group)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="torch.Tensor"):
        fake_quantize_tensor([[1.0, 2.0]], bits=4)  # type: ignore[arg-type]


def test_audit_quantization_on_calibrated_traditional_qwen3(calibrated_qwen3_traditional):
    prompts = [
        "the quick brown fox jumps over lazy dog",
        "what is one plus two answer three",
    ]
    report = audit_quantization(
        calibrated_qwen3_traditional,
        prompts,
        bits=4,
        group_size=16,
        device="cpu",
    )

    assert report["model_dir"] == calibrated_qwen3_traditional
    assert report["bits"] == 4
    assert report["group_size"] == 16
    assert report["num_prompts"] == 2

    # All 3 sections present with expected modes
    baseline = report["baseline"]
    router_safe = report["router_safe"]
    naive_all = report["naive_all"]

    assert baseline["mode"] == "baseline"
    assert router_safe["mode"] == "experts_only"
    assert naive_all["mode"] == "all_including_routers"

    # Baseline is the zero-drift reference
    assert baseline["logit_mse"] == 0.0
    assert baseline["logit_kl"] == 0.0
    assert baseline["top1_token_agreement"] == 1.0
    assert baseline["routing_flip_rate"] == 0.0
    assert baseline["quantized_tensors"] == 0
    assert baseline["protected_router_tensors"] > 0

    # Tensor accounting between Router-Safe and Naive
    assert router_safe["quantized_tensors"] > 0
    assert router_safe["protected_router_tensors"] == baseline["protected_router_tensors"]
    assert naive_all["protected_router_tensors"] == 0
    assert (
        naive_all["quantized_tensors"]
        == router_safe["quantized_tensors"] + router_safe["protected_router_tensors"]
    )

    # Metric bounds across both quantized modes
    for section in (router_safe, naive_all):
        assert math.isfinite(section["logit_mse"]) and section["logit_mse"] >= 0.0
        assert math.isfinite(section["logit_kl"]) and section["logit_kl"] >= 0.0
        assert 0.0 <= section["top1_token_agreement"] <= 1.0
        assert 0.0 <= section["routing_flip_rate"] <= 1.0
        assert math.isfinite(section["mean_entropy"])
        assert math.isfinite(section["entropy_delta"])

    # Router protection benefit matches exact deltas
    benefit = report["router_protection_benefit"]
    assert benefit["flip_rate_reduction"] == pytest.approx(
        naive_all["routing_flip_rate"] - router_safe["routing_flip_rate"]
    )
    assert benefit["kl_reduction"] == pytest.approx(
        naive_all["logit_kl"] - router_safe["logit_kl"]
    )
    assert benefit["mse_reduction"] == pytest.approx(
        naive_all["logit_mse"] - router_safe["logit_mse"]
    )
    assert benefit["top1_agreement_gain"] == pytest.approx(
        router_safe["top1_token_agreement"] - naive_all["top1_token_agreement"]
    )
    assert math.isfinite(benefit["relative_kl_reduction"])

    # Actionable GGUF router-protection recommendation
    assert "ffn_gate_inp=f32" in report["recommendation"]
    assert "llama-quantize --tensor-type ffn_gate_inp=f32" in report["recommendation"]

    # Markdown comparison table output
    md = report["markdown"]
    assert md == format_quant_audit_markdown(report)
    assert "| Configuration | Logit MSE | Logit KL |" in md
    assert "| Baseline |" in md
    assert "| Router-Safe (gates FP32) |" in md
    assert "| Naive (gates quantized) |" in md
    assert "ffn_gate_inp=f32" in md

    # Entire report is cleanly JSON-serializable
    roundtrip = json.loads(json.dumps(report))
    assert roundtrip["bits"] == 4
    assert roundtrip["num_prompts"] == 2


def test_audit_quantization_restores_weights_even_on_error(calibrated_qwen3_traditional):
    from transformers import AutoTokenizer

    model = load(calibrated_qwen3_traditional).eval()
    tokenizer = AutoTokenizer.from_pretrained(calibrated_qwen3_traditional)
    originals = {name: p.detach().clone() for name, p in model.named_parameters()}

    # Normal run leaves every parameter bit-for-bit restored
    with patch("MixtureKit.quant_audit.load_model", return_value=(model, tokenizer)):
        audit_quantization(
            calibrated_qwen3_traditional,
            "the quick brown fox",
            bits=4,
            group_size=16,
            device="cpu",
        )
    for name, p in model.named_parameters():
        assert torch.equal(p, originals[name]), f"Weight {name} was not restored after audit"

    # Exception during quantized pass still restores every parameter via try/finally
    call_count = 0
    orig_collect = MixtureKit.quant_audit._collect_logits_and_traces

    def _boom_on_second(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("simulated mid-audit failure")
        return orig_collect(*args, **kwargs)

    with (
        patch("MixtureKit.quant_audit.load_model", return_value=(model, tokenizer)),
        patch("MixtureKit.quant_audit._collect_logits_and_traces", side_effect=_boom_on_second),
    ):
        with pytest.raises(RuntimeError, match="simulated mid-audit failure"):
            audit_quantization(
                calibrated_qwen3_traditional,
                "the quick brown fox",
                bits=4,
                group_size=16,
                device="cpu",
            )
    for name, p in model.named_parameters():
        assert torch.equal(p, originals[name]), f"Weight {name} was left mutated after exception"


def test_audit_quantization_validation_errors(calibrated_qwen3_traditional):
    with pytest.raises(ValueError, match="bits"):
        audit_quantization(calibrated_qwen3_traditional, "hello world", bits=5)
    with pytest.raises(ValueError, match="prompts"):
        audit_quantization(calibrated_qwen3_traditional, [], bits=4)
    with pytest.raises(ValueError, match="empty"):
        audit_quantization(calibrated_qwen3_traditional, ["   "], bits=4)
    with pytest.raises(ValueError, match="max_length"):
        audit_quantization(calibrated_qwen3_traditional, "hello world", bits=4, max_length=0)


def test_audit_quant_cli_json_and_markdown(calibrated_qwen3_traditional, tmp_path, capsys):
    # 1. Pure JSON stdout via `--text ... --bits 4 --json`
    capsys.readouterr()
    rc = cli([
        "audit-quant",
        calibrated_qwen3_traditional,
        "--text",
        "the quick brown fox jumps over lazy dog",
        "--bits",
        "4",
        "--group-size",
        "16",
        "--device",
        "cpu",
        "--json",
    ])
    assert rc == 0
    raw_out = capsys.readouterr().out
    payload = json.loads(raw_out)
    assert payload["bits"] == 4
    assert payload["num_prompts"] == 1
    assert set(("baseline", "router_safe", "naive_all", "router_protection_benefit", "recommendation", "markdown")) <= set(payload.keys())
    assert "ffn_gate_inp=f32" in payload["recommendation"]
    assert payload["baseline"]["logit_mse"] == 0.0
    assert 0.0 <= payload["router_safe"]["routing_flip_rate"] <= 1.0
    assert 0.0 <= payload["naive_all"]["routing_flip_rate"] <= 1.0

    # 2. Markdown table output via `--prompts FILE` (no --json)
    prompts_file = tmp_path / "audit_prompts.txt"
    prompts_file.write_text(
        "the quick brown fox\nhello world what is the answer\n",
        encoding="utf-8",
    )
    capsys.readouterr()
    rc_md = cli([
        "audit-quant",
        calibrated_qwen3_traditional,
        "--prompts",
        str(prompts_file),
        "--bits",
        "4",
        "--group-size",
        "16",
        "--device",
        "cpu",
    ])
    assert rc_md == 0
    md_out = capsys.readouterr().out
    assert "| Baseline |" in md_out
    assert "| Router-Safe (gates FP32) |" in md_out
    assert "| Naive (gates quantized) |" in md_out
    assert "ffn_gate_inp=f32" in md_out
