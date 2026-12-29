"""Tests for Zero-Disk Streaming LoRA-to-MoE, DARE-TIES shared merging, and metadata/redaction."""

import json
import math
import os
from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from MixtureKit import build_moe
from MixtureKit._lora import LoraAdapter
from MixtureKit.cli import main as cli
from MixtureKit.hub import model_card
from MixtureKit.inspect import inspect_checkpoint, inspect_config
from conftest import PROMPT, load

# Projections adapted by synthetic LoRA adapters (mix of routed MLP/attn and shared attn)
_ADAPTED_PROJECTIONS = (
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "self_attn.q_proj",
    "self_attn.o_proj",
)


def _create_synthetic_lora_adapter(
    base_state_dict: dict,
    out_dir: Path,
    *,
    seed: int,
    r: int = 4,
    lora_alpha: float = 8.0,
    use_rslora: bool = False,
    modules_to_save: list | None = None,
    rank_pattern: dict | None = None,
    alpha_pattern: dict | None = None,
    include_lm_head: bool = False,
    save_as_bin: bool = False,
) -> dict:
    """
    Creates a synthetic PEFT-format LoRA adapter directory (`adapter_config.json` +
    `adapter_model.safetensors` or `adapter_model.bin`) and returns the manually
    computed fused dense state_dict (`W + scale * (B @ A)` + `modules_to_save`).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    adapter_tensors: dict[str, torch.Tensor] = {}
    fused_state = {k: v.detach().cpu().clone() for k, v in base_state_dict.items()}
    rank_pattern = dict(rank_pattern or {})
    alpha_pattern = dict(alpha_pattern or {})
    modules_to_save = list(modules_to_save or [])

    target_modules = sorted({proj.split(".")[-1] for proj in _ADAPTED_PROJECTIONS})

    for key, base_w in base_state_dict.items():
        if not key.endswith(".weight"):
            continue
        mod_path = key[: -len(".weight")]

        # Check if this parameter belongs to an adapted linear projection
        is_target = any(mod_path.endswith(f".{proj}") for proj in _ADAPTED_PROJECTIONS)
        if include_lm_head and key == "lm_head.weight":
            is_target = True

        if is_target and base_w.ndim == 2:
            out_features, in_features = base_w.shape
            eff_r = int(rank_pattern.get(mod_path, r))
            eff_alpha = float(alpha_pattern.get(mod_path, lora_alpha))
            lora_a = torch.randn((eff_r, in_features), generator=gen, dtype=torch.float32) * 0.2
            lora_b = torch.randn((out_features, eff_r), generator=gen, dtype=torch.float32) * 0.2

            adapter_tensors[f"base_model.model.{mod_path}.lora_A.weight"] = lora_a
            adapter_tensors[f"base_model.model.{mod_path}.lora_B.weight"] = lora_b

            scale = eff_alpha / math.sqrt(eff_r) if use_rslora else eff_alpha / eff_r
            delta = (lora_b @ lora_a) * scale
            fused_state[key] = (base_w.float() + delta).to(base_w.dtype)

        # Optional modules_to_save (e.g. "norm" matching "model.norm.weight")
        for mname in modules_to_save:
            if mod_path == mname or mod_path.endswith(f".{mname}"):
                replacement = base_w.float() + torch.randn(
                    base_w.shape, generator=gen, dtype=torch.float32
                ) * 0.15
                replacement = replacement.to(base_w.dtype)
                adapter_tensors[
                    f"base_model.model.{mod_path}.modules_to_save.default.weight"
                ] = replacement
                fused_state[key] = replacement.clone()

    cfg = {
        "peft_type": "LORA",
        "r": r,
        "lora_alpha": lora_alpha,
        "use_rslora": use_rslora,
        "fan_in_fan_out": False,
        "target_modules": target_modules,
        "modules_to_save": modules_to_save,
        "rank_pattern": rank_pattern,
        "alpha_pattern": alpha_pattern,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if save_as_bin:
        torch.save(adapter_tensors, out_dir / "adapter_model.bin")
    else:
        save_file(adapter_tensors, str(out_dir / "adapter_model.safetensors"))

    return fused_state


@pytest.fixture(scope="module")
def qwen3_lora_suite(experts, tmp_path_factory):
    """
    Creates 3 synthetic PEFT LoRA adapters on top of tiny `qwen3_0` (covering standard
    LoRA, rsLoRA, rank/alpha patterns, and `modules_to_save`), plus 3 manually fused
    dense checkpoints for exact parity comparison.
    """
    root = tmp_path_factory.mktemp("qwen3_lora_suite")
    base_dir = experts["qwen3"][0]
    base_model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.float32)
    base_tokenizer = AutoTokenizer.from_pretrained(base_dir)
    base_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

    specs = [
        # Expert 0: standard LoRA + modules_to_save on final RMSNorm
        dict(
            name="adapter_std",
            seed=101,
            r=4,
            lora_alpha=8.0,
            use_rslora=False,
            modules_to_save=["model.norm"],
        ),
        # Expert 1: rsLoRA (scale = alpha / sqrt(r)) + modules_to_save on final RMSNorm
        dict(
            name="adapter_rslora",
            seed=202,
            r=4,
            lora_alpha=8.0,
            use_rslora=True,
            modules_to_save=["model.norm"],
        ),
        # Expert 2: standard LoRA with per-module rank_pattern & alpha_pattern + modules_to_save
        dict(
            name="adapter_patterned",
            seed=303,
            r=2,
            lora_alpha=6.0,
            use_rslora=False,
            modules_to_save=["model.norm"],
            rank_pattern={"model.layers.0.mlp.gate_proj": 6},
            alpha_pattern={"model.layers.0.mlp.gate_proj": 12.0},
        ),
    ]

    adapter_dirs: list[str] = []
    fused_dirs: list[str] = []
    for spec in specs:
        name = spec.pop("name")
        a_dir = root / "adapters" / name
        fused_sd = _create_synthetic_lora_adapter(base_sd, a_dir, **spec)
        adapter_dirs.append(str(a_dir))

        f_dir = root / "fused" / name
        fused_model = AutoModelForCausalLM.from_config(base_model.config)
        fused_model.load_state_dict(fused_sd, strict=True)
        fused_model.save_pretrained(f_dir)
        base_tokenizer.save_pretrained(f_dir)
        fused_dirs.append(str(f_dir))

    return {
        "root": root,
        "base_dir": base_dir,
        "base_sd": base_sd,
        "adapter_dirs": adapter_dirs,
        "fused_dirs": fused_dirs,
    }


def _build_in_dir(config: dict, out_dir: Path, *, streaming: bool = True) -> Path:
    build_moe(
        config=config,
        torch_dtype=torch.float32,
        output_dir=str(out_dir),
        streaming=streaming,
    )
    return out_dir


def _lora_moe_config(method: str, model_type: str, base_dir: str, adapter_dirs: list[str], **extra):
    cfg = {
        "moe_method": method,
        "model_type": model_type,
        "base_model": base_dir,
        "num_experts_per_tok": 2,
        "experts": [
            {"expert_name": f"lora_{i}", "adapter_id": path}
            for i, path in enumerate(adapter_dirs)
        ],
        "router_layers": []
        if method == "bts"
        else ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "self_attn.q_proj"],
        "alpha": 0.01,
        "router_layers_index": [],
    }
    if method == "bts":
        cfg["stitch_freq"] = 2
    else:
        cfg["router_init"] = "random"
        cfg["router_seed"] = 42
    cfg.update(extra)
    return cfg


def _dense_moe_config(method: str, model_type: str, fused_dirs: list[str], **extra):
    cfg = {
        "moe_method": method,
        "model_type": model_type,
        "num_experts_per_tok": 2,
        "experts": [
            {"expert_name": f"lora_{i}", "model_id": path}
            for i, path in enumerate(fused_dirs)
        ],
        "router_layers": []
        if method == "bts"
        else ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "self_attn.q_proj"],
        "alpha": 0.01,
        "router_layers_index": [],
    }
    if method == "bts":
        cfg["stitch_freq"] = 2
    else:
        cfg["router_init"] = "random"
        cfg["router_seed"] = 42
    cfg.update(extra)
    return cfg


@pytest.mark.parametrize("method", ["traditional", "btx", "bts"])
@pytest.mark.parametrize("streaming", [True, False])
def test_lora_to_moe_exact_numerical_parity(qwen3_lora_suite, tmp_path, method, streaming):
    """
    Zero-disk streaming (and non-streaming) LoRA-to-MoE using base_model + adapter_id
    matches manually fused dense checkpoints to atol=1e-5 across traditional, BTX, and BTS.
    """
    base_dir = qwen3_lora_suite["base_dir"]
    adapter_dirs = qwen3_lora_suite["adapter_dirs"]
    fused_dirs = qwen3_lora_suite["fused_dirs"]

    lora_cfg = _lora_moe_config(method, f"lorapar_{method}_{int(streaming)}", base_dir, adapter_dirs)
    # Keep a snapshot to verify build_moe does not mutate caller's config dict
    lora_cfg_snapshot = json.dumps(lora_cfg, sort_keys=True)
    dense_cfg = _dense_moe_config(method, f"densepar_{method}_{int(streaming)}", fused_dirs)

    lora_out = _build_in_dir(lora_cfg, tmp_path / f"lora_{method}_{streaming}", streaming=streaming)
    dense_out = _build_in_dir(dense_cfg, tmp_path / f"dense_{method}_{streaming}", streaming=True)
    assert json.dumps(lora_cfg, sort_keys=True) == lora_cfg_snapshot

    lora_model = load(str(lora_out)).eval()
    dense_model = load(str(dense_out)).eval()

    # Every single parameter matches within 1e-5
    lora_sd = lora_model.state_dict()
    dense_sd = dense_model.state_dict()
    assert set(lora_sd.keys()) == set(dense_sd.keys())
    for key in lora_sd:
        assert torch.allclose(lora_sd[key], dense_sd[key], atol=1e-5), f"Mismatch in {key}"

    # Forward pass logits match within 1e-5 and differ meaningfully from the unadapted base model
    with torch.no_grad():
        lora_logits = lora_model(input_ids=PROMPT).logits
        dense_logits = dense_model(input_ids=PROMPT).logits
        base_logits = AutoModelForCausalLM.from_pretrained(
            base_dir, torch_dtype=torch.float32
        ).eval()(input_ids=PROMPT).logits

    assert lora_logits.isfinite().all()
    assert torch.allclose(lora_logits, dense_logits, atol=1e-5)
    assert not torch.allclose(lora_logits, base_logits, atol=1e-3)
    # Confirm modules_to_save (model.norm.weight) was applied rather than left at base values
    assert not torch.allclose(
        lora_sd["model.norm.weight"], qwen3_lora_suite["base_sd"]["model.norm.weight"], atol=1e-4
    )

    # Check config.json records adapter provenance
    saved_cfg = json.loads((lora_out / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["expert_adapter_ids"] == adapter_dirs
    assert saved_cfg["expert_adapter_is_local"] == [True, True, True]


def test_rslora_scaling_differs_from_standard_lora(qwen3_lora_suite):
    """rsLoRA scales deltas by alpha / sqrt(r) rather than alpha / r."""
    base_w = qwen3_lora_suite["base_sd"]["model.layers.0.mlp.gate_proj.weight"]
    rslora_dir = qwen3_lora_suite["adapter_dirs"][1]  # r=4, alpha=8 -> rslora=4.0 vs std=2.0
    with LoraAdapter(rslora_dir) as adapter:
        assert adapter.use_rslora is True
        applied = adapter.apply_delta("model.layers.0.mlp.gate_proj.weight", base_w)
        pair = adapter._lora_pairs["model.layers.0.mlp.gate_proj.weight"]
        a = adapter._get_tensor(pair.a_key).float()
        b = adapter._get_tensor(pair.b_key).float()
        expected_rslora = base_w.float() + (8.0 / math.sqrt(4.0)) * (b @ a)
        expected_std = base_w.float() + (8.0 / 4.0) * (b @ a)
        assert torch.allclose(applied, expected_rslora, atol=1e-6)
        assert not torch.allclose(applied, expected_std, atol=1e-3)


def test_lora_adapter_bin_fallback_and_reopen_after_close(qwen3_lora_suite, tmp_path):
    """LoraAdapter supports adapter_model.bin fallback and lazily reopens handles after close()."""
    base_sd = qwen3_lora_suite["base_sd"]
    bin_dir = tmp_path / "adapter_bin"
    fused_sd = _create_synthetic_lora_adapter(
        base_sd,
        bin_dir,
        seed=555,
        r=4,
        lora_alpha=8.0,
        use_rslora=True,
        modules_to_save=["model.norm"],
        save_as_bin=True,
    )

    with LoraAdapter(str(bin_dir)) as adapter:
        assert adapter.has_delta("model.layers.0.mlp.gate_proj.weight")
        assert adapter.has_delta("model.norm.weight")
        assert not adapter.has_delta("model.embed_tokens.weight")
        out_gate = adapter.apply_delta(
            "model.layers.0.mlp.gate_proj.weight", base_sd["model.layers.0.mlp.gate_proj.weight"]
        )
        out_norm = adapter.apply_delta("model.norm.weight", base_sd["model.norm.weight"])
        assert torch.allclose(out_gate, fused_sd["model.layers.0.mlp.gate_proj.weight"], atol=1e-6)
        assert torch.allclose(out_norm, fused_sd["model.norm.weight"], atol=1e-6)

    # Safetensors adapter lazily reopens after close()
    st_adapter = LoraAdapter(qwen3_lora_suite["adapter_dirs"][1])
    st_adapter.close()
    reopened = st_adapter.apply_delta(
        "model.layers.0.mlp.gate_proj.weight", base_sd["model.layers.0.mlp.gate_proj.weight"]
    )
    assert not torch.equal(reopened, base_sd["model.layers.0.mlp.gate_proj.weight"])
    st_adapter.close()


def test_lora_mixed_generalist_and_lm_head_untying(qwen3_lora_suite, tmp_path):
    """
    An adapter targeting tied `lm_head.weight` safely unties embeddings (`tie_word_embeddings=False`)
    with streaming == non-streaming parity, while experts without `adapter_id` act as raw base.
    """
    base_dir = qwen3_lora_suite["base_dir"]
    base_sd = qwen3_lora_suite["base_sd"]
    lm_head_adapter = tmp_path / "adapter_lm_head"
    _create_synthetic_lora_adapter(
        base_sd,
        lm_head_adapter,
        seed=707,
        r=2,
        lora_alpha=4.0,
        include_lm_head=True,
    )

    cfg = {
        "moe_method": "traditional",
        "model_type": "lorauntied",
        "base_model": base_dir,
        "num_experts_per_tok": 2,
        "router_init": "random",
        "router_seed": 7,
        "experts": [
            {"expert_name": "generalist"},  # inherits base_model with no adapter_id
            {"expert_name": "lm_head_adapted", "adapter_id": str(lm_head_adapter)},
        ],
    }
    out_stream = _build_in_dir(cfg, tmp_path / "untied_stream", streaming=True)
    out_nostream = _build_in_dir(cfg, tmp_path / "untied_nostream", streaming=False)

    cfg_stream = json.loads((out_stream / "config.json").read_text(encoding="utf-8"))
    cfg_nostream = json.loads((out_nostream / "config.json").read_text(encoding="utf-8"))
    assert cfg_stream["tie_word_embeddings"] is False
    assert cfg_nostream["tie_word_embeddings"] is False
    assert cfg_stream["expert_adapter_ids"] == [None, str(lm_head_adapter)]

    m_stream = load(str(out_stream)).eval()
    m_nostream = load(str(out_nostream)).eval()
    with torch.no_grad():
        assert torch.allclose(
            m_stream(input_ids=PROMPT).logits, m_nostream(input_ids=PROMPT).logits, atol=1e-5
        )


def test_dare_ties_determinism_and_streaming_parity(qwen3_lora_suite, tmp_path):
    """
    `shared_weights="dare_ties"` is deterministic for the same `merge_seed`, changes
    under a different `merge_seed`, and matches bit-for-bit between streaming and
    non-streaming builds.
    """
    base_dir = qwen3_lora_suite["base_dir"]
    adapter_dirs = qwen3_lora_suite["adapter_dirs"]

    common_extra = dict(
        shared_weights="dare_ties",
        dare_drop_rate=0.3,
        ties_density=0.5,
        merge_seed=123,
    )
    cfg_a = _lora_moe_config("traditional", "dareties_a", base_dir, adapter_dirs, **common_extra)
    cfg_b = _lora_moe_config("traditional", "dareties_b", base_dir, adapter_dirs, **common_extra)
    cfg_diff_seed = _lora_moe_config(
        "traditional",
        "dareties_c",
        base_dir,
        adapter_dirs,
        shared_weights="dare_ties",
        dare_drop_rate=0.3,
        ties_density=0.5,
        merge_seed=999,
    )

    out_stream_1 = _build_in_dir(cfg_a, tmp_path / "dare_stream_1", streaming=True)
    out_stream_2 = _build_in_dir(cfg_b, tmp_path / "dare_stream_2", streaming=True)
    out_nostream = _build_in_dir(cfg_a, tmp_path / "dare_nostream", streaming=False)
    out_diff_seed = _build_in_dir(cfg_diff_seed, tmp_path / "dare_diff_seed", streaming=True)

    m_s1 = load(str(out_stream_1)).eval()
    m_s2 = load(str(out_stream_2)).eval()
    m_ns = load(str(out_nostream)).eval()
    m_diff = load(str(out_diff_seed)).eval()

    sd_s1 = m_s1.state_dict()
    sd_s2 = m_s2.state_dict()
    sd_ns = m_ns.state_dict()
    sd_diff = m_diff.state_dict()

    for key in sd_s1:
        # Determinism across repeated runs with identical merge_seed
        assert torch.equal(sd_s1[key], sd_s2[key]), f"Non-deterministic DARE-TIES tensor: {key}"
        # Streaming == non-streaming parity
        assert torch.allclose(sd_s1[key], sd_ns[key], atol=1e-6), f"Streaming mismatch: {key}"

    # Different merge_seed produces different shared adapted projections (e.g. o_proj)
    assert not torch.equal(
        sd_s1["model.layers.0.self_attn.o_proj.weight"],
        sd_diff["model.layers.0.self_attn.o_proj.weight"],
    )

    with torch.no_grad():
        logits_s1 = m_s1(input_ids=PROMPT).logits
        logits_s2 = m_s2(input_ids=PROMPT).logits
        logits_ns = m_ns(input_ids=PROMPT).logits
    assert torch.equal(logits_s1, logits_s2)
    assert torch.allclose(logits_s1, logits_ns, atol=1e-5)

    # Mathematical invariant: dare_drop_rate=0.0 reduces DARE-TIES identically to TIES
    out_dare0 = _build_in_dir(
        _lora_moe_config(
            "traditional", "darezero", base_dir, adapter_dirs,
            shared_weights="dare_ties", dare_drop_rate=0.0, ties_density=0.5, merge_seed=123,
        ),
        tmp_path / "dare_drop0",
        streaming=True,
    )
    out_ties = _build_in_dir(
        _lora_moe_config(
            "traditional", "tiesref", base_dir, adapter_dirs,
            shared_weights="ties", ties_density=0.5,
        ),
        tmp_path / "ties_ref",
        streaming=True,
    )
    sd_dare0 = load(str(out_dare0)).state_dict()
    sd_ties = load(str(out_ties)).state_dict()
    for key in sd_dare0:
        assert torch.allclose(sd_dare0[key], sd_ties[key], atol=1e-6), f"dare0!=ties on {key}"

    # Validation rejects out-of-range dare_drop_rate and non-int merge_seed
    with pytest.raises(ValueError, match="dare_drop_rate"):
        build_moe(
            config=_lora_moe_config(
                "traditional", "bad_dare", base_dir, adapter_dirs,
                shared_weights="dare_ties", dare_drop_rate=1.0,
            ),
            torch_dtype=torch.float32,
            output_dir=str(tmp_path / "bad_dare_out"),
        )
    with pytest.raises(ValueError, match="merge_seed"):
        build_moe(
            config=_lora_moe_config(
                "traditional", "bad_seed", base_dir, adapter_dirs,
                shared_weights="dare_ties", merge_seed=True,
            ),
            torch_dtype=torch.float32,
            output_dir=str(tmp_path / "bad_seed_out"),
        )


def test_inspect_config_checkpoint_and_model_card_redaction(qwen3_lora_suite, tmp_path):
    """
    `inspect_config()`, `inspect_checkpoint()`, and `model_card()` handle LoRA-to-MoE
    configs and checkpoints cleanly, and `model_card()` redacts all local base/adapter paths.
    """
    base_dir = qwen3_lora_suite["base_dir"]
    adapter_dirs = qwen3_lora_suite["adapter_dirs"]

    cfg = _lora_moe_config(
        "traditional",
        "loracardmoe",
        base_dir,
        adapter_dirs,
        shared_weights="dare_ties",
        dare_drop_rate=0.3,
        merge_seed=42,
    )

    # 1. inspect_config() without reading weights
    cfg_report = inspect_config(cfg, dtype="float32")
    assert cfg_report["kind"] == "config"
    assert cfg_report["base_model"] == base_dir
    assert cfg_report["has_lora_adapters"] is True
    assert cfg_report["streaming_lora_fusion"] is True
    assert cfg_report["shared_weights"] == "dare_ties"
    assert len(cfg_report["experts"]) == 3
    for i, exp in enumerate(cfg_report["experts"]):
        assert exp["model_id"] == base_dir
        assert exp["adapter_id"] == adapter_dirs[i]
        assert exp["adapter_is_local"] is True

    # 2. Build via CLI so mixturekit_config.json is written alongside config.json
    cfg_path = tmp_path / "lora_build.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out_dir = tmp_path / "lora_built"
    assert cli(["build", str(cfg_path), "--output", str(out_dir), "--dtype", "float32"]) == 0

    # 3. inspect_checkpoint()
    ckpt_report = inspect_checkpoint(str(out_dir))
    assert ckpt_report["kind"] == "checkpoint"
    assert ckpt_report["has_lora_adapters"] is True
    assert [e["adapter_id"] for e in ckpt_report["experts"]] == adapter_dirs

    # 4. model_card() redacts local paths of both base_model and adapters
    card = model_card(str(out_dir), repo_id="my-org/qwen3-lora-moe")
    front = yaml.safe_load(card.split("---")[1])
    assert "lora" in front["tags"]
    assert "base_model" not in front  # all paths are local

    # Parent directories of local base_model and local adapters must never leak into the card
    base_parent = os.path.dirname(base_dir)
    adapter_parent = os.path.dirname(adapter_dirs[0])
    assert base_parent not in card
    assert adapter_parent not in card
    assert "local adapter `adapter_std`" in card
    assert "local adapter `adapter_rslora`" in card
    assert "<local: adapter_std>" in card
    assert "<local: qwen3_0>" in card
    assert "dare_ties" in card


def test_dora_and_quantized_adapters_are_rejected(qwen3_lora_suite, tmp_path):
    """DoRA (use_dora=True or lora_magnitude_vector) and quantized adapters raise clear ValueError."""
    base_dir = qwen3_lora_suite["base_dir"]
    base_sd = qwen3_lora_suite["base_sd"]

    # Case 1: adapter_config.json has use_dora=True
    dora_cfg_dir = tmp_path / "dora_cfg"
    _create_synthetic_lora_adapter(base_sd, dora_cfg_dir, seed=11)
    cfg_file = dora_cfg_dir / "adapter_config.json"
    cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
    cfg_data["use_dora"] = True
    cfg_file.write_text(json.dumps(cfg_data), encoding="utf-8")

    with pytest.raises(ValueError, match="DoRA"):
        LoraAdapter(str(dora_cfg_dir))

    with pytest.raises(ValueError, match="DoRA"):
        build_moe(
            config=_lora_moe_config(
                "traditional",
                "bad_dora_moe",
                base_dir,
                [str(dora_cfg_dir), qwen3_lora_suite["adapter_dirs"][0]],
            ),
            torch_dtype=torch.float32,
            output_dir=str(tmp_path / "bad_dora_out"),
            streaming=True,
        )

    # Case 2: weights contain lora_magnitude_vector even if use_dora is omitted
    dora_weight_dir = tmp_path / "dora_weight"
    dora_weight_dir.mkdir()
    (dora_weight_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 8}), encoding="utf-8"
    )
    save_file(
        {
            "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight": torch.zeros((4, 32)),
            "base_model.model.model.layers.0.mlp.gate_proj.lora_B.weight": torch.zeros((64, 4)),
            "base_model.model.model.layers.0.mlp.gate_proj.lora_magnitude_vector": torch.ones((64,)),
        },
        str(dora_weight_dir / "adapter_model.safetensors"),
    )
    with pytest.raises(ValueError, match="DoRA"):
        LoraAdapter(str(dora_weight_dir))

    # Case 3: quantized adapter flag rejected
    quant_dir = tmp_path / "quant_adapter"
    _create_synthetic_lora_adapter(base_sd, quant_dir, seed=22)
    q_file = quant_dir / "adapter_config.json"
    q_data = json.loads(q_file.read_text(encoding="utf-8"))
    q_data["load_in_4bit"] = True
    q_file.write_text(json.dumps(q_data), encoding="utf-8")
    with pytest.raises(ValueError, match="Quantized"):
        LoraAdapter(str(quant_dir))
