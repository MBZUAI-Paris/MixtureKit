"""
Fast CPU dual-version (Transformers 4.x / 5.x) tests for Phase 8 frontier upgrades:
1. Multi-SLERP (`shared_weights="multi_slerp"`) and DELLA-MagPrune (`shared_weights="della"`)
2. Cross-Tokenizer Vocabulary Alignment (`align_vocabularies=True`)
3. Progressive Expert Expansion (`MixtureKit.expand.expand_experts` & `mixturekit expand`)
4. Sub-MoE Subspace SVD Consolidation (`merge_redundant_experts(..., method="subspace_svd")`)
5. OCP MXFP4 (`fake_quantize_mxfp4`, `audit_quantization(..., quant_format="mxfp4")`, CLI)
   and 2-stage `llama-imatrix` + router-safe GGUF plans (`gguf_quantization_plan`)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import pytest
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast, Qwen3Config

import MixtureKit
from MixtureKit import build_moe
from MixtureKit.MoeExperts import MoeExperts, _merge_multi_slerp
from MixtureKit.cli import main as cli
from MixtureKit.expand import expand_experts
from MixtureKit.export import export_native, gguf_quantization_plan
from MixtureKit.prune import _merge_pair_tensors, merge_redundant_experts
from MixtureKit.quant_audit import audit_quantization, fake_quantize_mxfp4
from conftest import PROMPT, SPECIAL, WORDS, load, moe_config

EVAL_PROMPTS = [
    "the quick brown fox jumps over lazy dog",
    "what is one plus two answer three",
    "hello world quick brown fox four",
]


def _read_weights(model_dir: str | Path) -> Dict[str, torch.Tensor]:
    weights: Dict[str, torch.Tensor] = {}
    for file in sorted(Path(model_dir).glob("*.safetensors")):
        weights.update(load_file(str(file)))
    return weights


def _make_word_tokenizer(tokens: List[str]) -> PreTrainedTokenizerFast:
    vocab = {tok: idx for idx, tok in enumerate(tokens)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
    )


def _make_marker_vec(canonical_idx: int, hidden_size: int, *, offset: float, scale: float) -> torch.Tensor:
    base = torch.arange(hidden_size, dtype=torch.float32) * 0.01
    return base + (float(canonical_idx + 1) * scale + offset)


@pytest.fixture(scope="module")
def qwen3_trad_2exp(experts, tmp_path_factory) -> str:
    """2-expert Traditional Qwen3 MoE with deterministic persisted random routers."""
    out = tmp_path_factory.mktemp("frontier_trad_2exp") / "qwen3_trad_2exp"
    build_moe(
        config=moe_config(
            "traditional",
            "frontier_qwen3_trad_2exp",
            experts["qwen3"][:2],
            router_init="random",
            router_seed=5,
        ),
        torch_dtype=torch.float32,
        streaming=True,
        output_dir=str(out),
    )
    return str(out)


@pytest.fixture(scope="module")
def qwen3_trad_3exp(experts, tmp_path_factory) -> str:
    """3-expert Traditional Qwen3 MoE with deterministic persisted random routers."""
    out = tmp_path_factory.mktemp("frontier_trad_3exp") / "qwen3_trad_3exp"
    build_moe(
        config=moe_config(
            "traditional",
            "frontier_qwen3_trad_3exp",
            experts["qwen3"],
            router_init="random",
            router_seed=13,
        ),
        torch_dtype=torch.float32,
        streaming=True,
        output_dir=str(out),
    )
    return str(out)


@pytest.fixture(scope="module")
def qwen3_btx_2exp(experts, tmp_path_factory) -> str:
    """2-expert BTX Qwen3 MoE with deterministic persisted random routers."""
    out = tmp_path_factory.mktemp("frontier_btx_2exp") / "qwen3_btx_2exp"
    build_moe(
        config=moe_config(
            "btx",
            "frontier_qwen3_btx_2exp",
            experts["qwen3"][:2],
            router_init="random",
            router_seed=9,
        ),
        torch_dtype=torch.float32,
        streaming=True,
        output_dir=str(out),
    )
    return str(out)


# ========================================================================================
# 1. Multi-SLERP & DELLA (`shared_weights`)
# ========================================================================================


def test_multi_slerp_3_experts_streaming_parity_and_finite_logits(experts, tmp_path):
    weights = [0.5, 0.3, 0.2]
    out_stream = tmp_path / "mslerp_stream"
    out_full = tmp_path / "mslerp_full"

    common_cfg = dict(
        shared_weights="multi_slerp",
        expert_weights=weights,
        router_init="random",
        router_seed=11,
    )
    build_moe(
        config=moe_config("traditional", "mslerp_qwen3_stream", experts["qwen3"], **common_cfg),
        torch_dtype=torch.float32,
        streaming=True,
        output_dir=str(out_stream),
    )
    build_moe(
        config=moe_config("traditional", "mslerp_qwen3_full", experts["qwen3"], **common_cfg),
        torch_dtype=torch.float32,
        streaming=False,
        output_dir=str(out_full),
    )

    # Config metadata records multi_slerp
    with open(out_stream / "mixturekit_config.json", encoding="utf-8") as f:
        mk_cfg = json.load(f)
    assert mk_cfg["shared_weights"] == "multi_slerp"

    # Streaming == non-streaming weight parity
    w_stream = _read_weights(out_stream)
    w_full = _read_weights(out_full)
    assert w_stream.keys() == w_full.keys()
    for key in w_stream:
        assert torch.allclose(w_stream[key], w_full[key], atol=1e-5), f"Mismatch at {key}"

    # Verify a shared attention projection matches direct _merge_multi_slerp math
    exp_weights = [_read_weights(p) for p in experts["qwen3"]]
    probe_key = "model.layers.0.self_attn.q_proj.weight"
    expected = _merge_multi_slerp([ew[probe_key] for ew in exp_weights], weights)
    assert torch.allclose(w_stream[probe_key], expected, atol=1e-5)

    # Clean reload + finite logits + streaming/non-streaming logit parity
    m_stream, info_s = load(str(out_stream), output_loading_info=True)
    m_full, info_f = load(str(out_full), output_loading_info=True)
    assert not info_s["missing_keys"] and not info_s["unexpected_keys"]
    assert not info_f["missing_keys"] and not info_f["unexpected_keys"]

    m_stream.eval()
    m_full.eval()
    with torch.no_grad():
        logits_stream = m_stream(input_ids=PROMPT, use_cache=False).logits
        logits_full = m_full(input_ids=PROMPT, use_cache=False).logits
    assert torch.isfinite(logits_stream).all()
    assert torch.isfinite(logits_full).all()
    assert torch.allclose(logits_stream, logits_full, atol=1e-5)


def test_multi_slerp_identical_expert_reproduction_and_validation(experts, tmp_path):
    exp0 = experts["qwen3"][0]
    out_dir = tmp_path / "mslerp_identical"
    build_moe(
        config=moe_config(
            "traditional",
            "mslerp_identical_qwen3",
            [exp0, exp0, exp0],
            shared_weights="multi_slerp",
            expert_weights=[0.6, 0.3, 0.1],
            router_init="random",
            router_seed=3,
        ),
        torch_dtype=torch.float32,
        streaming=True,
        output_dir=str(out_dir),
    )

    orig_w = _read_weights(exp0)
    merged_w = _read_weights(out_dir)

    # Every shared (non-MLP, non-gate) tensor must reproduce expert 0 identically
    shared_checked = 0
    for key, orig_t in orig_w.items():
        if ".mlp." in key:
            continue
        assert key in merged_w
        assert torch.allclose(merged_w[key], orig_t, atol=1e-5), f"Identical reproduction failed at {key}"
        shared_checked += 1
    assert shared_checked > 0

    # Unit checks on _merge_multi_slerp edge cases
    t = torch.tensor([[1.0, -2.0, 0.5], [0.25, 3.0, -1.5]], dtype=torch.float32)
    assert torch.allclose(_merge_multi_slerp([t, t, t], [0.2, 0.5, 0.3]), t, atol=1e-5)

    zero_t = torch.zeros_like(t)
    assert torch.allclose(
        _merge_multi_slerp([zero_t, t], [0.5, 0.5]),
        0.5 * t,
        atol=1e-6,
    )

    with pytest.raises(ValueError, match="weights must sum to a positive"):
        _merge_multi_slerp([t, t], [0.0, 0.0])

    # Validation: multi_slerp requires >= 2 experts
    with pytest.raises(ValueError, match="multi_slerp"):
        MoeExperts(
            moe_config(
                "traditional",
                "mslerp_one_exp",
                [exp0],
                num_experts_per_tok=1,
                shared_weights="multi_slerp",
            ),
            torch_dtype=torch.float32,
        )


def test_della_3_experts_determinism_streaming_parity_and_validation(experts, tmp_path):
    out_stream_a = tmp_path / "della_stream_a"
    out_stream_b = tmp_path / "della_stream_b"
    out_full = tmp_path / "della_full"
    out_other_seed = tmp_path / "della_other_seed"

    della_kwargs = dict(
        shared_weights="della",
        della_density=0.5,
        della_epsilon=0.15,
        merge_seed=123,
        router_init="random",
        router_seed=11,
    )

    build_moe(
        config=moe_config("traditional", "della_qwen3_sa", experts["qwen3"], **della_kwargs),
        torch_dtype=torch.float32,
        streaming=True,
        output_dir=str(out_stream_a),
    )
    build_moe(
        config=moe_config("traditional", "della_qwen3_sb", experts["qwen3"], **della_kwargs),
        torch_dtype=torch.float32,
        streaming=True,
        output_dir=str(out_stream_b),
    )
    build_moe(
        config=moe_config("traditional", "della_qwen3_full", experts["qwen3"], **della_kwargs),
        torch_dtype=torch.float32,
        streaming=False,
        output_dir=str(out_full),
    )
    build_moe(
        config=moe_config(
            "traditional",
            "della_qwen3_seed999",
            experts["qwen3"],
            **{**della_kwargs, "merge_seed": 999},
        ),
        torch_dtype=torch.float32,
        streaming=True,
        output_dir=str(out_other_seed),
    )

    w_sa = _read_weights(out_stream_a)
    w_sb = _read_weights(out_stream_b)
    w_full = _read_weights(out_full)
    w_seed999 = _read_weights(out_other_seed)

    assert w_sa.keys() == w_sb.keys() == w_full.keys()
    for key in w_sa:
        # Exact determinism across repeated runs with identical merge_seed
        assert torch.equal(w_sa[key], w_sb[key]), f"Non-deterministic DELLA weight at {key}"
        # Streaming == non-streaming parity
        assert torch.allclose(w_sa[key], w_full[key], atol=1e-5), f"Streaming parity failed at {key}"

    # Different merge_seed changes stochastic drop masks on shared tensors
    probe_key = "model.layers.0.self_attn.q_proj.weight"
    assert not torch.allclose(w_sa[probe_key], w_seed999[probe_key], atol=1e-6)

    # Clean reload + finite logits + streaming/non-streaming logit parity
    m_stream, info_s = load(str(out_stream_a), output_loading_info=True)
    m_full, info_f = load(str(out_full), output_loading_info=True)
    assert not info_s["missing_keys"] and not info_s["unexpected_keys"]
    assert not info_f["missing_keys"] and not info_f["unexpected_keys"]

    m_stream.eval()
    m_full.eval()
    with torch.no_grad():
        logits_stream = m_stream(input_ids=PROMPT, use_cache=False).logits
        logits_full = m_full(input_ids=PROMPT, use_cache=False).logits
    assert torch.isfinite(logits_stream).all()
    assert torch.isfinite(logits_full).all()
    assert torch.allclose(logits_stream, logits_full, atol=1e-5)

    # Validation: reject invalid della_density and della_epsilon
    for bad_density in (0.0, -0.2, 1.01, True, float("nan")):
        with pytest.raises(ValueError, match="della_density"):
            MoeExperts(
                moe_config(
                    "traditional",
                    "della_bad_density",
                    experts["qwen3"],
                    shared_weights="della",
                    della_density=bad_density,
                ),
                torch_dtype=torch.float32,
            )

    for bad_eps in (-0.01, 0.5, 0.75, True, float("inf")):
        with pytest.raises(ValueError, match="della_epsilon"):
            MoeExperts(
                moe_config(
                    "traditional",
                    "della_bad_eps",
                    experts["qwen3"],
                    shared_weights="della",
                    della_epsilon=bad_eps,
                ),
                torch_dtype=torch.float32,
            )


# ========================================================================================
# 2. Cross-Tokenizer Vocabulary Alignment (`align_vocabularies=True`)
# ========================================================================================


def test_cross_tokenizer_vocab_alignment_permuted_ids_and_extra_token(tmp_path):
    hidden_size = 32
    base_tokens = list(SPECIAL) + list(WORDS)
    # Permute all word tokens in expert 1 (reverse order) AND append an extra token
    permuted_words = list(reversed(WORDS))
    extra_token = "<extra_domain_tok>"
    tokens_0 = list(base_tokens)
    tokens_1 = list(SPECIAL) + permuted_words + [extra_token]

    tok_0 = _make_word_tokenizer(tokens_0)
    tok_1 = _make_word_tokenizer(tokens_1)
    vocab_0 = tok_0.get_vocab()
    vocab_1 = tok_1.get_vocab()

    # Confirm the word tokens genuinely have permuted IDs across the two tokenizers
    permuted_count = sum(1 for w in WORDS if vocab_0[w] != vocab_1[w])
    assert permuted_count == len(WORDS)
    assert extra_token not in vocab_0 and extra_token in vocab_1

    canonical_ids = {tok: idx for idx, tok in enumerate(tokens_0 + [extra_token])}

    # Create two tiny untied Qwen3 experts with deterministic marker vectors
    exp0_dir = tmp_path / "vocab_exp0"
    exp1_dir = tmp_path / "vocab_exp1"

    embed_0_expected: Dict[str, torch.Tensor] = {}
    embed_1_expected: Dict[str, torch.Tensor] = {}
    lm_head_0_expected: Dict[str, torch.Tensor] = {}
    lm_head_1_expected: Dict[str, torch.Tensor] = {}

    for idx, (exp_dir, tok, vocab, seed, emb_offset, head_offset, emb_store, head_store) in enumerate(
        [
            (exp0_dir, tok_0, vocab_0, 8100, 1.0, -2.0, embed_0_expected, lm_head_0_expected),
            (exp1_dir, tok_1, vocab_1, 8101, 5.0, 7.0, embed_1_expected, lm_head_1_expected),
        ]
    ):
        cfg = Qwen3Config(
            vocab_size=len(vocab),
            hidden_size=hidden_size,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            max_position_embeddings=128,
            tie_word_embeddings=False,
            pad_token_id=vocab["<pad>"],
            bos_token_id=vocab["<bos>"],
            eos_token_id=vocab["<eos>"],
        )
        torch.manual_seed(seed)
        model = AutoModelForCausalLM.from_config(cfg)
        with torch.no_grad():
            for tok_str, tok_id in vocab.items():
                cid = canonical_ids[tok_str]
                e_vec = _make_marker_vec(cid, hidden_size, offset=emb_offset, scale=10.0)
                h_vec = _make_marker_vec(cid, hidden_size, offset=head_offset, scale=3.0)
                model.model.embed_tokens.weight[tok_id].copy_(e_vec)
                model.lm_head.weight[tok_id].copy_(h_vec)
                emb_store[tok_str] = e_vec
                head_store[tok_str] = h_vec
        model.save_pretrained(exp_dir)
        tok.save_pretrained(exp_dir)

    out_stream = tmp_path / "vocab_aligned_stream"
    out_full = tmp_path / "vocab_aligned_full"

    for out_dir, name, is_streaming in [
        (out_stream, "vocab_align_stream", True),
        (out_full, "vocab_align_full", False),
    ]:
        build_moe(
            config=moe_config(
                "traditional",
                name,
                [str(exp0_dir), str(exp1_dir)],
                shared_weights="average",
                align_vocabularies=True,
                router_init="random",
                router_seed=7,
            ),
            torch_dtype=torch.float32,
            streaming=is_streaming,
            output_dir=str(out_dir),
        )

    w_stream = _read_weights(out_stream)
    w_full = _read_weights(out_full)
    assert w_stream.keys() == w_full.keys()
    for key in w_stream:
        assert torch.allclose(w_stream[key], w_full[key], atol=1e-6), f"Alignment parity failed at {key}"

    # Verify config.json and mixturekit_config.json persist align_vocabularies=True
    with open(out_stream / "config.json", encoding="utf-8") as f:
        saved_cfg = json.load(f)
    with open(out_stream / "mixturekit_config.json", encoding="utf-8") as f:
        saved_mk_cfg = json.load(f)
    assert saved_cfg.get("align_vocabularies") is True
    assert saved_mk_cfg.get("align_vocabularies") is True

    # Reference tokenizer is expert 1 (largest vocab, len=23)
    merged_tok = AutoTokenizer.from_pretrained(str(out_stream))
    merged_vocab = merged_tok.get_vocab()
    assert len(merged_vocab) == len(vocab_1)
    assert merged_vocab == vocab_1

    merged_embed_stream = w_stream["model.embed_tokens.weight"]
    merged_embed_full = w_full["model.embed_tokens.weight"]
    merged_head_stream = w_stream["lm_head.weight"]
    merged_head_full = w_full["lm_head.weight"]
    assert merged_embed_stream.shape == (len(vocab_1), hidden_size)
    assert merged_head_stream.shape == (len(vocab_1), hidden_size)

    raw_embed_0 = _read_weights(exp0_dir)["model.embed_tokens.weight"]
    raw_embed_1 = _read_weights(exp1_dir)["model.embed_tokens.weight"]

    # Every shared token string must equal exact 0.5 * (exp0[tok] + exp1[tok]) by token string
    for tok_str in base_tokens:
        r_id = merged_vocab[tok_str]
        expected_e = 0.5 * (embed_0_expected[tok_str] + embed_1_expected[tok_str])
        expected_h = 0.5 * (lm_head_0_expected[tok_str] + lm_head_1_expected[tok_str])
        assert torch.allclose(merged_embed_stream[r_id], expected_e, atol=1e-5), (
            f"Streaming embed mismatch for token {tok_str!r}"
        )
        assert torch.allclose(merged_embed_full[r_id], expected_e, atol=1e-5), (
            f"Non-streaming embed mismatch for token {tok_str!r}"
        )
        assert torch.allclose(merged_head_stream[r_id], expected_h, atol=1e-5), (
            f"Streaming lm_head mismatch for token {tok_str!r}"
        )
        assert torch.allclose(merged_head_full[r_id], expected_h, atol=1e-5), (
            f"Non-streaming lm_head mismatch for token {tok_str!r}"
        )

        # Prove zero ID-scrambling corruption on permuted tokens
        if vocab_0[tok_str] != r_id and r_id < raw_embed_0.shape[0]:
            naive_scrambled = 0.5 * (raw_embed_0[r_id] + raw_embed_1[r_id])
            assert not torch.allclose(merged_embed_stream[r_id], naive_scrambled, atol=1e-2)

    # Extra token present only in expert 1 must preserve expert 1's exact vector (not diluted by 0.5)
    extra_id = merged_vocab[extra_token]
    assert torch.allclose(merged_embed_stream[extra_id], embed_1_expected[extra_token], atol=1e-5)
    assert torch.allclose(merged_embed_full[extra_id], embed_1_expected[extra_token], atol=1e-5)
    assert torch.allclose(merged_head_stream[extra_id], lm_head_1_expected[extra_token], atol=1e-5)
    assert torch.allclose(merged_head_full[extra_id], lm_head_1_expected[extra_token], atol=1e-5)

    # Clean reload & finite forward pass
    model, info = load(str(out_stream), output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    encoded = merged_tok("the quick brown fox " + extra_token, return_tensors="pt")
    with torch.no_grad():
        logits = model(input_ids=encoded["input_ids"], use_cache=False).logits
    assert torch.isfinite(logits).all()

    # BTS rejects align_vocabularies=True
    with pytest.raises(ValueError, match="align_vocabularies"):
        MoeExperts(
            moe_config(
                "bts",
                "bts_align_reject",
                [str(exp0_dir), str(exp1_dir)],
                align_vocabularies=True,
            ),
            torch_dtype=torch.float32,
        )


# ========================================================================================
# 3. Progressive Expert Expansion (`expand_experts` & `mixturekit expand`)
# ========================================================================================


def test_expand_experts_traditional_explicit_and_prompts_and_determinism(qwen3_trad_2exp, tmp_path):
    assert MixtureKit.expand_experts is expand_experts

    src_weights = _read_weights(qwen3_trad_2exp)

    # 3A. Explicit source_experts: 2 -> 4 experts (cloning [1, 0])
    out_explicit = tmp_path / "trad_expanded_explicit"
    summary = expand_experts(
        qwen3_trad_2exp,
        str(out_explicit),
        source_experts=[1, 0],
        noise_std=1e-4,
        seed=42,
    )
    assert summary["old_num_experts"] == 2
    assert summary["new_num_experts"] == 4
    assert len(summary["added_experts"]) == 2
    assert summary["source_experts"] == ["expert_1", "expert_0"]
    assert summary["noise_std"] == pytest.approx(1e-4)

    with open(out_explicit / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    assert cfg["num_experts"] == 4
    assert len(cfg["expert_names"]) == 4
    assert len(cfg["expert_model_ids"]) == 4

    exp_w = _read_weights(out_explicit)
    # Original experts 0 and 1 are bitwise identical; cloned experts 2 (from 1) and 3 (from 0)
    # have small Gaussian symmetry-breaking noise; router gates expanded cleanly.
    for layer_idx in range(4):
        gate_key = f"model.layers.{layer_idx}.mlp.gate.weight"
        assert exp_w[gate_key].shape[0] == 4
        assert torch.equal(exp_w[gate_key][0], src_weights[gate_key][0])
        assert torch.equal(exp_w[gate_key][1], src_weights[gate_key][1])
        assert torch.equal(exp_w[gate_key][2], src_weights[gate_key][1])
        assert torch.equal(exp_w[gate_key][3], src_weights[gate_key][0])

        for proj in ("gate_proj", "up_proj", "down_proj"):
            k0 = f"model.layers.{layer_idx}.mlp.experts.0.{proj}.weight"
            k1 = f"model.layers.{layer_idx}.mlp.experts.1.{proj}.weight"
            k2 = f"model.layers.{layer_idx}.mlp.experts.2.{proj}.weight"
            k3 = f"model.layers.{layer_idx}.mlp.experts.3.{proj}.weight"
            assert torch.equal(exp_w[k0], src_weights[k0])
            assert torch.equal(exp_w[k1], src_weights[k1])
            assert torch.allclose(exp_w[k2], src_weights[k1], atol=1e-2)
            assert not torch.equal(exp_w[k2], src_weights[k1])
            assert torch.allclose(exp_w[k3], src_weights[k0], atol=1e-2)
            assert not torch.equal(exp_w[k3], src_weights[k0])

    # Clean reload + finite logits
    model_exp, info = load(str(out_explicit), output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert model_exp.config.num_experts == 4
    model_exp.eval()
    with torch.no_grad():
        logits = model_exp(input_ids=PROMPT, use_cache=False).logits
    assert torch.isfinite(logits).all()

    # Determinism check with identical seed + exact clone check with noise_std=0.0
    out_repeat = tmp_path / "trad_expanded_repeat"
    expand_experts(
        qwen3_trad_2exp,
        str(out_repeat),
        source_experts=[1, 0],
        noise_std=1e-4,
        seed=42,
    )
    rep_w = _read_weights(out_repeat)
    for key in exp_w:
        assert torch.equal(exp_w[key], rep_w[key])

    out_zero_noise = tmp_path / "trad_expanded_zero_noise"
    expand_experts(
        qwen3_trad_2exp,
        str(out_zero_noise),
        source_experts=[0],
        noise_std=0.0,
    )
    zn_w = _read_weights(out_zero_noise)
    assert torch.equal(
        zn_w["model.layers.0.mlp.experts.2.gate_proj.weight"],
        src_weights["model.layers.0.mlp.experts.0.gate_proj.weight"],
    )

    # 3B. Auto load-based expansion via prompts: 2 -> 4 experts
    out_prompts = tmp_path / "trad_expanded_prompts"
    summary_p = expand_experts(
        qwen3_trad_2exp,
        str(out_prompts),
        add_experts=2,
        prompts=EVAL_PROMPTS,
        noise_std=1e-4,
        seed=7,
        device="cpu",
    )
    assert summary_p["old_num_experts"] == 2
    assert summary_p["new_num_experts"] == 4
    assert len(summary_p["added_experts"]) == 2
    assert len(summary_p["source_experts"]) == 2

    model_p, info_p = load(str(out_prompts), output_loading_info=True)
    assert not info_p["missing_keys"] and not info_p["unexpected_keys"]
    assert model_p.config.num_experts == 4
    with torch.no_grad():
        logits_p = model_p(input_ids=PROMPT, use_cache=False).logits
    assert torch.isfinite(logits_p).all()


def test_expand_experts_btx_and_cli_and_validation(qwen3_btx_2exp, qwen3_trad_2exp, tmp_path, capsys):
    # BTX 2 -> 3 experts
    src_btx_w = _read_weights(qwen3_btx_2exp)
    out_btx = tmp_path / "btx_expanded_3"
    summary_btx = expand_experts(
        qwen3_btx_2exp,
        str(out_btx),
        add_experts=1,
        source_experts=[0],
        noise_std=1e-4,
        seed=19,
    )
    assert summary_btx["old_num_experts"] == 2
    assert summary_btx["new_num_experts"] == 3
    assert len(summary_btx["added_experts"]) == 1

    btx_w = _read_weights(out_btx)
    gate_keys = [k for k in btx_w if k.endswith(".gate.weight")]
    assert gate_keys
    for gk in gate_keys:
        assert btx_w[gk].shape[0] == 3
        assert torch.equal(btx_w[gk][0], src_btx_w[gk][0])
        assert torch.equal(btx_w[gk][1], src_btx_w[gk][1])
        assert torch.equal(btx_w[gk][2], src_btx_w[gk][0])

    model_btx, info_btx = load(str(out_btx), output_loading_info=True)
    assert not info_btx["missing_keys"] and not info_btx["unexpected_keys"]
    assert model_btx.config.num_experts == 3
    with torch.no_grad():
        logits_btx = model_btx(input_ids=PROMPT, use_cache=False).logits
    assert torch.isfinite(logits_btx).all()

    # CLI: mixturekit expand MODEL OUT --add-experts 1 --json
    out_cli = tmp_path / "cli_expanded"
    rc = cli(["expand", qwen3_trad_2exp, str(out_cli), "--add-experts", "1", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["old_num_experts"] == 2
    assert payload["new_num_experts"] == 3
    assert len(payload["added_experts"]) == 1

    model_cli, info_cli = load(str(out_cli), output_loading_info=True)
    assert not info_cli["missing_keys"] and not info_cli["unexpected_keys"]
    assert model_cli.config.num_experts == 3
    with torch.no_grad():
        assert torch.isfinite(model_cli(input_ids=PROMPT, use_cache=False).logits).all()

    # Validation checks
    with pytest.raises(ValueError, match="not both"):
        expand_experts(
            qwen3_trad_2exp,
            str(tmp_path / "bad_both"),
            source_experts=[0],
            prompts=EVAL_PROMPTS,
        )
    with pytest.raises(ValueError, match="add_experts"):
        expand_experts(qwen3_trad_2exp, str(tmp_path / "bad_add"), add_experts=0)


# ========================================================================================
# 4. Sub-MoE Subspace SVD Consolidation (`merge_redundant_experts(..., method="subspace_svd")`)
# ========================================================================================


def test_subspace_svd_merge_redundant_experts_and_cli(qwen3_trad_3exp, tmp_path, capsys):
    # Direct unit checks on _merge_pair_tensors(..., method="subspace_svd")
    torch.manual_seed(77)
    w_a = torch.randn(16, 12, dtype=torch.float32)
    w_b = torch.randn(16, 12, dtype=torch.float32)

    # Identical matrices reproduce themselves
    assert torch.allclose(_merge_pair_tensors(w_a, w_a, "subspace_svd"), w_a, atol=1e-5)

    # Spectral energy preservation: subspace_svd preserves >= naive average Frobenius norm
    merged_svd = _merge_pair_tensors(w_a, w_b, "subspace_svd")
    merged_avg = _merge_pair_tensors(w_a, w_b, "average")
    assert merged_svd.shape == w_a.shape
    assert torch.isfinite(merged_svd).all()
    assert torch.linalg.norm(merged_svd).item() >= torch.linalg.norm(merged_avg).item() - 1e-5

    # 1D bias vector falls back to FP32 average
    b_a = torch.randn(16, dtype=torch.float32)
    b_b = torch.randn(16, dtype=torch.float32)
    assert torch.allclose(
        _merge_pair_tensors(b_a, b_b, "subspace_svd"),
        0.5 * (b_a + b_b),
        atol=1e-6,
    )

    # End-to-end consolidation: merge pair (0, 1) of 3-expert Traditional MoE -> 2 experts
    src_w = _read_weights(qwen3_trad_3exp)
    out_svd = tmp_path / "trad_subspace_svd_merged"
    summary = merge_redundant_experts(
        qwen3_trad_3exp,
        str(out_svd),
        pairs=[(0, 1)],
        method="subspace_svd",
    )
    assert summary["method"] == "subspace_svd"
    assert summary["old_num_experts"] == 3
    assert summary["new_num_experts"] == 2
    assert len(summary["merged_pairs"]) == 1

    merged_w = _read_weights(out_svd)
    for layer_idx in range(4):
        gate_key = f"model.layers.{layer_idx}.mlp.gate.weight"
        assert merged_w[gate_key].shape[0] == 2
        assert torch.allclose(
            merged_w[gate_key][0],
            0.5 * (src_w[gate_key][0] + src_w[gate_key][1]),
            atol=1e-6,
        )
        assert torch.equal(merged_w[gate_key][1], src_w[gate_key][2])

        for proj in ("gate_proj", "up_proj", "down_proj"):
            k0 = f"model.layers.{layer_idx}.mlp.experts.0.{proj}.weight"
            k1 = f"model.layers.{layer_idx}.mlp.experts.1.{proj}.weight"
            k2 = f"model.layers.{layer_idx}.mlp.experts.2.{proj}.weight"
            expected_0 = _merge_pair_tensors(src_w[k0], src_w[k1], "subspace_svd")
            assert torch.allclose(merged_w[k0], expected_0, atol=1e-6)
            assert torch.equal(merged_w[k1], src_w[k2])

    # Clean reload + finite logits + generation
    model, info = load(str(out_svd), output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert model.config.num_experts == 2
    model.eval()
    with torch.no_grad():
        logits = model(input_ids=PROMPT, use_cache=False).logits
    assert torch.isfinite(logits).all()
    gen = model.generate(PROMPT, max_new_tokens=4, do_sample=False)
    assert gen.shape[1] == PROMPT.shape[1] + 4

    # CLI: mixturekit merge-experts MODEL --output OUT --pairs 0,1 --method subspace_svd --json
    out_cli = tmp_path / "cli_subspace_svd"
    rc = cli(
        [
            "merge-experts",
            qwen3_trad_3exp,
            "--output",
            str(out_cli),
            "--pairs",
            "0,1",
            "--method",
            "subspace_svd",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["method"] == "subspace_svd"
    assert payload["new_num_experts"] == 2
    model_cli, info_cli = load(str(out_cli), output_loading_info=True)
    assert not info_cli["missing_keys"] and not info_cli["unexpected_keys"]
    with torch.no_grad():
        assert torch.isfinite(model_cli(input_ids=PROMPT, use_cache=False).logits).all()


# ========================================================================================
# 5. OCP MXFP4 (`fake_quantize_mxfp4`, `audit_quantization`) & 2-stage `imatrix` GGUF
# ========================================================================================


def test_fake_quantize_mxfp4_grid_zero_preservation_and_padding():
    assert MixtureKit.fake_quantize_mxfp4 is fake_quantize_mxfp4

    # Exact E2M1 grid values with max_abs = 6.0 -> E8M0 scale = 2^0 = 1.0 (exact reproduction)
    pos_grid = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    neg_grid = [-0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0]
    exact_block = torch.tensor(pos_grid + neg_grid + pos_grid + neg_grid, dtype=torch.float32)
    assert exact_block.numel() == 32

    q_exact = fake_quantize_mxfp4(exact_block, block_size=32)
    assert torch.equal(q_exact, exact_block)

    # Power-of-two rescaled exact E2M1 grid (scale = 2^-2 = 0.25 and 2^2 = 4.0)
    for scale in (0.25, 4.0):
        scaled_block = exact_block * scale
        assert torch.equal(fake_quantize_mxfp4(scaled_block, block_size=32), scaled_block)

    # Off-grid values snap to nearest signed E2M1 level
    probe = torch.zeros(32, dtype=torch.float32)
    probe[0] = 6.0  # anchors E8M0 block scale to 1.0
    probe[1] = 0.26   # -> 0.5
    probe[2] = -0.26  # -> -0.5
    probe[3] = 0.24   # -> 0.0
    probe[4] = 2.60   # -> 3.0
    probe[5] = -5.10  # -> -6.0
    q_probe = fake_quantize_mxfp4(probe, block_size=32)
    assert q_probe[0].item() == 6.0
    assert q_probe[1].item() == 0.5
    assert q_probe[2].item() == -0.5
    assert q_probe[3].item() == 0.0
    assert q_probe[4].item() == 3.0
    assert q_probe[5].item() == -6.0

    # Zero preservation: all-zero tensor and mixed zero-block + active-block tensor
    zeros = torch.zeros((4, 64), dtype=torch.float32)
    q_zeros = fake_quantize_mxfp4(zeros, block_size=32)
    assert torch.equal(q_zeros, zeros)
    assert torch.isfinite(q_zeros).all()

    mixed = torch.cat([torch.zeros(1, 32), exact_block.unsqueeze(0)], dim=1)
    q_mixed = fake_quantize_mxfp4(mixed, block_size=32)
    assert torch.equal(q_mixed[:, :32], torch.zeros(1, 32))
    assert torch.equal(q_mixed[:, 32:], exact_block.unsqueeze(0))

    # Non-multiple-of-32 shapes, dtype preservation, empty tensor, and validation
    torch.manual_seed(55)
    for shape, dtype in [((3, 37), torch.float32), ((5, 11), torch.bfloat16), ((2, 3, 19), torch.float16)]:
        t = torch.randn(shape, dtype=dtype)
        q = fake_quantize_mxfp4(t, block_size=32)
        assert q.shape == t.shape
        assert q.dtype == t.dtype
        assert torch.isfinite(q).all()

    empty = torch.empty((0, 32), dtype=torch.float32)
    assert fake_quantize_mxfp4(empty).shape == (0, 32)

    with pytest.raises(ValueError, match="block_size"):
        fake_quantize_mxfp4(exact_block, block_size=0)
    with pytest.raises(ValueError, match="block_size"):
        fake_quantize_mxfp4(exact_block, block_size=True)
    with pytest.raises(TypeError, match="torch.Tensor"):
        fake_quantize_mxfp4([1.0, 2.0])  # type: ignore[arg-type]


def test_audit_quantization_mxfp4_and_cli(qwen3_trad_3exp, capsys):
    report = audit_quantization(
        qwen3_trad_3exp,
        EVAL_PROMPTS[:2],
        quant_format="mxfp4",
        group_size=32,
        device="cpu",
    )
    assert report["quant_format"] == "mxfp4"
    assert report["bits"] == 4
    assert report["group_size"] == 32
    assert report["num_prompts"] == 2
    assert report["baseline"]["logit_mse"] == 0.0
    assert report["baseline"]["routing_flip_rate"] == 0.0
    assert report["router_safe"]["protected_router_tensors"] > 0
    assert report["naive_all"]["protected_router_tensors"] == 0
    assert math.isfinite(report["router_safe"]["logit_kl"])
    assert math.isfinite(report["naive_all"]["logit_kl"])
    assert "MXFP4" in report["markdown"]
    assert "ffn_gate_inp=f32" in report["recommendation"]

    # CLI: mixturekit audit-quant MODEL --text "..." --format mxfp4 --json
    capsys.readouterr()  # discard stdout from direct Python audit_quantization() call
    rc = cli(
        [
            "audit-quant",
            qwen3_trad_3exp,
            "--text",
            EVAL_PROMPTS[0],
            "--format",
            "mxfp4",
            "--group-size",
            "32",
            "--device",
            "cpu",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["quant_format"] == "mxfp4"
    assert payload["bits"] == 4
    assert payload["group_size"] == 32
    assert payload["baseline"]["logit_mse"] == 0.0
    assert "MXFP4" in payload["markdown"]

    with pytest.raises(ValueError, match="quant_format"):
        audit_quantization(qwen3_trad_3exp, EVAL_PROMPTS[0], quant_format="fp8", device="cpu")


def test_gguf_quantization_plan_imatrix_router_safe_and_transformers_v5(qwen3_trad_3exp, tmp_path):
    # Test on traditional MixtureKit checkpoint (needs_export=True)
    plan_trad = gguf_quantization_plan(
        qwen3_trad_3exp,
        quant="Q4_K_M",
        output_prefix="qwen3_trad_demo",
        calibration_file="my_calib.txt",
    )
    assert plan_trad["needs_export"] is True
    assert plan_trad["calibration_file"] == "my_calib.txt"
    assert plan_trad["imatrix_file"] == "qwen3_trad_demo-imatrix.dat"
    assert "llama-imatrix" in plan_trad["imatrix_command"]
    assert "my_calib.txt" in plan_trad["imatrix_command"]
    assert "--imatrix" in plan_trad["imatrix_quantize_command"]
    assert "--tensor-type ffn_gate_inp=f32" in plan_trad["imatrix_quantize_command"]
    assert "--tensor-type ffn_gate_inp=f32" in plan_trad["quantize_command"]
    assert "AutoModelForCausalLM.from_pretrained" in plan_trad["transformers_gguf_snippet"]
    assert "gguf_file=" in plan_trad["transformers_gguf_snippet"]
    assert "llama-imatrix" in plan_trad["script"]
    assert "CALIBRATION_FILE" in plan_trad["script"]
    assert "--tensor-type ffn_gate_inp=f32" in plan_trad["script"]
    assert "gguf_file=" in plan_trad["script"]

    # Export native Qwen3-MoE with write_gguf_script=True and check both plan & emitted script
    native_dir = tmp_path / "qwen3_native_export"
    export_native(qwen3_trad_3exp, str(native_dir), verify=True, write_gguf_script=True)

    plan_native = gguf_quantization_plan(
        str(native_dir),
        quant="IQ4_NL",
        output_prefix="qwen3_native_moe",
        calibration_file="wiki_calib.txt",
    )
    assert plan_native["needs_export"] is False
    assert plan_native["quant"] == "IQ4_NL"
    assert plan_native["calibration_file"] == "wiki_calib.txt"
    assert "llama-imatrix" in plan_native["imatrix_command"]
    assert "--imatrix" in plan_native["imatrix_quantize_command"]
    assert "--tensor-type ffn_gate_inp=f32" in plan_native["imatrix_quantize_command"]
    assert "gguf_file=" in plan_native["transformers_gguf_snippet"]

    script_file = native_dir / "convert_to_gguf.sh"
    assert script_file.is_file()
    script_text = script_file.read_text(encoding="utf-8")
    assert "llama-imatrix" in script_text
    assert "--tensor-type ffn_gate_inp=f32" in script_text
    assert "gguf_file=" in script_text
