"""Unit tests for MixtureKit's universal RoutingAdapter architecture and global registry."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from MixtureKit.routing_adapters import (
    GenericPyTorchMoeAdapter,
    MixtureKitBTSAdapter,
    MixtureKitBTXTraditionalAdapter,
    NativeHFMoeAdapter,
    RoutingAdapter,
    compute_routing_weights,
    detect_routing_adapter,
    list_routing_adapters,
    register_routing_adapter,
    unregister_routing_adapter,
)


# ---------------------------------------------------------------------------
# 1. compute_routing_weights tests
# ---------------------------------------------------------------------------


def test_compute_routing_weights_topk_softmax():
    logits = torch.tensor([[3.0, 1.0, -2.0, 0.5], [0.0, 2.0, 4.0, -1.0]])
    weights = compute_routing_weights(logits, top_k=2, strategy="topk_softmax")

    assert weights.dtype == torch.float32
    assert weights.shape == logits.shape
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2), atol=1e-6)
    assert ((weights > 0).sum(dim=-1) == 2).all()

    # Row 0 top-2 are experts 0 and 1 with logits 3.0 and 1.0
    expected_row0 = F.softmax(torch.tensor([3.0, 1.0]), dim=-1)
    assert torch.allclose(weights[0, [0, 1]], expected_row0, atol=1e-6)
    assert weights[0, 2].item() == 0.0 and weights[0, 3].item() == 0.0

    # Row 1 top-2 are experts 2 and 1 with logits 4.0 and 2.0
    expected_row1 = F.softmax(torch.tensor([2.0, 4.0]), dim=-1)
    assert torch.allclose(weights[1, [1, 2]], expected_row1, atol=1e-6)


def test_compute_routing_weights_softmax_topk_renorm_and_unnorm():
    logits = torch.tensor([[2.0, 1.0, 0.5, -1.0]])
    full_probs = F.softmax(logits, dim=-1)

    renorm = compute_routing_weights(logits, top_k=2, strategy="softmax_topk", renorm_topk=True)
    assert renorm.dtype == torch.float32
    assert torch.allclose(renorm.sum(dim=-1), torch.ones(1), atol=1e-6)
    expected_renorm = full_probs[0, :2] / full_probs[0, :2].sum()
    assert torch.allclose(renorm[0, :2], expected_renorm, atol=1e-6)

    unnorm = compute_routing_weights(logits, top_k=2, strategy="softmax_topk", renorm_topk=False)
    assert torch.allclose(unnorm[0, :2], full_probs[0, :2], atol=1e-6)
    assert unnorm[0, 2].item() == 0.0 and unnorm[0, 3].item() == 0.0
    assert unnorm.sum().item() < 1.0


def test_compute_routing_weights_sigmoid_topk_with_score_bias():
    # DeepSeek-V3 / Llama-4 style: select using sigmoid(logits) + bias, weight using unbiased sigmoid
    logits = torch.tensor([[2.0, 0.5, -0.5, -2.0]])
    scores = torch.sigmoid(logits)
    # Huge bias pushes expert 3 into top-2 selection, but weights come from unbiased sigmoid scores
    bias = torch.tensor([0.0, 0.0, 0.0, 10.0])

    weights = compute_routing_weights(
        logits, top_k=2, strategy="sigmoid_topk", score_bias=bias, renorm_topk=True
    )
    assert weights.dtype == torch.float32
    assert torch.allclose(weights.sum(dim=-1), torch.ones(1), atol=1e-6)
    # Selected experts must be 3 (biased) and 0 (highest unbiased score)
    assert weights[0, 0].item() > 0.0 and weights[0, 3].item() > 0.0
    assert weights[0, 1].item() == 0.0 and weights[0, 2].item() == 0.0

    # Unbiased sigmoid weights of experts 0 and 3, renormalized
    expected_pair = scores[0, [0, 3]] / scores[0, [0, 3]].sum()
    assert torch.allclose(weights[0, [0, 3]], expected_pair, atol=1e-6)


def test_compute_routing_weights_topk_softmax_and_softmax_topk_score_bias():
    logits = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    bias = torch.tensor([0.0, 0.0, 5.0, 0.0])

    w_topk = compute_routing_weights(logits, top_k=2, strategy="topk_softmax", score_bias=bias)
    assert w_topk[0, 0].item() > 0 and w_topk[0, 2].item() > 0
    assert torch.allclose(w_topk.sum(dim=-1), torch.ones(1), atol=1e-6)
    # Unbiased softmax over logits [1.0, 0.0] gives > 0.5 to expert 0 despite bias on expert 2
    assert w_topk[0, 0].item() > w_topk[0, 2].item()

    w_soft = compute_routing_weights(logits, top_k=2, strategy="softmax_topk", score_bias=bias)
    assert w_soft[0, 0].item() > 0 and w_soft[0, 2].item() > 0
    assert torch.allclose(w_soft.sum(dim=-1), torch.ones(1), atol=1e-6)
    assert w_soft[0, 0].item() > w_soft[0, 2].item()


def test_compute_routing_weights_router_top_p():
    # Sharply peaked token (row 0) vs uniform token (row 1)
    logits = torch.tensor(
        [
            [5.0, 0.0, 0.0, 0.0],  # probs ~ [0.980, 0.0066, 0.0066, 0.0066]
            [0.0, 0.0, 0.0, 0.0],  # probs = [0.25, 0.25, 0.25, 0.25]
        ]
    )
    for strategy in ("topk_softmax", "softmax_topk", "sigmoid_topk"):
        weights = compute_routing_weights(logits, top_k=4, strategy=strategy, top_p=0.6)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(2), atol=1e-6)
        if strategy != "sigmoid_topk":
            # Row 0 needs only 1 expert to exceed 0.6; row 1 needs 3 experts (0.25+0.25+0.25 >= 0.6)
            assert int((weights[0] > 0).sum().item()) == 1
            assert int((weights[1] > 0).sum().item()) == 3
        else:
            # Sigmoid uniform row has equal normalized scores (0.25 each) -> 3 experts
            assert int((weights[1] > 0).sum().item()) == 3

    # top_k still caps the maximum active experts even when top_p=0.99
    capped = compute_routing_weights(logits, top_k=2, strategy="softmax_topk", top_p=0.99)
    assert int((capped[1] > 0).sum().item()) == 2
    assert torch.allclose(capped.sum(dim=-1), torch.ones(2), atol=1e-6)


def test_compute_routing_weights_shapes_disabled_and_validation():
    # 3D (B, T, E) and bfloat16 -> returns float32 with identical shape
    logits_3d = torch.randn(2, 5, 4, dtype=torch.bfloat16)
    out = compute_routing_weights(logits_3d, top_k=2, strategy="softmax_topk")
    assert out.dtype == torch.float32
    assert out.shape == (2, 5, 4)
    assert torch.allclose(out.sum(dim=-1), torch.ones(2, 5), atol=1e-5)

    # Disabled experts (-inf) never receive positive weight even with score_bias
    masked_logits = torch.tensor([[float("-inf"), float("-inf"), 1.0, 2.0]])
    bias = torch.tensor([100.0, 100.0, 0.0, 0.0])
    for strat in ("topk_softmax", "softmax_topk", "sigmoid_topk"):
        w = compute_routing_weights(masked_logits, top_k=2, strategy=strat, score_bias=bias)
        assert w[0, 0].item() == 0.0 and w[0, 1].item() == 0.0
        assert torch.allclose(w.sum(dim=-1), torch.ones(1), atol=1e-6)

    with pytest.raises(ValueError):
        compute_routing_weights(torch.randn(2, 4), top_k=0)
    with pytest.raises(ValueError):
        compute_routing_weights(torch.randn(2, 4), top_k=2, strategy="unknown")
    with pytest.raises(ValueError):
        compute_routing_weights(torch.randn(2, 4), top_k=2, top_p=0.0)
    with pytest.raises(ValueError):
        compute_routing_weights(torch.randn(2, 4), top_k=2, top_p=1.5)


# ---------------------------------------------------------------------------
# 2. Native HF MoE architectures (real tiny models)
# ---------------------------------------------------------------------------


def _build_tiny_hf_moe(arch: str):
    import transformers

    torch.manual_seed(42)
    if arch == "mixtral":
        cfg = transformers.MixtralConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_local_experts=4,
            num_experts_per_tok=2,
        )
        return transformers.MixtralForCausalLM(cfg).eval()
    if arch == "qwen2_moe":
        cfg = transformers.Qwen2MoeConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
        )
        return transformers.Qwen2MoeForCausalLM(cfg).eval()
    if arch == "qwen3_moe":
        if not hasattr(transformers, "Qwen3MoeConfig"):
            pytest.skip("Qwen3MoeConfig not available in installed transformers")
        cfg = transformers.Qwen3MoeConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
        )
        return transformers.Qwen3MoeForCausalLM(cfg).eval()
    if arch == "olmoe":
        cfg = transformers.OlmoeConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
        )
        return transformers.OlmoeForCausalLM(cfg).eval()
    if arch == "granitemoe":
        if not hasattr(transformers, "GraniteMoeConfig"):
            pytest.skip("GraniteMoeConfig not available in installed transformers")
        cfg = transformers.GraniteMoeConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_local_experts=4,
            num_experts_per_tok=2,
        )
        return transformers.GraniteMoeForCausalLM(cfg).eval()
    if arch == "deepseek_v3":
        if not hasattr(transformers, "DeepseekV3Config"):
            pytest.skip("DeepseekV3Config not available in installed transformers")
        cfg = transformers.DeepseekV3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=32,
            num_hidden_layers=2,
            first_k_dense_replace=0,
            num_attention_heads=2,
            num_key_value_heads=2,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_group=2,
            topk_group=1,
            kv_lora_rank=8,
            qk_rope_head_dim=8,
            qk_nope_head_dim=8,
            v_head_dim=8,
        )
        return transformers.DeepseekV3ForCausalLM(cfg).eval()
    raise ValueError(f"Unknown arch: {arch}")


@pytest.mark.parametrize(
    "arch,expected_strategy",
    [
        ("mixtral", "softmax_topk"),
        ("qwen2_moe", "softmax_topk"),
        ("qwen3_moe", "softmax_topk"),
        ("olmoe", "softmax_topk"),
        ("granitemoe", "softmax_topk"),
        ("deepseek_v3", "sigmoid_topk"),
    ],
)
def test_native_hf_moe_tracing_and_steering(arch, expected_strategy):
    model = _build_tiny_hf_moe(arch)
    adapter = detect_routing_adapter(model)

    assert isinstance(adapter, NativeHFMoeAdapter)
    assert adapter.method_label(model) == arch
    assert adapter.num_experts(model) == 4
    assert adapter.top_k(model) == 2
    assert adapter.routing_strategy(model) == expected_strategy
    assert adapter.expert_names(model) == ["expert 0", "expert 1", "expert 2", "expert 3"]

    routers = adapter.find_router_modules(model)
    assert len(routers) == 2
    # Never hook shared_expert_gate (out_features=1) or attention gates
    for label, mod in routers:
        assert "shared_expert" not in label
        assert "attn" not in label
        if isinstance(mod, nn.Linear):
            assert mod.out_features == 4

    input_ids = torch.tensor([[1, 5, 9, 13, 17]])

    # 1. Baseline tracing
    recorded: Dict[str, Any] = {}
    hooks = adapter.install_trace_hooks(model, recorded)
    try:
        with torch.no_grad():
            base_logits = model(input_ids=input_ids).logits
    finally:
        for h in hooks:
            h.remove()

    assert len(recorded) == 2
    for weights in recorded.values():
        assert weights.shape == (5, 4)
        assert weights.dtype == torch.float32
        assert torch.allclose(weights.sum(dim=-1), torch.ones(5), atol=1e-5)
        assert ((weights > 0).sum(dim=-1) == 2).all()

    # 2. Universal SteerMoE steering + disabled expert verification
    steered_recorded: Dict[str, Any] = {}
    steer_hooks = adapter.install_steering_hooks(
        model,
        steering={3: 10.0},
        layer_steering={0: {2: -4.0}},
        disabled_experts=[0, 1],
    )
    trace_hooks = adapter.install_trace_hooks(model, steered_recorded)
    try:
        with torch.no_grad():
            steered_logits = model(input_ids=input_ids).logits
    finally:
        for h in trace_hooks + steer_hooks:
            h.remove()

    assert torch.isfinite(steered_logits).all()
    assert not torch.allclose(base_logits, steered_logits, atol=1e-5)

    for weights in steered_recorded.values():
        assert weights.shape == (5, 4)
        # Disabled experts 0 and 1 must receive zero weight
        assert torch.all(weights[:, 0] == 0.0)
        assert torch.all(weights[:, 1] == 0.0)
        # Expert 3 has +50.0 boost so it must dominate every token
        assert torch.all(weights[:, 3] > 0.5)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(5), atol=1e-5)

    # Disabling all experts must raise ValueError
    with pytest.raises(ValueError, match="Cannot disable all"):
        adapter.install_steering_hooks(model, disabled_experts=[0, 1, 2, 3])


def test_native_hf_trace_via_model_outputs_fallback():
    model = _build_tiny_hf_moe("mixtral")
    adapter = detect_routing_adapter(model)
    input_ids = torch.tensor([[1, 2, 3, 4]])

    fallback = adapter.trace_via_model_outputs(model, input_ids)
    assert fallback is not None
    assert len(fallback) == 2
    for weights in fallback.values():
        assert weights.shape == (4, 4)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(4), atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Transformers 5.x 3-tuple router output: (logits, weights, indices)
# ---------------------------------------------------------------------------


class _Transformers5TopKRouter(nn.Module):
    """Simulates a Transformers 5.x TopKRouter returning (router_logits, routing_weights, selected_experts)."""

    def __init__(self, hidden_size: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = True
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_size) * 0.1)

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        router_logits = F.linear(flat, self.weight)
        probs = F.softmax(router_logits.float(), dim=-1)
        routing_weights, selected_experts = torch.topk(probs, self.top_k, dim=-1)
        routing_weights = (routing_weights / routing_weights.sum(dim=-1, keepdim=True)).to(hidden_states.dtype)
        return router_logits, routing_weights, selected_experts


class _Transformers5MoeBlock(nn.Module):
    def __init__(self, hidden_size: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.gate = _Transformers5TopKRouter(hidden_size, num_experts, top_k)
        self.experts = nn.ModuleList([nn.Linear(hidden_size, hidden_size, bias=False) for _ in range(num_experts)])
        self.last_selected: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat = x.reshape(-1, orig_shape[-1])
        _router_logits, routing_weights, selected_experts = self.gate(flat)
        self.last_selected = selected_experts.detach().clone()

        out = torch.zeros_like(flat)
        for k_idx in range(selected_experts.shape[-1]):
            exp_ids = selected_experts[:, k_idx]
            w = routing_weights[:, k_idx].unsqueeze(-1)
            for e in range(len(self.experts)):
                mask = exp_ids == e
                if mask.any():
                    out[mask] += w[mask] * self.experts[e](flat[mask])
        return out.reshape(orig_shape)


class _Transformers5MoeModel(nn.Module):
    def __init__(self, hidden_size: int = 16, num_experts: int = 4, top_k: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="qwen3_moe",
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            norm_topk_prob=True,
        )
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict({"mlp": _Transformers5MoeBlock(hidden_size, num_experts, top_k)})
                for _ in range(2)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = x + layer["mlp"](x)
        return x


def test_transformers_v5_three_tuple_router_tracing_and_steering():
    torch.manual_seed(7)
    model = _Transformers5MoeModel(hidden_size=16, num_experts=4, top_k=2).eval()
    adapter = detect_routing_adapter(model)

    assert isinstance(adapter, NativeHFMoeAdapter)
    assert adapter.num_experts(model) == 4
    assert adapter.top_k(model) == 2
    assert adapter.routing_strategy(model) == "softmax_topk"

    x = torch.randn(1, 6, 16)

    # Trace unsteered 3-tuple router
    recorded: Dict[str, Any] = {}
    hooks = adapter.install_trace_hooks(model, recorded)
    try:
        with torch.no_grad():
            base_out = model(x)
    finally:
        for h in hooks:
            h.remove()

    assert len(recorded) == 2
    for weights in recorded.values():
        assert weights.shape == (6, 4)
        assert weights.dtype == torch.float32
        assert torch.allclose(weights.sum(dim=-1), torch.ones(6), atol=1e-6)
        assert ((weights > 0).sum(dim=-1) == 2).all()

    base_selected_l0 = model.layers[0]["mlp"].last_selected.clone()
    assert base_selected_l0.shape == (6, 2)

    # Steer 3-tuple router: strongly favor expert 2 & disable experts 0 and 1
    steered_recorded: Dict[str, Any] = {}
    steer_hooks = adapter.install_steering_hooks(
        model,
        steering={2: 20.0},
        disabled_experts=[0, 1],
    )
    trace_hooks = adapter.install_trace_hooks(model, steered_recorded)
    try:
        with torch.no_grad():
            steered_out = model(x)
    finally:
        for h in trace_hooks + steer_hooks:
            h.remove()

    assert not torch.allclose(base_out, steered_out, atol=1e-5)

    # Downstream expert dispatch actually received recomputed selected_experts!
    for layer in model.layers:
        selected = layer["mlp"].last_selected
        assert selected.dtype == base_selected_l0.dtype
        assert selected.shape == (6, 2)
        # Top-1 must be expert 2 for every token, and experts 0 & 1 must never be selected
        assert torch.all(selected[:, 0] == 2)
        assert not torch.any(selected == 0)
        assert not torch.any(selected == 1)

    for weights in steered_recorded.values():
        assert torch.all(weights[:, 0] == 0.0)
        assert torch.all(weights[:, 1] == 0.0)
        assert torch.all(weights[:, 2] > 0.99)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(6), atol=1e-6)


# ---------------------------------------------------------------------------
# 4. GenericPyTorchMoeAdapter (pure nn.Module, NO HF config)
# ---------------------------------------------------------------------------


class _PurePyTorchMoeLayer(nn.Module):
    def __init__(self, dim: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.router(x)
        top_logits, top_ids = logits.topk(self.top_k, dim=-1)
        weights = F.softmax(top_logits, dim=-1)
        out = torch.zeros_like(x)
        for k_idx in range(self.top_k):
            for e_idx, expert in enumerate(self.experts):
                mask = top_ids[..., k_idx] == e_idx
                if mask.any():
                    out[mask] += weights[..., k_idx][mask].unsqueeze(-1) * expert(x[mask])
        return out


class _PurePyTorchMoeModel(nn.Module):
    """Pure PyTorch MoE without any Hugging Face config."""

    def __init__(self, dim: int = 12, num_experts: int = 3, top_k: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_PurePyTorchMoeLayer(dim, num_experts, top_k) for _ in range(2)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = x + blk(x)
        return x


def test_generic_pytorch_moe_adapter_no_hf_config():
    torch.manual_seed(11)
    model = _PurePyTorchMoeModel(dim=12, num_experts=3, top_k=2).eval()
    assert not hasattr(model, "config")

    adapter = detect_routing_adapter(model)
    assert isinstance(adapter, GenericPyTorchMoeAdapter)
    assert adapter.method_label(model) == "custom_moe"
    assert adapter.num_experts(model) == 3
    assert adapter.top_k(model) == 2
    assert adapter.expert_names(model) == ["expert 0", "expert 1", "expert 2"]
    assert adapter.routing_strategy(model) == "topk_softmax"

    routers = adapter.find_router_modules(model)
    assert len(routers) == 2

    x = torch.randn(1, 4, 12)
    recorded: Dict[str, Any] = {}
    hooks = adapter.install_trace_hooks(model, recorded)
    try:
        with torch.no_grad():
            base_out = model(x)
    finally:
        for h in hooks:
            h.remove()

    assert len(recorded) == 2
    for w in recorded.values():
        assert w.shape == (4, 3)
        assert torch.allclose(w.sum(dim=-1), torch.ones(4), atol=1e-6)
        assert ((w > 0).sum(dim=-1) == 2).all()

    # Steer layer 0 toward expert 1 and disable expert 2 globally
    steered_recorded: Dict[str, Any] = {}
    s_hooks = adapter.install_steering_hooks(
        model,
        layer_steering={0: {1: 25.0}},
        disabled_experts=[2],
    )
    t_hooks = adapter.install_trace_hooks(model, steered_recorded)
    try:
        with torch.no_grad():
            steered_out = model(x)
    finally:
        for h in t_hooks + s_hooks:
            h.remove()

    assert not torch.allclose(base_out, steered_out, atol=1e-5)
    assert torch.all(steered_recorded["blocks.0"][:, 1] > 0.99)
    assert torch.all(steered_recorded["blocks.0"][:, 2] == 0.0)
    assert torch.all(steered_recorded["blocks.1"][:, 2] == 0.0)


# ---------------------------------------------------------------------------
# 5. MixtureKit BTX / Traditional / BTS adapters
# ---------------------------------------------------------------------------


def test_mixturekit_btx_and_bts_adapters():
    # Mock MixtureKit traditional model with duplicate expert names + parent e_score_correction_bias
    class _FakeRouted(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(8, 3, bias=False)
            self.experts = nn.ModuleList([nn.Linear(8, 8, bias=False) for _ in range(3)])
            self.num_experts_per_tok = 2
            self.routing_strategy = "topk_softmax"
            self.register_buffer("e_score_correction_bias", torch.tensor([0.0, 0.0, 100.0]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _ = self.gate(x)
            return x

    class _FakeMKModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                moe_method="traditional",
                num_experts=3,
                num_experts_per_tok=2,
                expert_names=["qwen", "qwen", "math"],
            )
            self.mlp = _FakeRouted()
            self.__dict__["_routed_modules"] = [self.mlp]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.mlp(x)

    mk_model = _FakeMKModel().eval()
    adapter = detect_routing_adapter(mk_model)
    assert isinstance(adapter, MixtureKitBTXTraditionalAdapter)
    assert adapter.method_label(mk_model) == "traditional"
    assert adapter.expert_names(mk_model) == ["qwen #0", "qwen #1", "math"]

    rec: Dict[str, Any] = {}
    hooks = adapter.install_trace_hooks(mk_model, rec)
    try:
        with torch.no_grad():
            mk_model(torch.randn(1, 3, 8))
    finally:
        for h in hooks:
            h.remove()

    # Parent's e_score_correction_bias (+100 on expert 2) ensures expert 2 is selected on every token
    assert torch.all(rec["mlp"][:, 2] > 0.0)
    assert torch.allclose(rec["mlp"].sum(dim=-1), torch.ones(3), atol=1e-6)

    # Mock BTS model
    class _FakeStitch(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.merge_into_hub = True
            self.w_gate = nn.ModuleList([nn.Linear(8, 1) for _ in range(3)])
            self.w_proj = nn.ModuleList([nn.Linear(8, 8) for _ in range(2)])

        def forward(self, streams: List[torch.Tensor]) -> torch.Tensor:
            return streams[0]

    class _FakeBTSModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                moe_method="bts",
                num_experts=3,
                expert_names=["base", "code", "math"],
            )
            self.layer0 = nn.Module()
            self.layer0.stitches = _FakeStitch()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.layer0.stitches([x, x * 0.5, x * 2.0])

    bts_model = _FakeBTSModel().eval()
    bts_adapter = detect_routing_adapter(bts_model)
    assert isinstance(bts_adapter, MixtureKitBTSAdapter)
    assert bts_adapter.method_label(bts_model) == "bts"
    assert bts_adapter.expert_names(bts_model) == ["base (hub)", "code", "math"]

    bts_rec: Dict[str, Any] = {}
    bts_hooks = bts_adapter.install_trace_hooks(bts_model, bts_rec)
    try:
        with torch.no_grad():
            bts_model(torch.randn(1, 4, 8))
    finally:
        for h in bts_hooks:
            h.remove()

    assert "layer0" in bts_rec
    assert bts_rec["layer0"].shape == (4, 3)
    assert torch.allclose(bts_rec["layer0"].sum(dim=-1), torch.ones(4), atol=1e-5)

    with pytest.raises(ValueError, match="not BTS"):
        bts_adapter.install_steering_hooks(bts_model, steering={0: 1.0})


# ---------------------------------------------------------------------------
# 6. Registry extensibility & error handling
# ---------------------------------------------------------------------------


def test_register_and_unregister_custom_adapter():
    # Built-in order: BTS(100) > BTX/Trad(90) > NativeHF(70) > Generic(10)
    builtin = list_routing_adapters()
    assert builtin[:4] == [
        "mixturekit_bts",
        "mixturekit_btx_traditional",
        "native_hf_moe",
        "generic_pytorch_moe",
    ]

    class _TaggedModel(nn.Module):
        is_special_custom = True

        def __init__(self) -> None:
            super().__init__()
            self.my_router = nn.Linear(8, 5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.my_router(x)

    class _CustomAdapter(RoutingAdapter):
        name = "test_special_custom_adapter"

        def can_handle(self, model: Any) -> bool:
            return bool(getattr(model, "is_special_custom", False))

        def method_label(self, model: Any) -> str:
            return "special_custom"

        def find_router_modules(self, model: Any) -> List[Tuple[str, nn.Module]]:
            return [("custom_layer", model.my_router)]

    model = _TaggedModel().eval()

    # Before registration, dense/unrecognized model raises helpful ValueError
    with pytest.raises(ValueError, match="No routing adapter matched"):
        detect_routing_adapter(model)

    register_routing_adapter(_CustomAdapter(), priority=85)
    try:
        names = list_routing_adapters()
        assert "test_special_custom_adapter" in names
        # Priority 85 sits between BTX/Traditional (90) and NativeHF (70)
        assert names.index("mixturekit_btx_traditional") < names.index("test_special_custom_adapter")
        assert names.index("test_special_custom_adapter") < names.index("native_hf_moe")

        detected = detect_routing_adapter(model)
        assert detected.name == "test_special_custom_adapter"
        assert detected.num_experts(model) == 5
        assert detected.method_label(model) == "special_custom"

        rec: Dict[str, Any] = {}
        hooks = detected.install_trace_hooks(model, rec)
        try:
            with torch.no_grad():
                model(torch.randn(1, 3, 8))
        finally:
            for h in hooks:
                h.remove()
        assert rec["custom_layer"].shape == (3, 5)
        assert torch.allclose(rec["custom_layer"].sum(dim=-1), torch.ones(3), atol=1e-6)
    finally:
        assert unregister_routing_adapter("test_special_custom_adapter") is True
        assert unregister_routing_adapter("test_special_custom_adapter") is False

    assert "test_special_custom_adapter" not in list_routing_adapters()


def test_detect_routing_adapter_rejects_dense_model():
    dense = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 8))
    with pytest.raises(ValueError, match="No routing adapter matched"):
        detect_routing_adapter(dense)


# ---------------------------------------------------------------------------
# 7. Multi-step autoregressive recording (append_steps=True)
# ---------------------------------------------------------------------------


def test_append_steps_records_prefill_and_decode_steps():
    model = _build_tiny_hf_moe("mixtral")
    adapter = detect_routing_adapter(model)

    recorded: Dict[str, Any] = {}
    hooks = adapter.install_trace_hooks(model, recorded, append_steps=True)
    try:
        with torch.no_grad():
            # Step 0: prefill 4 prompt tokens with KV cache
            out = model(input_ids=torch.tensor([[1, 2, 3, 4]]), use_cache=True)
            past = out.past_key_values
            # Steps 1..3: 3 autoregressive single-token decode steps
            for tok in (5, 6, 7):
                out = model(
                    input_ids=torch.tensor([[tok]]),
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
    finally:
        for h in hooks:
            h.remove()

    assert len(recorded) == 2
    for step_list in recorded.values():
        assert isinstance(step_list, list)
        assert len(step_list) == 4  # prefill + 3 decode steps
        assert step_list[0].shape == (4, 4)
        for decode_step in step_list[1:]:
            assert decode_step.shape == (1, 4)
            assert torch.allclose(decode_step.sum(dim=-1), torch.ones(1), atol=1e-5)

        full_seq = torch.cat(step_list, dim=0)
        assert full_seq.shape == (7, 4)
        assert torch.allclose(full_seq.sum(dim=-1), torch.ones(7), atol=1e-5)
