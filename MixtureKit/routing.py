"""
Token routing of a model merged with MixtureKit: which experts every token is sent to,
layer by layer::

    from MixtureKit.routing import load_model, trace_routing

    model, tokenizer = load_model("models_merge/gemmax")
    trace = trace_routing(model, tokenizer, "Bonjour, how are you?")
    trace.dominant_experts()      # the main expert of every token
    trace.to_html()               # a colour-coded view, displayed inline in notebooks

BTX and traditional MoE: the routers' top-k weights over the experts. BTS has no router:
the weights are the share of every stream (hub and experts) in the hub at the stitch
layers that merge the experts into the hub.
"""

import colorsys
import csv
import html
import inspect
import io
import json
import math
import os
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from MixtureKit.routing_adapters import RoutingAdapter, detect_routing_adapter

# Distinct colours that stay readable under dark text
PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#EECA3B", "#9D755D"]


def _expert_color(index: int) -> str:
    """Returns a perceptually distinct ``#RRGGBB`` hex color for any expert index."""
    idx = int(index)
    if 0 <= idx < len(PALETTE):
        return PALETTE[idx]
    offset = (idx - len(PALETTE)) if idx >= len(PALETTE) else abs(idx)
    hue = ((28.0 + offset * 137.50776405003785) % 360.0) / 360.0
    lightness_tiers = (0.46, 0.56, 0.40)
    sat_tiers = (0.66, 0.58)
    lightness = lightness_tiers[offset % len(lightness_tiers)]
    saturation = sat_tiers[(offset // len(lightness_tiers)) % len(sat_tiers)]
    r, g, b = colorsys.hls_to_rgb(hue, lightness, saturation)
    return f"#{round(r * 255):02X}{round(g * 255):02X}{round(b * 255):02X}"


def available_devices():
    """The devices torch can use here: CUDA, Apple silicon (MPS), CPU."""
    devices = []
    if torch.cuda.is_available():
        devices.append("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        devices.append("mps")
    return devices + ["cpu"]


def default_device():
    """CUDA, then Apple silicon (MPS), then CPU."""
    return available_devices()[0]


def _load_pretrained_with_fallback(loader_fn, model_id, **kwargs):
    """
    Loads a Hugging Face model or tokenizer cleanly for both MixtureKit checkpoints
    (which define ``auto_map`` and require ``trust_remote_code=True``) and native HF MoE
    checkpoints (which do not require remote code).
    """
    prefer_remote = False
    if isinstance(model_id, str) and os.path.isdir(model_id):
        cfg_path = os.path.join(model_id, "config.json")
        if os.path.isfile(cfg_path):
            try:
                with open(cfg_path, encoding="utf-8") as fh:
                    prefer_remote = bool(json.load(fh).get("auto_map"))
            except (OSError, ValueError, TypeError):
                prefer_remote = False

    order = (True, False) if prefer_remote else (False, True)
    last_exc: Optional[Exception] = None
    for trust_remote in order:
        try:
            return loader_fn(model_id, trust_remote_code=trust_remote, **kwargs)
        except (ValueError, KeyError, ImportError) as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def load_model(model_id, device=None, dtype=None):
    """
    Loads a MixtureKit or native Hugging Face MoE model and its tokenizer for inspection.

    Parameters
    ----------
    model_id: str
        A local directory or a Hub id of a MixtureKit or native HF MoE model.
    device: str, default=None
        "cuda", "mps" or "cpu"; the first one available by default.
    dtype: torch.dtype, default=None
        bfloat16 on CUDA, float32 elsewhere by default.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or default_device()
    if dtype is None:
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    from ._streaming import dtype_kwargs

    tokenizer = _load_pretrained_with_fallback(AutoTokenizer.from_pretrained, model_id)
    model = _load_pretrained_with_fallback(
        AutoModelForCausalLM.from_pretrained,
        model_id,
        **dtype_kwargs(dtype),
    )
    return model.to(device).eval(), tokenizer


def _config_candidates_from_obj(config_or_model: Any) -> List[Any]:
    cfg = (
        getattr(config_or_model, "config", None)
        if isinstance(config_or_model, torch.nn.Module)
        else config_or_model
    )
    if cfg is None:
        return []
    candidates: List[Any] = [cfg]
    if hasattr(cfg, "get_text_config"):
        try:
            text_cfg = cfg.get_text_config()
            if text_cfg is not None and text_cfg is not cfg:
                candidates.append(text_cfg)
        except Exception:
            pass
    text_sub = getattr(cfg, "text_config", None)
    if text_sub is not None and text_sub not in candidates:
        candidates.append(text_sub)
    for item in list(candidates):
        ffn_cfg = getattr(item, "ffn_config", None)
        if ffn_cfg is not None and ffn_cfg not in candidates:
            candidates.append(ffn_cfg)
    return candidates


def expert_names(config_or_model):
    """
    The names of the experts (streams for BTS) from a model or its configuration.

    Supports both MixtureKit configurations and native Hugging Face MoE configs
    (``num_experts``, ``num_local_experts``, ``n_routed_experts``, etc.).
    """
    if isinstance(config_or_model, torch.nn.Module):
        try:
            return detect_routing_adapter(config_or_model).expert_names(config_or_model)
        except ValueError:
            pass

    candidates = _config_candidates_from_obj(config_or_model)
    raw_names: Optional[List[str]] = None
    n_experts: Optional[int] = None
    is_bts = False
    for cfg in candidates:
        if raw_names is None:
            cand_names = getattr(cfg, "expert_names", None)
            if cand_names:
                raw_names = [str(n) for n in cand_names]
        if n_experts is None:
            for attr in (
                "num_experts",
                "num_local_experts",
                "n_routed_experts",
                "num_routed_experts",
                "moe_num_experts",
            ):
                val = getattr(cfg, attr, None)
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    n_experts = val
                    break
        if getattr(cfg, "moe_method", None) == "bts":
            is_bts = True

    names = list(raw_names) if raw_names is not None else []
    if n_experts is None:
        n_experts = len(names)
    names = names[:n_experts] + [f"expert {i}" for i in range(len(names), n_experts)]
    if is_bts and names and not names[0].endswith("(hub)"):
        names[0] = f"{names[0]} (hub)"
    # Copies of one model share a name: they are numbered
    return [f"{name} #{i}" if names.count(name) > 1 else name for i, name in enumerate(names)]


@dataclass
class RoutingTrace:
    """
    The routing of one text.

    Attributes
    ----------
    tokens: list of str
        The text of every token.
    experts: list of str
        The expert names, in router order.
    layers: dict
        Layer name -> tensor (tokens, experts): the weight of every expert for every token,
        0 for the experts a token is not sent to. Every row sums to 1.
    method: str
        "btx", "traditional" or "bts".
    """

    tokens: List[str]
    experts: List[str]
    layers: Dict[str, torch.Tensor] = field(default_factory=dict)
    method: str = "btx"
    adapter: Optional[str] = None

    @property
    def text(self) -> str:
        """The tokens put back together."""
        return "".join(self.tokens)

    def mean_weights(self, layers: Optional[List[str]] = None) -> torch.Tensor:
        """(tokens, experts): the weights averaged over the layers."""
        names = list(self.layers) if layers is None else list(layers)
        if not names:
            return torch.zeros((len(self.tokens), len(self.experts)), dtype=torch.float)
        chosen = [self.layers[name] for name in names]
        return torch.stack(chosen).mean(dim=0)

    def dominant_experts(self, layers: Optional[List[str]] = None) -> List[int]:
        """The expert with the largest average weight, for every token."""
        if not self.tokens or not self.experts:
            return []
        return self.mean_weights(layers).argmax(dim=-1).tolist()

    def expert_share(self, layers: Optional[List[str]] = None) -> List[float]:
        """The share of the tokens whose main expert is each expert."""
        dominant = self.dominant_experts(layers)
        return [dominant.count(e) / max(len(dominant), 1) for e in range(len(self.experts))]

    def layer_load(self) -> torch.Tensor:
        """(layers, experts): the mean weight of every expert in every layer."""
        if not self.layers:
            return torch.zeros((0, len(self.experts)), dtype=torch.float)
        loads = []
        for weights in self.layers.values():
            if weights.shape[0] == 0:
                loads.append(torch.zeros(weights.shape[1], dtype=torch.float))
            else:
                loads.append(weights.float().mean(dim=0))
        return torch.stack(loads)

    def layer_entropy(self) -> Dict[str, float]:
        """
        Normalized Shannon entropy H(p) / log(num_experts) in [0, 1] of the mean expert
        distribution in every layer (0.0 = total routing collapse, 1.0 = uniform balance).
        """
        entropies = {}
        for name, weights in self.layers.items():
            if weights.shape[0] == 0 or len(self.experts) <= 1:
                entropies[name] = 0.0
            else:
                mean_dist = weights.float().mean(dim=0)
                entropies[name] = float(_normalized_entropy(mean_dist).item())
        return entropies

    def mean_entropy(self) -> float:
        """Mean normalized Shannon entropy across all traced layers, in [0, 1]."""
        entropies = self.layer_entropy()
        if not entropies:
            return 0.0
        return sum(entropies.values()) / len(entropies)

    def token_entropy(self, layers: Optional[List[str]] = None) -> torch.Tensor:
        """(tokens,): per-token normalized Shannon entropy across experts, in [0, 1]."""
        weights = self.mean_weights(layers).float()
        if weights.shape[0] == 0:
            return torch.zeros(0, dtype=torch.float)
        return _normalized_entropy(weights)

    def coactivation_matrix(self, threshold: float = 0.0) -> List[List[float]]:
        """
        (E, E) matrix where entry [i][j] is the fraction of (layer, token) positions
        where both expert i and expert j had routing weight > threshold. The diagonal
        [i][i] is the activation rate of expert i, and the matrix is symmetric.
        """
        n_experts = len(self.experts)
        if n_experts == 0:
            return []
        counts = torch.zeros((n_experts, n_experts), dtype=torch.float64)
        total = 0
        for weights in self.layers.values():
            if weights.shape[0] == 0:
                continue
            active = (weights.detach().cpu().float() > threshold).to(torch.float64)
            counts += active.T @ active
            total += int(weights.shape[0])
        if total == 0:
            return [[0.0] * n_experts for _ in range(n_experts)]
        return [[float(val) for val in row] for row in (counts / total).tolist()]

    def summary(self, dead_threshold: float = 0.01) -> Dict[str, Any]:
        """
        Structured routing health summary including entropy, load imbalance (coefficient
        of variation), dead experts (receiving less than `dead_threshold` average load),
        and expert co-activation matrix.
        """
        shares = self.expert_share()
        entropies = self.layer_entropy()
        mean_ent = sum(entropies.values()) / len(entropies) if entropies else 0.0
        load = self.layer_load()
        if load.numel() > 0:
            avg_load = load.mean(dim=0)
            mean_val = avg_load.mean().item()
            std_val = avg_load.std(unbiased=False).item()
            load_imbalance_cv = float(std_val / mean_val) if mean_val > 0 else 0.0
            avg_load_list = avg_load.tolist()
            dead_experts = [
                name for name, val in zip(self.experts, avg_load_list) if val < dead_threshold
            ]
        else:
            avg_load_list = [0.0] * len(self.experts)
            load_imbalance_cv = 0.0
            dead_experts = []
        coact = [[round(val, 4) for val in row] for row in self.coactivation_matrix()]
        return {
            "method": self.method,
            "num_tokens": len(self.tokens),
            "num_layers": len(self.layers),
            "experts": list(self.experts),
            "expert_share": {name: float(s) for name, s in zip(self.experts, shares)},
            "expert_load": {name: float(v) for name, v in zip(self.experts, avg_load_list)},
            "mean_entropy": float(mean_ent),
            "layer_entropy": entropies,
            "load_imbalance_cv": float(load_imbalance_cv),
            "dead_experts": dead_experts,
            "coactivation_matrix": coact,
        }

    def compare(self, other: "RoutingTrace", dead_threshold: float = 0.01) -> Dict[str, Any]:
        """
        Compares this trace ("before") against `other` ("after") on the same text.
        Raises ValueError if the two traces have different token counts.
        """
        if not isinstance(other, RoutingTrace):
            raise TypeError("other must be a RoutingTrace")
        if len(self.tokens) != len(other.tokens):
            raise ValueError(
                f"Cannot compare routing traces with different token counts "
                f"({len(self.tokens)} vs {len(other.tokens)})."
            )
        num_tokens = len(self.tokens)
        dom_before = self.dominant_experts()
        dom_after = other.dominant_experts()
        if not dom_before and not dom_after:
            flipped_indices: List[int] = []
        elif len(dom_before) != len(dom_after):
            flipped_indices = list(range(num_tokens))
        else:
            same_names = self.experts == other.experts
            flipped_indices = [
                i
                for i, (b_idx, a_idx) in enumerate(zip(dom_before, dom_after))
                if (
                    b_idx != a_idx
                    if same_names
                    else self.experts[b_idx] != other.experts[a_idx]
                )
            ]

        before_sum = self.summary(dead_threshold=dead_threshold)
        after_sum = other.summary(dead_threshold=dead_threshold)
        dead_before = list(before_sum["dead_experts"])
        dead_after = list(after_sum["dead_experts"])
        dead_after_set = set(dead_after)
        other_experts_set = set(other.experts)
        recovered_experts = [
            name
            for name in dead_before
            if name in other_experts_set and name not in dead_after_set
        ]

        entropy_before = float(before_sum["mean_entropy"])
        entropy_after = float(after_sum["mean_entropy"])
        cv_before = float(before_sum["load_imbalance_cv"])
        cv_after = float(after_sum["load_imbalance_cv"])

        return {
            "num_tokens": num_tokens,
            "tokens": list(self.tokens),
            "flipped_tokens": len(flipped_indices),
            "flip_rate": len(flipped_indices) / max(1, num_tokens),
            "flipped_indices": flipped_indices,
            "entropy_before": entropy_before,
            "entropy_after": entropy_after,
            "entropy_delta": entropy_after - entropy_before,
            "load_imbalance_cv_before": cv_before,
            "load_imbalance_cv_after": cv_after,
            "load_imbalance_cv_delta": cv_after - cv_before,
            "dead_experts_before": dead_before,
            "dead_experts_after": dead_after,
            "recovered_experts": recovered_experts,
            "expert_share_before": dict(before_sum["expert_share"]),
            "expert_share_after": dict(after_sum["expert_share"]),
        }

    def compare_html(
        self,
        other: "RoutingTrace",
        *,
        title_before: str = "Before",
        title_after: str = "After",
        title: str = "Routing Comparison",
    ) -> str:
        """
        Produces a self-contained, XSS-escaped HTML card comparing this trace ("before")
        against `other` ("after") with KPI summary, side-by-side highlighted token views,
        shared expert legend, and per-expert load comparison bars.
        """
        diff = self.compare(other)
        flipped_set = set(diff["flipped_indices"])

        all_experts: List[str] = list(self.experts)
        for name in other.experts:
            if name not in all_experts:
                all_experts.append(name)
        color_map = {name: _expert_color(i) for i, name in enumerate(all_experts)}

        esc_title = html.escape(title, quote=True)
        esc_before = html.escape(title_before, quote=True)
        esc_after = html.escape(title_after, quote=True)
        esc_method_before = html.escape(self.method.upper(), quote=True)
        esc_method_after = html.escape(other.method.upper(), quote=True)

        def _delta_pill(delta: float, *, higher_is_better: bool) -> str:
            if abs(delta) < 1e-6:
                fg, bg, txt = "#57606a", "#f6f8fa", "0.00"
            else:
                good = (delta > 0) if higher_is_better else (delta < 0)
                fg, bg = ("#1a7f37", "#dafbe1") if good else ("#cf222e", "#ffebe9")
                txt = f"{delta:+.2f}"
            return (
                f"<span style='display:inline-block;padding:1px 6px;border-radius:10px;"
                f"font-size:11px;font-weight:600;color:{fg};background:{bg};margin-left:6px'>"
                f"{txt}</span>"
            )

        recovered = diff["recovered_experts"]
        if recovered:
            recovered_sub = html.escape(", ".join(recovered), quote=True)
        else:
            recovered_sub = (
                f"dead: {len(diff['dead_experts_before'])} &rarr; "
                f"{len(diff['dead_experts_after'])}"
            )

        kpi_card_style = (
            "background:#f6f8fa;border:1px solid #d0d7de;border-radius:6px;padding:8px 10px"
        )
        kpi_label_style = "font-size:11px;color:#57606a;text-transform:uppercase;letter-spacing:.03em"
        kpi_val_style = "font-size:17px;font-weight:600;margin-top:2px;color:#1f2328"
        kpi_sub_style = "font-size:11px;color:#57606a;margin-top:2px"

        kpi_strip = (
            "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));"
            "gap:8px;margin:10px 0 12px'>"
            f"<div style='{kpi_card_style}'>"
            f"<div style='{kpi_label_style}'>Token Flip Rate</div>"
            f"<div style='{kpi_val_style}'>{diff['flip_rate']:.1%}</div>"
            f"<div style='{kpi_sub_style}'>{diff['flipped_tokens']} / {diff['num_tokens']} tokens</div>"
            "</div>"
            f"<div style='{kpi_card_style}'>"
            f"<div style='{kpi_label_style}'>Mean Entropy</div>"
            f"<div style='{kpi_val_style}'>{diff['entropy_before']:.2f} &rarr; "
            f"{diff['entropy_after']:.2f}"
            f"{_delta_pill(diff['entropy_delta'], higher_is_better=True)}</div>"
            f"<div style='{kpi_sub_style}'>0 = collapsed, 1 = uniform</div>"
            "</div>"
            f"<div style='{kpi_card_style}'>"
            f"<div style='{kpi_label_style}'>Load Imbalance (CV)</div>"
            f"<div style='{kpi_val_style}'>{diff['load_imbalance_cv_before']:.2f} &rarr; "
            f"{diff['load_imbalance_cv_after']:.2f}"
            f"{_delta_pill(diff['load_imbalance_cv_delta'], higher_is_better=False)}</div>"
            f"<div style='{kpi_sub_style}'>lower is more balanced</div>"
            "</div>"
            f"<div style='{kpi_card_style}'>"
            f"<div style='{kpi_label_style}'>Dead Experts Recovered</div>"
            f"<div style='{kpi_val_style}'>{len(recovered)}</div>"
            f"<div style='{kpi_sub_style}'>{recovered_sub}</div>"
            "</div>"
            "</div>"
        )

        dom_before = self.dominant_experts()
        dom_after = other.dominant_experts()

        def _render_panel(trace: "RoutingTrace", panel_title_esc: str, method_esc: str) -> str:
            weights = trace.mean_weights().tolist()
            dominant = trace.dominant_experts()
            spans = []
            for idx, token in enumerate(trace.tokens):
                if trace.experts and idx < len(dominant):
                    exp_idx = dominant[idx]
                    exp_name = trace.experts[exp_idx]
                    colour = color_map.get(exp_name, _expert_color(exp_idx))
                    row = weights[idx]
                    alpha = 0.25 + 0.65 * row[exp_idx]
                    tip_parts = [
                        f"{trace.experts[e]}: {w:.0%}" for e, w in enumerate(row) if w > 0.005
                    ]
                else:
                    colour = "#d0d7de"
                    alpha = 0.3
                    tip_parts = []
                is_flipped = idx in flipped_set
                if is_flipped:
                    b_name = self.experts[dom_before[idx]] if self.experts and idx < len(dom_before) else "none"
                    a_name = other.experts[dom_after[idx]] if other.experts and idx < len(dom_after) else "none"
                    tip_parts.insert(0, f"Flipped: {b_name} -> {a_name}")
                    border_css = (
                        "border:2px solid #1f2328;font-weight:600;"
                        "box-shadow:0 1px 2px rgba(31,35,40,0.18);"
                    )
                else:
                    border_css = "border:1px solid transparent;"
                tip = " | ".join(tip_parts)
                text = html.escape(token).replace("\n", "↵<br>") or "&nbsp;"
                spans.append(
                    f"<span title='{html.escape(tip, quote=True)}' "
                    f"style='background:{_rgba(colour, alpha)};{border_css}"
                    f"border-radius:4px;padding:1px 3px;margin:1px 0;white-space:pre-wrap'>"
                    f"{text}</span>"
                )
            return (
                "<div style='background:#ffffff;border:1px solid #d0d7de;border-radius:6px;"
                "padding:10px 12px'>"
                f"<div style='font-weight:600;font-size:13px;margin-bottom:4px'>{panel_title_esc}"
                f" <span style='font-weight:400;font-size:11px;color:#57606a'>· {method_esc} · "
                f"{len(trace.layers)} layers</span></div>"
                f"<div dir='auto' style='font-size:14px;line-height:2.1'>{''.join(spans)}</div>"
                "</div>"
            )

        panels = (
            "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));"
            "gap:12px;margin-bottom:12px'>"
            + _render_panel(self, esc_before, esc_method_before)
            + _render_panel(other, esc_after, esc_method_after)
            + "</div>"
        )

        legend_items = [
            (
                "<span style='display:inline-block;margin:2px 10px 2px 0'>"
                f"<span style='display:inline-block;width:12px;height:12px;border-radius:3px;"
                f"background:{color_map[name]};vertical-align:middle;margin-right:5px'></span>"
                f"{html.escape(name, quote=True)}</span>"
            )
            for name in all_experts
        ]
        legend_items.append(
            "<span style='display:inline-block;margin:2px 10px 2px 0'>"
            "<span style='display:inline-block;width:12px;height:12px;border-radius:3px;"
            "border:2px solid #1f2328;background:#f6f8fa;vertical-align:middle;"
            "margin-right:5px;box-sizing:border-box'></span>"
            "Flipped dominant expert</span>"
        )
        legend = f"<div style='font-size:12px;margin-bottom:10px'>{''.join(legend_items)}</div>"

        load_before = self.summary()["expert_load"]
        load_after = other.summary()["expert_load"]
        bar_rows = []
        for name in all_experts:
            lb = float(load_before.get(name, 0.0))
            la = float(load_after.get(name, 0.0))
            colour = color_map[name]
            esc_name = html.escape(name, quote=True)
            wb = max(0.0, min(100.0, lb * 100.0))
            wa = max(0.0, min(100.0, la * 100.0))
            bar_rows.append(
                "<div style='margin-bottom:6px'>"
                "<div style='display:flex;justify-content:space-between;font-size:12px;"
                "margin-bottom:2px'>"
                f"<span><span style='display:inline-block;width:9px;height:9px;border-radius:2px;"
                f"background:{colour};vertical-align:middle;margin-right:6px'></span>"
                f"<strong>{esc_name}</strong></span>"
                f"<span style='color:#57606a'>{lb:.1%} &rarr; {la:.1%} ({la - lb:+.1%})</span>"
                "</div>"
                "<div style='background:#eef1f4;border-radius:3px;height:6px;overflow:hidden;"
                "margin-bottom:2px'>"
                f"<div title='{esc_before}: {lb:.1%}' style='width:{wb:.1f}%;height:100%;"
                f"background:{_rgba(colour, 0.45)}'></div></div>"
                "<div style='background:#eef1f4;border-radius:3px;height:7px;overflow:hidden'>"
                f"<div title='{esc_after}: {la:.1%}' style='width:{wa:.1f}%;height:100%;"
                f"background:{colour}'></div></div>"
                "</div>"
            )

        bars_section = (
            "<div style='background:#f6f8fa;border:1px solid #d0d7de;border-radius:6px;"
            "padding:10px 12px'>"
            f"<div style='font-weight:600;font-size:12px;color:#1f2328;margin-bottom:6px'>"
            f"Per-expert mean load "
            f"<span style='font-weight:400;color:#57606a'>(top bar: {esc_before}, "
            f"bottom bar: {esc_after})</span></div>"
            f"{''.join(bar_rows)}"
            "</div>"
            if bar_rows
            else ""
        )

        return (
            "<div style='font-family:system-ui,sans-serif;line-height:1.5;color:#1f2328;"
            "background:#ffffff;padding:14px 16px;border-radius:8px;border:1px solid #d0d7de'>"
            f"<div style='font-weight:600;font-size:16px'>{esc_title}</div>"
            f"<div style='font-size:12px;color:#57606a;margin-top:2px'>"
            f"{esc_before} ({esc_method_before}) vs {esc_after} ({esc_method_after}) · "
            f"hover any token for per-expert weights</div>"
            f"{kpi_strip}"
            f"{legend}"
            f"{panels}"
            f"{bars_section}"
            "</div>"
        )

    def to_json(self, indent: int = 2) -> str:
        """Serializes the routing summary, per-token weights, and per-layer loads to JSON."""
        weights = self.mean_weights().tolist()
        dominant = self.dominant_experts()
        tok_ent = self.token_entropy().tolist()
        token_rows = [
            {
                "index": i,
                "token": token,
                "dominant_expert": self.experts[dom] if self.experts else "",
                "entropy": float(ent),
                "weights": {name: float(w) for name, w in zip(self.experts, row)},
            }
            for i, (token, dom, ent, row) in enumerate(zip(self.tokens, dominant, tok_ent, weights))
        ]
        layer_rows = {
            layer_name: {name: float(val) for name, val in zip(self.experts, row)}
            for layer_name, row in zip(self.layers, self.layer_load().tolist())
        }
        payload = {**self.summary(), "tokens": token_rows, "layers": layer_rows}
        return json.dumps(payload, indent=indent, ensure_ascii=False)

    def to_studio_json(
        self,
        *,
        title: Optional[str] = None,
        include_html: bool = False,
    ) -> Dict[str, Any]:
        """
        Produces the unified MixtureKit Studio JSON payload containing the full 3D
        layer-by-token-by-expert routing tensor, mean token weights, per-layer loads,
        and routing health summary.
        """
        layer_names = sorted(self.layers.keys(), key=_layer_order)
        num_experts = len(self.experts)

        layers_3d: List[List[List[float]]] = []
        layer_load_2d: List[List[float]] = []
        for name in layer_names:
            weights = self.layers[name].detach().cpu().float()
            layers_3d.append(
                [[round(float(v), 4) for v in row] for row in weights.tolist()]
            )
            if weights.shape[0] == 0:
                layer_load_2d.append([0.0] * num_experts)
            else:
                mean_row = weights.mean(dim=0).tolist()
                layer_load_2d.append([round(float(v), 4) for v in mean_row])

        mean_weights_2d = [
            [round(float(v), 4) for v in row]
            for row in self.mean_weights(layer_names).detach().cpu().float().tolist()
        ]

        payload: Dict[str, Any] = {
            "method": self.method,
            "tokens": list(self.tokens),
            "experts": list(self.experts),
            "layer_names": layer_names,
            "layers": layers_3d,
            "mean_weights": mean_weights_2d,
            "layer_load": layer_load_2d,
            "summary": self.summary(),
        }
        if self.adapter is not None:
            payload["adapter"] = self.adapter
        if include_html:
            payload["html"] = self.to_html(title=title)
        return payload

    @classmethod
    def from_studio_json(cls, data: Union[str, Mapping[str, Any]]) -> "RoutingTrace":
        """
        Reconstructs a :class:`RoutingTrace` from either the MixtureKit Studio JSON
        schema (``to_studio_json()`` / ``/api/trace``) or the legacy ``to_json()`` format.
        """
        if isinstance(data, str):
            parsed = json.loads(data)
        elif isinstance(data, Mapping):
            parsed = data
        else:
            raise TypeError(
                f"data must be a JSON string or mapping, got {type(data).__name__}"
            )

        if not isinstance(parsed, Mapping):
            raise TypeError(
                f"Parsed JSON must be an object/mapping, got {type(parsed).__name__}"
            )

        # Support unwrapping a GenerationRoutingTrace payload if passed directly
        if (
            "trace" in parsed
            and "layers" not in parsed
            and isinstance(parsed["trace"], Mapping)
        ):
            parsed = parsed["trace"]

        method = str(parsed.get("method", "btx"))
        experts = [str(e) for e in (parsed.get("experts") or [])]
        n_experts = len(experts)
        adapter_raw = parsed.get("adapter")
        adapter = str(adapter_raw) if adapter_raw is not None else None
        raw_tokens = parsed.get("tokens") or []
        raw_layers = parsed.get("layers")

        # Legacy `to_json()` format: `tokens` is a list of dicts with `"token"` and `"weights"`
        is_legacy = bool(raw_tokens) and isinstance(raw_tokens[0], Mapping)
        if not is_legacy and isinstance(raw_layers, Mapping) and raw_layers:
            first_val = next(iter(raw_layers.values()))
            if isinstance(first_val, Mapping):
                is_legacy = True

        if is_legacy:
            tokens = [str(row.get("token", "")) for row in raw_tokens]
            n_tokens = len(tokens)
            token_rows = []
            for row in raw_tokens:
                w_map = row.get("weights") or {}
                token_rows.append([float(w_map.get(name, 0.0)) for name in experts])
            token_tensor = (
                torch.tensor(token_rows, dtype=torch.float32).reshape(n_tokens, n_experts)
                if n_tokens > 0
                else torch.zeros((0, n_experts), dtype=torch.float32)
            )
            layers_dict: Dict[str, torch.Tensor] = {}
            if isinstance(raw_layers, Mapping) and raw_layers:
                for layer_name in raw_layers.keys():
                    layers_dict[str(layer_name)] = token_tensor.clone()
            elif n_tokens > 0:
                layers_dict["layer 0"] = token_tensor
            layers_dict = dict(sorted(layers_dict.items(), key=lambda item: _layer_order(item[0])))
            return cls(
                tokens=tokens,
                experts=experts,
                layers=layers_dict,
                method=method,
                adapter=adapter,
            )

        # Studio JSON schema: `tokens` is a list of str and `layers` is a 3D list (or dict of 2D lists)
        tokens = [str(t) for t in raw_tokens]
        n_tokens = len(tokens)
        layers_dict = {}

        if isinstance(raw_layers, list):
            layer_names = [str(n) for n in (parsed.get("layer_names") or [])]
            if not layer_names:
                layer_names = [f"layer {i}" for i in range(len(raw_layers))]
            if len(layer_names) != len(raw_layers):
                raise ValueError(
                    f"layer_names length ({len(layer_names)}) does not match layers length ({len(raw_layers)})"
                )
            for name, matrix in zip(layer_names, raw_layers):
                if n_tokens == 0:
                    layers_dict[name] = torch.zeros((0, n_experts), dtype=torch.float32)
                else:
                    layers_dict[name] = torch.tensor(matrix, dtype=torch.float32).reshape(
                        n_tokens, n_experts
                    )
        elif isinstance(raw_layers, Mapping):
            for name, matrix in raw_layers.items():
                if n_tokens == 0:
                    layers_dict[str(name)] = torch.zeros((0, n_experts), dtype=torch.float32)
                else:
                    layers_dict[str(name)] = torch.tensor(matrix, dtype=torch.float32).reshape(
                        n_tokens, n_experts
                    )
        elif parsed.get("mean_weights") is not None and n_tokens > 0:
            layers_dict["layer 0"] = torch.tensor(
                parsed["mean_weights"], dtype=torch.float32
            ).reshape(n_tokens, n_experts)

        layers_dict = dict(sorted(layers_dict.items(), key=lambda item: _layer_order(item[0])))
        return cls(
            tokens=tokens,
            experts=experts,
            layers=layers_dict,
            method=method,
            adapter=adapter,
        )

    def to_csv(self) -> str:
        """Serializes per-token expert weights and token entropy as CSV."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["token_index", "token", "dominant_expert", "token_entropy", *self.experts])
        weights = self.mean_weights().tolist()
        dominant = self.dominant_experts()
        tok_ent = self.token_entropy().tolist()
        for i, (token, dom, ent, row) in enumerate(zip(self.tokens, dominant, tok_ent, weights)):
            dom_name = self.experts[dom] if self.experts else ""
            writer.writerow([i, token, dom_name, f"{ent:.6f}", *(f"{w:.6f}" for w in row)])
        return buf.getvalue()

    def to_html(self, layers: Optional[List[str]] = None, title: Optional[str] = None) -> str:
        """
        A self-contained, colour-coded view of the routing: every token is coloured by its
        main expert, more or less opaque with that expert's average weight. Notebooks
        display it inline.
        """
        weights = self.mean_weights(layers)
        dominant = self.dominant_experts(layers)
        share = self.expert_share(layers)
        legend = "".join(
            f"<span style='display:inline-block;margin:2px 10px 2px 0'>"
            f"<span style='display:inline-block;width:12px;height:12px;border-radius:3px;"
            f"background:{_expert_color(e)};vertical-align:middle;margin-right:6px'></span>"
            f"{html.escape(name)} <span style='opacity:.7'>({share[e]:.0%} of tokens)</span></span>"
            for e, name in enumerate(self.experts)
        )
        spans = []
        for token, expert, row in zip(self.tokens, dominant, weights.tolist()):
            colour = _expert_color(expert)
            alpha = 0.25 + 0.65 * row[expert]
            tip = " | ".join(f"{self.experts[e]}: {w:.0%}" for e, w in enumerate(row) if w > 0.005)
            text = html.escape(token).replace("\n", "↵<br>") or "&nbsp;"
            spans.append(
                f"<span title='{html.escape(tip, quote=True)}' style='background:{_rgba(colour, alpha)};"
                f"border-radius:4px;padding:1px 2px;margin:1px 0;white-space:pre-wrap'>{text}</span>"
            )
        n_layers = len(layers) if layers else len(self.layers)
        what = "stitch layers merging into the hub" if self.method == "bts" else "routed layers"
        header = html.escape(title) if title else "Token routing"
        return (
            "<div style='font-family:system-ui,sans-serif;line-height:2;color:#1f2328;"
            "background:#ffffff;padding:12px 16px;border-radius:8px;border:1px solid #d0d7de'>"
            f"<div style='font-weight:600;font-size:15px'>{header}</div>"
            f"<div style='font-size:12px;opacity:.75;margin-bottom:6px'>{html.escape(self.method.upper())} · "
            f"main expert per token, averaged over {n_layers} {what}; hover a token for its weights</div>"
            f"<div style='font-size:13px;margin-bottom:8px'>{legend}</div>"
            f"<div dir='auto' style='font-size:15px'>{''.join(spans)}</div></div>"
        )

    def _repr_html_(self):
        return self.to_html()


def _normalized_entropy(probs: torch.Tensor) -> torch.Tensor:
    """Normalized Shannon entropy H(p) / log(K) along the last dimension, in [0, 1]."""
    k = probs.shape[-1]
    if k <= 1:
        return torch.zeros(probs.shape[:-1], dtype=torch.float, device=probs.device)
    p = probs.float().clamp(min=0.0)
    total = p.sum(dim=-1, keepdim=True)
    p = torch.where(total > 0, p / total.clamp(min=1e-12), torch.zeros_like(p))
    log_p = torch.where(p > 0, p.clamp(min=1e-12).log(), torch.zeros_like(p))
    entropy = -(p * log_p).sum(dim=-1)
    return (entropy / math.log(k)).clamp(0.0, 1.0)


def _rgba(hex_colour, alpha):
    r, g, b = (int(hex_colour[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha:.2f})"


def _top_k_weights(logits, top_k):
    """The router weights over all the experts: softmax over the top-k logits, 0 elsewhere."""
    top_logits, top_ids = logits.float().topk(top_k, dim=-1)
    weights = torch.zeros_like(logits, dtype=torch.float)
    return weights.scatter(-1, top_ids, top_logits.softmax(dim=-1))


def _layer_label(name):
    """model.layers.3.mlp.up_proj -> layer 3 · mlp.up_proj"""
    parts = name.split(".")
    for i, part in enumerate(parts):
        if part.isdigit() and i > 0 and parts[i - 1] in (
            "layers",
            "layer",
            "blocks",
            "block",
            "h",
            "decoder_layers",
            "encoder_layers",
        ):
            rest = ".".join(parts[i + 1 :])
            return f"layer {part}" + (f" · {rest}" if rest else "")
    return name


def _model_device(model: Any) -> torch.device:
    dev = getattr(model, "device", None)
    if dev is not None:
        return torch.device(dev)
    if isinstance(model, torch.nn.Module):
        for param in model.parameters():
            return param.device
        for buf in model.buffers():
            return buf.device
    return torch.device("cpu")


def _max_position_embeddings(model: Any) -> Optional[int]:
    config = getattr(model, "config", None)
    if config is None:
        return None
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    max_pos = getattr(text_config, "max_position_embeddings", None) or getattr(
        text_config, "n_positions", None
    )
    return int(max_pos) if isinstance(max_pos, int) and max_pos > 0 else None


def _forward_input_ids(model: Any, input_ids: torch.Tensor) -> Any:
    """Calls ``model(input_ids=input_ids)`` or falls back to positional ``model(input_ids)`` for custom modules."""
    forward_fn = getattr(model, "forward", None)
    use_kw = True
    if forward_fn is not None:
        try:
            sig = inspect.signature(forward_fn)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if "input_ids" not in sig.parameters and not has_var_kw:
                use_kw = False
        except (TypeError, ValueError):
            pass
    if use_kw:
        return model(input_ids=input_ids)
    return model(input_ids)


def trace_routing(
    model,
    tokenizer,
    text,
    add_special_tokens=True,
    max_length=None,
    adapter: Optional[RoutingAdapter] = None,
) -> RoutingTrace:
    """
    Runs any supported Mixture-of-Experts model on ``text`` and records the routing
    weights of every token, layer by layer.

    Supports MixtureKit merged models (``traditional``, ``btx``, ``bts``), native
    Hugging Face MoEs (Mixtral, Qwen2/3-MoE, OLMoE, DeepSeek-V2/V3, Granite-MoE, etc.),
    and custom PyTorch ``nn.Module`` MoE models via :class:`RoutingAdapter`.

    Parameters
    ----------
    model: PreTrainedModel or nn.Module
        Any MoE model handled by a registered :class:`RoutingAdapter`.
    tokenizer: PreTrainedTokenizer
        Its tokenizer.
    text: str
        The text to route.
    add_special_tokens: bool, default=True
        Whether the tokenizer adds its special tokens (e.g. BOS). They are not shown.
    max_length: int, optional
        Maximum token sequence length (truncates the encoded input when set).
    adapter: RoutingAdapter, optional
        Explicit routing adapter to use instead of automatic detection.
    """
    if adapter is not None and not isinstance(adapter, RoutingAdapter):
        raise TypeError(
            f"adapter must be a RoutingAdapter instance, got {type(adapter).__name__}"
        )
    resolved_adapter = adapter if adapter is not None else detect_routing_adapter(model)
    if max_length is not None and max_length <= 0:
        raise ValueError("max_length must be a positive integer")

    encoded = _encode(tokenizer, text, add_special_tokens, max_length=max_length)
    input_ids = encoded["input_ids"]
    if input_ids.shape[-1] == 0:
        raise ValueError("The text has no token to route")
    tokens, keep = _token_texts(tokenizer, text, encoded, add_special_tokens=add_special_tokens)
    if not keep:
        raise ValueError("The text has no token to route")

    max_pos = _max_position_embeddings(model)
    if max_pos is not None and input_ids.shape[-1] > max_pos:
        raise ValueError(
            f"Input has {input_ids.shape[-1]} tokens, exceeding the model's maximum sequence "
            f"length ({max_pos}). Pass max_length={max_pos} to truncate."
        )
    input_ids = input_ids.to(_model_device(model))

    recorded: Dict[str, Any] = {}
    # One trace at a time: the hooks of a shared model (e.g. a Space) would otherwise
    # also record the forward passes of other users
    with _TRACE_LOCK:
        hooks: List[Any] = []
        was_training = model.training
        try:
            model.eval()
            hooks = resolved_adapter.install_trace_hooks(model, recorded, append_steps=False)
            if hooks:
                with torch.no_grad():
                    _forward_input_ids(model, input_ids)
            if not recorded:
                fallback = resolved_adapter.trace_via_model_outputs(model, input_ids)
                if fallback:
                    recorded.update(fallback)
            if not recorded:
                raise ValueError("No router or stitch layer found in this model")
        finally:
            for hook in hooks:
                hook.remove()
            model.train(was_training)

    n_ids = input_ids.shape[-1]
    layers: Dict[str, torch.Tensor] = {}
    for name, weights in recorded.items():
        layers[_layer_label(name)] = weights.reshape(n_ids, -1).detach().cpu()[keep]
    layers = dict(sorted(layers.items(), key=lambda item: _layer_order(item[0])))

    method = resolved_adapter.method_label(model)
    try:
        names = resolved_adapter.expert_names(model)
    except ValueError:
        n_exp = next(iter(layers.values())).shape[-1] if layers else 0
        names = [f"expert {i}" for i in range(n_exp)]

    return RoutingTrace(
        tokens=tokens,
        experts=names,
        layers=layers,
        method=method,
        adapter=resolved_adapter.name,
    )


@dataclass
class GenerationRoutingTrace:
    """
    Unified routing trace spanning prompt prefill and autoregressive token generation.

    Attributes
    ----------
    prompt: str
        Original input prompt text.
    generated_text: str
        Decoded text of the newly generated tokens.
    prompt_token_count: int
        Number of prompt tokens included in ``trace.tokens``.
    generated_token_count: int
        Number of generated decode tokens whose routing was traced in ``trace.tokens``.
    trace: RoutingTrace
        Combined layer-by-layer routing trace covering ``prompt_tokens + generated_tokens``.
    adapter_name: str, optional
        Name of the :class:`RoutingAdapter` used to capture the trace.
    """

    prompt: str
    generated_text: str
    prompt_token_count: int
    generated_token_count: int
    trace: RoutingTrace
    adapter_name: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the generation routing trace to a plain JSON-compatible dict."""
        return {
            "prompt": self.prompt,
            "generated_text": self.generated_text,
            "prompt_token_count": self.prompt_token_count,
            "generated_token_count": self.generated_token_count,
            "adapter": self.adapter_name,
            "trace": self.trace.to_studio_json(),
        }

    def to_studio_json(
        self,
        *,
        title: Optional[str] = None,
        include_html: bool = False,
    ) -> Dict[str, Any]:
        """Serializes the generation routing trace in the MixtureKit Studio JSON schema."""
        return {
            "prompt": self.prompt,
            "generated_text": self.generated_text,
            "prompt_token_count": self.prompt_token_count,
            "generated_token_count": self.generated_token_count,
            "adapter": self.adapter_name,
            "trace": self.trace.to_studio_json(title=title, include_html=include_html),
        }


def _decode_step_tokens(tokenizer, token_ids: Sequence[int]) -> List[str]:
    """Decodes generated token IDs into one display piece per token."""
    tokens: List[str] = []
    anchor_ids: List[int] = []
    anchor_text = ""
    pending: List[int] = []
    last_piece = ""
    for tok_id in token_ids:
        pending.append(int(tok_id))
        if anchor_ids:
            combined = _safe_decode(tokenizer, anchor_ids + pending)
            if combined.startswith(anchor_text):
                piece = combined[len(anchor_text) :]
            else:
                piece = _safe_decode(tokenizer, pending)
        else:
            piece = _safe_decode(tokenizer, pending)
        if piece.endswith("\ufffd") and len(pending) < 4:
            tokens.append("")
            last_piece = piece
        else:
            tokens.append(piece)
            anchor_ids = list(pending)
            anchor_text = _safe_decode(tokenizer, anchor_ids)
            pending.clear()
            last_piece = ""
    if pending and tokens:
        tokens[-1] = tokens[-1] + last_piece
    return tokens


def trace_generation(
    model,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 32,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_p: float = 1.0,
    add_special_tokens: bool = True,
    max_length: Optional[int] = None,
    adapter: Optional[RoutingAdapter] = None,
    **gen_kwargs: Any,
) -> GenerationRoutingTrace:
    """
    Runs autoregressive generation (``model.generate``) while recording layer-by-layer
    routing for every prompt prefill token and every decoded generation step.

    Handles both KV-cached generation (``use_cache=True``) and non-cached generation
    (``use_cache=False``), aligning the traced tokens cleanly with the recorded router
    forward passes (excluding the final stop/EOS token that is not fed back into the model).
    """
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
        raise ValueError(f"max_new_tokens must be a positive integer, got {max_new_tokens!r}")
    if max_length is not None and max_length <= 0:
        raise ValueError("max_length must be a positive integer")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0.0
    ):
        raise ValueError(f"temperature must be a finite number >= 0.0, got {temperature!r}")
    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not (0.0 < top_p <= 1.0)
    ):
        raise ValueError(f"top_p must be a finite number in (0.0, 1.0], got {top_p!r}")
    if adapter is not None and not isinstance(adapter, RoutingAdapter):
        raise TypeError(
            f"adapter must be a RoutingAdapter instance, got {type(adapter).__name__}"
        )

    resolved_adapter = adapter if adapter is not None else detect_routing_adapter(model)

    encoded = _encode(tokenizer, prompt, add_special_tokens, max_length=max_length)
    input_ids = encoded["input_ids"]
    if input_ids.shape[-1] == 0:
        raise ValueError("The prompt has no token to route")
    prompt_tokens, keep = _token_texts(
        tokenizer, prompt, encoded, add_special_tokens=add_special_tokens
    )
    if not keep:
        raise ValueError("The prompt has no token to route")

    max_pos = _max_position_embeddings(model)
    if max_pos is not None and input_ids.shape[-1] > max_pos:
        raise ValueError(
            f"Prompt has {input_ids.shape[-1]} tokens, exceeding the model's maximum sequence "
            f"length ({max_pos}). Pass max_length={max_pos} to truncate."
        )

    device = _model_device(model)
    input_ids = input_ids.to(device)
    gen_inputs: Dict[str, torch.Tensor] = {"input_ids": input_ids}
    if "attention_mask" in encoded and encoded["attention_mask"] is not None:
        gen_inputs["attention_mask"] = encoded["attention_mask"].to(device)

    call_kwargs: Dict[str, Any] = dict(gen_kwargs)
    effective_do_sample = bool(do_sample) and float(temperature) > 0.0
    call_kwargs["max_new_tokens"] = max_new_tokens
    call_kwargs["do_sample"] = effective_do_sample
    if effective_do_sample:
        call_kwargs["temperature"] = float(temperature)
        call_kwargs["top_p"] = float(top_p)
    if "pad_token_id" not in call_kwargs:
        pad_id = (
            tokenizer.pad_token_id
            if getattr(tokenizer, "pad_token_id", None) is not None
            else getattr(tokenizer, "eos_token_id", None)
        )
        if pad_id is not None:
            call_kwargs["pad_token_id"] = pad_id

    recorded: Dict[str, List[torch.Tensor]] = {}
    with _TRACE_LOCK:
        hooks: List[Any] = []
        was_training = model.training
        try:
            model.eval()
            hooks = resolved_adapter.install_trace_hooks(model, recorded, append_steps=True)
            if not hooks:
                raise ValueError("No router or stitch layer found in this model")
            with torch.no_grad():
                sequences = model.generate(**gen_inputs, **call_kwargs)
        finally:
            for hook in hooks:
                hook.remove()
            model.train(was_training)

    if not recorded:
        raise ValueError("No routing steps were recorded during generation")

    seq_tensor = sequences.sequences if hasattr(sequences, "sequences") else sequences
    n_prompt_ids = int(input_ids.shape[-1])
    full_ids = seq_tensor[0].detach().cpu().tolist()
    generated_ids = full_ids[n_prompt_ids:]

    per_layer_prefill: Dict[str, torch.Tensor] = {}
    per_layer_decode: Dict[str, List[torch.Tensor]] = {}
    for name, steps in recorded.items():
        if not steps:
            continue
        prefill = steps[0].detach().cpu().float()
        if prefill.shape[0] == n_prompt_ids:
            prefill_kept = prefill[keep]
        else:
            valid_keep = [idx for idx in keep if idx < prefill.shape[0]]
            prefill_kept = prefill[valid_keep]
        per_layer_prefill[name] = prefill_kept

        decode_rows: List[torch.Tensor] = []
        for step_weights in steps[1:]:
            st = step_weights.detach().cpu().float()
            if st.shape[0] == 0:
                continue
            decode_rows.append(st[-1:] if st.shape[0] > 1 else st)
        per_layer_decode[name] = decode_rows

    if not per_layer_prefill:
        raise ValueError("No routing steps were recorded during generation")

    min_decode_steps = min(len(rows) for rows in per_layer_decode.values())
    traced_gen_count = min(len(generated_ids), min_decode_steps)

    layers: Dict[str, torch.Tensor] = {}
    for name, prefill_kept in per_layer_prefill.items():
        parts = [prefill_kept] + per_layer_decode[name][:traced_gen_count]
        layers[_layer_label(name)] = torch.cat(parts, dim=0)
    layers = dict(sorted(layers.items(), key=lambda item: _layer_order(item[0])))

    gen_tokens = _decode_step_tokens(tokenizer, generated_ids[:traced_gen_count])
    all_tokens = list(prompt_tokens) + gen_tokens

    try:
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    except TypeError:
        generated_text = tokenizer.decode(generated_ids)

    method = resolved_adapter.method_label(model)
    try:
        names = resolved_adapter.expert_names(model)
    except ValueError:
        n_exp = next(iter(layers.values())).shape[-1] if layers else 0
        names = [f"expert {i}" for i in range(n_exp)]

    routing_trace = RoutingTrace(
        tokens=all_tokens,
        experts=names,
        layers=layers,
        method=method,
        adapter=resolved_adapter.name,
    )
    return GenerationRoutingTrace(
        prompt=prompt,
        generated_text=generated_text,
        prompt_token_count=len(prompt_tokens),
        generated_token_count=len(gen_tokens),
        trace=routing_trace,
        adapter_name=resolved_adapter.name,
    )


_TRACE_LOCK = threading.Lock()


def _router_hook(recorded, name, top_k):
    def record(gate, inputs, logits):
        recorded[name] = _top_k_weights(logits, top_k)

    return record


def _stream_share_hook(recorded, name):
    """
    BTS: the share of every stream (hub, experts) in the hub merged by the stitch layer,
    as the norm of its gated contribution relative to the sum of the norms.
    """

    def record(module, inputs, output):
        x_hub, x_experts = inputs[0][0], inputs[0][1:]
        gates = torch.stack([gate(x_hub) for gate in module.w_gate], dim=-1).float().softmax(dim=-1)
        streams = [x_hub] + [proj(x) for proj, x in zip(module.w_proj, x_experts)]
        contribution = (gates * torch.stack(streams, dim=-1).float()).norm(dim=-2)
        recorded[name.rsplit(".stitches", 1)[0]] = contribution / contribution.sum(-1, keepdim=True).clamp(min=1e-12)

    return record


def _encode(tokenizer, text, add_special_tokens, max_length=None):
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    kwargs = {"return_tensors": "pt", "add_special_tokens": add_special_tokens}
    if max_length is not None:
        kwargs["truncation"] = True
        kwargs["max_length"] = max_length
    if getattr(tokenizer, "is_fast", False):
        kwargs["return_offsets_mapping"] = True
    return tokenizer(text, **kwargs)


def _safe_decode(tokenizer, token_ids):
    try:
        return tokenizer.decode(
            token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
    except TypeError:
        return tokenizer.decode(token_ids)


def _slow_keep_positions(tokenizer, text, ids, special, add_special_tokens):
    """Positions in `ids` belonging to `text`, dropping only tokenizer-added special tokens."""
    if not add_special_tokens:
        return list(range(len(ids)))
    raw_ids = tokenizer.encode(text, add_special_tokens=False)
    if not raw_ids:
        return [i for i, token_id in enumerate(ids) if token_id not in special]
    # Common case: raw_ids (or a truncated prefix of it) sits contiguously inside ids
    n_raw = min(len(raw_ids), len(ids))
    raw_prefix = raw_ids[:n_raw]
    bos_id = getattr(tokenizer, "bos_token_id", None)
    matches = [
        s
        for s in range(len(ids) - n_raw + 1)
        if ids[s : s + n_raw] == raw_prefix
        and all(t in special for t in ids[:s])
        and all(t in special for t in ids[s + n_raw :])
    ]
    if matches:
        # If text starts with a typed BOS token and BOS was also prepended, prefer the non-0 match
        start = next((s for s in matches if s > 0 and ids[0] == bos_id), matches[0])
        return list(range(start, start + n_raw))
    # Fallback two-pointer alignment
    keep, j = [], 0
    for i, token_id in enumerate(ids):
        if j < len(raw_ids) and token_id == raw_ids[j]:
            keep.append(i)
            j += 1
        elif token_id not in special:
            keep.append(i)
    return keep


def _token_texts(tokenizer, text, encoded, add_special_tokens=True):
    """
    The text of every token and the positions kept (the special tokens the tokenizer
    added are dropped, special tokens written in the text are kept). With a fast
    tokenizer, a token's text is its span of the original text, preceded by the spaces
    before it: the tokens read back as the text, spaces and multi-byte characters included
    (pieces of one character show the character once).
    """
    ids = encoded["input_ids"][0].tolist()
    special = set(getattr(tokenizer, "all_special_ids", None) or ())
    if "offset_mapping" in encoded:
        offsets = encoded["offset_mapping"][0].tolist()
        keep, tokens, previous_end = [], [], 0
        for i, (token_id, (start, end)) in enumerate(zip(ids, offsets)):
            if token_id in special and start == end:
                continue  # added by the tokenizer
            keep.append(i)
            tokens.append(text[previous_end:end] if end > previous_end else "")
            previous_end = max(previous_end, end)
        return tokens, keep

    # Slow tokenizers: keep typed special tokens and decode incrementally in O(N),
    # buffering split multi-byte UTF-8 sequences until the character completes.
    keep = _slow_keep_positions(tokenizer, text, ids, special, add_special_tokens)
    tokens: List[str] = []
    anchor_ids: List[int] = []
    anchor_text = ""
    pending: List[int] = []
    last_piece = ""

    for i in keep:
        pending.append(ids[i])
        if anchor_ids:
            combined = _safe_decode(tokenizer, anchor_ids + pending)
            if combined.startswith(anchor_text):
                piece = combined[len(anchor_text) :]
            else:
                piece = _safe_decode(tokenizer, pending)
        else:
            piece = _safe_decode(tokenizer, pending)

        if piece.endswith("\ufffd") and len(pending) < 4:
            tokens.append("")
            last_piece = piece
        else:
            tokens.append(piece)
            anchor_ids = list(pending)
            anchor_text = _safe_decode(tokenizer, anchor_ids)
            pending.clear()
            last_piece = ""

    if pending and tokens:
        tokens[-1] = tokens[-1] + last_piece
    return tokens, keep


def _layer_order(label):
    parts = label.split(" ", 2)
    return (int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else -1, label)


def _aligned_layer_weights(trace: RoutingTrace, experts: List[str]) -> List[torch.Tensor]:
    """Returns detached float32 layer weight tensors with columns aligned to `experts`."""
    n_experts = len(experts)
    if n_experts == 0:
        return []
    if trace.experts == experts:
        return [
            w.detach().cpu().float()
            for w in trace.layers.values()
            if w.shape[0] > 0 and w.shape[1] == n_experts
        ]
    index_map = {name: i for i, name in enumerate(experts)}
    col_pairs = [
        (src_idx, index_map[name])
        for src_idx, name in enumerate(trace.experts)
        if name in index_map
    ]
    aligned = []
    for w in trace.layers.values():
        if w.shape[0] == 0:
            continue
        src = w.detach().cpu().float()
        out = torch.zeros((src.shape[0], n_experts), dtype=torch.float)
        for src_idx, dst_idx in col_pairs:
            if src_idx < src.shape[1]:
                out[:, dst_idx] = src[:, src_idx]
        aligned.append(out)
    return aligned


@dataclass
class RoutingCorpus:
    """
    Multi-prompt routing analytics across one or more labeled domains.

    Attributes
    ----------
    traces: list of RoutingTrace
        One trace per prompt in the corpus.
    labels: list of str
        Domain label for each prompt (e.g. ``"code"``, ``"math"``, ``"chat"``).
    prompts: list of str
        Original prompt text for each trace.
    experts: list of str
        Expert names, in router order.
    method: str
        ``"btx"``, ``"traditional"``, or ``"bts"``.
    """

    traces: List[RoutingTrace]
    labels: List[str]
    prompts: List[str]
    experts: List[str]
    method: str = "btx"

    def __post_init__(self) -> None:
        if not (len(self.traces) == len(self.labels) == len(self.prompts)):
            raise ValueError(
                f"traces ({len(self.traces)}), labels ({len(self.labels)}), and "
                f"prompts ({len(self.prompts)}) must have the same length."
            )

    def _aggregate_share(self, indices: Sequence[int]) -> Tuple[Dict[str, float], int]:
        n_experts = len(self.experts)
        if n_experts == 0:
            return {}, 0
        totals = torch.zeros(n_experts, dtype=torch.float64)
        count = 0
        for idx in indices:
            for weights in _aligned_layer_weights(self.traces[idx], self.experts):
                totals += weights.to(torch.float64).sum(dim=0)
                count += int(weights.shape[0])
        if count == 0:
            return {name: 0.0 for name in self.experts}, 0
        shares = (totals / count).tolist()
        return {name: float(val) for name, val in zip(self.experts, shares)}, count

    def specialization_matrix(self) -> Dict[str, Dict[str, float]]:
        """
        For each unique domain label, computes the mean expert routing share across all
        tokens and layers of prompts in that domain: ``{domain: {expert: share}}``.
        """
        grouped: Dict[str, List[int]] = {}
        for idx, label in enumerate(self.labels):
            grouped.setdefault(label, []).append(idx)
        return {
            domain: self._aggregate_share(indices)[0]
            for domain, indices in grouped.items()
        }

    def domain_purity(self) -> float:
        """
        Measures how cleanly domains separate onto distinct experts: average over domains
        of ``max_e share(domain, e)`` normalized against uniform ``1 / E`` and scaled to
        ``[0.0, 1.0]`` (0.0 = uniform random, 1.0 = 100% single-expert specialization).
        """
        n_experts = len(self.experts)
        if n_experts <= 1:
            return 0.0
        spec = self.specialization_matrix()
        if not spec:
            return 0.0
        uniform = 1.0 / n_experts
        denom = 1.0 - uniform
        purities = []
        for shares in spec.values():
            if not shares:
                purities.append(0.0)
                continue
            max_share = max(shares.values())
            normalized = (max_share - uniform) / denom
            purities.append(max(0.0, min(1.0, float(normalized))))
        return float(sum(purities) / len(purities))

    def mean_entropy(self) -> float:
        """Mean normalized Shannon entropy across all traced prompts, in ``[0.0, 1.0]``."""
        if not self.traces:
            return 0.0
        return float(sum(trace.mean_entropy() for trace in self.traces) / len(self.traces))

    def expert_share(self) -> Dict[str, float]:
        """Corpus-wide mean routing share for each expert across all tokens and layers."""
        shares, _ = self._aggregate_share(range(len(self.traces)))
        return shares

    def dead_experts(self, threshold: float = 0.01) -> List[str]:
        """Experts whose corpus-wide mean routing share is below ``threshold``."""
        shares, count = self._aggregate_share(range(len(self.traces)))
        if count == 0:
            return []
        return [name for name, share in shares.items() if share < threshold]

    def coactivation_matrix(self, threshold: float = 0.0) -> List[List[float]]:
        """
        (E, E) symmetric matrix where entry ``[i][j]`` is the fraction of all
        ``(prompt, layer, token)`` positions where both expert ``i`` and expert ``j``
        had routing weight ``> threshold``.
        """
        n_experts = len(self.experts)
        if n_experts == 0:
            return []
        counts = torch.zeros((n_experts, n_experts), dtype=torch.float64)
        total = 0
        for trace in self.traces:
            for weights in _aligned_layer_weights(trace, self.experts):
                active = (weights > threshold).to(torch.float64)
                counts += active.T @ active
                total += int(weights.shape[0])
        if total == 0:
            return [[0.0] * n_experts for _ in range(n_experts)]
        return [[float(val) for val in row] for row in (counts / total).tolist()]

    def summary(self) -> Dict[str, Any]:
        """Returns a complete JSON-serializable corpus routing analytics dictionary."""
        spec = self.specialization_matrix()
        coact = [[round(val, 4) for val in row] for row in self.coactivation_matrix()]
        per_prompt = []
        for idx, (trace, label, prompt) in enumerate(
            zip(self.traces, self.labels, self.prompts)
        ):
            prompt_share, count = self._aggregate_share([idx])
            dominant = (
                max(prompt_share.items(), key=lambda item: item[1])[0]
                if prompt_share and count > 0
                else ""
            )
            per_prompt.append(
                {
                    "index": idx,
                    "label": label,
                    "prompt": prompt,
                    "num_tokens": len(trace.tokens),
                    "mean_entropy": float(trace.mean_entropy()),
                    "dominant_expert": dominant,
                    "expert_share": prompt_share,
                }
            )
        return {
            "method": self.method,
            "num_prompts": len(self.traces),
            "total_tokens": sum(len(t.tokens) for t in self.traces),
            "experts": list(self.experts),
            "expert_share": self.expert_share(),
            "mean_entropy": self.mean_entropy(),
            "domain_purity": self.domain_purity(),
            "dead_experts": self.dead_experts(),
            "specialization_matrix": spec,
            "coactivation_matrix": coact,
            "per_prompt": per_prompt,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serializes the corpus routing summary to formatted JSON."""
        return json.dumps(self.summary(), indent=indent, ensure_ascii=False)

    def to_csv(self) -> str:
        """Serializes per-prompt metrics and per-domain specialization summary rows as CSV."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "row_type",
                "index",
                "domain",
                "prompt",
                "num_tokens",
                "mean_entropy",
                "dominant_expert",
                *self.experts,
            ]
        )
        data = self.summary()
        for row in data["per_prompt"]:
            writer.writerow(
                [
                    "prompt",
                    row["index"],
                    row["label"],
                    row["prompt"],
                    row["num_tokens"],
                    f"{row['mean_entropy']:.6f}",
                    row["dominant_expert"],
                    *(f"{row['expert_share'].get(e, 0.0):.6f}" for e in self.experts),
                ]
            )
        grouped: Dict[str, List[int]] = {}
        for idx, label in enumerate(self.labels):
            grouped.setdefault(label, []).append(idx)
        spec = data["specialization_matrix"]
        for domain, indices in grouped.items():
            shares = spec.get(domain, {})
            dom_tokens = sum(len(self.traces[i].tokens) for i in indices)
            dom_entropy = (
                sum(self.traces[i].mean_entropy() for i in indices) / len(indices)
                if indices
                else 0.0
            )
            dom_expert = (
                max(shares.items(), key=lambda item: item[1])[0]
                if shares and any(v > 0 for v in shares.values())
                else ""
            )
            writer.writerow(
                [
                    "domain_summary",
                    "",
                    domain,
                    "",
                    dom_tokens,
                    f"{dom_entropy:.6f}",
                    dom_expert,
                    *(f"{shares.get(e, 0.0):.6f}" for e in self.experts),
                ]
            )
        return buf.getvalue()

    def to_report_html(self, title: str = "MixtureKit Corpus Routing Report") -> str:
        """
        Generates a standalone, zero-dependency, XSS-escaped HTML Routing Gallery report
        with top KPIs, a Domain x Expert Specialization Heatmap, and interactive clickable
        prompt tabs showing full color-coded per-token traces.
        """
        data = self.summary()
        spec = data["specialization_matrix"]
        overall_share = data["expert_share"]
        dead = data["dead_experts"]
        domains = list(spec.keys())
        domain_to_idx = {dom: i for i, dom in enumerate(domains)}
        color_map = {
            name: _expert_color(i) for i, name in enumerate(self.experts)
        }

        esc_title = html.escape(title, quote=True)
        esc_method = html.escape(self.method.upper(), quote=True)

        grouped: Dict[str, List[int]] = {}
        for idx, label in enumerate(self.labels):
            grouped.setdefault(label, []).append(idx)

        avg_tokens = (
            data["total_tokens"] / data["num_prompts"] if data["num_prompts"] > 0 else 0.0
        )
        dead_sub = (
            html.escape(", ".join(dead), quote=True) if dead else "none (&lt;1% load)"
        )

        # 1. KPI cards
        kpi_html = (
            "<section class='mk-kpis' aria-label='Corpus metrics'>"
            "<div class='mk-kpi'>"
            "<div class='mk-kpi-label'>Prompts</div>"
            f"<div class='mk-kpi-val'>{data['num_prompts']}</div>"
            f"<div class='mk-kpi-sub'>{len(domains)} domain{'s' if len(domains) != 1 else ''}</div>"
            "</div>"
            "<div class='mk-kpi'>"
            "<div class='mk-kpi-label'>Total Tokens</div>"
            f"<div class='mk-kpi-val'>{data['total_tokens']}</div>"
            f"<div class='mk-kpi-sub'>avg {avg_tokens:.1f} / prompt</div>"
            "</div>"
            "<div class='mk-kpi'>"
            "<div class='mk-kpi-label'>Mean Entropy</div>"
            f"<div class='mk-kpi-val'>{data['mean_entropy']:.3f}</div>"
            "<div class='mk-kpi-sub'>0 = collapsed · 1 = uniform</div>"
            "</div>"
            "<div class='mk-kpi'>"
            "<div class='mk-kpi-label'>Domain Purity</div>"
            f"<div class='mk-kpi-val'>{data['domain_purity']:.3f}</div>"
            "<div class='mk-kpi-sub'>0 = uniform · 1 = pure</div>"
            "</div>"
            "<div class='mk-kpi'>"
            "<div class='mk-kpi-label'>Dead Experts</div>"
            f"<div class='mk-kpi-val'>{len(dead)}</div>"
            f"<div class='mk-kpi-sub'>{dead_sub}</div>"
            "</div>"
            "</section>"
        )

        # 2. Domain x Expert Specialization Heatmap
        if domains and self.experts:
            header_cells = [
                "<th class='mk-th-left'>Domain</th>",
                "<th class='mk-th-num'>Prompts</th>",
                "<th class='mk-th-num'>Tokens</th>",
            ]
            for name in self.experts:
                colour = color_map[name]
                esc_name = html.escape(name, quote=True)
                header_cells.append(
                    "<th>"
                    f"<span class='mk-dot' style='background:{colour}'></span>"
                    f"{esc_name}</th>"
                )
            header_cells.append("<th class='mk-th-left'>Primary Expert</th>")

            body_rows = []
            for domain in domains:
                shares = spec[domain]
                indices = grouped.get(domain, [])
                dom_tokens = sum(len(self.traces[i].tokens) for i in indices)
                max_val = max(shares.values()) if shares else 0.0
                top_expert = (
                    max(shares.items(), key=lambda item: item[1])[0]
                    if shares and max_val > 0
                    else ""
                )
                esc_domain = html.escape(domain, quote=True)
                row_cells = [
                    f"<td class='mk-td-domain'><span class='mk-badge'>{esc_domain}</span></td>",
                    f"<td class='mk-td-num'>{len(indices)}</td>",
                    f"<td class='mk-td-num'>{dom_tokens}</td>",
                ]
                for name in self.experts:
                    val = float(shares.get(name, 0.0))
                    colour = color_map[name]
                    alpha = 0.06 + 0.80 * max(0.0, min(1.0, val))
                    fg = "#ffffff" if val >= 0.58 else "#1f2328"
                    is_owner = name == top_expert and max_val > 0
                    cell_cls = "mk-heat-cell mk-heat-owner" if is_owner else "mk-heat-cell"
                    tip = html.escape(f"{domain} -> {name}: {val:.1%}", quote=True)
                    row_cells.append(
                        f"<td class='{cell_cls}' title='{tip}' "
                        f"style='background:{_rgba(colour, alpha)};color:{fg}'>"
                        f"{val:.1%}</td>"
                    )
                if top_expert:
                    owner_col = color_map[top_expert]
                    owner_html = (
                        f"<span class='mk-dot' style='background:{owner_col}'></span>"
                        f"<strong>{html.escape(top_expert, quote=True)}</strong>"
                    )
                else:
                    owner_html = "<span class='mk-muted'>—</span>"
                row_cells.append(f"<td class='mk-td-owner'>{owner_html}</td>")
                body_rows.append(f"<tr>{''.join(row_cells)}</tr>")

            # Corpus Overall footer row
            overall_top = (
                max(overall_share.items(), key=lambda item: item[1])[0]
                if overall_share and any(v > 0 for v in overall_share.values())
                else ""
            )
            foot_cells = [
                "<td class='mk-td-domain'><strong>Corpus Overall</strong></td>",
                f"<td class='mk-td-num'><strong>{data['num_prompts']}</strong></td>",
                f"<td class='mk-td-num'><strong>{data['total_tokens']}</strong></td>",
            ]
            for name in self.experts:
                val = float(overall_share.get(name, 0.0))
                colour = color_map[name]
                alpha = 0.06 + 0.72 * max(0.0, min(1.0, val))
                fg = "#ffffff" if val >= 0.58 else "#1f2328"
                foot_cells.append(
                    f"<td class='mk-heat-cell' style='background:{_rgba(colour, alpha)};color:{fg}'>"
                    f"<strong>{val:.1%}</strong></td>"
                )
            if overall_top:
                foot_owner = (
                    f"<span class='mk-dot' style='background:{color_map[overall_top]}'></span>"
                    f"<strong>{html.escape(overall_top, quote=True)}</strong>"
                )
            else:
                foot_owner = "<span class='mk-muted'>—</span>"
            foot_cells.append(f"<td class='mk-td-owner'>{foot_owner}</td>")

            heatmap_html = (
                "<section class='mk-card'>"
                "<div class='mk-section-head'>"
                "<h2>Domain &times; Expert Specialization Heatmap</h2>"
                "<p>Mean routing weight across all tokens and layers per domain. "
                "Outlined cells mark each domain&#39;s primary expert.</p>"
                "</div>"
                "<div class='mk-table-wrap'>"
                "<table class='mk-heatmap'>"
                f"<thead><tr>{''.join(header_cells)}</tr></thead>"
                f"<tbody>{''.join(body_rows)}</tbody>"
                f"<tfoot><tr>{''.join(foot_cells)}</tr></tfoot>"
                "</table>"
                "</div>"
                "</section>"
            )
        else:
            heatmap_html = (
                "<section class='mk-card'>"
                "<div class='mk-section-head'><h2>Domain &times; Expert Specialization Heatmap</h2></div>"
                "<p class='mk-muted'>No prompts or experts traced.</p>"
                "</section>"
            )

        # 3. Interactive Clickable Prompt Gallery
        filter_buttons = []
        if len(domains) > 1:
            filter_buttons.append(
                "<button type='button' class='mk-filter active' data-filter='all'>"
                f"All ({data['num_prompts']})</button>"
            )
            for domain in domains:
                d_idx = domain_to_idx[domain]
                d_count = len(grouped.get(domain, []))
                filter_buttons.append(
                    f"<button type='button' class='mk-filter' data-filter='{d_idx}'>"
                    f"{html.escape(domain, quote=True)} ({d_count})</button>"
                )
        filter_bar = (
            f"<div class='mk-filters' role='group' aria-label='Filter prompts by domain'>"
            f"{''.join(filter_buttons)}</div>"
            if filter_buttons
            else ""
        )

        tab_buttons = []
        tab_panels = []
        for idx, (trace, label, prompt, prompt_meta) in enumerate(
            zip(self.traces, self.labels, self.prompts, data["per_prompt"])
        ):
            d_idx = domain_to_idx.get(label, 0)
            esc_label = html.escape(label, quote=True)
            preview_raw = " ".join(prompt.split())
            if len(preview_raw) > 44:
                preview_raw = preview_raw[:41].rstrip() + "..."
            esc_preview = html.escape(preview_raw or "(empty)", quote=True)
            is_first = idx == 0
            tab_cls = "mk-tab active" if is_first else "mk-tab"
            aria_sel = "true" if is_first else "false"
            tab_buttons.append(
                f"<button type='button' role='tab' class='{tab_cls}' "
                f"aria-selected='{aria_sel}' data-tab-idx='{idx}' data-domain-idx='{d_idx}'>"
                f"<span class='mk-tab-top'><span class='mk-tab-num'>#{idx + 1}</span>"
                f"<span class='mk-badge mk-badge-sm'>{esc_label}</span></span>"
                f"<span class='mk-tab-preview'>{esc_preview}</span>"
                "</button>"
            )

            # Build per-prompt legend and colored token spans
            p_shares = prompt_meta["expert_share"]
            legend_items = []
            for e_name in self.experts:
                colour = color_map[e_name]
                share_val = float(p_shares.get(e_name, 0.0))
                legend_items.append(
                    "<span class='mk-legend-item'>"
                    f"<span class='mk-dot' style='background:{colour}'></span>"
                    f"{html.escape(e_name, quote=True)} "
                    f"<span class='mk-muted'>({share_val:.0%})</span>"
                    "</span>"
                )

            weights = trace.mean_weights().tolist()
            dominant = trace.dominant_experts()
            token_spans = []
            for tok_idx, token in enumerate(trace.tokens):
                if trace.experts and tok_idx < len(dominant):
                    exp_idx = dominant[tok_idx]
                    exp_name = trace.experts[exp_idx]
                    colour = color_map.get(exp_name, _expert_color(exp_idx))
                    row = weights[tok_idx]
                    alpha = 0.24 + 0.66 * row[exp_idx]
                    tip = " | ".join(
                        f"{trace.experts[e]}: {w:.0%}"
                        for e, w in enumerate(row)
                        if w > 0.005
                    )
                else:
                    colour = "#d0d7de"
                    alpha = 0.30
                    tip = ""
                tok_html = html.escape(token, quote=True).replace("\n", "&#8629;<br>") or "&nbsp;"
                token_spans.append(
                    f"<span class='mk-tok' title='{html.escape(tip, quote=True)}' "
                    f"style='background:{_rgba(colour, alpha)}'>{tok_html}</span>"
                )

            panel_hidden = "" if is_first else " hidden"
            esc_prompt_full = html.escape(prompt, quote=True)
            tab_panels.append(
                f"<div class='mk-panel' role='tabpanel' data-panel-idx='{idx}'{panel_hidden}>"
                "<div class='mk-panel-meta'>"
                f"<span class='mk-badge'>{esc_label}</span>"
                f"<span class='mk-meta-pill'>Prompt #{idx + 1}</span>"
                f"<span class='mk-meta-pill'>{len(trace.tokens)} tokens</span>"
                f"<span class='mk-meta-pill'>{len(trace.layers)} layers</span>"
                f"<span class='mk-meta-pill'>entropy {trace.mean_entropy():.3f}</span>"
                "</div>"
                f"<div class='mk-prompt-quote' dir='auto'>{esc_prompt_full}</div>"
                f"<div class='mk-legend'>{''.join(legend_items)}</div>"
                f"<div class='mk-tokens' dir='auto'>{''.join(token_spans)}</div>"
                "</div>"
            )

        if tab_buttons:
            gallery_body = (
                f"{filter_bar}"
                "<div class='mk-gallery'>"
                f"<div class='mk-tabs' role='tablist' aria-label='Traced prompts'>"
                f"{''.join(tab_buttons)}</div>"
                f"<div class='mk-panels'>{''.join(tab_panels)}</div>"
                "</div>"
            )
        else:
            gallery_body = "<p class='mk-muted'>No prompts in this corpus.</p>"

        gallery_html = (
            "<section class='mk-card'>"
            "<div class='mk-section-head'>"
            "<h2>Interactive Prompt Routing Gallery</h2>"
            "<p>Click any prompt to inspect its color-coded per-token expert trace. "
            "Hover any token for exact per-expert weights.</p>"
            "</div>"
            f"{gallery_body}"
            "</section>"
        )

        css = (
            ":root{--bg:#f6f8fa;--card:#ffffff;--border:#d0d7de;--ink:#1f2328;"
            "--muted:#57606a;--accent:#0969da;--accent-soft:#ddf4ff}"
            "*{box-sizing:border-box}"
            "body{margin:0;background:var(--bg);color:var(--ink);"
            "font-family:system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;"
            "line-height:1.5;-webkit-font-smoothing:antialiased}"
            ".mk-wrap{max-width:1160px;margin:0 auto;padding:24px 20px 44px}"
            ".mk-header{display:flex;flex-wrap:wrap;justify-content:space-between;"
            "align-items:flex-end;gap:12px;margin-bottom:18px}"
            ".mk-header h1{margin:0;font-size:22px;font-weight:700;letter-spacing:-.01em}"
            ".mk-sub{font-size:13px;color:var(--muted);margin-top:4px}"
            ".mk-method{display:inline-block;padding:3px 9px;border-radius:999px;"
            "background:#eaeef2;color:var(--ink);font-size:11px;font-weight:700;"
            "letter-spacing:.04em;vertical-align:middle;margin-left:8px}"
            ".mk-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));"
            "gap:10px;margin-bottom:18px}"
            ".mk-kpi{background:var(--card);border:1px solid var(--border);border-radius:10px;"
            "padding:12px 14px;box-shadow:0 1px 2px rgba(31,35,40,.04)}"
            ".mk-kpi-label{font-size:11px;font-weight:600;color:var(--muted);"
            "text-transform:uppercase;letter-spacing:.04em}"
            ".mk-kpi-val{font-size:22px;font-weight:700;margin-top:3px;color:var(--ink)}"
            ".mk-kpi-sub{font-size:11px;color:var(--muted);margin-top:2px;"
            "white-space:nowrap;overflow:hidden;text-overflow:ellipsis}"
            ".mk-card{background:var(--card);border:1px solid var(--border);border-radius:10px;"
            "padding:18px 20px;margin-bottom:18px;box-shadow:0 1px 2px rgba(31,35,40,.04)}"
            ".mk-section-head{margin-bottom:12px}"
            ".mk-section-head h2{margin:0;font-size:16px;font-weight:700}"
            ".mk-section-head p{margin:3px 0 0;font-size:12.5px;color:var(--muted)}"
            ".mk-table-wrap{overflow-x:auto}"
            ".mk-heatmap{width:100%;border-collapse:separate;border-spacing:4px;font-size:13px}"
            ".mk-heatmap th{padding:6px 10px;font-size:12px;font-weight:600;color:var(--muted);"
            "text-align:center;white-space:nowrap}"
            ".mk-heatmap th.mk-th-left{text-align:left}"
            ".mk-heatmap th.mk-th-num{text-align:right}"
            ".mk-heatmap td{padding:7px 10px;border-radius:6px;white-space:nowrap}"
            ".mk-td-domain{text-align:left}"
            ".mk-td-num{text-align:right;color:var(--muted);font-variant-numeric:tabular-nums}"
            ".mk-td-owner{text-align:left;font-size:12.5px}"
            ".mk-heat-cell{text-align:center;font-weight:600;font-variant-numeric:tabular-nums;"
            "min-width:78px;border:1px solid rgba(31,35,40,.08)}"
            ".mk-heat-owner{box-shadow:inset 0 0 0 2px rgba(31,35,40,.65)}"
            ".mk-heatmap tfoot td{border-top:2px solid var(--border);padding-top:9px}"
            ".mk-dot{display:inline-block;width:10px;height:10px;border-radius:3px;"
            "vertical-align:middle;margin-right:6px}"
            ".mk-badge{display:inline-block;padding:2px 8px;border-radius:999px;"
            "background:var(--accent-soft);color:var(--accent);font-size:11.5px;font-weight:600}"
            ".mk-badge-sm{font-size:10.5px;padding:1px 6px}"
            ".mk-muted{color:var(--muted)}"
            ".mk-filters{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px}"
            ".mk-filter{appearance:none;border:1px solid var(--border);background:var(--bg);"
            "color:var(--ink);border-radius:999px;padding:4px 11px;font-size:12px;"
            "font-weight:600;cursor:pointer}"
            ".mk-filter:hover{border-color:var(--accent)}"
            ".mk-filter.active{background:var(--ink);color:#ffffff;border-color:var(--ink)}"
            ".mk-gallery{display:grid;grid-template-columns:270px 1fr;gap:14px;align-items:start}"
            "@media(max-width:780px){.mk-gallery{grid-template-columns:1fr}}"
            ".mk-tabs{display:flex;flex-direction:column;gap:6px;max-height:480px;"
            "overflow-y:auto;padding-right:2px}"
            ".mk-tab{appearance:none;text-align:left;width:100%;border:1px solid var(--border);"
            "background:var(--bg);border-radius:8px;padding:8px 10px;cursor:pointer;"
            "transition:border-color .12s,background .12s}"
            ".mk-tab:hover{border-color:var(--accent);background:#ffffff}"
            ".mk-tab.active{background:#ffffff;border-color:var(--accent);"
            "box-shadow:0 0 0 2px rgba(9,105,218,.15)}"
            ".mk-tab[hidden]{display:none}"
            ".mk-tab-top{display:flex;align-items:center;justify-content:space-between;"
            "gap:6px;margin-bottom:4px}"
            ".mk-tab-num{font-size:11px;font-weight:700;color:var(--muted)}"
            ".mk-tab-preview{display:block;font-size:12.5px;color:var(--ink);"
            "white-space:nowrap;overflow:hidden;text-overflow:ellipsis}"
            ".mk-panels{min-width:0}"
            ".mk-panel{border:1px solid var(--border);border-radius:8px;padding:14px 16px;"
            "background:#ffffff}"
            ".mk-panel-meta{display:flex;flex-wrap:wrap;align-items:center;gap:8px;"
            "margin-bottom:10px}"
            ".mk-meta-pill{font-size:11.5px;color:var(--muted);background:var(--bg);"
            "border:1px solid var(--border);border-radius:999px;padding:2px 8px}"
            ".mk-prompt-quote{font-size:12.5px;color:var(--muted);background:var(--bg);"
            "border-left:3px solid var(--border);padding:6px 10px;border-radius:0 6px 6px 0;"
            "margin-bottom:10px;white-space:pre-wrap;word-break:break-word}"
            ".mk-legend{display:flex;flex-wrap:wrap;gap:6px 12px;font-size:12.5px;"
            "margin-bottom:10px;padding-bottom:8px;border-bottom:1px solid #eaeef2}"
            ".mk-legend-item{display:inline-flex;align-items:center}"
            ".mk-tokens{font-size:15px;line-height:2.15;word-break:break-word}"
            ".mk-tok{border-radius:4px;padding:1px 3px;margin:1px 0;white-space:pre-wrap}"
        )

        # Pure DOM-index JS with zero user strings interpolated
        script = (
            "(function(){"
            "var tabs=Array.prototype.slice.call(document.querySelectorAll('.mk-tab'));"
            "var panels=Array.prototype.slice.call(document.querySelectorAll('.mk-panel'));"
            "var filters=Array.prototype.slice.call(document.querySelectorAll('.mk-filter'));"
            "function selectTab(idx){"
            "tabs.forEach(function(t){"
            "var on=t.getAttribute('data-tab-idx')===String(idx);"
            "t.classList.toggle('active',on);"
            "t.setAttribute('aria-selected',on?'true':'false');"
            "});"
            "panels.forEach(function(p){"
            "var on=p.getAttribute('data-panel-idx')===String(idx);"
            "if(on){p.removeAttribute('hidden');}else{p.setAttribute('hidden','');}"
            "});"
            "}"
            "tabs.forEach(function(t){"
            "t.addEventListener('click',function(){"
            "selectTab(t.getAttribute('data-tab-idx'));"
            "});"
            "});"
            "filters.forEach(function(btn){"
            "btn.addEventListener('click',function(){"
            "var f=btn.getAttribute('data-filter');"
            "filters.forEach(function(b){b.classList.toggle('active',b===btn);});"
            "var firstVisible=null;"
            "tabs.forEach(function(t){"
            "var show=(f==='all')||(t.getAttribute('data-domain-idx')===f);"
            "if(show){t.removeAttribute('hidden');if(firstVisible===null){firstVisible=t;}}"
            "else{t.setAttribute('hidden','');}"
            "});"
            "if(firstVisible){selectTab(firstVisible.getAttribute('data-tab-idx'));}"
            "});"
            "});"
            "})();"
        )

        return (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{esc_title}</title>"
            f"<style>{css}</style>"
            "</head><body><main class='mk-wrap'>"
            "<header class='mk-header'><div>"
            f"<h1>{esc_title}<span class='mk-method'>{esc_method}</span></h1>"
            f"<div class='mk-sub'>{len(self.experts)} experts &middot; "
            f"{len(domains)} domain{'s' if len(domains) != 1 else ''} &middot; "
            f"{data['num_prompts']} traced prompt{'s' if data['num_prompts'] != 1 else ''}</div>"
            "</div></header>"
            f"{kpi_html}"
            f"{heatmap_html}"
            f"{gallery_html}"
            "</main>"
            f"<script>{script}</script>"
            "</body></html>"
        )

    def _repr_html_(self) -> str:
        return self.to_report_html()


def trace_corpus(
    model,
    tokenizer,
    prompts: Union[Sequence[str], Mapping[str, Sequence[str]]],
    *,
    labels: Optional[Sequence[str]] = None,
    max_length: Optional[int] = None,
) -> RoutingCorpus:
    """
    Runs the model on a corpus of prompts in ``eval()`` mode under ``torch.no_grad()``
    and returns a :class:`RoutingCorpus` with per-domain specialization analytics.

    Parameters
    ----------
    model: PreTrainedModel
        A model merged with MixtureKit (loaded with ``trust_remote_code=True``).
    tokenizer: PreTrainedTokenizer
        Its tokenizer.
    prompts: Sequence[str] or Mapping[str, Sequence[str]]
        Either a sequence of prompt strings (paired with optional ``labels``) or a
        mapping ``{domain: [prompt, ...]}``.
    labels: Sequence[str], optional
        Domain label for each prompt when ``prompts`` is a sequence of strings.
        Defaults to ``"default"`` for every prompt.
    max_length: int, optional
        Maximum token sequence length passed through to :func:`trace_routing`.
    """
    flat_prompts: List[str] = []
    flat_labels: List[str] = []

    if isinstance(prompts, Mapping):
        if labels is not None:
            raise ValueError(
                "labels cannot be passed when prompts is a mapping of {domain: prompts}"
            )
        for domain, domain_prompts in prompts.items():
            if isinstance(domain_prompts, (str, bytes)) or not isinstance(
                domain_prompts, Iterable
            ):
                raise TypeError(
                    f"Prompts for domain {domain!r} must be a sequence of strings"
                )
            domain_label = str(domain)
            for item in domain_prompts:
                if not isinstance(item, str):
                    raise TypeError("Every prompt must be a string")
                flat_prompts.append(item)
                flat_labels.append(domain_label)
    else:
        if isinstance(prompts, (str, bytes)) or not isinstance(prompts, Iterable):
            raise TypeError(
                "prompts must be a sequence of strings or a mapping of {domain: prompts}"
            )
        flat_prompts = list(prompts)
        for item in flat_prompts:
            if not isinstance(item, str):
                raise TypeError("Every prompt must be a string")
        if labels is None:
            flat_labels = ["default"] * len(flat_prompts)
        else:
            if isinstance(labels, (str, bytes)) or not isinstance(labels, Iterable):
                raise TypeError("labels must be a sequence of strings")
            flat_labels = [str(lbl) for lbl in labels]
            if len(flat_labels) != len(flat_prompts):
                raise ValueError(
                    f"labels length ({len(flat_labels)}) must match prompts length ({len(flat_prompts)})"
                )

    if not flat_prompts:
        raise ValueError("prompts must contain at least one prompt")

    was_training = model.training
    traces: List[RoutingTrace] = []
    try:
        model.eval()
        with torch.no_grad():
            for prompt in flat_prompts:
                traces.append(
                    trace_routing(model, tokenizer, prompt, max_length=max_length)
                )
    finally:
        model.train(was_training)

    first = traces[0]
    return RoutingCorpus(
        traces=traces,
        labels=flat_labels,
        prompts=flat_prompts,
        experts=list(first.experts),
        method=first.method,
    )
