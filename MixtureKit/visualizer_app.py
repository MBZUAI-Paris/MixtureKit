"""
The routing visualizer, a Streamlit app.

    mixturekit visualize MODEL
    streamlit run MixtureKit/visualizer_app.py -- MODEL [--device cpu]
"""

import argparse
import gc
import json
import os
import sys

import streamlit as st
import torch

from MixtureKit.cli import DEFAULT_TEXT
from MixtureKit.routing import (
    PALETTE,
    available_devices,
    default_device,
    expert_names,
    load_model,
    trace_corpus,
    trace_routing,
)
from MixtureKit.steer import expert_steering

DEFAULT_BATCH_CORPUS = (
    "code: def fibonacci(n: int) -> int: return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)\n"
    "code: SELECT user_id, COUNT(*) FROM events GROUP BY user_id ORDER BY 2 DESC;\n"
    "math: Compute the derivative of f(x) = 3x^3 - 5x + 7 and evaluate at x = 2.\n"
    "math: If 2x + 5 = 17, solve for x step by step.\n"
    "chat: Bonjour, how are you doing today? Tell me a short story about Paris.\n"
    "chat: What are three tips for writing clear, maintainable documentation?"
)

DEFAULT_DEMO_PROMPTS = [
    {
        "label": "Multilingual",
        "text": DEFAULT_TEXT,
    },
    {
        "label": "Code + Math",
        "text": (
            "Write a Python function to compute the integral of x^2 from 0 to n:\n"
            "def integrate_square(n: float) -> float:\n"
            "    return (n ** 3) / 3.0"
        ),
    },
    {
        "label": "Reasoning",
        "text": (
            "A train leaves Paris at 09:00 traveling at 120 km/h. Another leaves Lyon "
            "460 km away at 10:00 at 140 km/h. At what time do they meet? Let's solve step by step."
        ),
    },
]


def _demo_prompts():
    raw = os.environ.get("MIXTUREKIT_DEMO_PROMPTS", "").strip()
    if not raw:
        return DEFAULT_DEMO_PROMPTS
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return DEFAULT_DEMO_PROMPTS
    if not isinstance(parsed, list):
        return DEFAULT_DEMO_PROMPTS
    valid = [
        {"label": item["label"].strip(), "text": item["text"]}
        for item in parsed
        if isinstance(item, dict)
        and isinstance(item.get("label"), str)
        and item["label"].strip()
        and isinstance(item.get("text"), str)
        and item["text"].strip()
    ]
    return valid or DEFAULT_DEMO_PROMPTS


def _set_prompt(prompt_text):
    st.session_state["routing_text"] = prompt_text


def _streamlit_version():
    parts = []
    for part in st.__version__.split(".")[:2]:
        digits = "".join(ch for ch in part if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def _arguments():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("model", nargs="?", default="")
    parser.add_argument("--device", default=None)
    parser.add_argument("--compare", default="")
    args, _ = parser.parse_known_args(sys.argv[1:])
    # The environment wins and fixes the model, e.g. in a Hugging Face Space:
    # MIXTUREKIT_MODEL=org/model (a merged model runs its own modeling code, so visitors of a
    # public app must not choose it)
    args.fixed = bool(os.environ.get("MIXTUREKIT_MODEL"))
    args.model = os.environ.get("MIXTUREKIT_MODEL") or args.model
    env_compare = os.environ.get("MIXTUREKIT_COMPARE_MODEL", "").strip()
    args.compare_model = env_compare if args.fixed else (env_compare or args.compare.strip())
    args.compare_disabled = args.fixed and not bool(env_compare)
    return args


@st.cache_resource(max_entries=2, show_spinner="Loading the model...")
def _load(model_id, device):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return load_model(model_id, device=device)


def _render_layer_load_chart(load_df, experts, order):
    colours = [PALETTE[i % len(PALETTE)] for i in range(len(experts))]
    try:
        import altair as alt

        long_df = load_df.reset_index(names="layer").melt(
            id_vars="layer", var_name="expert", value_name="load"
        )
        expert_rank = {name: i for i, name in enumerate(experts)}
        long_df["expert_order"] = long_df["expert"].map(expert_rank)
        chart = (
            alt.Chart(long_df)
            .mark_bar()
            .encode(
                y=alt.Y("layer:N", sort=order, title=None),
                x=alt.X("load:Q", stack="normalize", title="Mean expert load"),
                color=alt.Color(
                    "expert:N",
                    scale=alt.Scale(domain=list(experts), range=colours),
                    legend=alt.Legend(title="Expert", orient="bottom"),
                ),
                order=alt.Order("expert_order:Q"),
                tooltip=[
                    alt.Tooltip("layer:N", title="Layer"),
                    alt.Tooltip("expert:N", title="Expert"),
                    alt.Tooltip("load:Q", title="Mean weight", format=".1%"),
                ],
            )
        )
        if _streamlit_version() >= (1, 50):
            st.altair_chart(chart, width="stretch")
        else:
            st.altair_chart(chart, use_container_width=True)
    except ImportError:
        # Fallback when Altair is unavailable: match Vega-Lite's alphabetical colour domain
        sorted_colours = [
            PALETTE[i % len(PALETTE)]
            for i in sorted(range(len(experts)), key=experts.__getitem__)
        ]
        st.bar_chart(load_df, horizontal=True, stack=True, color=sorted_colours)


def _render_coactivation_matrix(trace, pd):
    with st.expander("Expert co-activation matrix"):
        if not trace.experts:
            st.info("No experts traced.")
            return
        st.caption(
            "Percentage of (layer, token) positions where both experts are active "
            "simultaneously (diagonal = expert activation rate)."
        )
        coact = trace.coactivation_matrix()
        coact_pct = pd.DataFrame(
            [[round(val * 100, 1) for val in row] for row in coact],
            index=trace.experts,
            columns=trace.experts,
        )
        try:
            import altair as alt

            rows = [
                {
                    "expert_a": trace.experts[i],
                    "expert_b": trace.experts[j],
                    "rate": coact[i][j],
                    "label": f"{coact[i][j]:.0%}",
                }
                for i in range(len(trace.experts))
                for j in range(len(trace.experts))
            ]
            long_df = pd.DataFrame(rows)
            order = list(trace.experts)
            base = alt.Chart(long_df).encode(
                x=alt.X("expert_b:N", sort=order, title=None),
                y=alt.Y("expert_a:N", sort=order, title=None),
            )
            heatmap = base.mark_rect().encode(
                color=alt.Color(
                    "rate:Q",
                    scale=alt.Scale(scheme="blues", domain=[0, 1]),
                    legend=alt.Legend(title="Co-activation", format=".0%"),
                ),
                tooltip=[
                    alt.Tooltip("expert_a:N", title="Expert A"),
                    alt.Tooltip("expert_b:N", title="Expert B"),
                    alt.Tooltip("rate:Q", title="Co-activation", format=".1%"),
                ],
            )
            labels = base.mark_text(fontSize=12).encode(
                text="label:N",
                color=alt.condition(
                    alt.datum.rate > 0.55, alt.value("white"), alt.value("#1f2328")
                ),
            )
            chart = (heatmap + labels).properties(
                height=max(180, 48 * len(trace.experts))
            )
            if _streamlit_version() >= (1, 50):
                st.altair_chart(chart, width="stretch")
            else:
                st.altair_chart(chart, use_container_width=True)
        except ImportError:
            pass
        if _streamlit_version() >= (1, 49):
            st.dataframe(coact_pct, width="stretch")
        else:
            st.dataframe(coact_pct, use_container_width=True)


def _parse_batch_prompts(raw_text, *, max_prompts=None, max_chars=None):
    """Parses newline-separated `domain: prompt` lines into (prompts, labels)."""
    prompts = []
    labels = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if ":" in line:
            domain_part, prompt_part = line.split(":", 1)
            domain = domain_part.strip()
            prompt = prompt_part.strip()
            if not domain:
                domain = "general"
            if not prompt:
                continue
        else:
            domain = "general"
            prompt = line
        if max_chars is not None:
            prompt = prompt[:max_chars]
        prompts.append(prompt)
        labels.append(domain)
        if max_prompts is not None and len(prompts) >= max_prompts:
            break
    return prompts, labels


def _render_batch_specialization(model, tokenizer, model_id, device, pd, stretch_kwargs, *, fixed=False):
    with st.expander("Batch / Domain Specialization"):
        st.caption(
            "Enter one `domain: prompt` per line to measure Domain × Expert specialization, "
            "Domain Purity, and export a standalone interactive HTML Routing Gallery."
        )
        if "batch_corpus_text" not in st.session_state:
            st.session_state["batch_corpus_text"] = DEFAULT_BATCH_CORPUS

        raw_limit = 4000 if fixed else None
        raw_batch = st.text_area(
            "Batch prompts (one `domain: prompt` per line)",
            key="batch_corpus_text",
            height=150,
            max_chars=raw_limit,
        )
        if raw_limit is not None:
            raw_batch = raw_batch[:raw_limit]

        run_clicked = st.button(
            "Run Batch Analysis",
            key="run_batch_corpus",
            **stretch_kwargs,
        )

        cache_key = (model_id, device)
        if run_clicked:
            batch_prompts, batch_labels = _parse_batch_prompts(
                raw_batch,
                max_prompts=24 if fixed else None,
                max_chars=500 if fixed else None,
            )
            if not batch_prompts:
                st.warning("Enter at least one non-empty `domain: prompt` line.")
            else:
                try:
                    with st.spinner(f"Tracing {len(batch_prompts)} prompts..."):
                        corpus = trace_corpus(
                            model,
                            tokenizer,
                            batch_prompts,
                            labels=batch_labels,
                        )
                    st.session_state["batch_corpus_result"] = {
                        "key": cache_key,
                        "corpus": corpus,
                    }
                except Exception as error:
                    st.error(f"Cannot trace batch corpus: {error}")

        cached = st.session_state.get("batch_corpus_result")
        if not cached or cached.get("key") != cache_key:
            return

        corpus = cached["corpus"]
        data = corpus.summary()
        spec = data["specialization_matrix"]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Prompts", str(data["num_prompts"]))
        k2.metric("Total tokens", str(data["total_tokens"]))
        k3.metric(
            "Domain purity",
            f"{data['domain_purity']:.3f}",
            help="Normalized specialization in [0, 1] (0 = uniform, 1 = pure single-expert per domain).",
        )
        k4.metric(
            "Mean entropy",
            f"{data['mean_entropy']:.3f}",
            help="Mean normalized Shannon entropy across traced prompts.",
        )
        k5.metric(
            "Dead experts",
            str(len(data["dead_experts"])),
            help="Experts receiving <1% average routing share across the corpus.",
        )

        if data["dead_experts"]:
            st.warning(
                f"Dead experts (<1% corpus load): {', '.join(data['dead_experts'])}"
            )

        if spec and corpus.experts:
            domains = list(spec.keys())
            spec_pct = pd.DataFrame(
                [
                    [round(spec[dom].get(exp, 0.0) * 100.0, 1) for exp in corpus.experts]
                    for dom in domains
                ],
                index=domains,
                columns=corpus.experts,
            )
            try:
                import altair as alt

                rows = [
                    {
                        "domain": dom,
                        "expert": exp,
                        "share": float(spec[dom].get(exp, 0.0)),
                        "label": f"{spec[dom].get(exp, 0.0):.0%}",
                    }
                    for dom in domains
                    for exp in corpus.experts
                ]
                long_df = pd.DataFrame(rows)
                base = alt.Chart(long_df).encode(
                    x=alt.X("expert:N", sort=list(corpus.experts), title=None),
                    y=alt.Y("domain:N", sort=domains, title=None),
                )
                heatmap = base.mark_rect().encode(
                    color=alt.Color(
                        "share:Q",
                        scale=alt.Scale(scheme="blues", domain=[0, 1]),
                        legend=alt.Legend(title="Mean share", format=".0%"),
                    ),
                    tooltip=[
                        alt.Tooltip("domain:N", title="Domain"),
                        alt.Tooltip("expert:N", title="Expert"),
                        alt.Tooltip("share:Q", title="Mean share", format=".1%"),
                    ],
                )
                labels_layer = base.mark_text(fontSize=12).encode(
                    text="label:N",
                    color=alt.condition(
                        alt.datum.share > 0.55, alt.value("white"), alt.value("#1f2328")
                    ),
                )
                chart = (heatmap + labels_layer).properties(
                    height=max(160, 44 * len(domains))
                )
                if _streamlit_version() >= (1, 50):
                    st.altair_chart(chart, width="stretch")
                else:
                    st.altair_chart(chart, use_container_width=True)
            except ImportError:
                pass

            st.caption("Domain × Expert mean routing share (%)")
            if _streamlit_version() >= (1, 49):
                st.dataframe(spec_pct, width="stretch")
            else:
                st.dataframe(spec_pct, use_container_width=True)

        report_html = corpus.to_report_html(
            title=f"MixtureKit Corpus Routing Report · {model_id}"
        )
        dl_rep, dl_cjson, dl_ccsv, _ = st.columns([2, 1, 1, 2])
        dl_rep.download_button(
            "Download Corpus Report HTML",
            data=report_html,
            file_name="corpus_routing_report.html",
            mime="text/html",
            **stretch_kwargs,
        )
        dl_cjson.download_button(
            "Download Corpus JSON",
            data=corpus.to_json(),
            file_name="corpus_routing.json",
            mime="application/json",
            **stretch_kwargs,
        )
        dl_ccsv.download_button(
            "Download Corpus CSV",
            data=corpus.to_csv(),
            file_name="corpus_routing.csv",
            mime="text/csv",
            **stretch_kwargs,
        )


def _render_comparison(trace, model_id, compare_id, device, text, stretch_kwargs):
    st.divider()
    st.subheader("Before vs. After comparison")
    try:
        compare_model, compare_tokenizer = _load(compare_id, device)
    except Exception as error:
        st.error(f"Cannot load comparison model {compare_id} on {device}: {error}")
        return
    try:
        compare_trace = trace_routing(compare_model, compare_tokenizer, text)
    except Exception as error:
        st.error(f"Cannot trace comparison model: {error}")
        return
    try:
        diff = trace.compare(compare_trace)
    except ValueError as error:
        st.warning(f"Cannot compare routing on this prompt: {error}")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Token flip rate",
        f"{diff['flip_rate']:.1%}",
        delta=f"{diff['flipped_tokens']}/{diff['num_tokens']} tokens",
        delta_color="off",
        help="Share of tokens whose dominant expert changed between models.",
    )
    c2.metric(
        "Mean entropy",
        f"{diff['entropy_after']:.2f}",
        delta=f"{diff['entropy_delta']:+.2f}",
        help="Normalized Shannon entropy change (higher is more balanced).",
    )
    c3.metric(
        "Load imbalance (CV)",
        f"{diff['load_imbalance_cv_after']:.2f}",
        delta=f"{diff['load_imbalance_cv_delta']:+.2f}",
        delta_color="inverse",
        help="Change in coefficient of variation of expert load (lower is more balanced).",
    )
    c4.metric(
        "Dead experts recovered",
        str(len(diff["recovered_experts"])),
        delta=f"dead: {len(diff['dead_experts_before'])} → {len(diff['dead_experts_after'])}",
        delta_color="off",
        help="Experts dead (<1% load) in the first model that became active in the second.",
    )

    compare_card = trace.compare_html(
        compare_trace,
        title_before=f"Before · {model_id}",
        title_after=f"After · {compare_id}",
        title="Before vs. After routing comparison",
    )
    st.html(compare_card)

    compare_document = (
        "<!doctype html><meta charset='utf-8'><title>Routing comparison</title>"
        + compare_card
    )
    dl_cmp, _ = st.columns([1, 4])
    dl_cmp.download_button(
        "Download Comparison HTML",
        data=compare_document,
        file_name="routing_comparison.html",
        mime="text/html",
        **stretch_kwargs,
    )


def _render_steering_controls(model):
    """
    Renders live SteerMoE test-time expert steering sliders and disable multiselect.
    Returns `(steering_bias, disabled_indices)` when steering is active, else `(None, None)`.
    """
    moe_method = getattr(getattr(model, "config", None), "moe_method", None)
    if not hasattr(model, "set_expert_steering") or moe_method == "bts":
        return None, None
    names = expert_names(model.config)
    if not names:
        return None, None

    steering_bias = {}
    disabled_indices = []
    with st.expander("Test-time expert steering (SteerMoE)"):
        st.caption(
            "Adjust per-expert router logit biases or mask experts out at test time "
            "without modifying weights. Token routing colors and layer charts update live."
        )
        n_cols = min(4, len(names))
        cols = st.columns(n_cols)
        for idx, name in enumerate(names):
            val = cols[idx % n_cols].slider(
                name,
                min_value=-5.0,
                max_value=5.0,
                value=0.0,
                step=0.25,
                key=f"steer_bias_{idx}",
            )
            if val != 0.0:
                steering_bias[idx] = float(val)

        if "steer_disabled_experts" in st.session_state:
            valid_prev = [n for n in st.session_state["steer_disabled_experts"] if n in names]
            if len(valid_prev) != len(st.session_state["steer_disabled_experts"]):
                st.session_state["steer_disabled_experts"] = valid_prev

        disabled_names = st.multiselect(
            "Disable experts",
            options=names,
            default=[],
            key="steer_disabled_experts",
            help="Mask selected experts out of routing (-inf logits). At least 1 expert must remain active.",
        )
        if len(disabled_names) >= len(names):
            st.warning(
                "At least 1 expert must remain active; disable selection is ignored until one expert is left enabled."
            )
        elif disabled_names:
            name_to_idx = {name: idx for idx, name in enumerate(names)}
            disabled_indices = [name_to_idx[n] for n in disabled_names if n in name_to_idx]

        if steering_bias or disabled_indices:
            parts = []
            if steering_bias:
                parts.append(
                    "biases: "
                    + ", ".join(f"{names[i]} ({v:+.2f})" for i, v in steering_bias.items())
                )
            if disabled_indices:
                parts.append(
                    "disabled: " + ", ".join(names[i] for i in disabled_indices)
                )
            st.caption("Active steering — " + " · ".join(parts))

    return (steering_bias or None), (disabled_indices or None)


def main():
    st.set_page_config(page_title="MixtureKit routing", layout="wide")
    args = _arguments()

    with st.sidebar:
        st.header("Model")
        model_id = st.text_input(
            "Merged model (directory or Hub id)", value=args.model, disabled=args.fixed
        )
        compare_model_id = st.text_input(
            "Compare with second model (Before vs. After)",
            value=args.compare_model,
            disabled=args.compare_disabled,
            help="Optional second merged model (e.g., calibrated or trained) to compare routing.",
        )
        devices = available_devices()
        default_dev = args.device or default_device()
        if default_dev not in devices:
            devices.insert(0, default_dev)
        device = st.selectbox(
            "Device",
            devices,
            index=devices.index(default_dev),
            disabled=args.fixed,
        )

    # Enforce server-side locks when MIXTUREKIT_MODEL fixes the Space configuration
    if args.fixed:
        model_id = args.model
        device = default_dev
        if not args.compare_model:
            compare_model_id = ""
        elif compare_model_id.strip():
            compare_model_id = args.compare_model

    st.title("Which expert does every token use?")
    if not model_id:
        st.info("Enter a model merged with MixtureKit in the sidebar.")
        return
    try:
        model, tokenizer = _load(model_id, device)
    except Exception as error:  # shown in the app instead of a stack trace
        st.error(f"Cannot load {model_id} on {device}: {error}")
        return

    # A link can carry the text: ?text=...
    initial = st.query_params.get("text") or DEFAULT_TEXT
    limit = 2000 if args.fixed else None
    if "routing_text" not in st.session_state:
        st.session_state["routing_text"] = initial[:limit] if limit else initial

    stretch_kwargs = {"width": "stretch"} if _streamlit_version() >= (1, 50) else {"use_container_width": True}

    demo_prompts = _demo_prompts()
    if demo_prompts:
        chip_cols = st.columns(len(demo_prompts))
        for idx, (col, chip) in enumerate(zip(chip_cols, demo_prompts)):
            chip_text = chip["text"][:limit] if limit else chip["text"]
            col.button(
                chip["label"],
                key=f"demo_prompt_{idx}",
                on_click=_set_prompt,
                args=(chip_text,),
                **stretch_kwargs,
            )

    text = st.text_area("Text", key="routing_text", height=120, max_chars=limit)
    if limit is not None:
        text = text[:limit]
    if not text.strip():
        st.warning("Type some text to route.")
        return

    steering_bias, disabled_indices = _render_steering_controls(model)
    try:
        if steering_bias or disabled_indices:
            with expert_steering(
                model,
                steering=steering_bias,
                disabled_experts=disabled_indices,
            ):
                trace = trace_routing(model, tokenizer, text)
        else:
            trace = trace_routing(model, tokenizer, text)
    except Exception as error:
        st.error(f"Cannot trace routing: {error}")
        return
    layer_names = list(trace.layers)

    with st.sidebar:
        st.header("Layers")
        chosen = st.multiselect(
            "Average over (all by default)", layer_names, default=[],
            help="Pick layers to see their routing alone.",
        )
    layers = chosen or None

    html_card = trace.to_html(layers=layers, title="Main expert of every token")
    st.html(html_card)

    html_document = (
        "<!doctype html><meta charset='utf-8'><title>Token routing</title>"
        + trace.to_html(layers=layers, title=f"Token routing · {model_id}")
    )
    dl_html, dl_json, _ = st.columns([1, 1, 4])
    dl_html.download_button(
        "Download HTML",
        data=html_document,
        file_name="routing.html",
        mime="text/html",
        **stretch_kwargs,
    )
    dl_json.download_button(
        "Download JSON",
        data=trace.to_json(),
        file_name="routing.json",
        mime="application/json",
        **stretch_kwargs,
    )

    import pandas as pd

    weights = trace.mean_weights(layers)
    table = pd.DataFrame(
        (weights * 100).round(decimals=1).tolist(), columns=trace.experts,
        index=[f"{i}: {t!r}" for i, t in enumerate(trace.tokens)],
    )
    left, right = st.columns(2)
    with left:
        st.subheader("Expert weights per token (%)")
        if _streamlit_version() >= (1, 49):
            st.dataframe(table, width="stretch")
        else:
            st.dataframe(table, use_container_width=True)
    with right:
        st.subheader("Load of every expert per layer")
        health = trace.summary()
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Mean entropy",
            f"{health['mean_entropy']:.2f}",
            help="Normalized Shannon entropy across layers (0 = collapsed, 1 = uniform).",
        )
        m2.metric(
            "Load imbalance (CV)",
            f"{health['load_imbalance_cv']:.2f}",
            help="Coefficient of variation of expert loads (lower is more balanced).",
        )
        m3.metric(
            "Dead experts",
            str(len(health["dead_experts"])),
            help="Experts receiving <1% average load across layers.",
        )
        if health["dead_experts"]:
            st.warning(
                f"Dead experts (<1% average load): {', '.join(health['dead_experts'])}"
            )
        # Numbered labels, padded: preserves layer order on the axis
        width = len(str(max(len(layer_names) - 1, 0)))
        order = [f"{i:0{width}d} · {name}" for i, name in enumerate(layer_names)]
        load = pd.DataFrame(trace.layer_load().tolist(), columns=trace.experts, index=order)
        _render_layer_load_chart(load, trace.experts, order)
        st.caption(
            "Mean weight of each expert over the tokens. A layer where one expert takes "
            "everything has collapsed routing."
        )

    _render_coactivation_matrix(trace, pd)
    _render_batch_specialization(
        model,
        tokenizer,
        model_id,
        device,
        pd,
        stretch_kwargs,
        fixed=args.fixed,
    )

    compare_id = compare_model_id.strip()
    if compare_id:
        _render_comparison(trace, model_id, compare_id, device, text, stretch_kwargs)


if __name__ == "__main__":
    main()
