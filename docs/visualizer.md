# Routing visualizer

See **which experts every token is sent to**, layer by layer: whether the experts specialize
(e.g. one per language or script), and whether a router has collapsed onto one expert.

![The routing of a two-expert MoE of Nile 4B models: Latin-script (Arabizi) tokens go to one expert, Arabic-script tokens to the other](../examples/vis_example.png)

An example: a BTX MoE of the Nile 4B Arabic-script and Latin-script experts, built for this
illustration, with its routers trained briefly (250 steps) on Egyptian chat in both scripts.

## MixtureKit Studio (and legacy Streamlit app)

**MixtureKit Studio** is a universal 60fps React/TypeScript + FastAPI MoE routing
observatory that works on **MixtureKit merges** (Traditional, BTX, BTS), **exported native
checkpoints**, **any Hugging Face MoE** (Mixtral, Qwen2/3-MoE, OLMoE, DeepSeek-V2/V3,
Granite-MoE, Phi-MoE, DBRX, Switch, JetMoE, Llama-4 / Gemma-4 MoE across Transformers 4.x
and 5.x), and **custom PyTorch MoE models** via the pluggable `RoutingAdapter` registry:

```bash
pip install "mixturekit[vis]"                            # or "mixturekit[studio]" for Studio only
mixturekit studio models_merge/gemmax                    # launch Studio on a MixtureKit merge
mixturekit studio allenai/OLMoE-1B-7B-0924               # or ANY native Hugging Face MoE!
mixturekit studio my-org/my-moe --compare my-org/my-moe-cal --lock-model
mixturekit visualize models_merge/gemmax                 # auto-launches Studio if available, else Streamlit
mixturekit visualize models_merge/gemmax --backend streamlit   # force legacy Streamlit app on port 8501
```

It runs on CUDA, Apple silicon (MPS) or CPU (`--device` to choose) and includes:

| Capability | What it gives you |
| --- | --- |
| **Universal MoE Adapter Registry** | Auto-detects MixtureKit (`traditional`/`btx`/`bts`), native HF MoEs (both 4.x raw-logit routers and 5.x fused 3D tuple routers, `softmax_topk`, `sigmoid_topk`, `router_top_p`, and `e_score_correction_bias`), and generic PyTorch MoEs—or register your own via `register_routing_adapter()` |
| **3-Way Routing Inspector** | Switch seamlessly between **Token Ribbon** (color-coded text + 60fps layer scrubber), **Layer × Token Matrix** (HiDPI 60fps Canvas heatmap with Dominant Expert & Routing Entropy modes), and **Token Flow** (interactive SVG layer-to-layer trajectory river for any clicked token) |
| **64–256+ Expert Scalability** | Procedural perceptually distinct palette for arbitrary $E$, Top-$K$ + `"Other (N)"` stacked layer bars, Top-$K \times K$ co-activation submatrix, and searchable/sortable SteerMoE sliders with 1-click Boost/Mute actions (try the built-in **OLMoE-1B-7B 64-expert** preset!) |
| **Live Autoregressive Generation** | Trace prefill + token-by-token decode routing (`POST /api/trace-generation` or Python `trace_generation()`) with separate Prefill vs. Decode expert share comparison and animated Demo Mode playback |
| **Universal SteerMoE sliders** | Tune per-expert router logit biases (`-5.0` to `+5.0`) and disable experts (`-inf` masking) on MixtureKit *or* native HF MoE models via universal router hooks |
| **Offline Trace JSON Drop-In** | Drag and drop any `trace.to_studio_json()` or `mixturekit visualize --json` file straight into the browser Studio (works 100% client-side on GitHub Pages with zero backend) |
| **Before-vs-After diff & Corpus** | Compare two checkpoints side by side (flip rate, entropy/CV deltas, dead experts recovered), run multi-domain Corpus Specialization heatmaps, and export 1-click high-DPI PNG Social Cards, HTML, JSON, and CSV |

When `fastapi`, `uvicorn`, and the pre-built `MixtureKit/_studio_dist` bundle are present,
`mixturekit visualize MODEL` selects MixtureKit Studio automatically (`--backend auto`,
default port `7860`). If Studio dependencies or static assets are absent—or when you pass
`--backend streamlit`—it falls back seamlessly to the classic Streamlit visualizer
(`MixtureKit/visualizer_app.py`, default port `8501`).

Environment variables configure both Studio and Space deployments:

- `MIXTUREKIT_MODEL`: pre-loads a local path or Hugging Face Hub model ID.
- `MIXTUREKIT_COMPARE_MODEL`: optional second checkpoint for Before-vs-After comparison.
- `MIXTUREKIT_LOCK_MODEL`: when set to `1` / `true` (or `--lock-model`), locks the model
  selector so visitors cannot load arbitrary remote code (`trust_remote_code`).
- `MIXTUREKIT_DEMO_PROMPTS`: optional JSON array of `{"label": "...", "text": "..."}`
  objects rendered as one-click prompt chips.

## As a Hugging Face Space

Share **MixtureKit Studio** for your model with a public Docker Space:

1. Create a Space with the **Docker** SDK (CPU basic is enough for models up to a few
   billion parameters; set build arg `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124`
   for GPU Spaces).
2. Build from the repository with
   [`space/Dockerfile`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/space/Dockerfile)
   (a 2-stage `node:22-slim` + `python:3.12-slim` build that compiles `web/` into
   `MixtureKit/_studio_dist`, sets `MIXTUREKIT_LOCK_MODEL=1`, exposes port `7860`, health-checks
   `/api/health`, and launches `uvicorn MixtureKit.studio_api:create_app --factory`).
3. In the Space settings, add `MIXTUREKIT_MODEL` with the Hub ID of your merged model (plus
   optional `MIXTUREKIT_COMPARE_MODEL`, `MIXTUREKIT_DEMO_PROMPTS`, and the secret `HF_TOKEN`
   if the model is private).

The model is locked by default (`MIXTUREKIT_LOCK_MODEL=1`) because a merged model runs its
own modeling code (`trust_remote_code`): only expose models you trust. The legacy Streamlit
entry point (`space/app.py`) remains available if you prefer Streamlit.

## Before-vs-after routing diff (`--compare`)

Compare two checkpoints on the same prompt (for example, before vs. after `mixturekit calibrate`
or `mixturekit train`) directly from the command line:

```bash
mixturekit visualize models_merge/qwen3_lora_moe \
    --compare models_merge/qwen3_lora_moe_cal \
    --text "Write a Python binary search, then prove its O(log n) complexity." \
    --html routing_diff.html
```

This prints the token flip rate (share of tokens whose dominant expert changed), normalized
entropy and load-imbalance CV deltas, and any dead experts recovered, and writes a
self-contained side-by-side comparison HTML card (`routing_diff.html`) with KPI cards,
flipped-token outlines, and per-expert mean load comparison bars. You can also launch the
interactive app with `--compare MODEL_B` to inspect diffs interactively.

## Interactive HTML Routing Reports (`--prompts-file`)

Evaluate routing specialization across a full multi-domain prompt suite—not just one sentence
at a time—using `--prompts-file` with a domain-tagged YAML/JSON prompt file (such as
[`examples/corpus_prompts.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/corpus_prompts.yaml))
or a plain text file (one prompt per line):

```bash
mixturekit visualize models_merge/qwen3_lora_moe \
    --prompts-file examples/corpus_prompts.yaml \
    --html report.html --json report.json --csv report.csv
```

A domain-tagged YAML file maps each domain label to its evaluation prompts:

```yaml
chat:
  - "Summarize the main takeaways from a quarterly product review in three concise bullet points."
code:
  - "Write a Python async worker pool with bounded concurrency and graceful shutdown."
math:
  - "Prove by induction that the sum of the first n odd integers equals n squared."
multilingual:
  - "Bonjour ! Pouvez-vous résumer les avantages des modèles Mixture-of-Experts en français ?"
```

`mixturekit visualize --prompts-file` traces every prompt via `trace_corpus()`, prints
corpus-wide and per-domain expert shares (with domain purity, mean entropy, and dead-expert
checks), and generates a self-contained zero-dependency **interactive HTML Routing Gallery
Report** (`report.html`, via `RoutingCorpus.to_report_html()`) featuring:

- **Corpus KPI overview**: total prompts, total tokens, mean normalized entropy, **domain
  purity** (0 = uniform, 1 = pure single-expert specialization), and dead-expert count across
  the full suite.
- **Domain × Expert specialization heatmap**: shows mean routing weight across all tokens and
  layers per domain (`chat`, `code`, `math`, `multilingual`) with each domain's primary expert
  outlined.
- **Interactive prompt gallery**: filter by domain pill and click any prompt tab to inspect
  its color-coded per-token expert trace with hover tooltips—no running server required.

## Inference-time expert steering (**SteerMoE**, ICLR 2026)

MixtureKit supports **SteerMoE** behavioral expert discovery and zero-weight-change
inference-time steering across the CLI, Python API, and Streamlit visualizer app:

- **Discover behaviorally selective experts from the CLI**: pass contrasting positive
  (`--pos`) and negative/baseline (`--neg`) prompt files to `mixturekit steer`:

  ```bash
  mixturekit steer models_merge/qwen3_della_cal \
      --pos pos_prompts.txt --neg neg_prompts.txt --top-n 5
  ```

  This ranks every `(layer, expert)` pair by differential routing activation between the
  positive and negative prompt sets and prints a suggested steering vector.

- **Steer live in MixtureKit Studio (or the Streamlit fallback)**: open
  `mixturekit studio MODEL` (or `mixturekit visualize MODEL`) and use the **SteerMoE**
  panel to adjust per-expert router logit bias sliders (`-5.0` to `+5.0`) or disable experts
  (retaining at least 1 active expert). Because MixtureKit attaches a steering hook on each
  router gate, the live token-routing highlights, entropy metrics, and layer charts reflect
  your active steering state immediately.

- **Steer in Python (`MixtureKit.steer`)**:

  ```python
  from MixtureKit.routing import load_model, trace_routing
  from MixtureKit.steer import (
      discover_behavioral_experts,
      expert_steering,
      steered_generate,
  )

  model, tokenizer = load_model("models_merge/qwen3_della_cal")

  # 1. Discover experts differentially activated by a target behavior
  report = discover_behavioral_experts(
      model,
      tokenizer,
      positive_prompts=["Write clean, well-typed Python code for a binary search."],
      negative_prompts=["Summarize the plot of a classic French novel."],
      top_n=5,
  )
  suggested = report["suggested_steering"]

  # 2. Apply temporary inference-time logit biases (global or per-layer) or disable experts
  with expert_steering(model, steering=suggested, disabled_experts=[0]):
      steered_trace = trace_routing(model, tokenizer, "Implement quicksort in Python.")

  # 3. Run baseline vs. steered generation and inspect the routing diff in one call
  result = steered_generate(
      model,
      tokenizer,
      "Implement quicksort in Python.",
      steering={1: 2.5},
      max_new_tokens=64,
  )
  print(result["baseline_text"])
  print(result["steered_text"])
  print(result["routing_diff"])
  ```

## HTML, JSON and CSV exports

```bash
mixturekit visualize models_merge/gemmax --text "Bonjour ! صباح الخير" \
    --html routing.html --json routing.json --csv routing.csv
```

prints the share of the tokens of every expert along with routing entropy, load imbalance CV,
and any dead-expert warnings, and writes a self-contained HTML page plus structured JSON/CSV
exports for downstream analysis.

## In Python or a notebook

```python
from MixtureKit.routing import load_model, trace_corpus, trace_routing

model, tokenizer = load_model("models_merge/gemmax")
trace = trace_routing(model, tokenizer, "Bonjour ! صباح الخير")
trace                      # displayed inline in Jupyter and Colab
trace.dominant_experts()   # the main expert of every token
trace.expert_share()       # the share of the tokens of every expert
trace.layer_load()         # (layers, experts) mean weights
trace.layer_entropy()      # per-layer normalized Shannon entropy in [0, 1]
trace.mean_entropy()       # mean normalized entropy across layers
trace.token_entropy()      # (tokens,) per-token normalized entropy
trace.summary()            # structured dict: shares, loads, entropy, load_imbalance_cv, dead_experts, coactivation_matrix
trace.coactivation_matrix()  # (experts, experts) fraction of (layer, token) positions co-selected
trace.to_json()            # JSON with summary, per-token weights and per-layer loads
trace.to_csv()             # RFC-4180 CSV of per-token weights and token entropy
trace.layers               # layer -> (tokens, experts) weights

# Multi-prompt corpus routing analysis & interactive HTML Routing Report
corpus = trace_corpus(
    model,
    tokenizer,
    {
        "chat": ["Summarize this meeting in three bullet points."],
        "code": ["Write a Python async worker pool with bounded concurrency."],
        "math": ["Prove by induction that the sum of the first n odd integers is n^2."],
        "multilingual": ["Bonjour ! صباح الخير"],
    },
)
corpus.specialization_matrix()  # domain -> {expert_name: mean routing share}
corpus.domain_purity()          # normalized [0, 1] domain-to-expert separation score
corpus.summary()                # corpus KPIs, specialization_matrix, coactivation_matrix, per_prompt
report_html = corpus.to_report_html(title="Routing Report · gemmax")
report_json = corpus.to_json()
report_csv = corpus.to_csv()

# Before-vs-After comparison against a second checkpoint (e.g. calibrated or trained)
model_b, tok_b = load_model("models_merge/gemmax-cal")
trace_after = trace_routing(model_b, tok_b, "Bonjour ! صباح الخير")
diff = trace.compare(trace_after)             # flip_rate, entropy_delta, load_imbalance_cv_delta, recovered_experts
html_card = trace.compare_html(               # self-contained side-by-side HTML diff card
    trace_after,
    title_before="Before calibration",
    title_after="After calibration",
)
```

```{tip}
To monitor routing entropy, load imbalance CV, per-expert load, and dead-expert warnings live
during `Trainer` or TRL `SFTTrainer` runs, attach `MixtureKit.training.RouterHealthCallback`
(see {doc}`api`).
```

## What is shown for each method

- **BTX**: every routed projection has its own router (e.g. `layer 3 · mlp.up_proj`).
- **Traditional**: one router per layer (`layer 3 · mlp`).
- **BTS**: there is no router; the weights are the share of every stream (the hub and the
  experts) in the hub at the stitch layers that merge the experts into the hub: the size of each stream's gated contribution
  relative to the others.

Routers are created when a model is built and trained afterwards: an untrained model shows
random routing, different at every load.
