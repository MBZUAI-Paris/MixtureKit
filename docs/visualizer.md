# Routing visualizer

See **which experts every token is sent to**, layer by layer: whether the experts specialize
(e.g. one per language or script), and whether a router has collapsed onto one expert.

![The routing of a two-expert MoE of Nile 4B models: Latin-script (Arabizi) tokens go to one expert, Arabic-script tokens to the other](../examples/vis_example.png)

An example: a BTX MoE of the Nile 4B Arabic-script and Latin-script experts, built for this
illustration, with its routers trained briefly (250 steps) on Egyptian chat in both scripts.

## The app

```bash
pip install "mixturekit[vis]"
mixturekit visualize models_merge/gemmax                 # a local merged model
mixturekit visualize my-org/my-moe                       # or the Hub id of a model built with MixtureKit
```

It runs on CUDA, Apple silicon (MPS) or CPU (`--device` to choose) and shows:

| Section | What it tells you |
| --- | --- |
| Main expert of every token | Each token coloured by its main expert, averaged over the layers; hover a token for its weights |
| Expert weights per token | The weight of every expert for every token, in % |
| Load of every expert per layer | The mean weight of each expert in each layer alongside routing health metrics: **mean normalized entropy** (0 = collapsed, 1 = balanced), **load imbalance CV**, and a **dead-expert warning** banner when any expert falls below 1% load |
| Expert co-activation matrix | Symmetric heatmap and table showing the percentage of `(layer, token)` positions where each pair of experts is active simultaneously (diagonal = expert activation rate) |
| Before vs. After comparison | Optional side-by-side comparison against a second checkpoint (via `--compare MODEL_B` or the sidebar input) showing **token flip rate**, **entropy** & **CV deltas**, **dead experts recovered**, side-by-side highlighted tokens, and a downloadable comparison HTML |
| Live SteerMoE steering sliders | Expandable **Test-time expert steering (SteerMoE)** panel with per-expert router logit bias sliders (`-5.0` to `+5.0`, step `0.25`) and a **Disable experts** multiselect (`-inf` masking, keeping at least 1 expert active): token routing colors and layer charts update live without modifying checkpoint weights |

Pick layers in the sidebar to see their routing alone. The `MIXTUREKIT_MODEL` environment
variable, when set, chooses the model and locks it: visitors cannot load another one (set
`MIXTUREKIT_COMPARE_MODEL` alongside it to lock a Before-vs-After comparison pair in a Space).

## As a Hugging Face Space

Share the visualizer of your model with a public demo:

1. Create a Space with the **Docker** SDK (CPU basic is enough for models up to a few
   billion parameters).
2. Upload the files of
   [`space/`](https://github.com/MBZUAI-Paris/MixtureKit/tree/main/space) to it.
3. In the Space settings, add the variable `MIXTUREKIT_MODEL` with the Hub id of your merged
   model (and the secret `HF_TOKEN` if the model is private).

The model is fixed by the variable because a merged model runs its own modeling code
(`trust_remote_code`): only show models you trust.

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

- **Steer live in the Streamlit visualizer**: open `mixturekit visualize MODEL` and expand
  **Test-time expert steering (SteerMoE)** to adjust per-expert router logit bias sliders
  (`-5.0` to `+5.0`) or mask experts out via **Disable experts** (retaining at least 1
  active expert). Because MixtureKit attaches a steering hook on each router gate, the
  live token-routing highlights, entropy metrics, and layer charts reflect your active
  steering state immediately.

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
