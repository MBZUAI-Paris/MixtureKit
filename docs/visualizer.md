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

Pick layers in the sidebar to see their routing alone. The `MIXTUREKIT_MODEL` environment
variable, when set, chooses the model and locks it: visitors cannot load another one.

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
from MixtureKit.routing import load_model, trace_routing

model, tokenizer = load_model("models_merge/gemmax")
trace = trace_routing(model, tokenizer, "Bonjour ! صباح الخير")
trace                      # displayed inline in Jupyter and Colab
trace.dominant_experts()   # the main expert of every token
trace.expert_share()       # the share of the tokens of every expert
trace.layer_load()         # (layers, experts) mean weights
trace.layer_entropy()      # per-layer normalized Shannon entropy in [0, 1]
trace.mean_entropy()       # mean normalized entropy across layers
trace.token_entropy()      # (tokens,) per-token normalized entropy
trace.summary()            # structured dict: shares, loads, entropy, load_imbalance_cv, dead_experts
trace.to_json()            # JSON with summary, per-token weights and per-layer loads
trace.to_csv()             # RFC-4180 CSV of per-token weights and token entropy
trace.layers               # layer -> (tokens, experts) weights
```

## What is shown for each method

- **BTX**: every routed projection has its own router (e.g. `layer 3 · mlp.up_proj`).
- **Traditional**: one router per layer (`layer 3 · mlp`).
- **BTS**: there is no router; the weights are the share of every stream (the hub and the
  experts) in the hub at the stitch layers that merge the experts into the hub: the size of each stream's gated contribution
  relative to the others.

Routers are created when a model is built and trained afterwards: an untrained model shows
random routing, different at every load.
