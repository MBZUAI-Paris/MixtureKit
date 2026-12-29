---
title: MixtureKit Studio
emoji: 🔀
colorFrom: indigo
colorTo: pink
sdk: docker
app_port: 7860
license: bsd-3-clause
short_description: Interactive React + FastAPI routing workbench for MixtureKit MoE models
tags:
  - mixturekit
  - mixture-of-experts
  - moe
  - visualization
  - studio
---

# MixtureKit Studio

Type any prompt—or click one of the demo chips—to inspect token-by-token expert routing in a
Mixture-of-Experts model built with [MixtureKit](https://github.com/MBZUAI-Paris/MixtureKit)
at 60fps in a modern React/TypeScript + FastAPI workbench:

- **Instant layer scrubbing**: glide smoothly across all layers (or aggregated mean routing)
  with live token coloring, hover probability breakdowns, and routing health KPIs (normalized
  entropy, load imbalance CV, dead-expert warnings).
- **Live SteerMoE sliders**: adjust per-expert router logit biases or disable experts at
  inference time without touching checkpoint weights.
- **Before-vs-After diff**: compare two checkpoints side by side with token flip rates,
  entropy/CV deltas, and recovered dead experts.
- **Domain Specialization heatmap**: evaluate multi-domain prompt corpora and inspect
  Domain × Expert specialization matrices and domain purity.
- **1-click PNG Social Card export** plus downloadable HTML, JSON, and CSV routing artifacts.

## Deploy your own Space

1. Duplicate this Space (or build the repository with `space/Dockerfile` in a Docker Hugging
   Face Space; the 2-stage Dockerfile builds `web/` into `MixtureKit/_studio_dist` and serves
   the FastAPI backend on port `7860`).
2. In **Settings → Variables and secrets**, configure:
   - **`MIXTUREKIT_MODEL`** *(required for locked public Spaces)*: Hugging Face repo ID (or
     local path) of your merged MoE model (e.g. `MBZUAI-Paris/Nile-Chat-MoE` or
     `your-org/qwen3-code-math-moe`).
   - **`MIXTUREKIT_COMPARE_MODEL`** *(optional)*: Second Hugging Face repo ID (or local path)
     pre-loaded for side-by-side Before-vs-After routing diff analysis.
   - **`MIXTUREKIT_LOCK_MODEL`** *(default `1` in Docker)*: Locks the model selector so public
     visitors cannot load arbitrary remote checkpoints (`trust_remote_code`). Set to `0` for
     private/local experimentation.
   - **`MIXTUREKIT_DEMO_PROMPTS`** *(optional)*: JSON array of `{"label": "...", "text": "..."}`
     objects shown as one-click prompt chips above the prompt editor.
   - **`HF_TOKEN`** *(secret, optional)*: Required only if your model repository is private.

### Example `MIXTUREKIT_DEMO_PROMPTS`

**Nile-Chat (Arabic / French / English) Space:**

```json
[
  {"label": "Egyptian Arabic", "text": "ازيك يا صاحبي؟ ممكن تشرحلي الذكاء الاصطناعي ببساطة؟"},
  {"label": "Code-switching", "text": "Bonjour! ازيك النهاردة؟ Let's solve x^2 - 5x + 6 = 0 together."},
  {"label": "MSA + English", "text": "ما هي عاصمة مصر؟ Explain its history in two concise sentences."}
]
```

**Qwen3 (Code / Math / Reasoning) Space:**

```json
[
  {"label": "Code + Math", "text": "Write a Python function to compute the integral of x^2 from 0 to n:\ndef integrate_square(n: float) -> float:"},
  {"label": "Reasoning", "text": "A train leaves Paris at 09:00 at 120 km/h and another leaves Lyon 460 km away at 10:00 at 140 km/h. When do they meet?"},
  {"label": "Multilingual", "text": "Bonjour ! The integral of x^2 is x^3 / 3. صباح الخير يا صاحبي"}
]
```

> **Legacy Streamlit fallback**: `space/app.py` remains available if you prefer running the
> classic Streamlit visualizer (`mixturekit visualize MODEL --backend streamlit`).
