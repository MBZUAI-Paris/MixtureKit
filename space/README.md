---
title: MixtureKit Routing Visualizer
emoji: 🔀
colorFrom: indigo
colorTo: pink
sdk: docker
app_port: 8501
license: bsd-3-clause
short_description: See which expert every token uses in a MixtureKit MoE
tags:
  - mixturekit
  - mixture-of-experts
  - moe
  - visualization
---

# MixtureKit Routing Visualizer

Type any prompt—or click one of the demo chips—to see which expert of a Mixture-of-Experts model
built with [MixtureKit](https://github.com/MBZUAI-Paris/MixtureKit) handles every token, overall
and layer by layer, complete with routing health metrics (entropy, load imbalance CV, dead
experts) and one-click **HTML** / **JSON** export.

## Deploy your own Space

1. Duplicate this Space (or push the `space/` folder to a new Docker Hugging Face Space).
2. In **Settings → Variables and secrets**, set:
   - **`MIXTUREKIT_MODEL`** *(required)*: Hugging Face repo ID of your merged MoE model (e.g.
     `MBZUAI-Paris/Nile-Chat-MoE` or `your-org/qwen3-code-math-moe`). Setting this locks the
     model selector so visitors cannot execute arbitrary remote code.
   - **`MIXTUREKIT_DEMO_PROMPTS`** *(optional)*: JSON array of `{"label": "...", "text": "..."}`
     objects shown as one-click prompt chips above the text box.
3. Share pre-filled links with `?text=Your+prompt+here`.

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
