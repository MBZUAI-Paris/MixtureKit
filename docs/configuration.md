# Configuration

`mixturekit build` reads a YAML file, `build_moe` the same keys as a dictionary. Examples:
[`examples/configs/`](https://github.com/MBZUAI-Paris/MixtureKit/tree/main/examples/configs).

| Key | Meaning |
| --- | --- |
| `moe_method` | `btx`, `traditional` or `bts` |
| `model_type` | The name of the merged model, also its default folder `models_merge/<model_type>` |
| `experts` | A list of `{expert_name, model_id}` (or `{expert_name, adapter_id}` with top-level `base_model` for zero-disk LoRA-to-MoE), Hub ids or local directories; with BTS the first one is the hub |
| `router_layers` | BTX: the projections turned into routed experts, e.g. `mlp.gate_proj`, `self_attn.q_proj` |
| `router_layers_index` | BTX: the decoder blocks to convert, `[]` for all of them (traditional converts every block) |
| `num_experts_per_tok` | The number of experts used for every token (top-k), 2 by default (for `top_k = 1`, `norm_topk_prob` defaults to `false` so LM loss trains the routers) |
| `routing_strategy` | BTX, traditional: probability normalization order — `topk_softmax` (default: select top-k logits first, then apply softmax) or **`softmax_topk`** (apply softmax across all experts first, then select top-k; optional renormalization controlled by `norm_topk_prob`) |
| `align_vocabularies` | BTX, traditional: `false` by default; set `true` to align `embed_tokens` and `lm_head` across experts with mismatched or extended tokenizers by matching token strings before FP32 merging |
| `alpha` | BTX, traditional: the weight of the load balancing loss, `0` (the default) to disable it; `0.01` is a common choice (requires `num_experts_per_tok < num_experts` for non-zero gradient) |
| `router_bias_update_speed` | BTX, traditional: DeepSeek-V3 auxiliary-loss-free load balancing update step size (`0.0` by default to disable; e.g. `0.001` dynamically nudges per-expert routing biases during training so you can set `alpha: 0.0` without load-balancing gradient interference) |
| `router_z_loss_coef` | BTX, traditional: optional ST-MoE router z-loss weight (`0.0` by default; e.g. `0.001`) |
| `router_top_p` | BTX, traditional: optional nucleus (top-p) dynamic routing threshold in `(0.0, 1.0]` (`null` by default to use fixed top-k); keeps the smallest prefix of top-k experts whose cumulative probability reaches `router_top_p` (always at least 1 expert per token); adjustable at runtime via `model.set_router_top_p(...)` |
| `expert_capacity_factor` | BTX, traditional: optional Switch-style per-expert token capacity multiplier (`> 0.0`, `null` by default for unlimited capacity); caps each expert at `ceil(factor * n_tokens * top_k / num_experts)` using deterministic stable sorting, dropping overflow assignments cleanly; adjustable at runtime via `model.set_expert_capacity_factor(...)` |
| `norm_topk_prob` | BTX, traditional: renormalize top-k probabilities (`true` for `top_k > 1`, `false` for `top_k = 1` by default) |
| `shared_expert` | Traditional only: add an always-active shared MLP (`int` expert index, `expert_name`, `model_id`, or `"average"`), gated by a zero-initialized `shared_expert_gate` |
| `expert_intermediate_sizes` | Traditional only: per-expert MLP widths (list of positive `intermediate_size` ints, auto-detected from each expert's `config.json` when combining full-width and width-pruned/compact experts of the same family and `hidden_size`, and persisted in `config.json`) |
| `preserve_vision` | BTX, traditional (multimodal VLM checkpoints such as Gemma 3): `false` by default (merges the text language model only); set `true` (or pass `preserve_vision=True` to `build_moe`) to keep and merge the vision tower and multimodal projector so the resulting MoE loads with `AutoModelForImageTextToText` + `AutoProcessor` for image + text inference |
| `use_batched_experts` | BTX, traditional: execute routed experts via batched matrix operations during inference instead of a Python per-expert loop (`false` by default; `true` lowers dispatch overhead on GPU/MPS while preserving numerical parity for uniform-width experts; heterogeneous-width MoEs automatically fall back to per-expert dispatch; toggleable at runtime via `model.set_use_batched_experts(...)`) |
| `stitch_freq` | BTS: a stitch layer every `stitch_freq` blocks (and on the last block), 5 by default |
| `stitch_layers_index` | BTS: the blocks followed by a stitch layer, instead of `stitch_freq` |

## Heterogeneous expert widths (`expert_intermediate_sizes`)

Traditional MoEs (`moe_method: traditional`) can compose experts of the same model family and
`hidden_size` that have **different MLP widths (`intermediate_size`)**—for example, pairing a
full-width generalist checkpoint with compact, width-pruned specialist fine-tunes:

```yaml
moe_method: traditional
model_type: qwen3_hetero_moe
num_experts_per_tok: 2
shared_weights: average
router_init: cheap_embed
experts:
  - expert_name: generalist_full
    model_id: Qwen/Qwen3-4B                       # full-width MLP (e.g. intermediate_size: 9728)
    positive_prompts: ["Summarize the main takeaways from a team meeting..."]
  - expert_name: coder_compact
    model_id: ./experts/qwen3-4b-coder-pruned     # compact MLP (e.g. intermediate_size: 4864)
    positive_prompts: ["Write a Python async worker pool..."]
  - expert_name: math_compact
    model_id: ./experts/qwen3-4b-math-pruned      # compact MLP (e.g. intermediate_size: 4864)
    positive_prompts: ["Prove by induction that..."]
```

During composition, MixtureKit inspects each expert's `intermediate_size` and persists
`expert_intermediate_sizes` (e.g. `[9728, 4864, 4864]`) into `config.json`. Each routed expert
`mlp.experts.{i}` instantiates with its own `intermediate_size = expert_intermediate_sizes[i]`,
while shared attention, embedding, and normalization tensors retain identical shapes and merge
in FP32 as usual.

Notes for heterogeneous-width checkpoints:

- **Batched execution**: `use_batched_experts: true` requires uniform expert widths; when
  `expert_intermediate_sizes` contains differing widths, MixtureKit automatically uses
  per-expert dispatch.
- **Pruning & consolidation**: `mixturekit prune` slices `expert_intermediate_sizes` cleanly
  for surviving experts, and `mixturekit merge-experts` merges pairs that share the same width
  while refusing mismatched-width pairs.
- **Serving & export**: native transformers MoE architectures (`MixtralForCausalLM`,
  `Qwen2MoeForCausalLM`, `Qwen3MoeForCausalLM`, `GraniteMoeForCausalLM`, `OlmoeForCausalLM`)
  require a single uniform `intermediate_size`, so heterogeneous checkpoints load directly via
  `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` and serve through
  `mixturekit serve-config` or MixtureKit's out-of-tree vLLM plugin
  (`VLLM_PLUGINS=mixturekit`, see {doc}`export`).

See the full flagship recipe in
[`examples/configs/heterogeneous_qwen3.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/heterogeneous_qwen3.yaml).

## Multimodal VLM MoE composition (`preserve_vision: true`)

By default (`preserve_vision: false`), multimodal checkpoints such as Gemma 3 are merged
through their text-only language model (`Gemma3ForCausalLM`), dropping the vision encoder.
Set `preserve_vision: true` to compose a **true Vision-Language MoE** that retains the vision
tower (`vision_tower.*`) and multimodal projector (`multi_modal_projector.*`) while turning
the language backbone's feed-forward (or BTX) layers into routed experts:

```yaml
moe_method: traditional
model_type: gemma3_vlm_moe
preserve_vision: true
use_batched_experts: true
shared_weights: activation
calibration_prompts:
  - "Describe the key visual elements and text in a technical diagram."
  - "Summarize the main findings of a clinical chest X-ray report."
  - "Expliquez en français le fonctionnement d'un modèle Mixture-of-Experts."
router_init: cheap_embed
experts:
  - expert_name: general
    model_id: google/gemma-3-4b-it
    positive_prompts: ["Describe the objects and setting in this photograph..."]
  - expert_name: medical
    model_id: google/medgemma-4b-it
    positive_prompts: ["Interpret the radiographic findings in this chest X-ray..."]
  - expert_name: french
    model_id: Sufi2425/FrenchGemma-3-4B-Instruct
    positive_prompts: ["Résumez cet article scientifique en trois points clés..."]
```

The merged checkpoint saves the full multimodal config, modeling wrapper, and processor files,
so it loads directly for image + text inference without MixtureKit installed:

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

processor = AutoProcessor.from_pretrained("models_merge/gemma3_vlm_moe")
model = AutoModelForImageTextToText.from_pretrained(
    "models_merge/gemma3_vlm_moe", trust_remote_code=True
)
```

See the full flagship recipe in
[`examples/configs/vlm_gemma3_moe.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/vlm_gemma3_moe.yaml).

## Zero-disk streaming LoRA-to-MoE (`base_model` + `adapter_id`)

Instead of pre-merging LoRA adapters into full dense checkpoints on disk, set a shared
top-level `base_model` and specify `adapter_id` (a local PEFT/Unsloth/TRL adapter directory
or Hugging Face Hub adapter repo) on each specialist expert:

```yaml
moe_method: traditional
model_type: qwen3_lora_moe
base_model: Qwen/Qwen3-4B
shared_weights: dare_ties
dare_drop_rate: 0.5
merge_seed: 42
router_init: cheap_embed
experts:
  - expert_name: coder
    adapter_id: ./adapters/qwen3-4b-coder-lora
    positive_prompts: ["Write a Python async worker pool..."]
  - expert_name: math
    adapter_id: ./adapters/qwen3-4b-math-lora
    positive_prompts: ["Prove by induction that..."]
```

MixtureKit reads each adapter's `adapter_config.json` and safetensors weights directly and
fuses `W_base + (lora_alpha / r) * (B @ A)` tensor by tensor during streaming composition:

- **Zero intermediate disk footprint**: no merged dense checkpoints are written to disk.
- **No `peft` dependency required**: pure PyTorch + safetensors streaming math.
- **O(single tensor) RAM**: peak memory stays bounded by a single layer tensor at a time.

You can also mix full `model_id` experts and `adapter_id` experts in the same config, or omit
`adapter_id` on an expert to keep `base_model` unmodified as a generalist expert. See
[`examples/configs/lora_to_moe_qwen3.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/lora_to_moe_qwen3.yaml).

## Shared-weight merging (`shared_weights`)

For BTX and traditional MoE, non-routed parameters (embeddings, norms, non-routed projections)
are merged in float32 accumulation before casting to the target dtype:

| Key | Meaning |
| --- | --- |
| `shared_weights` | `average` (default), `base`, `slerp` (2 experts), **`multi_slerp`** (N-expert barycentric spherical linear interpolation), `task_arithmetic`, `ties`, `dare_ties`, **`della`** (DELLA-MagPrune magnitude-aware probabilistic pruning & rescaling), or **`activation`** (RegMean activation-aware merging) |
| `base_expert` | Reference expert for `base`, `task_arithmetic`, `ties`, `dare_ties`, and `della` (int index, `expert_name`, or `model_id`; `0` by default) |
| `base_model` | Base anchor model id or path for `task_arithmetic` / `ties` / `dare_ties` / `della`, and the shared base checkpoint for per-expert `adapter_id` LoRA-to-MoE composition |
| `calibration_prompts` | Top-level list of prompt strings used by `shared_weights: activation` to collect per-input-channel activation energies (`E[x^2]`) across experts (falls back to experts' `positive_prompts` if omitted) |
| `activation_eps` | Diagonal stabilization constant `eps` for `shared_weights: activation` (`1e-6` by default) |
| `activation_max_length` | Maximum token length per prompt during `shared_weights: activation` energy collection (`256` by default) |
| `expert_weights` | Top-level list of non-negative weights (mutually exclusive with per-expert `weight`; also used as barycentric weights in `multi_slerp`) |
| `slerp_t` | Interpolation factor in `[0, 1]` for 2-expert `slerp` |
| `ties_density` | Fraction of largest task-vector parameters kept in `(0, 1]` for `ties` and `dare_ties` (`0.5` by default) |
| `dare_drop_rate` | Drop probability `p` in `[0, 1)` for `dare_ties`: randomly zeros `p` of task-vector parameters and rescales survivors by `1 / (1 - p)` before TIES sign-election (`0.5` is a common default) |
| `della_density` | Target keep density in `(0.0, 1.0]` for `shared_weights: della` (DELLA-MagPrune, `0.5` by default) |
| `della_epsilon` | Magnitude-aware drop-rate window half-width in `[0.0, 0.5)` for `shared_weights: della` (`0.15` by default): assigns lower drop probabilities to high-magnitude task-vector entries and higher drop probabilities to small-magnitude entries before `1 / (1 - p_j)` rescaling and FP32 merging |
| `merge_seed` | Deterministic RNG seed for stochastic masking in `dare_ties` and `della` (`42` by default) |
| `merge_scale` / `ties_scale` | Scaling factor applied to task vectors (`1.0` by default) |

### Multi-SLERP & DELLA-MagPrune (`shared_weights: multi_slerp | della`)

MixtureKit extends FP32 shared-weight merging with two 2026 frontier merging methods for
3+ experts:

- **`shared_weights: multi_slerp`** generalizes 2-expert spherical linear interpolation
  (`slerp`) to **N experts** via weighted barycentric spherical averaging in FP32
  (`expert_weights` controls the barycentric weights, uniform by default), preserving tensor
  norms along the hypersphere without requiring an anchor `base_model`.
- **`shared_weights: della`** implements **DELLA-MagPrune** (Drop and rEscaLe via sampLing
  with mAgnitude): instead of uniform random dropout (`dare_ties`), it ranks each task
  vector's delta magnitudes and assigns lower drop probabilities to large-magnitude weights
  and higher drop probabilities to small-magnitude weights, rescales surviving parameters by
  `1 / (1 - p_j)`, and resolves sign conflicts in FP32 (`merge_seed`, `merge_scale`).

### Cross-tokenizer vocabulary alignment (`align_vocabularies: true`)

When specialist fine-tunes add custom chat, code, or domain tokens (or reorder vocabulary
entries), naive row-by-row merging of `embed_tokens.weight` and `lm_head.weight` can misalign
tokens or fail on mismatched shapes. Set `align_vocabularies: true` to align every expert's
vocabulary against the merged tokenizer by matching token strings before FP32 merging—copying
exact token rows into their aligned slots and merging overlapping tokens cleanly. See the
complete 3-expert recipe in
[`examples/configs/della_multi_slerp_qwen3.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/della_multi_slerp_qwen3.yaml).

### Routing strategy (`routing_strategy: softmax_topk`)

By default (`routing_strategy: topk_softmax`), routers select the top-k expert logits per
token and apply softmax over those top-k values. Set `routing_strategy: softmax_topk` to
compute softmax probabilities across **all** experts first and then take the top-k experts
(matching Mixtral / Qwen3-MoE probability calibration; combine with `norm_topk_prob: true` to
renormalize selected probabilities to sum to 1). `routing_strategy` is saved in `config.json`
and honored by both sequential and batched expert dispatch.

### Activation-aware RegMean merging (`shared_weights: activation`)

Standard parameter-space averaging (`average`, `ties`, `dare_ties`) treats every input
channel of a shared attention or projector weight matrix equally, even when specialists rely
on different input features. With `shared_weights: activation`, MixtureKit runs low-memory
forward pre-hooks over `calibration_prompts` to collect per-input-channel activation energies
`E[x^2]` (`O(in_features)` memory per `nn.Linear` layer) and merges each 2D shared linear
weight `(out_features, in_features)` in FP32 by column-wise activation weighting:

```text
w_i(c)   = (base_weight_i * (energy_i[c] + eps)) / sum_j(base_weight_j * (energy_j[c] + eps))
W_merged = sum_i W_i * w_i[None, :]
```

where `base_weight_i` reflects `expert_weights` (uniform by default) and `eps` provides
diagonal numerical stabilization. Non-2D shared tensors (norms, biases, embeddings) and any
layers without complete activation stats fall back cleanly to FP32 weighted averaging.

## Batched expert execution (`use_batched_experts`)

Set `use_batched_experts: true` in your build config (or `build_moe` dict) — or toggle it at
runtime via `model.set_use_batched_experts(True)` — to replace the sequential per-expert
Python dispatch loop during inference with vectorized batched expert execution (`torch.bmm` /
padded batched dispatch). This reduces kernel-launch and Python loop overhead on CUDA and
Apple Silicon (MPS) as `num_experts` and batch sizes grow, while maintaining numerical parity
with sequential dispatch. Batched execution applies to uniform-width experts; heterogeneous
checkpoints (`expert_intermediate_sizes` with differing widths) automatically fall back to
per-expert dispatch.

## Router initialization (`router_init`)

| Key | Meaning |
| --- | --- |
| `router_init` | `none` (default: omit gates, random on load), `uniform` (zeros), `random` (seeded), `cheap_embed` (input-embedding centroids), or `hidden` (hidden-state centroids) |
| `router_seed` | Random seed for `router_init: random` (`42` by default) |
| `positive_prompts` | Per-expert list of prompts describing that expert's domain (required for `cheap_embed` / `hidden`) |
| `negative_prompts` | Optional per-expert list of contrast prompts |
| `negative_prompt_weight` | Weight subtracted for `negative_prompts` (`0.5` by default) |

When `router_init` is not `none`, `*.gate.weight` tensors are saved directly into the merged
checkpoint (zero missing keys on load).

## Build options

Options of the build itself: with `mixturekit build`, in the file or on the command line
(which wins); with `build_moe`, as arguments (or inside `config`):

| Key | Option | `build_moe` | Meaning |
| --- | --- | --- | --- |
| `dtype` | `--dtype` | `torch_dtype` | `bfloat16` (default), `float16` or `float32` |
| `output_dir` | `--output` | `output_dir` | Where to write the merged model, `models_merge/<model_type>` by default |
| `streaming` | `--no-streaming` | `streaming` | Read and write tensor by tensor (default), or load the full experts |
| — | `--dry-run` | — | Validate the config and estimate parameter counts, shards and peak RAM without loading weights |

## Memory

By default the experts are read from their safetensors files and the merged model is written
tensor by tensor: a merge needs memory for a few tensors at a time (the largest tensor of every
expert, e.g. the embeddings), not for the experts. The experts are still downloaded to disk. Models
whose weights cannot be streamed (e.g. `.bin` checkpoints) are loaded whole.

## Python

```python
import torch
from MixtureKit import build_moe

config = {
    "moe_method": "btx",
    "model_type": "gemmax",
    "num_experts_per_tok": 2,
    "experts": [
        {"expert_name": "FrenchGemma", "model_id": "Sufi2425/FrenchGemma-3-4B-Instruct"},
        {"expert_name": "MedGemma", "model_id": "google/medgemma-4b-it"},
    ],
    "router_layers": ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"],
    "router_layers_index": [],
    "alpha": 0.01,
}
path = build_moe(config, torch_dtype=torch.bfloat16)
```

`model_cls` loads the experts with another class than `AutoModelForCausalLM`, e.g.
`Gemma3ForCausalLM`.

## Flagship recipes

- [`examples/configs/della_multi_slerp_qwen3.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/della_multi_slerp_qwen3.yaml):
  3-expert Qwen3 Traditional MoE (`chat`, `coder`, `math`) showcasing `shared_weights: della`
  (DELLA-MagPrune, with `multi_slerp` alternative), `routing_strategy: softmax_topk`,
  cross-tokenizer vocabulary alignment (`align_vocabularies: true`), and `router_init: cheap_embed`.
- [`examples/configs/heterogeneous_qwen3.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/heterogeneous_qwen3.yaml):
  heterogeneous-width Qwen3 Traditional MoE combining a full-width generalist (`Qwen/Qwen3-4B`)
  with width-pruned/compact coder and math specialists (`expert_intermediate_sizes`), FP32
  shared merging, `cheap_embed` routers, and ST-MoE z-loss.
- [`examples/configs/vlm_gemma3_moe.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/vlm_gemma3_moe.yaml):
  flagship multimodal Gemma 3 4B VLM MoE (`general`, `medical`, `french`) demonstrating
  `preserve_vision: true` (SigLIP vision tower + multimodal projector preserved for
  `AutoModelForImageTextToText`), `shared_weights: activation` RegMean merging over
  `calibration_prompts`, and `use_batched_experts: true`.
- [`examples/configs/lora_to_moe_qwen3.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/lora_to_moe_qwen3.yaml):
  zero-disk streaming LoRA-to-MoE recipe (`base_model` + per-expert `adapter_id`, no `peft`
  required, O(single tensor) RAM) with FP32 `dare_ties` shared merging (`dare_drop_rate`,
  `merge_seed`), `cheap_embed` routers, load balancing (`alpha: 0.01`), and ST-MoE z-loss.
- [`examples/configs/qwen3_3x_coder_math_chat.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/qwen3_3x_coder_math_chat.yaml):
  3-expert Qwen3 Traditional MoE (`chat`, `coder`, `math`) with FP32 `ties` shared merging,
  `cheap_embed` router initialization, load balancing (`alpha: 0.01`), and ST-MoE z-loss
  (`router_z_loss_coef: 0.001`).
- [`examples/configs/qwen2_shared_expert.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/qwen2_shared_expert.yaml):
  3-expert Qwen 2.5 Traditional MoE with `shared_expert: 0` and DeepSeek-V3 auxiliary-loss-free
  balancing (`router_bias_update_speed: 0.001`), ready for native `Qwen2MoeForCausalLM` export.
- [`examples/corpus_prompts.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/corpus_prompts.yaml):
  domain-tagged prompt corpus (`chat`, `code`, `math`, `multilingual`) ready for
  `mixturekit visualize MODEL --prompts-file examples/corpus_prompts.yaml --html report.html`.
- [`examples/unsloth_to_mixturekit_gguf.ipynb`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/unsloth_to_mixturekit_gguf.ipynb):
  end-to-end Unsloth specialist LoRA → MixtureKit build → Ridge router calibration → routing
  diagnostics → native `Qwen3MoeForCausalLM` export → `llama.cpp` GGUF and Ollama.
- [`examples/huggingface_cookbook_mixturekit_trl.ipynb`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/huggingface_cookbook_mixturekit_trl.ipynb):
  Hugging Face Cookbook walkthrough covering `--dry-run`, `build_moe` (TIES + `cheap_embed`),
  Ridge calibration, TRL `SFTTrainer` + `moe_loss_function` + DeepSeek-V3 balancing,
  `trace_routing` audit, `prune_experts`, verified native export (`--gguf-script`), and
  `generate_serving_bundle`.
- [`examples/upcycle_qwen3.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/upcycle_qwen3.yaml):
  dense-to-MoE fine-grained upcycling reference (`mixturekit upcycle Qwen/Qwen3-0.6B qwen3_upcycled --num-splits 4 --top-k 2 --shared-expert`).
- [`examples/ablation_matrix.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/ablation_matrix.yaml):
  multi-variant ablation matrix for `mixturekit ablate` comparing Traditional (average vs.
  TIES + Ridge calibration), BTX, and BTS on the same parent specialists.
