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
| `alpha` | BTX, traditional: the weight of the load balancing loss, `0` (the default) to disable it; `0.01` is a common choice (requires `num_experts_per_tok < num_experts` for non-zero gradient) |
| `router_bias_update_speed` | BTX, traditional: DeepSeek-V3 auxiliary-loss-free load balancing update step size (`0.0` by default to disable; e.g. `0.001` dynamically nudges per-expert routing biases during training so you can set `alpha: 0.0` without load-balancing gradient interference) |
| `router_z_loss_coef` | BTX, traditional: optional ST-MoE router z-loss weight (`0.0` by default; e.g. `0.001`) |
| `router_top_p` | BTX, traditional: optional nucleus (top-p) dynamic routing threshold in `(0.0, 1.0]` (`null` by default to use fixed top-k); keeps the smallest prefix of top-k experts whose cumulative probability reaches `router_top_p` (always at least 1 expert per token); adjustable at runtime via `model.set_router_top_p(...)` |
| `expert_capacity_factor` | BTX, traditional: optional Switch-style per-expert token capacity multiplier (`> 0.0`, `null` by default for unlimited capacity); caps each expert at `ceil(factor * n_tokens * top_k / num_experts)` using deterministic stable sorting, dropping overflow assignments cleanly; adjustable at runtime via `model.set_expert_capacity_factor(...)` |
| `norm_topk_prob` | BTX, traditional: renormalize top-k probabilities (`true` for `top_k > 1`, `false` for `top_k = 1` by default) |
| `shared_expert` | Traditional only: add an always-active shared MLP (`int` expert index, `expert_name`, `model_id`, or `"average"`), gated by a zero-initialized `shared_expert_gate` |
| `stitch_freq` | BTS: a stitch layer every `stitch_freq` blocks (and on the last block), 5 by default |
| `stitch_layers_index` | BTS: the blocks followed by a stitch layer, instead of `stitch_freq` |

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
| `shared_weights` | `average` (default), `base`, `slerp` (2 experts), `task_arithmetic`, `ties`, or `dare_ties` |
| `base_expert` | Reference expert for `base` (int index, `expert_name`, or `model_id`; `0` by default) |
| `base_model` | Base anchor model id or path for `task_arithmetic` / `ties` / `dare_ties`, and the shared base checkpoint for per-expert `adapter_id` LoRA-to-MoE composition |
| `expert_weights` | Top-level list of non-negative weights (mutually exclusive with per-expert `weight`) |
| `slerp_t` | Interpolation factor in `[0, 1]` for `slerp` |
| `ties_density` | Fraction of largest task-vector parameters kept in `(0, 1]` for `ties` and `dare_ties` (`0.5` by default) |
| `dare_drop_rate` | Drop probability `p` in `[0, 1)` for `dare_ties`: randomly zeros `p` of task-vector parameters and rescales survivors by `1 / (1 - p)` before TIES sign-election (`0.5` is a common default) |
| `merge_seed` | Deterministic RNG seed for stochastic DARE masking in `dare_ties` (`42` by default) |
| `merge_scale` / `ties_scale` | Scaling factor applied to task vectors (`1.0` by default) |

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
