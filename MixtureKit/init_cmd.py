"""Zero-friction configuration scaffolding for ``mixturekit init``."""

from __future__ import annotations

import os
from typing import Any, Dict, List

PRESETS: Dict[str, Dict[str, Any]] = {
    "traditional": {
        "description": "Mixtral-style Traditional MoE from fine-tuned checkpoints (GGUF / vLLM / MLX exportable)",
        "default_filename": "mixturekit.yaml",
        "content": """# MixtureKit Traditional MoE configuration
# Preview RAM & disk size first:  mixturekit build mixturekit.yaml --dry-run
# Build on a laptop:              mixturekit build mixturekit.yaml
# Fast router calibration:        mixturekit calibrate models_merge/my_moe --method ridge
# Inspect & steer live:           mixturekit studio models_merge/my_moe

moe_method: traditional
model_type: my_moe
num_experts_per_tok: 2
shared_weights: ties        # average | base | slerp | multi_slerp | ties | dare_ties | della | activation
base_expert: 0
router_init: cheap_embed    # none | uniform | random | cheap_embed | hidden
alpha: 0.01                 # Switch load-balancing loss weight
router_z_loss_coef: 0.001   # ST-MoE numerical stability z-loss
dtype: bfloat16

experts:
  - expert_name: general
    model_id: Qwen/Qwen3-0.6B-Base
    positive_prompts:
      - "Explain how transformers work in plain English."
  - expert_name: chat
    model_id: Qwen/Qwen3-0.6B
    positive_prompts:
      - "Write a helpful step-by-step response to a user question."
""",
        "next_steps": [
            "mixturekit build {path} --dry-run",
            "mixturekit build {path}",
            "mixturekit studio models_merge/my_moe",
        ],
    },
    "lora-moe": {
        "description": "Zero-disk streaming LoRA-to-MoE from one base model + PEFT LoRA adapters (no peft needed)",
        "default_filename": "lora_to_moe.yaml",
        "content": """# MixtureKit Zero-Disk Streaming LoRA-to-MoE configuration
# Fuses W_base + (alpha / r) * (B @ A) tensor-by-tensor in FP32 with O(single tensor) RAM.

moe_method: traditional
model_type: my_lora_moe
base_model: Qwen/Qwen3-0.6B
num_experts_per_tok: 2
shared_weights: dare_ties
router_init: cheap_embed
alpha: 0.01
dtype: bfloat16

experts:
  - expert_name: base
    positive_prompts:
      - "Summarize this article clearly and concisely."
  - expert_name: code
    adapter_id: your-org/qwen3-code-lora   # replace with your local path or HF Hub LoRA id
    positive_prompts:
      - "def quicksort(arr): return arr if len(arr) <= 1 else ..."
  - expert_name: math
    adapter_id: your-org/qwen3-math-lora   # replace with your local path or HF Hub LoRA id
    positive_prompts:
      - "Prove by induction that the sum of the first n odd numbers is n^2."
""",
        "next_steps": [
            "mixturekit build {path} --dry-run",
            "mixturekit build {path}",
            "mixturekit calibrate models_merge/my_lora_moe --method ridge",
        ],
    },
    "della": {
        "description": "2026 SOTA DELLA-MagPrune + softmax_topk + cross-tokenizer vocabulary alignment",
        "default_filename": "della_moe.yaml",
        "content": """# MixtureKit DELLA-MagPrune + softmax_topk + vocabulary alignment
moe_method: traditional
model_type: my_della_moe
num_experts_per_tok: 2
shared_weights: della        # or multi_slerp for N-expert barycentric spherical interpolation
della_density: 0.5
della_epsilon: 0.15
routing_strategy: softmax_topk
align_vocabularies: true
router_init: cheap_embed
alpha: 0.01
dtype: bfloat16

experts:
  - expert_name: general
    model_id: Qwen/Qwen3-0.6B-Base
    positive_prompts: ["Summarize the key points of a technical report."]
  - expert_name: chat
    model_id: Qwen/Qwen3-0.6B
    positive_prompts: ["Answer a user's question clearly and helpfully."]
  - expert_name: math
    model_id: Qwen/Qwen3-0.6B
    positive_prompts: ["Solve the differential equation dy/dx = 2x with y(0) = 1."]
""",
        "next_steps": [
            "mixturekit build {path} --dry-run",
            "mixturekit build {path}",
            "mixturekit audit-quant models_merge/my_della_moe --format mxfp4 --text 'Solve x^2 - 4 = 0'",
        ],
    },
    "btx": {
        "description": "Branch-Train-MiX (BTX) with fine-grained routers on chosen attention & MLP projections",
        "default_filename": "btx_moe.yaml",
        "content": """# MixtureKit Branch-Train-MiX (BTX) configuration
moe_method: btx
model_type: my_btx_moe
num_experts_per_tok: 2
router_layers:
  - q_proj
  - gate_proj
  - up_proj
  - down_proj
shared_weights: multi_slerp
router_init: uniform
alpha: 0.01
dtype: bfloat16

experts:
  - expert_name: expert_a
    model_id: google/gemma-3-1b-pt
  - expert_name: expert_b
    model_id: google/gemma-3-1b-it
""",
        "next_steps": [
            "mixturekit build {path} --dry-run",
            "mixturekit build {path}",
            "mixturekit studio models_merge/my_btx_moe",
        ],
    },
    "bts": {
        "description": "Branch-Train-Stitch (BTS) keeping all experts intact alongside trainable stitch layers",
        "default_filename": "bts_moe.yaml",
        "content": """# MixtureKit Branch-Train-Stitch (BTS) configuration
moe_method: bts
model_type: my_bts_moe
stitch_freq: 4
dtype: bfloat16

experts:
  - expert_name: hub
    model_id: meta-llama/Llama-3.2-1B
  - expert_name: specialist
    model_id: meta-llama/Llama-3.2-1B-Instruct
""",
        "next_steps": [
            "mixturekit build {path} --dry-run",
            "mixturekit build {path}",
            "mixturekit train mixture_training/config_training.yaml",
        ],
    },
    "vlm": {
        "description": "Multimodal Vision-Language MoE (preserve_vision: true + activation-aware RegMean merging)",
        "default_filename": "vlm_moe.yaml",
        "content": """# MixtureKit Multimodal VLM MoE configuration (Gemma 3 / Qwen-VL)
moe_method: traditional
model_type: my_vlm_moe
preserve_vision: true
num_experts_per_tok: 2
shared_weights: activation
use_batched_experts: true
router_init: uniform
alpha: 0.01
dtype: bfloat16

calibration_prompts:
  - "Describe the objects and layout shown in this image."
  - "Extract all numbers and equations from the diagram."

experts:
  - expert_name: general_vlm
    model_id: google/gemma-3-4b-it
  - expert_name: domain_vlm
    model_id: google/gemma-3-4b-pt
""",
        "next_steps": [
            "mixturekit build {path} --dry-run",
            "mixturekit build {path}",
            "mixturekit inspect models_merge/my_vlm_moe",
        ],
    },
    "heterogeneous": {
        "description": "Heterogeneous-width Traditional MoE combining experts with different MLP intermediate_size",
        "default_filename": "heterogeneous_moe.yaml",
        "content": """# MixtureKit Heterogeneous Expert Widths configuration
# Experts share hidden_size & attention but may have different FFN intermediate_size values.
moe_method: traditional
model_type: my_hetero_moe
num_experts_per_tok: 2
shared_weights: base
base_expert: 0
router_init: random
alpha: 0.01
dtype: bfloat16

experts:
  - expert_name: full_generalist
    model_id: your-org/qwen3-full-width
  - expert_name: compact_specialist
    model_id: your-org/qwen3-pruned-mlp
""",
        "next_steps": [
            "mixturekit build {path} --dry-run",
            "mixturekit build {path}",
            "mixturekit inspect models_merge/my_hetero_moe",
        ],
    },
    "ablation": {
        "description": "Head-to-head Traditional vs. BTX vs. BTS ablation matrix for mixturekit ablate",
        "default_filename": "ablation.yaml",
        "content": """# MixtureKit Automated Ablation Matrix configuration
# Run: mixturekit ablate ablation.yaml --output ablation_results
dtype: bfloat16

experts:
  - expert_name: general
    model_id: Qwen/Qwen3-0.6B-Base
    positive_prompts: ["Explain gradient descent clearly."]
  - expert_name: chat
    model_id: Qwen/Qwen3-0.6B
    positive_prompts: ["Write a friendly reply to a customer question."]

prompts:
  - "Write a Python function to check if a number is prime and explain why it works."
  - "Summarize the main causes of ocean tides in three sentences."

variants:
  - name: traditional_avg
    moe_method: traditional
    num_experts_per_tok: 2
    shared_weights: average
    router_init: uniform
  - name: traditional_dare_ties_ridge
    moe_method: traditional
    num_experts_per_tok: 2
    shared_weights: dare_ties
    router_init: random
    calibrate: ridge
  - name: btx_mlp
    moe_method: btx
    router_layers: [gate_proj, up_proj, down_proj]
    num_experts_per_tok: 2
    router_init: uniform
  - name: bts_full
    moe_method: bts
""",
        "next_steps": [
            "mixturekit ablate {path} --output ablation_results",
        ],
    },
}


def list_presets() -> Dict[str, str]:
    """Return a mapping of available preset names to short descriptions."""
    return {name: meta["description"] for name, meta in PRESETS.items()}


def render_preset(preset: str = "traditional") -> str:
    """Return the commented YAML template for ``preset``."""
    if preset not in PRESETS:
        valid = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset {preset!r}. Choose one of: {valid}")
    return str(PRESETS[preset]["content"])


def write_preset_config(
    preset: str = "traditional",
    output_path: str | None = None,
    *,
    force: bool = False,
) -> Dict[str, Any]:
    """Write a starter YAML config for ``preset`` and return its path and next steps."""
    if preset not in PRESETS:
        valid = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset {preset!r}. Choose one of: {valid}")

    meta = PRESETS[preset]
    target = output_path or str(meta["default_filename"])
    if os.path.exists(target) and not force:
        raise FileExistsError(f"{target} already exists (pass --force to overwrite)")

    parent = os.path.dirname(os.path.abspath(target))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        f.write(str(meta["content"]))

    next_steps: List[str] = [step.format(path=target) for step in meta["next_steps"]]
    return {
        "preset": preset,
        "description": meta["description"],
        "path": target,
        "next_steps": next_steps,
    }


__all__ = ["PRESETS", "list_presets", "render_preset", "write_preset_config"]
