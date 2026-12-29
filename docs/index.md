# MixtureKit

**Turn the fine-tuned models you already have into one Mixture-of-Experts model.**

MixtureKit merges Hugging Face checkpoints that share an architecture (e.g. a base model and its
math, code or language fine-tunes) into a single MoE model, trains the routers that pick the
experts for every token, and shows which expert every token uses.

```bash
pip install "mixturekit[train,vis]"
mixturekit build examples/configs/lora_to_moe_qwen3.yaml --dry-run  # preview sizes & RAM
mixturekit build examples/configs/lora_to_moe_qwen3.yaml            # zero-disk LoRA -> MoE (or VLM: vlm_gemma3_moe.yaml)
# or upcycle a single dense model: mixturekit upcycle Qwen/Qwen3-0.6B qwen3_upcycled --num-splits 4 --top-k 2 --shared-expert
mixturekit calibrate models_merge/qwen3_lora_moe --method ridge --output qwen3_lora_moe-cal
# or full gradient router training: mixturekit train my_training.yaml
mixturekit visualize qwen3_lora_moe-cal --prompts-file examples/corpus_prompts.yaml --html report.html
mixturekit audit-quant qwen3_lora_moe-cal --bits 4 --prompts examples/corpus_prompts.yaml
# consolidate redundant co-activating experts: mixturekit merge-experts qwen3_lora_moe-cal --prompts examples/corpus_prompts.yaml --output qwen3_lora_moe-merged
mixturekit export qwen3_lora_moe-cal qwen3_lora_moe-native --verify --verify-logits --gguf-script
mixturekit serve-config qwen3_lora_moe-native qwen3_lora_moe-serve  # vLLM (+ out-of-tree plugin), SGLang, FastAPI & Ollama
```

- **Heterogeneous expert widths (`expert_intermediate_sizes`)**: compose Traditional MoE
  experts of the same model family and `hidden_size` with **different MLP widths** (such as a
  full-width generalist alongside width-pruned/compact specialists); MixtureKit auto-detects
  each expert's `intermediate_size` and instantiates every routed expert at its own width. See
  {doc}`configuration` and `examples/configs/heterogeneous_qwen3.yaml`.
- **True multimodal VLM MoE composition (`preserve_vision: true`)**: compose multimodal
  Vision-Language checkpoints (such as Gemma 3 VLM experts) while keeping the vision tower
  and multimodal projector intact alongside MoE language layers, loading natively with
  `AutoModelForImageTextToText` and `AutoProcessor`. See {doc}`configuration`.
- **Zero-disk streaming LoRA-to-MoE**: compose one `base_model` and per-expert `adapter_id`
  LoRA adapters directly into an MoE by fusing `W_base + (alpha / r) * (B @ A)` tensor by
  tensor—no intermediate merged checkpoints on disk, no `peft` required, and O(single tensor)
  RAM. See {doc}`configuration`.
- **Three ways to compose experts + dense-to-MoE upcycling**: Branch-Train-MiX (BTX),
  Mixtral-style MoE (with optional shared expert), Branch-Train-Stitch (BTS), and
  fine-grained sparse upcycling (`mixturekit upcycle`). See {doc}`methods`.
- **Low memory merges & activation-aware shared-weight strategies**: experts are read and
  the merged model written tensor by tensor with FP32 accumulation (`average`, `base`,
  `slerp`, `task_arithmetic`, `ties`, `dare_ties`, and RegMean **`activation`** merging over
  `calibration_prompts`), plus optional zero-shot/deterministic `router_init`, nucleus
  routing (`router_top_p`), Switch-style capacity caps (`expert_capacity_factor`), and
  vectorized batched expert execution (`use_batched_experts: true`).
- **Plain transformers models**: a merged model loads with
  `AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)` (or
  `AutoModelForImageTextToText.from_pretrained(...)` when `preserve_vision: true`),
  MixtureKit not needed, tested on transformers 4.52–5.27+.
- **Fast router calibration, full training & live telemetry**: calibrate routers in seconds with
  `mixturekit calibrate` (closed-form `ridge` or `prototype` fitting) or run
  `mixturekit train` with load balancing (`alpha`), DeepSeek-V3 auxiliary-loss-free
  balancing (`router_bias_update_speed`), optional ST-MoE router z-loss
  (`router_z_loss_coef`), live `RouterHealthCallback` training telemetry, and optional LoRA on
  the experts.
- **Routing visualizer, interactive corpus reports, diff, pruning, consolidation & quant auditing**:
  an app, single-prompt HTML/JSON/CSV exports, multi-prompt **interactive HTML Routing Reports**
  (`--prompts-file`, `trace_corpus()`, `RoutingCorpus`) with domain-by-expert heatmaps,
  entropy/CV/dead-expert/co-activation metrics, before-vs-after diffs (`--compare`,
  `RoutingTrace.compare()`, `compare_html()`), `mixturekit prune` to drop dead experts,
  `mixturekit merge-experts` (`merge_redundant_experts`) to consolidate redundant co-activating
  expert pairs via FP32 `average` or `slerp`, `mixturekit audit-quant` (`audit_quantization`)
  to audit INT2/INT3/INT4/INT8 router quantization sensitivity (`ffn_gate_inp=f32`),
  `mixturekit ablate` for multi-variant comparison matrices, plus `mixturekit inspect`,
  `doctor`, and `upgrade`.
- **Hub ready**: `mixturekit push` uploads the model with a generated model card.
- **Native export, out-of-tree vLLM plugin & serving bundles**: a traditional MoE of
  uniform-width Llama, Mistral, Qwen2, Qwen3 or Granite experts becomes a native Mixtral,
  Qwen2-MoE, Qwen3-MoE, Granite-MoE or **OLMoE** (`OlmoeForCausalLM`, via `--target olmoe`
  for Llama/Qwen3) model (`--target`, `--verify`, `--verify-logits`, `--fused-experts`, and
  `--gguf-script` supported). Non-exportable checkpoints (**BTX**, **BTS**,
  **heterogeneous-width Traditional MoEs**, and **VLM** MoEs) plug directly into vLLM via
  MixtureKit's built-in `vllm.general_plugins` entry point (`MixtureKit.vllm_plugin`,
  `VLLM_PLUGINS=mixturekit`), and `mixturekit serve-config` generates ready-to-run vLLM,
  SGLang, FastAPI (`/v1/routing`), and Ollama / GGUF bundles. See {doc}`export`.

[Try it in Colab](https://colab.research.google.com/github/MBZUAI-Paris/MixtureKit/blob/main/examples/build_your_own_moe.ipynb):
merge two Qwen3-0.6B models, train the routers and look at the routing in about 15 minutes on a free GPU
(step-by-step [tutorial](https://huggingface.co/blog/AC-723/build-your-own-mixture-of-experts-from-two-fine-tu)).
For the full end-to-end practitioner workflow (Unsloth LoRA specialists → MixtureKit TIES MoE →
Ridge calibration → native `Qwen3MoeForCausalLM` → GGUF & Ollama), open the
[Unsloth → MixtureKit → GGUF notebook](https://colab.research.google.com/github/MBZUAI-Paris/MixtureKit/blob/main/examples/unsloth_to_mixturekit_gguf.ipynb)
or the [Hugging Face Cookbook (MixtureKit & TRL) notebook](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/huggingface_cookbook_mixturekit_trl.ipynb),
or start from the flagship configs
[`heterogeneous_qwen3.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/heterogeneous_qwen3.yaml),
[`vlm_gemma3_moe.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/vlm_gemma3_moe.yaml),
[`lora_to_moe_qwen3.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/lora_to_moe_qwen3.yaml),
[`qwen3_3x_coder_math_chat.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/qwen3_3x_coder_math_chat.yaml),
[`qwen2_shared_expert.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/qwen2_shared_expert.yaml),
[`corpus_prompts.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/corpus_prompts.yaml),
[`upcycle_qwen3.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/upcycle_qwen3.yaml),
and [`ablation_matrix.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/ablation_matrix.yaml).

```{toctree}
:maxdepth: 2
:caption: Guide

quickstart
methods
configuration
cli
training
visualizer
export
benchmark
upgrade
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
```

## Citation

MixtureKit was published at ACL 2026 (System Demonstrations): [paper](https://aclanthology.org/2026.acl-demo.15/), also on [arXiv](https://arxiv.org/abs/2512.12121).

```bibtex
@inproceedings{chamma-etal-2026-mixturekit,
  title = "{M}ixture{K}it: A General Framework for Composing, Training, and Visualizing Mixture-of-Experts Models",
  author = "Chamma, Ahmad and El Herraoui, Omar and Shang, Guokan",
  booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 3: System Demonstrations)",
  month = jul,
  year = "2026",
  address = "San Diego, California, United States",
  publisher = "Association for Computational Linguistics",
  url = "https://aclanthology.org/2026.acl-demo.15/",
  doi = "10.18653/v1/2026.acl-demo.15",
  pages = "148--156"
}
```
