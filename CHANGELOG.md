# Changelog

All notable changes to MixtureKit are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2026-12-29

### Added

- **Universal Pluggable `RoutingAdapter` Registry & Hook-Based SteerMoE (`MixtureKit.routing_adapters`)**:
  Generalized `trace_routing()`, `trace_generation()`, `expert_steering()`, `discover_behavioral_experts()`, `steered_generate()`, and **MixtureKit Studio** so they work out of the box on **any MoE architecture**—MixtureKit merges (`traditional`, `btx`, `bts`), exported native checkpoints, native Hugging Face MoEs (`Mixtral`, `Qwen2-MoE`, `Qwen3-MoE`, `OLMoE`, `DeepSeek-V2/V3`, `Granite-MoE`, `Phi-MoE`, `DBRX`, `Switch`, `JetMoE`, `Llama-4`, `Gemma-4` across Transformers 4.x and 5.x fused 3D tuple routers), and custom PyTorch `nn.Module` MoEs (`GenericPyTorchMoeAdapter`), plus `register_routing_adapter()` for custom architectures. Added `compute_routing_weights()` supporting `topk_softmax`, `softmax_topk`, `sigmoid_topk`, `e_score_correction_bias`, and adaptive `router_top_p`.
- **Autoregressive Generation Tracing & Unified Studio JSON Schema (`trace_generation`, `to_studio_json`, `POST /api/trace-generation`)**:
  Added `GenerationRoutingTrace` and `trace_generation()` capturing layer-by-layer routing across both prefill and autoregressive decode tokens (KV-cached and uncached), plus `RoutingTrace.to_studio_json()` / `from_studio_json()` for lossless client-side Studio import/export.
- **MixtureKit Studio v2 (`mixturekit studio` / `MixtureKit.studio_api` / `MixtureKit.create_studio_app`)**:
  Added a universal 60fps React 19 / TypeScript / Tailwind v4 + FastAPI MoE routing observatory scaled to **256+ experts**, featuring:
  - **3-Way Routing Inspector**: **Token Ribbon** (60fps layer scrubber), **Layer × Token Matrix** (HiDPI Canvas heatmap with Dominant Expert & Routing Entropy modes), and **Token Flow** (interactive SVG layer-to-layer trajectory river for any clicked token).
  - **Live Generation Tab**: prefill vs. decode token routing with Prefill/Decode share comparison and animated Demo Mode playback.
  - **64–256+ Expert Scale**: golden-angle procedural palette beyond 8 experts, Top-K + `"Other (N)"` stacked bars & Top-12×12 co-activation heatmap, searchable/sortable SteerMoE sliders with 1-click Boost/Mute actions, and a built-in **OLMoE-1B-7B (64 Experts · Top-8 · 16 Layers)** showcase preset.
  - **Offline Trace JSON Drop-In**: drag-and-drop any `trace.json` straight into the browser Studio (100% client-side on GitHub Pages at `https://mbzuai-paris.github.io/MixtureKit/studio/` with zero backend).
  - **Before-vs-After diff**, **Domain Specialization heatmap**, **Contrastive SteerMoE Discovery**, and **1-click 2x PNG Social Card export**.
  - Added the `mixturekit studio [MODEL] [--compare MODEL_B] [--device DEV] [--host 127.0.0.1] [--port 7860] [--lock-model]` CLI command and `--backend {auto,studio,streamlit}` on `mixturekit visualize` (auto-launching Studio on port `7860` when `fastapi`, `uvicorn`, and `MixtureKit/_studio_dist/index.html` are available, with seamless fallback to the legacy Streamlit visualizer on port `8501`).
  - Added lazy top-level export `MixtureKit.create_studio_app`, new optional extra `mixturekit[studio]` (also bundled in `mixturekit[vis]`), wheel artifact packaging for `MixtureKit/_studio_dist/**`, and a 2-stage `node:22-slim` + `python:3.12-slim` Hugging Face Space `space/Dockerfile` on port `7860` with `MIXTUREKIT_LOCK_MODEL=1` and `/api/health` healthcheck.
- **Zero-Friction Onboarding & Ecosystem Discovery (`mixturekit init`, Hub Badges, `docs/llms.txt`)**:
  Added `mixturekit init` scaffolding 8 curated starter YAML presets (`traditional`, `lora-moe`, `della`, `btx`, `bts`, `vlm`, `heterogeneous`, `ablation`), viral `Built with MixtureKit` + `Inspect in MixtureKit Studio` badges on every generated HF Model Card, and `docs/llms.txt` deployed automatically to GitHub Pages.
- **SteerMoE behavioral expert discovery & inference-time steering (`mixturekit steer` / `MixtureKit.steer`, ICLR 2026)**:
  Added `discover_behavioral_experts`, `expert_steering`, and `steered_generate` to identify
  behaviorally selective `(layer, expert)` pairs from contrasting positive/negative prompt
  sets and steer generation at inference time by biasing, scaling, or suppressing expert
  routing without modifying weights on disk. Integrated live **SteerMoE steering sliders**
  into the Streamlit visualizer app (`MixtureKit.visualizer_app`) for interactive per-expert
  boost/suppress exploration.
- **Delta-SVD expert compression (`mixturekit compress` / `MixtureKit.compress`, D²-MoE)**:
  Added `compress_experts_svd` to decompose routed expert weights per layer into a shared
  mean base weight plus per-expert truncated SVD low-rank deltas (`W_base + U_i @ V_i`),
  reducing checkpoint size and memory footprint while preserving expert specialization.
- **Progressive expert expansion & softmax-before-top-k routing (`mixturekit expand` / `MixtureKit.expand`, `routing_strategy: softmax_topk`)**:
  - Added `expand_experts` and `mixturekit expand` to grow existing MoE checkpoints by
    appending new specialist experts (or cloning/expanding existing slots) and extending
    router gate rows while preserving prior expert routing behavior.
  - Added `routing_strategy: softmax_topk` (softmax across all experts before top-k
    selection) alongside default top-k routing in build configs and generated modeling files.
- **Multi-SLERP, DELLA-MagPrune & cross-tokenizer vocabulary alignment (`shared_weights: multi_slerp | della`, `align_vocabularies: true`)**:
  - Added `shared_weights: multi_slerp` for N-expert barycentric spherical linear
    interpolation in FP32 (generalizing 2-expert `slerp` to 3+ experts).
  - Added `shared_weights: della` (DELLA-MagPrune) for magnitude-aware probabilistic
    task-vector pruning and rescaling in FP32 accumulation (`merge_seed`, `merge_scale`).
  - Added `align_vocabularies: true` to align `embed_tokens` and `lm_head` across experts
    with extended or mismatched tokenizer vocabularies by matching token strings before
    merging. Added flagship recipe `examples/configs/della_multi_slerp_qwen3.yaml`.
- **Sub-MoE subspace merging, OCP MXFP4 quantization auditing & 2-stage `imatrix` GGUF**:
  - Added `--method subspace_svd` to `mixturekit merge-experts` (`merge_redundant_experts`)
    to merge redundant co-activating expert pairs within a shared joint SVD subspace in FP32,
    reducing destructive interference relative to element-wise averaging.
  - Added `--format mxfp4` to `mixturekit audit-quant` (`audit_quantization`) to audit OCP
    Microscaling FP4 (`MXFP4`, E2M1 with shared 8-bit E8M0 block scales) router sensitivity
    alongside INT2/INT3/INT4/INT8 auditing.
  - Upgraded `mixturekit export --gguf-script`, `gguf_quantization_plan`, and
    `mixturekit serve-config` to generate a **2-stage `llama-imatrix` + `ffn_gate_inp=f32`**
    GGUF workflow (Stage 1 importance matrix calibration with `llama-imatrix`, Stage 2
    quantization with `--imatrix` and FP32-pinned router gates).
- **Heterogeneous expert widths (`expert_intermediate_sizes`)**:
  Traditional MoE composition now supports combining experts of the same model family and
  `hidden_size` with **different MLP widths (`intermediate_size`)**—for example, pairing a
  full-width generalist with width-pruned or compact specialists. MixtureKit automatically
  detects each expert's `intermediate_size`, persists `expert_intermediate_sizes` in
  `config.json`, instantiates each routed expert at its own width, automatically falls back
  to per-expert dispatch when widths differ, slices widths cleanly in `prune_experts`, and
  refuses mismatched-width native export or expert merges. Added flagship recipe
  `examples/configs/heterogeneous_qwen3.yaml`.
- **Out-of-tree vLLM plugin (`vllm.general_plugins` / `MixtureKit.vllm_plugin`)**:
  Registered `mixturekit = "MixtureKit.vllm_plugin:register"` under
  `[project.entry-points."vllm.general_plugins"]` (re-exported as
  `MixtureKit.register_vllm_plugin`), providing `MixtureKitVllmForCausalLM`
  (`MixtureKitForCausalLM`), `register()`, `vllm_serve_command()`, `is_vllm_available()`, and
  `get_supported_architectures()` with zero hard dependency on `vllm`. Enables serving
  non-exportable MixtureKit checkpoints (**BTX**, **BTS**, **heterogeneous-width Traditional
  MoEs**, and **VLM** MoEs) via `VLLM_PLUGINS=mixturekit vllm serve ... --trust-remote-code`,
  integrated automatically into `mixturekit serve-config`.
- **Redundant expert consolidation (`mixturekit merge-experts` / `MixtureKit.prune.merge_redundant_experts`)**:
  Consolidates redundant expert pairs in `traditional` and `btx` checkpoints without
  discarding weights, selecting either explicit disjoint pairs or the highest co-activating
  disjoint pairs computed via `trace_routing` across evaluation prompts (`num_merges`).
  Merges expert weights in FP32 using `average` (`0.5 * (A + B)`) or `slerp` (`t=0.5`),
  averages the corresponding router gate rows, updates `expert_intermediate_sizes` (rejecting
  mismatched-width pairs), and atomically streams compacted safetensors shards (`--dry-run`
  and `--json` supported). Re-exported as `MixtureKit.merge_redundant_experts`.
- **Router quantization sensitivity auditing (`mixturekit audit-quant` / `MixtureKit.quant_audit`)**:
  Added `audit_quantization`, `fake_quantize_tensor`, and `format_quant_audit_markdown`
  (re-exported as `MixtureKit.audit_quantization`) to quantify INT2/INT3/INT4/INT8 symmetric
  per-group (or per-row) fake-quantization impact across **Baseline (FP)**, **Router-Safe
  (`ffn_gate_inp=f32`)**, and **Naive (quantized routers)** configurations while restoring
  original weights safely. Reports `logit_mse`, `logit_kl`, `top1_token_agreement`,
  `routing_flip_rate`, `mean_entropy`, `entropy_delta`, `router_protection_benefit`, and an
  actionable `llama-quantize --tensor-type ffn_gate_inp=f32` recommendation.

## [1.2.0] - Unreleased

### Added

- **True multimodal VLM MoE composition (`preserve_vision: true`)**:
  Composing multimodal Vision-Language checkpoints (such as Gemma 3 VLM experts) with
  `preserve_vision: true` preserves the full multimodal wrapper, vision tower, and
  multimodal projector alongside the routed MoE language layers so checkpoints load with
  `AutoModelForImageTextToText` + `AutoProcessor` for native image + text inference. Added
  flagship recipe `examples/configs/vlm_gemma3_moe.yaml`.
- **Activation-aware RegMean shared-weight merging (`shared_weights: activation`)**:
  Merges shared 2D linear projections in FP32 using low-memory diagonal per-input-channel
  activation energies (`E[x^2]`, O(in_features) memory) collected via forward pre-hooks over
  `calibration_prompts` (falling back to experts' `positive_prompts` when omitted), cleanly
  falling back to FP32 weighted averaging for norms, biases, and embeddings.
- **Batched expert execution (`use_batched_experts: true`)**:
  Optional vectorized batched expert dispatch for routed MoE layers that eliminates
  per-expert Python loop overhead for faster GPU/MPS forward passes while matching
  sequential expert dispatch numerically.
- **OLMoE native export, explicit `--target` override & `--verify-logits` parity check**:
  - Added native **`OlmoeForCausalLM`** (`olmoe`) export support for Llama and Qwen3
    traditional MoEs (with automatic QK-norm adaptation) alongside `MixtralForCausalLM`,
    `Qwen2MoeForCausalLM`, `Qwen3MoeForCausalLM`, and `GraniteMoeForCausalLM`.
  - Added `--target` (`target=...` in `export_native` / `native_config`) to explicitly
    select the target native MoE architecture (`mixtral`, `qwen2_moe`, `qwen3_moe`,
    `granite_moe`, `olmoe`).
  - Added `--verify-logits` (`verify_logits=True` in `export_native`) to run a
    deterministic CPU forward pass through both the MixtureKit source checkpoint and the
    exported native checkpoint (`trust_remote_code=False`) and verify numerical logit parity
    before committing.
- **Multi-prompt corpus routing & interactive HTML Routing Reports (`RoutingCorpus` / `trace_corpus()` / `--prompts-file`)**:
  - Added `MixtureKit.routing.trace_corpus()` and `RoutingCorpus` (also exported from
    top-level `MixtureKit`) for corpus-level and domain-tagged routing analysis
    (`specialization_matrix()`, `domain_purity()`, `mean_entropy()`, `expert_share()`,
    `dead_experts()`, `coactivation_matrix()`, `summary()`, `to_report_html()`, `to_json()`,
    `to_csv()`).
  - Added `mixturekit visualize MODEL --prompts-file FILE --html report.html` to generate
    self-contained zero-dependency interactive HTML Routing Gallery reports with corpus KPIs
    (including domain purity), Domain × Expert specialization heatmaps, and clickable
    domain-filtered prompt tabs. Added domain-tagged prompt corpus
    `examples/corpus_prompts.yaml` (`chat`, `code`, `math`, `multilingual`).
- **Zero-disk streaming LoRA-to-MoE composition (`base_model` + per-expert `adapter_id`)**:
  Compose a single `base_model` checkpoint and multiple LoRA adapters directly into a
  Traditional, BTX, or BTS MoE by fusing `W_base + (lora_alpha / r) * (B @ A)` tensor by
  tensor on the fly in O(single tensor) RAM—with zero intermediate merged checkpoints written
  to disk and no `peft` dependency required. Added flagship recipe
  `examples/configs/lora_to_moe_qwen3.yaml`.
- **DARE-TIES shared-weight merging (`shared_weights: dare_ties`)**:
  Stochastically drops and rescales task-vector deltas (`dare_drop_rate`, deterministic
  `merge_seed`) before TIES sign-election and disjoint averaging (`ties_density`,
  `ties_scale` / `merge_scale`) in FP32 accumulation.
- **Before-vs-after routing diff & expert co-activation analysis**:
  - `mixturekit visualize MODEL --compare MODEL_B --text "..."` (and the Streamlit visualizer
    app's side-by-side comparison mode / `MIXTUREKIT_COMPARE_MODEL` env var) compares routing
    between two checkpoints, reporting token flip rate, entropy and load-imbalance CV deltas,
    recovered dead experts, and a self-contained side-by-side HTML diff card.
  - Added `RoutingTrace.compare()`, `RoutingTrace.compare_html()`, and
    `RoutingTrace.coactivation_matrix()` (symmetric `(E, E)` expert co-selection matrix, also
    included in `RoutingTrace.summary()` and the visualizer app).
- **Live training router telemetry (`RouterHealthCallback`)**:
  Added `MixtureKit.training.RouterHealthCallback`, a `TrainerCallback` that periodically
  traces evaluation prompts during `Trainer` / TRL `SFTTrainer` runs and logs live routing
  entropy, load imbalance CV, per-expert load shares, and dead-expert warnings to active
  logging backends.
- **Dense-to-MoE fine-grained sparse upcycling (`mixturekit upcycle` / `MixtureKit.upcycle`)**:
  `upcycle_dense_to_moe` splits a single dense causal LM's MLP intermediate neurons into
  fine-grained routed experts (DeepSeekMoE / Qwen3-MoE style) with `importance` (FP32 L2-norm
  scoring + snake interleaving) or `contiguous` partitioning, optional always-active
  `shared_expert_splits` (`--shared-expert`), and tensor-by-tensor streaming.
- **Automated multi-variant ablation harness (`mixturekit ablate` / `MixtureKit.ablation`)**:
  `run_ablation` builds, optionally calibrates (`ridge` / `prototype`), inspects parameter
  activity, and profiles routing health (entropy, CV, dead experts) and forward latency
  across Traditional, BTX, and BTS variants from a single YAML/dict specification, emitting
  `ablation.md`, `ablation.csv`, and `ablation.json`.
- **Production serving bundle generator (`mixturekit serve-config` / `MixtureKit.serve`)**:
  `generate_serving_bundle` inspects any MixtureKit or native exported MoE checkpoint and
  writes tailored `serve_vllm.sh`, `serve_sglang.sh`, OpenAI-compatible `serve_fastapi.py`
  (with live `/v1/routing` telemetry across Traditional, BTX, and BTS), router-safe
  `convert_gguf.sh`, Ollama `Modelfile`, and `README.md`.
- **Fused 3D expert export & router-safe GGUF scripts (`mixturekit export --fused-experts --gguf-script`)**:
  - `export_native(..., fused_experts=True)` stream-stacks expert weights per layer into
    transformers 5.x native fused 3D tensors (`*.experts.gate_up_proj`, `*.experts.down_proj`),
    verified end-to-end by `--verify`.
  - `export_native(..., write_gguf_script=True)` and `gguf_quantization_plan(...)` emit
    router-safe `llama.cpp` conversion/quantization scripts pinning router gates to FP32
    (`--tensor-type ffn_gate_inp=f32`) plus Ollama `Modelfile` and MLX conversion commands.
- **Dynamic nucleus routing (`router_top_p`) & capacity-factor dropping (`expert_capacity_factor`)**:
  BTX and Traditional routers now support dynamic top-p probability mass selection
  (`router_top_p` in `(0.0, 1.0]`, keeping at least 1 expert per token) and Switch-style
  per-expert token capacity caps (`expert_capacity_factor > 0.0` with deterministic stable
  sorting), configurable in build YAML or at runtime via `model.set_router_top_p(...)` and
  `model.set_expert_capacity_factor(...)`.
- **Fast router calibration (`mixturekit calibrate` / `MixtureKit.calibrate`)**:
  Closed-form, gradient-free router calibration (`ridge` and `prototype` solvers on
  per-expert calibration prompts or build-config `positive_prompts`) to specialize routers
  in a single forward pass without GPU gradient training, or as a warm-start before
  `mixturekit train`.
- **Expert utilization analysis & pruning (`mixturekit prune` / `MixtureKit.prune`)**:
  Analyze per-expert routing load (`analyze_experts`) and drop dead or explicitly selected
  experts (`prune_experts`) from `traditional` and `btx` checkpoints, streaming compacted
  safetensors shards with contiguously re-indexed experts, sliced router rows, and updated
  metadata (`--dry-run` and `--json` supported).
- **Pre-flight inspection & environment diagnostics**:
  - `mixturekit build --dry-run` validates build configs and estimates total/active
    parameter counts, disk footprint, shard count, peak streaming RAM, and native export
    eligibility without downloading or loading weights.
  - `mixturekit inspect` inspects YAML build configs (meta-device skeletons) and merged
    checkpoints (safetensors headers only, zero tensor reads), with `--json` output.
  - `mixturekit doctor` checks Python, PyTorch, CUDA/MPS/CPU devices, transformers version,
    optional extras (`train`, `bench`, `vis`), and Hugging Face Hub auth (`--json` supported).
  - `mixturekit upgrade` CLI command for atomic in-place checkpoint upgrades with automatic
    `base_model_class` detection on current checkpoints.
- **DeepSeek-V3 auxiliary-loss-free load balancing (`router_bias_update_speed`)**:
  Dynamically adjusts per-expert routing biases during training to balance expert load
  without introducing auxiliary loss gradient interference.
- **ST-MoE router z-loss (`router_z_loss_coef`)**: Stabilizes router logits during training
  in both built-in `outputs.loss` and external trainers via `MixtureKit.training.moe_loss_function`,
  with runtime control via `model.set_router_z_loss_coef(...)`.
- **Always-active shared expert (`shared_expert`)**: Traditional MoEs can attach a
  designated expert (`int` index, `expert_name`, `model_id`) or `"average"` MLP gated by a
  zero-initialized `shared_expert_gate`, trained automatically by `mixturekit train` and
  natively exportable to `Qwen2MoeForCausalLM`.
- **FP32 shared-weight merging strategies (`shared_weights`)**: Non-routed parameters now
  accumulate in float32 before casting to target dtype, supporting weighted `average`,
  `base` (`base_expert`), `slerp` (`slerp_t`), `task_arithmetic`, `ties`, and `dare_ties`
  (`dare_drop_rate`, `merge_seed`, `ties_density`, `ties_scale` / `merge_scale`, optional
  `base_model`).
- **Semantic and deterministic router initialization (`router_init`)**: Initialize and persist
  `*.gate.weight` tensors directly in merged checkpoints using `uniform`, seeded `random`
  (`router_seed`), or prompt-guided `cheap_embed` / `hidden` centroids (`positive_prompts`,
  `negative_prompts`, `negative_prompt_weight`).
- **Expanded native export & verification (`mixturekit export --verify`)**:
  - Added native export targets for **`Qwen2MoeForCausalLM`** (preserving `shared_expert` or
    writing a zeroed minimal shared expert for exact parity) and **`GraniteMoeForCausalLM`**
    (streaming stacked `input_linear` / `output_linear` tensors per layer), alongside
    `MixtralForCausalLM` and `Qwen3MoeForCausalLM`.
  - `--verify` (`export_native(..., verify=True)`) validates staged exports on the `meta`
    device under native transformers (`trust_remote_code=False`) with zero missing or
    unexpected keys before atomically committing the output directory.
- **Routing health diagnostics & structured exports**:
  - `RoutingTrace.layer_entropy()`, `mean_entropy()`, `token_entropy()`, and `summary()`
    report normalized Shannon entropy, load imbalance CV, and dead-expert warnings across
    the CLI, Python API, and Streamlit visualizer app.
  - Added `--json` and `--csv` export flags to `mixturekit visualize` (`trace.to_json()` /
    `trace.to_csv()`).
- **Practitioner recipes, cookbook notebooks & PEP 561 typing**:
  - Added `examples/huggingface_cookbook_mixturekit_trl.ipynb` (*Compose, Calibrate, Train,
    Inspect, and Deploy a Mixture-of-Experts with MixtureKit & TRL* — dry-run → TIES +
    `cheap_embed` build → Ridge calibration → TRL `SFTTrainer` + `moe_loss_function` +
    DeepSeek-V3 balancing → routing audit → `prune_experts` → verified native export with
    GGUF script → `generate_serving_bundle`).
  - Added `examples/unsloth_to_mixturekit_gguf.ipynb` (Unsloth specialist LoRA fine-tuning →
    MixtureKit TIES + `cheap_embed` MoE → Ridge calibration → routing diagnostics →
    native `Qwen3MoeForCausalLM` export → `llama.cpp` GGUF & Ollama).
  - Added `examples/ablation_matrix.yaml` (Traditional average vs. TIES + Ridge, BTX, and
    BTS sweep) and `examples/upcycle_qwen3.yaml` (Qwen3-0.6B dense-to-MoE upcycling reference).
  - Added flagship configs `examples/configs/vlm_gemma3_moe.yaml`,
    `examples/configs/lora_to_moe_qwen3.yaml`,
    `examples/configs/qwen3_3x_coder_math_chat.yaml`,
    `examples/configs/qwen2_shared_expert.yaml`, and domain-tagged prompt corpus
    `examples/corpus_prompts.yaml`.
  - Added `MixtureKit/py.typed` package marker and verified compatibility across
    `transformers` 4.52–5.27+.

### Changed

- Top-1 routing (`num_experts_per_tok: 1`) now defaults `norm_topk_prob` to `false` (Switch
  Transformer weighting) so language modeling loss provides non-zero gradients to routers;
  exporting top-1 checkpoints to Mixtral or Granite-MoE emits a warning because those native
  architectures always renormalize top-k probabilities.
- `mixturekit push` automatically refreshes unmodified auto-generated model cards (tracked
  via digest) while preserving user-edited cards, excludes DeepSpeed/optimizer artifacts
  (including `zero_to_fp32.py`), and refuses `--private` uploads to existing public repos.
- `mixturekit build` validates `model_type`, `experts`, `num_experts_per_tok`, and YAML
  null values eagerly before loading configs or weights.

### Fixed

- **Atomic checkpoint upgrades & exports**: `upgrade_checkpoint` and `export_native` now
  stage safetensors, JSON files, and modeling scripts atomically before replacing targets or
  removing obsolete `.py` files, preventing partial/corrupted checkpoints on failure.
- **Multi-GPU BTS `device_map="auto"` & KV-cache correctness**: Aligned tensors across hub
  and expert stream devices, added BTS shared-state cleanup, and fixed cache reconstruction.
- **LoRA + router training reliability**: Preserved exact router, `shared_expert_gate`, and
  BTS stitch module paths in `modules_to_save`, avoided unsafe FP32 casting under
  DeepSpeed/FSDP, and fixed cross-device aux/z-loss aggregation and empty-target batches in
  `moe_loss_function`.
- **Streaming weight mapping & tied embeddings**: Preserved unprefixed top-level keys (such
  as `lm_head.weight`), respected `_tied_weights_keys` when `tie_word_embeddings` is enabled,
  handled extended vocabularies with per-row normalization in FP32 merges, and rejected
  unsafe or colliding `model_type` names.
- **Routing trace & benchmark accuracy**: Fixed slow-tokenizer token alignment in
  `trace_routing`, stopped multiplying non-fraction metrics (such as perplexity or BLEU) by
  100 in `mixturekit benchmark`, and escaped Markdown table cells in model cards and
  benchmark reports.

## [1.1.1] - 2026-10-15

### Changed

- Added citation for the ACL 2026 System Demonstrations paper (`2026.acl-demo.15`).
- Updated installation instructions for PyPI (`pip install mixturekit`) and polished README
  branding and tutorial links.

## [1.1.0] - 2026-10-15

### Added

- Full `mixturekit` CLI (`build`, `train`, `visualize`, `card`, `push`, `export`, `benchmark`).
- Native export of traditional Llama/Mistral and Qwen3 MoEs to `MixtralForCausalLM` and
  `Qwen3MoeForCausalLM` for GGUF / llama.cpp, vLLM, SGLang, and MLX.
- Interactive routing visualizer app, Hugging Face Space template, inline notebook HTML view,
  and 15-minute Colab notebook (`examples/build_your_own_moe.ipynb`).
- `lm-evaluation-harness` benchmarking (`mixturekit benchmark`), Sphinx documentation site,
  and transformers 5 / Gemma 3 / Gemma 4 / Qwen 3.5 support.

### Fixed

- Excluded padding tokens from load-balancing loss computation and defaulted builds to
  `bfloat16` with Python 3.13 support.
