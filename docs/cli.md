# Command line

```text
mixturekit build CONFIG.yaml [--output DIR] [--dtype bfloat16|float16|float32] [--no-streaming]
                             [--dry-run] [--push-to-hub ORG/NAME] [--private]
mixturekit inspect TARGET [--dtype bfloat16|float16|float32] [--json]
mixturekit upgrade MODEL [--base-model-class CLS]
mixturekit doctor [--json]
mixturekit calibrate MODEL [--data FILE] [--method ridge|prototype] [--ridge-alpha FLOAT]
                           [--output DIR] [--device cuda|mps|cpu] [--max-length 512] [--json]
mixturekit train CONFIG.yaml
mixturekit prune MODEL [--output DIR] [--drop EXPERT ...] [--prompts FILE]
                       [--threshold 0.01] [--device cuda|mps|cpu] [--dry-run] [--json]
mixturekit merge-experts MODEL [--output DIR] [--pairs A,B ...] [--prompts FILE]
                               [--num-merges 1] [--method average|slerp]
                               [--device cuda|mps|cpu] [--dry-run] [--json]
mixturekit audit-quant MODEL (--text TEXT | --prompts FILE) [--bits 2|3|4|8]
                             [--group-size 64] [--device cuda|mps|cpu] [--json]
mixturekit visualize MODEL [--compare MODEL_B] [--text TEXT] [--prompts-file FILE]
                           [--html FILE] [--json FILE] [--csv FILE]
                           [--device cuda|mps|cpu] [--port 8501]
mixturekit card MODEL [--repo-id ORG/NAME]
mixturekit push MODEL ORG/NAME [--private]
mixturekit export MODEL OUTPUT [--target TARGET] [--verify] [--verify-logits]
                               [--fused-experts] [--gguf-script]
mixturekit upcycle MODEL MODEL_TYPE [--num-splits 4] [--top-k 2] [--strategy importance|contiguous]
                                    [--shared-expert] [--router-init random|uniform|none]
                                    [--dtype bfloat16|float16|float32] [--output DIR] [--json]
mixturekit ablate CONFIG.yaml [--output DIR] [--device cuda|mps|cpu] [--json]
mixturekit serve-config MODEL OUTPUT [--quant Q4_K_M] [--port 8000] [--tp 1] [--json]
mixturekit benchmark CONFIG.yaml
```

`build`
: Merges the experts described in the YAML file (see {doc}`configuration`) — including
  heterogeneous-width Traditional MoE configs (`expert_intermediate_sizes` auto-detected per
  expert), multimodal VLM MoE configs (`preserve_vision: true`), zero-disk streaming
  LoRA-to-MoE configs (`base_model` + per-expert `adapter_id`), activation-aware RegMean
  merging (`shared_weights: activation` + `calibration_prompts`), `shared_weights: dare_ties`,
  and batched expert execution (`use_batched_experts: true`) — and saves the configuration it
  was built from, with the datatype used, as `mixturekit_config.json`. `--dry-run` validates
  the configuration and prints estimated parameter counts, disk size, shard count, peak
  streaming RAM, and export eligibility without downloading or loading weights.
  `--push-to-hub` uploads the result.

`inspect`
: Inspects a YAML build configuration (meta-device skeleton) or a merged model checkpoint
  (safetensors headers only, zero tensor reads), reporting parameter counts, active ratio,
  stored routers/stitches, transformers 4/5 portability, and export eligibility. Pass `--json`
  for machine-readable output.

`upgrade`
: Upgrades a merged model checkpoint in place to the current MixtureKit modeling files
  (see {doc}`upgrade`). Auto-detects `base_model_class` on current checkpoints; pass
  `--base-model-class` for pre-1.1 checkpoints.

`doctor`
: Checks Python, PyTorch, available devices (CUDA/MPS/CPU), transformers version,
  optional extras (`train`, `bench`, `vis`), and Hugging Face Hub authentication status.

`calibrate`
: Calibrates router weights in a single forward pass without gradient descent using
  closed-form `ridge` (L2-regularized via `--ridge-alpha`, default `1.0`) or `prototype`
  fitting on per-expert prompts from `--data` (JSON/YAML/JSONL) or the checkpoint's stored
  `positive_prompts`. Writes to `--output` (or updates the checkpoint in place) and persists
  calibrated `*.gate.weight` tensors ready for `mixturekit export`. Pass `--json` for
  machine-readable output.

`train`
: Trains the routers, `shared_expert_gate`, or stitch layers (see {doc}`training`).
  Needs `mixturekit[train]`.

`prune`
: Analyzes expert utilization and removes dead or explicitly selected experts from a
  `traditional` or `btx` checkpoint. Drop experts explicitly with `--drop EXPERT ...` or
  auto-detect dead experts below `--threshold` (default `0.01`) using `--prompts FILE`.
  Streams compacted safetensors shards with contiguously re-indexed experts and sliced
  router rows to `--output`. Pass `--dry-run` to preview the plan without writing files, or
  `--json` for machine-readable output.

`merge-experts`
: Consolidates redundant expert pairs in a `traditional` or `btx` checkpoint without
  discarding their weights (backed by `MixtureKit.prune.merge_redundant_experts`). Specify
  explicit disjoint comma-separated pairs with `--pairs A,B ...` (e.g. `--pairs 0,1`) or
  pass `--prompts FILE` to compute the average expert co-activation matrix via
  `trace_routing` and greedily merge the top `--num-merges` highest co-activating disjoint
  pairs. Merges expert tensors in FP32 via `average` (`0.5 * (A + B)`) or `slerp` (`t=0.5`),
  averages corresponding router gate rows, updates `expert_intermediate_sizes` (refusing
  mismatched-width pairs), and atomically streams compacted safetensors shards to `--output`.
  Supports `--dry-run` and `--json`.

`audit-quant`
: Audits router quantization sensitivity on a MixtureKit or native MoE checkpoint (backed by
  `MixtureKit.quant_audit.audit_quantization`). Pass `--text TEXT` or `--prompts FILE` (text,
  JSON, or YAML), plus `--bits` (`2`, `3`, `4`, or `8`, default `4`) and `--group-size`
  (default `64`). Applies symmetric per-group fake quantization and compares **Baseline (FP)**,
  **Router-Safe (`ffn_gate_inp=f32`)**, and **Naive (quantized routers)**, reporting
  `logit_mse`, `logit_kl`, `top1_token_agreement`, `routing_flip_rate`, `mean_entropy`,
  `entropy_delta`, and an actionable `llama-quantize --tensor-type ffn_gate_inp=f32`
  recommendation (see {doc}`export`). Supports `--device` and `--json`.

`visualize`
: Opens the routing app (optionally pre-loaded with `--compare MODEL_B` for side-by-side
  Before vs. After comparison), or runs headless CLI analysis:
  - With `--text`, `--html`, `--json`, or `--csv`: prints the share of every expert plus
    routing entropy, load imbalance CV, and dead-expert warnings, and writes the requested
    view/export files (see {doc}`visualizer`).
  - With `--prompts-file FILE` (YAML/JSON domain-tagged prompt corpus such as
    `examples/corpus_prompts.yaml`, or a plain list/text file of prompts): traces the full
    corpus via `trace_corpus()`, prints corpus-wide and per-domain expert shares, and writes
    a self-contained **interactive HTML Routing Report** (`--html report.html`, plus optional
    `--json` and `--csv`) with domain-by-expert specialization heatmaps and prompt filters.
  - With `--compare MODEL_B --text "..."`: computes a Before-vs-After routing diff (token
    flip rate, entropy and CV deltas, recovered dead experts) and writes a side-by-side
    comparison HTML.
  Needs `mixturekit[vis]` for the interactive Streamlit app.

`card`
: Writes the model card (`README.md`) of a merged model.

`push`
: Uploads a merged model with its card to the Hugging Face Hub. Untouched auto-generated
  cards are refreshed automatically while user-edited cards are preserved. Training state
  (checkpoints, optimizer, DeepSpeed files) and the local build configuration are excluded;
  the card holds the build configuration with local paths redacted. `--private` refuses to
  upload into an existing public repository.

`export`
: Writes a traditional MoE of Llama, Mistral, Qwen2, Qwen3 or Granite experts as a native
  Mixtral, Qwen2-MoE, Qwen3-MoE, Granite-MoE or **OLMoE** (`OlmoeForCausalLM`, via
  `--target olmoe` for Llama/Qwen3) model (see {doc}`export`). `--target` explicitly selects
  or overrides the native target architecture (`mixtral`, `qwen2_moe`, `qwen3_moe`,
  `granite_moe`, or `olmoe`). `--verify` checks on the `meta` device that the exported
  checkpoint loads natively with zero missing/unexpected keys before committing the output
  directory. `--verify-logits` runs a deterministic CPU forward pass through both the
  MixtureKit checkpoint and the exported native model (`trust_remote_code=False`) to verify
  numerical logit parity. `--fused-experts` writes transformers 5.x fused 3D expert tensors
  (`*.experts.gate_up_proj` and `*.experts.down_proj`). `--gguf-script` writes a router-safe
  `convert_to_gguf.sh` (pinning router gates to FP32) and an Ollama `Modelfile` inside the
  exported directory.

`upcycle`
: Sparse-upcycles a single dense causal LM checkpoint into a fine-grained `traditional`
  MoE by partitioning each MLP's intermediate neurons into `--num-splits` routed experts
  (default `4`, `--top-k 2`), using `importance` (FP32 L2-norm scoring + snake
  interleaving) or `contiguous` splitting. Pass `--shared-expert` to retain an
  always-active shared expert alongside the routed experts, `--router-init` (`random`,
  `uniform`, or `none`), `--dtype`, `--output`, and `--json` (see
  `examples/upcycle_qwen3.yaml`).

`ablate`
: Runs an automated multi-variant MoE ablation sweep from a YAML or JSON config (see
  `examples/ablation_matrix.yaml`), building and optionally calibrating each variant
  (Traditional, BTX, BTS), profiling routing health and forward latency, and writing
  `ablation.md`, `ablation.csv`, and `ablation.json` to `--output`. Pass `--device` and
  `--json` as needed.

`serve-config`
: Inspects a MixtureKit or native exported MoE checkpoint and generates a ready-to-run
  serving bundle in `OUTPUT`: `serve_vllm.sh` (automatically enabling MixtureKit's out-of-tree
  vLLM general plugin `VLLM_PLUGINS=mixturekit` / `MixtureKit.vllm_plugin:register` for
  unexported or heterogeneous Traditional, BTX, BTS, and VLM checkpoints), `serve_sglang.sh`,
  OpenAI-compatible `serve_fastapi.py` (with `/v1/chat/completions`, `/v1/routing`, and
  `/health` working for Traditional, BTX, and BTS), router-safe `convert_gguf.sh` + Ollama
  `Modelfile` (for native or export-eligible traditional MoEs), and `README.md`. Configure
  GGUF quantization (`--quant`, default `Q4_K_M`), HTTP port (`--port`, default `8000`),
  tensor parallel size (`--tp`, default `1`), and `--json`.

`benchmark`
: Scores merged models and their experts with lm-evaluation-harness (see {doc}`benchmark`).
  Needs `mixturekit[bench]`.
