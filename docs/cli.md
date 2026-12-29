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
mixturekit visualize MODEL [--text TEXT] [--html FILE] [--json FILE] [--csv FILE]
                           [--device cuda|mps|cpu] [--port 8501]
mixturekit card MODEL [--repo-id ORG/NAME]
mixturekit push MODEL ORG/NAME [--private]
mixturekit export MODEL OUTPUT [--verify]
mixturekit benchmark CONFIG.yaml
```

`build`
: Merges the experts described in the YAML file (see {doc}`configuration`) and saves the
  configuration it was built from, with the datatype used, as `mixturekit_config.json`.
  `--dry-run` validates the configuration and prints estimated parameter counts, disk size,
  shard count, peak streaming RAM, and export eligibility without downloading or loading
  weights. `--push-to-hub` uploads the result.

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

`visualize`
: Opens the routing app, or with `--text`, `--html`, `--json`, or `--csv` prints the share
  of every expert plus routing entropy, load imbalance CV, and dead-expert warnings, and
  writes the requested view/export files (see {doc}`visualizer`). Needs `mixturekit[vis]`
  for the app.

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
  Mixtral, Qwen2-MoE, Qwen3-MoE or Granite-MoE model (see {doc}`export`). `--verify`
  checks that the exported checkpoint loads natively with zero missing/unexpected keys
  before committing the output directory.

`benchmark`
: Scores merged models and their experts with lm-evaluation-harness (see {doc}`benchmark`).
  Needs `mixturekit[bench]`.
