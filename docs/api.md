# API

## Building and upcycling

```{eval-rst}
.. autofunction:: MixtureKit.build_moe

.. autofunction:: MixtureKit.upgrade_checkpoint

.. py:module:: MixtureKit.upcycle

.. autofunction:: MixtureKit.upcycle.upcycle_dense_to_moe
```

`build_moe` supports heterogeneous expert widths (`expert_intermediate_sizes`, automatically
detected from each expert's `intermediate_size` when composing Traditional MoEs with differing
MLP widths), multimodal VLM composition (`preserve_vision: true` to preserve vision towers and
multimodal projectors for `AutoModelForImageTextToText`), FP32 shared merging including
Multi-SLERP (`shared_weights: "multi_slerp"`), DELLA-MagPrune (`shared_weights: "della"`),
and activation-aware RegMean (`shared_weights: "activation"` with `calibration_prompts`),
cross-tokenizer vocabulary alignment (`align_vocabularies: true`), softmax-before-top-k
routing (`routing_strategy: "softmax_topk"`), and vectorized batched expert dispatch
(`use_batched_experts: true`). See {doc}`configuration` for the full schema and flagship
recipes.

## Inspection and diagnostics

```{eval-rst}
.. automodule:: MixtureKit.inspect
   :members: inspect_config, inspect_checkpoint, inspect_target, doctor_report, format_inspect_report, format_doctor_report
```

## Routing

```{eval-rst}
.. automodule:: MixtureKit.routing
   :members: load_model, trace_routing, trace_generation, RoutingTrace, GenerationRoutingTrace, trace_corpus, RoutingCorpus, expert_names, available_devices, default_device

.. automodule:: MixtureKit.routing_adapters
   :members: RoutingAdapter, MixtureKitBTSAdapter, MixtureKitBTXTraditionalAdapter, NativeHFMoeAdapter, GenericPyTorchMoeAdapter, compute_routing_weights, register_routing_adapter, unregister_routing_adapter, list_routing_adapters, detect_routing_adapter
```

Key `RoutingTrace` diagnostics and comparison methods include `RoutingTrace.compare()` (token
flip rate, entropy and load-imbalance CV deltas, and recovered dead experts between two traces),
`RoutingTrace.compare_html()` (self-contained side-by-side HTML diff card),
`RoutingTrace.to_studio_json()` / `RoutingTrace.from_studio_json()` (unified schema shared
with MixtureKit Studio's drag-and-drop JSON importer), and
`RoutingTrace.coactivation_matrix()` (symmetric `(E, E)` expert pair co-activation rates, also
included in `RoutingTrace.summary()`). `trace_routing()` and `trace_generation()` use
`detect_routing_adapter()` so they work universally across MixtureKit merges, exported native
checkpoints, native Hugging Face MoEs (Mixtral, Qwen2/3-MoE, OLMoE, DeepSeek-V2/V3, Granite-MoE,
etc.), and custom PyTorch MoEs. `trace_corpus()` returns a `RoutingCorpus` with
`specialization_matrix()`, `domain_purity()`, `mean_entropy()`, `expert_share()`,
`dead_experts()`, `coactivation_matrix()`, `summary()`, `to_report_html()`, `to_json()`, and
`to_csv()`. See {doc}`visualizer` for single-prompt, generation, corpus report, and comparison
usage examples.

## MixtureKit Studio

```{eval-rst}
.. py:module:: MixtureKit.studio_api

.. py:function:: MixtureKit.studio_api.create_app(default_model: Optional[str] = None, compare_model: Optional[str] = None, device: Optional[str] = None, lock_model: Optional[bool] = None, demo_prompts: Optional[List[Dict[str, str]]] = None, max_cached_models: int = 2) -> Any

   Create the FastAPI application backing **MixtureKit Studio** (React/TypeScript routing
   workbench with instant layer scrubbing, live SteerMoE sliders, Before-vs-After diff,
   Domain Specialization heatmap, 1-click PNG Social Card export, and ``/api/health``).

   Reads ``MIXTUREKIT_MODEL``, ``MIXTUREKIT_COMPARE_MODEL``, ``MIXTUREKIT_DEVICE``,
   ``MIXTUREKIT_LOCK_MODEL``, and ``MIXTUREKIT_DEMO_PROMPTS`` from the environment when
   arguments are omitted, and serves the pre-built React bundle from
   ``MixtureKit/_studio_dist`` when present.

   :param default_model: Optional local directory or Hub id to pre-load on startup.
   :param compare_model: Optional second model for Before-vs-After routing diff.
   :param device: Compute device (``"cuda"``, ``"mps"``, or ``"cpu"``).
   :param lock_model: When ``True``, restricts requests to ``{default_model, compare_model}`` and pins the device.
   :param demo_prompts: Optional list of ``{"label": str, "text": str}`` prompt chips.
   :param max_cached_models: Maximum number of ``(model, tokenizer)`` pairs kept in the LRU cache (default ``2``).
   :returns: Configured ``fastapi.FastAPI`` application instance (requires ``mixturekit[studio]`` or ``mixturekit[vis]``).

.. py:function:: MixtureKit.studio_api.run_studio(default_model: Optional[str] = None, *, compare_model: Optional[str] = None, device: Optional[str] = None, host: str = '127.0.0.1', port: int = 7860, lock_model: Optional[bool] = None, demo_prompts: Optional[List[Dict[str, str]]] = None, max_cached_models: int = 2, log_level: str = 'info') -> None

   Launch **MixtureKit Studio** using ``uvicorn`` on ``host:port``.

   :param default_model: Optional local directory or Hub id to pre-load.
   :param compare_model: Optional second model for Before-vs-After routing diff.
   :param device: Compute device (``"cuda"``, ``"mps"``, or ``"cpu"``).
   :param host: Network interface to bind (default ``"127.0.0.1"``).
   :param port: TCP port to listen on (default ``7860``).
   :param lock_model: Lock the pre-loaded checkpoint against client-side switching.
   :param demo_prompts: Optional list of ``{"label": str, "text": str}`` prompt chips.
   :param max_cached_models: Maximum number of cached models (default ``2``).
   :param log_level: Uvicorn log level (default ``"info"``).
```

`create_app` is also lazily re-exported at top level as `MixtureKit.create_studio_app`
(without importing `fastapi` until accessed). Launch from the CLI via
`mixturekit studio [MODEL]` or `mixturekit visualize MODEL` (see {doc}`visualizer` and
{doc}`cli`).

## Model cards and the Hub

```{eval-rst}
.. automodule:: MixtureKit.hub
   :members: model_card, write_model_card, push_to_hub
```

## Export and serving

```{eval-rst}
.. automodule:: MixtureKit.export
   :members: export_native, native_config, gguf_quantization_plan
```

`export_native` and `native_config` support native targets `MixtralForCausalLM` (`mixtral`),
`Qwen2MoeForCausalLM` (`qwen2_moe`), `Qwen3MoeForCausalLM` (`qwen3_moe`),
`GraniteMoeForCausalLM` (`granite_moe`), and `OlmoeForCausalLM` (`olmoe`). Pass `target=...`
to override target auto-detection, `verify=True` for `meta`-device key/shape validation, and
`verify_logits=True` for end-to-end forward-pass numerical logit equivalence verification.
See {doc}`export`.

```{eval-rst}
.. automodule:: MixtureKit.serve

.. py:function:: MixtureKit.serve.generate_serving_bundle(model_dir: str, output_dir: str, *, quant: str = 'Q4_K_M', port: int = 8000, tensor_parallel_size: int = 1) -> dict

   Generate a ready-to-run production serving directory tailored to ``model_dir``.

   Inspects ``config.json`` (``moe_method``, ``architectures``, ``base_model_class``,
   ``num_experts``, ``num_experts_per_tok``) and writes ``README.md``,
   ``serve_vllm.sh``, ``serve_sglang.sh``, OpenAI-compatible ``serve_fastapi.py``
   (with ``/v1/chat/completions``, ``/v1/routing``, and ``/health`` across Traditional,
   BTX, and BTS), plus router-safe ``convert_gguf.sh`` and an Ollama ``Modelfile``
   for native-exported or export-eligible traditional MoEs.

   :param model_dir: Local directory of the MixtureKit or native exported MoE model.
   :param output_dir: Destination directory for the generated serving bundle.
   :param quant: Target ``llama.cpp`` GGUF quantization type (default ``"Q4_K_M"``).
   :param port: HTTP serving port for vLLM, SGLang, and FastAPI (default ``8000``).
   :param tensor_parallel_size: Tensor parallel degree for vLLM / SGLang (default ``1``).
   :returns: Dictionary with ``output_dir``, ``model_kind``, ``export_target``, and ``files_written``.

.. automodule:: MixtureKit.vllm_plugin
   :members: PLUGIN_NAME, PLUGIN_ARCHITECTURE, PLUGIN_ENTRYPOINT, PLUGIN_MODEL_CLASS, is_vllm_available, get_supported_architectures, register, MixtureKitVllmForCausalLM, vllm_serve_command
```

`MixtureKit.vllm_plugin` is also registered automatically via the
`[project.entry-points."vllm.general_plugins"]` entry point
(`mixturekit = "MixtureKit.vllm_plugin:register"`), and `register` is re-exported at top level
as `MixtureKit.register_vllm_plugin`. See {doc}`export`.

## Quantization sensitivity auditing

```{eval-rst}
.. automodule:: MixtureKit.quant_audit
   :members: audit_quantization, fake_quantize_tensor, fake_quantize_mxfp4, format_quant_audit_markdown
```

`audit_quantization` and `fake_quantize_mxfp4` are also exported at top level from
`MixtureKit` and power `mixturekit audit-quant` (supporting both symmetric integer
`quant_format="int"` and OCP Microscaling FP4 `quant_format="mxfp4"`). See {doc}`export` and
{doc}`cli`.

## Test-time expert steering (SteerMoE)

```{eval-rst}
.. automodule:: MixtureKit.steer
   :members: discover_behavioral_experts, expert_steering, steered_generate
```

`discover_behavioral_experts`, `expert_steering`, and `steered_generate` are also exported at
top level from `MixtureKit` and power `mixturekit steer` and the live Streamlit steering
sliders in `mixturekit visualize`. See {doc}`visualizer` and {doc}`cli`.

## Delta-SVD expert compression (D²-MoE)

```{eval-rst}
.. py:module:: MixtureKit.compress

.. py:function:: MixtureKit.compress.compress_experts_svd(model_dir: str, output_dir: str, *, rank: int = 16, base_strategy: str = 'mean', max_shard_size: Union[int, str] = 5368709120) -> Dict[str, Any]

   Compress a MixtureKit Traditional MoE checkpoint using D²-MoE / MoE-SVD Delta-SVD
   decomposition and write the compressed checkpoint atomically to ``output_dir``.

   Streams projection-by-projection so peak RAM stays bounded by a single projection
   matrix. For each routed layer and SwiGLU/GeGLU projection (``gate_proj``, ``up_proj``,
   ``down_proj``), computes a shared base weight ``W_base`` (``base_strategy="mean"`` or
   ``"expert_0"``) and rank-``r`` truncated SVD delta factors ``(u, v)`` such that
   ``W_i ≈ W_base + u @ v``, writing ``base_mlp.<p>.weight`` and per-expert
   ``experts.<i>.<p>.u`` / ``experts.<i>.<p>.v`` tensors.

   :param model_dir: Local directory of the source Traditional MoE MixtureKit checkpoint.
   :param output_dir: Destination directory for the compressed checkpoint.
   :param rank: Target SVD truncation rank for per-expert deltas (integer ``>= 1``, default ``16``).
   :param base_strategy: Shared base weight strategy: ``"mean"`` or ``"expert_0"`` (default ``"mean"``).
   :param max_shard_size: Maximum size of each output safetensors shard (default ``5 GiB``).
   :returns: Dictionary with ``output_dir``, ``rank``, ``base_strategy``, ``num_experts``,
      ``num_layers``, ``original_expert_bytes``, ``compressed_expert_bytes``,
      ``expert_compression_ratio``, and ``mean_relative_error``.
```

`compress_experts_svd` is also exported at top level as `MixtureKit.compress_experts_svd` and
powers `mixturekit compress`. See {doc}`cli`.

## Progressive expert expansion

```{eval-rst}
.. py:module:: MixtureKit.expand

.. autofunction:: MixtureKit.expand.expand_experts
```

`expand_experts` is also exported at top level as `MixtureKit.expand_experts` and powers
`mixturekit expand`. See {doc}`cli`.

## Ablations and benchmarks

```{eval-rst}
.. automodule:: MixtureKit.ablation
   :members: run_ablation, default_variants, format_ablation_markdown

.. automodule:: MixtureKit.benchmark
   :members: run, count_parameters, main_metric
```

## Training

```{eval-rst}
.. automodule:: MixtureKit.training
   :members: moe_loss_function, load_balancing_weight, configure_router_balancing, mark_trained

.. py:class:: MixtureKit.training.RouterHealthCallback

   ``transformers.TrainerCallback`` for live routing telemetry during ``Trainer`` and TRL
   ``SFTTrainer`` runs. Periodically traces evaluation prompts and logs normalized routing
   entropy, load imbalance CV, per-expert load shares, and dead-expert warnings to active
   logging backends (e.g. Weights & Biases, TensorBoard, console).
```

## Router calibration

```{eval-rst}
.. automodule:: MixtureKit.calibrate
   :members: calibrate_routers
```

## Expert analysis, pruning, and consolidation

```{eval-rst}
.. automodule:: MixtureKit.prune
   :members: analyze_experts, prune_experts, merge_redundant_experts
```

`analyze_experts`, `prune_experts`, and `merge_redundant_experts` (supporting `average`,
`slerp`, and Sub-MoE `subspace_svd` merging) are also exported at top level from `MixtureKit`
and power `mixturekit prune` and `mixturekit merge-experts`.
