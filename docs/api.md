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
multimodal projectors for `AutoModelForImageTextToText`), activation-aware RegMean shared
merging (`shared_weights: "activation"` with `calibration_prompts`), and vectorized batched
expert dispatch (`use_batched_experts: true`). See {doc}`configuration` for the full schema
and flagship recipes.

## Inspection and diagnostics

```{eval-rst}
.. automodule:: MixtureKit.inspect
   :members: inspect_config, inspect_checkpoint, inspect_target, doctor_report, format_inspect_report, format_doctor_report
```

## Routing

```{eval-rst}
.. automodule:: MixtureKit.routing
   :members: load_model, trace_routing, RoutingTrace, trace_corpus, RoutingCorpus, expert_names, available_devices, default_device
```

Key `RoutingTrace` diagnostics and comparison methods include `RoutingTrace.compare()` (token
flip rate, entropy and load-imbalance CV deltas, and recovered dead experts between two traces),
`RoutingTrace.compare_html()` (self-contained side-by-side HTML diff card), and
`RoutingTrace.coactivation_matrix()` (symmetric `(E, E)` expert pair co-activation rates, also
included in `RoutingTrace.summary()`). `trace_corpus()` returns a `RoutingCorpus` with
`specialization_matrix()`, `domain_purity()`, `mean_entropy()`, `expert_share()`,
`dead_experts()`, `coactivation_matrix()`, `summary()`, `to_report_html()`, `to_json()`, and
`to_csv()`. See {doc}`visualizer` for single-prompt, corpus report, and comparison usage
examples.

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
   :members: audit_quantization, fake_quantize_tensor, format_quant_audit_markdown
```

`audit_quantization` is also exported at top level as `MixtureKit.audit_quantization` and
powers `mixturekit audit-quant`. See {doc}`export` and {doc}`cli`.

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

`analyze_experts`, `prune_experts`, and `merge_redundant_experts` are also exported at top
level from `MixtureKit` and power `mixturekit prune` and `mixturekit merge-experts`.
