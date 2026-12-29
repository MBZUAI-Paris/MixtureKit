# Older models and limitations

## Models built with earlier versions

Models merged with MixtureKit before version 1.1 carry modeling files generated for
transformers 4.52 and do not load with recent transformers versions. Upgrade them atomically
in place: the weights are kept (BTX shards are untouched; traditional MoE weights are renamed
to the current layout; missing BTS stitch layers are added), and shard indices are rebuilt
when needed.

```bash
mixturekit upgrade models_merge/gemmax --base-model-class Gemma3ForCausalLM
```

Or in Python:

```python
from MixtureKit import upgrade_checkpoint

upgrade_checkpoint("models_merge/gemmax", base_model_class="Gemma3ForCausalLM")
```

`base_model_class` is the transformers causal LM class of the experts, e.g.
`Qwen3ForCausalLM` or `LlamaForCausalLM` (`Gemma3ForCausalLM` for Gemma 3, multimodal
included). The weights are checked against the upgraded model on the `meta` device before
any file is changed.

On a model already in the current layout (e.g. built from a development version), you can omit
`--base-model-class` on the CLI; MixtureKit refreshes the modeling files and legacy RoPE
fields atomically.

## Known limitations

- BTS with Gemma 4: only the hub's per-layer embeddings are kept, and the expert streams use
  the hub's per-layer inputs, so an expert stream differs slightly from its original model.
- BTS needs `input_ids` (`inputs_embeds` alone are not supported).
- BTS with `device_map="auto"` across several GPUs: expert layers align inputs/outputs
  automatically across devices, though placing a hub layer and its `model.expert_layers.N`
  on the same GPU avoids cross-device copies.
- trl 1.15 and later require Triton (Linux) for training; on macOS/Windows `mixturekit[train]`
  pins `trl<1.15`.
