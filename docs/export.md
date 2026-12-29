# Export to Mixtral, Qwen2-MoE, Qwen3-MoE, Granite-MoE and GGUF

A **traditional** MoE of Llama, Mistral, Qwen2, Qwen3 or Granite experts maps directly to a
native transformers MoE architecture. `mixturekit export` writes it as that native model
(atomically staged before replacing the target directory):

| Experts | Native model | Notes |
| --- | --- | --- |
| Llama, Mistral | `MixtralForCausalLM` | `w1`/`w2`/`w3` expert layout |
| Qwen2 | `Qwen2MoeForCausalLM` | Exports `shared_expert` when enabled, or a zeroed minimal shared expert for exact parity |
| Qwen3 | `Qwen3MoeForCausalLM` | `mlp.gate` and `mlp.experts.N.*` layout |
| Granite | `GraniteMoeForCausalLM` | Streams stacked `input_linear` / `output_linear` per layer |

```bash
mixturekit export models_merge/llama3moe llama3moe-mixtral --verify
```

```python
from MixtureKit.export import export_native

export_native("models_merge/llama3moe", "llama3moe-mixtral", verify=True)
```

With `--verify` (`verify=True`), MixtureKit loads the staged export via native transformers
(`trust_remote_code=False`) on the `meta` device and confirms zero missing or unexpected keys
before committing to the output directory.

The exported model computes the same outputs in transformers (4.52 to 5.x, whichever version
exported it), loads without `trust_remote_code` and works with the tools that support these
architectures, such as llama.cpp (GGUF), vLLM, SGLang and MLX.

Train the routers first (see {doc}`training`) or initialize them with `router_init: cheap_embed`
/ `hidden` (see {doc}`configuration`): a fresh merge with `router_init: none` does not store its
routers (they are random at every load), so it is refused. The output directory must be new,
empty, or a previous export, which is replaced.

## GGUF and llama.cpp

```bash
python llama.cpp/convert_hf_to_gguf.py llama3moe-mixtral --outfile llama3moe.gguf --outtype bf16
llama.cpp/build/bin/llama-quantize llama3moe.gguf llama3moe-Q4_K_M.gguf Q4_K_M
llama.cpp/build/bin/llama-cli -m llama3moe-Q4_K_M.gguf -p "Hello"
```

The weights are written tensor by tensor, like a merge.

## Limitations

- BTX models (one router per projection) and BTS models (every expert runs) have no native
  equivalent and cannot be exported; neither can experts of other families (e.g. Gemma 3).
- `shared_expert` is only supported when exporting to `Qwen2MoeForCausalLM`.
- Llama experts with biases in their projections, and Qwen3 experts with
  `use_sliding_window` / `sliding_attention`, are refused.
- Top-1 routing (`num_experts_per_tok: 1`, `norm_topk_prob: false`) preserves Switch Transformer
  probabilities in MixtureKit, Qwen2-MoE and Qwen3-MoE, while Mixtral and Granite-MoE always
  renormalize top-k weights (`export_native` emits a warning when exporting top-1 to Mixtral or
  Granite-MoE).
- llama.cpp itself ignores Mistral's sliding window and only supports SiLU Llama
  projections, as for the dense models; Qwen3 experts with `attention_bias` export for
  transformers but do not load in llama.cpp.
