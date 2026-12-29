# Export to Mixtral, Qwen2-MoE, Qwen3-MoE, Granite-MoE, OLMoE and GGUF

A **traditional** MoE of Llama, Mistral, Qwen2, Qwen3 or Granite experts maps directly to a
native transformers MoE architecture. `mixturekit export` writes it as that native model
(atomically staged before replacing the target directory):

| Experts | `--target` | Native model | Notes |
| --- | --- | --- | --- |
| Llama, Mistral | `mixtral` | `MixtralForCausalLM` | `w1`/`w2`/`w3` expert layout |
| Qwen2 | `qwen2_moe` | `Qwen2MoeForCausalLM` | Exports `shared_expert` when enabled, or a zeroed minimal shared expert for exact parity |
| Qwen3 | `qwen3_moe` | `Qwen3MoeForCausalLM` | `mlp.gate` and `mlp.experts.N.*` layout |
| Granite | `granite_moe` | `GraniteMoeForCausalLM` | Streams stacked `input_linear` / `output_linear` per layer |
| Llama, Qwen3 | `olmoe` | `OlmoeForCausalLM` | Explicit OLMoE target (`--target olmoe`); `mlp.gate` + `mlp.experts.N.*` with automatic QK-norm adaptation |

```bash
mixturekit export models_merge/llama3moe llama3moe-mixtral --verify --verify-logits --gguf-script
# Explicitly export Llama or Qwen3 experts to native OLMoE:
mixturekit export models_merge/qwen3moe qwen3moe-olmoe --target olmoe --verify --verify-logits
# For transformers 5.x native fused 3D expert tensors:
mixturekit export models_merge/llama3moe llama3moe-mixtral-fused --verify --fused-experts
```

```python
from MixtureKit.export import export_native, gguf_quantization_plan

export_native(
    "models_merge/llama3moe",
    "llama3moe-mixtral",
    target=None,              # optional override: "mixtral", "qwen2_moe", "qwen3_moe", "granite_moe", "olmoe"
    verify=True,              # meta-device key & shape verification under trust_remote_code=False
    verify_logits=True,       # forward-pass numerical logit parity check against the source MoE
    fused_experts=False,      # True writes transformers 5.x fused 3D expert tensors
    write_gguf_script=True,   # writes router-safe convert_to_gguf.sh and Ollama Modelfile
)
```

With `--target` (`target=...`), you can override the auto-detected target architecture when
multiple native formats are compatible (for example, exporting a compatible traditional MoE to
`--target olmoe` for `OlmoeForCausalLM` or `--target mixtral` for `MixtralForCausalLM`).

With `--verify` (`verify=True`), MixtureKit loads the staged export via native transformers
(`trust_remote_code=False`) on the `meta` device and confirms zero missing or unexpected keys
before committing to the output directory.

With `--verify-logits` (`verify_logits=True`), MixtureKit loads both the source MixtureKit
checkpoint (`trust_remote_code=True`) and the staged native checkpoint
(`trust_remote_code=False`) on CPU, runs a deterministic forward pass, and verifies numerical
logit parity (`max_abs_diff <= 1e-4` in FP32, `<= 1e-2` in lower precision) before atomically
committing the output directory.

With `--fused-experts` (`fused_experts=True`), MixtureKit stream-stacks expert weights per
layer into transformers 5.x native fused 3D tensors (`*.experts.gate_up_proj` of shape
`[E, 2*I, H]` and `*.experts.down_proj` of shape `[E, H, I]`) instead of the default portable
per-expert layout.

The exported model computes the same outputs in transformers (4.52–5.27+, whichever version
exported it; use the default portable layout for cross-version 4.x/5.x and llama.cpp
compatibility), loads without `trust_remote_code` and works with the tools that support these
architectures, such as llama.cpp (GGUF), vLLM, SGLang and MLX.

Train the routers first (see {doc}`training`) or initialize them with `router_init: cheap_embed`
/ `hidden` (see {doc}`configuration`): a fresh merge with `router_init: none` does not store its
routers (they are random at every load), so it is refused. The output directory must be new,
empty, or a previous export, which is replaced.

## Auditing router quantization sensitivity (`mixturekit audit-quant`)

Before quantizing an MoE checkpoint to INT4/INT8 or GGUF, run `mixturekit audit-quant` (or
`MixtureKit.quant_audit.audit_quantization`) to measure how much protecting router gates in
FP32 (`--tensor-type ffn_gate_inp=f32`) preserves routing stability and next-token logits:

```bash
mixturekit audit-quant models_merge/qwen3_lora_moe_cal --bits 4 --group-size 64 \
    --prompts examples/corpus_prompts.yaml
```

```python
from MixtureKit import audit_quantization

report = audit_quantization(
    "models_merge/qwen3_lora_moe_cal",
    ["Write a Python binary search.", "Solve 2x + 5 = 17."],
    bits=4,
    group_size=64,
)
print(report["markdown"])
```

The auditor loads the model once in `eval()` mode, applies symmetric per-group (or per-row when
`group_size <= 0`) fake quantization at `bits` ∈ `{2, 3, 4, 8}`, and compares three
configurations while restoring the original weights in a `try/finally` block:

1. **Baseline**: full-precision checkpoint.
2. **Router-Safe (`experts_only` / `ffn_gate_inp=f32`)**: quantizes non-router `nn.Linear`
   layers while keeping router gates (`*.gate.weight`, `*.shared_expert_gate.weight`,
   `*.stitches.*`), embeddings, and `lm_head` unquantized.
3. **Naive (`all_including_routers`)**: quantizes router gates alongside all other linear
   layers.

The returned report quantifies `logit_mse`, `logit_kl`, `top1_token_agreement`,
`routing_flip_rate`, `mean_entropy`, `entropy_delta`, and `router_protection_benefit`
(`flip_rate_reduction`, `kl_reduction`, `top1_agreement_gain`), along with an actionable
`llama-quantize --tensor-type ffn_gate_inp=f32` recommendation.

## Out-of-tree vLLM plugin (`MixtureKit.vllm_plugin`)

For **native-exported** Traditional MoEs (`mixturekit export`), vLLM uses its built-in fused
MoE kernels without `--trust-remote-code`. For **non-exportable** MixtureKit checkpoints—such
as **BTX**, **BTS**, **heterogeneous-width Traditional MoEs** (`expert_intermediate_sizes`),
and **VLM** MixtureKit checkpoints—MixtureKit ships an out-of-tree vLLM general plugin
registered via Python entry points:

```toml
[project.entry-points."vllm.general_plugins"]
mixturekit = "MixtureKit.vllm_plugin:register"
```

When both `MixtureKit` and `vllm` are installed, enable the plugin at launch with
`VLLM_PLUGINS=mixturekit` (no vLLM fork or hard `vllm` dependency in MixtureKit):

```bash
VLLM_PLUGINS=mixturekit vllm serve models_merge/qwen3_hetero_cal \
    --port 8000 --tensor-parallel-size 1 --trust-remote-code
```

```python
from MixtureKit.vllm_plugin import register, vllm_serve_command

register()  # registers MixtureKitForCausalLM (MixtureKitVllmForCausalLM) with vLLM's ModelRegistry
cmd = vllm_serve_command("models_merge/qwen3_hetero_cal", port=8000, tensor_parallel_size=1)
```

`mixturekit serve-config` automatically exports `VLLM_PLUGINS=mixturekit` inside
`serve_vllm.sh` whenever the target checkpoint requires custom MixtureKit modeling code
(unexported/heterogeneous Traditional, BTX, BTS, or VLM).

## GGUF, llama.cpp, Ollama, and serving bundles

Pass `--gguf-script` (`write_gguf_script=True`) to `mixturekit export` (or call
`gguf_quantization_plan(model_dir, quant="Q4_K_M")`) to generate a router-safe
`convert_to_gguf.sh` script and an Ollama `Modelfile` inside the exported directory.
Router gates are pinned to FP32 (`--tensor-type ffn_gate_inp=f32`) so 4-bit/5-bit
quantization does not distort or collapse expert routing:

```bash
python llama.cpp/convert_hf_to_gguf.py llama3moe-mixtral --outfile llama3moe.gguf --outtype bf16
llama.cpp/build/bin/llama-quantize --tensor-type ffn_gate_inp=f32 llama3moe.gguf llama3moe-Q4_K_M.gguf Q4_K_M
llama.cpp/build/bin/llama-cli -m llama3moe-Q4_K_M.gguf -p "Hello"
```

To generate a complete deployment directory for **vLLM**, **SGLang**, **OpenAI-compatible
FastAPI** (with a live `/v1/routing` endpoint that works even for BTX and BTS), and
**Ollama / llama.cpp**, run `mixturekit serve-config`:

```bash
mixturekit serve-config llama3moe-mixtral deploy/llama3moe --quant Q4_K_M --port 8000 --tp 1
```

```python
from MixtureKit.serve import generate_serving_bundle

bundle = generate_serving_bundle(
    "llama3moe-mixtral",
    "deploy/llama3moe",
    quant="Q4_K_M",
    port=8000,
    tensor_parallel_size=1,
)
```

The weights are written tensor by tensor, like a merge.

## Limitations

- BTX models (one router per projection) and BTS models (every expert runs) have no native
  equivalent and cannot be exported; neither can heterogeneous-width Traditional MoEs
  (`expert_intermediate_sizes` with differing widths—native Mixtral, Qwen2-MoE, Qwen3-MoE,
  Granite-MoE, and OLMoE require a single uniform `intermediate_size`), experts of unsupported
  families (e.g. Gemma 3), or multimodal `preserve_vision: true` VLM wrappers (which carry a
  vision tower and multimodal projector). Serve those checkpoints via
  `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`, `serve_fastapi.py` from
  `mixturekit serve-config`, or MixtureKit's out-of-tree vLLM plugin
  (`VLLM_PLUGINS=mixturekit`).
- `shared_expert` is only supported when exporting to `Qwen2MoeForCausalLM`.
- Llama experts with biases in their projections, and Qwen3 experts with
  `use_sliding_window` / `sliding_attention`, are refused.
- Top-1 routing (`num_experts_per_tok: 1`, `norm_topk_prob: false`) preserves Switch Transformer
  probabilities in MixtureKit, Qwen2-MoE, Qwen3-MoE and OLMoE, while Mixtral and Granite-MoE
  always renormalize top-k weights (`export_native` emits a warning when exporting top-1 to
  Mixtral or Granite-MoE).
- `OlmoeForCausalLM` (`--target olmoe`) requires a transformers version that includes
  `OlmoeConfig` / `OlmoeForCausalLM`.
- llama.cpp itself ignores Mistral's sliding window and only supports SiLU Llama
  projections, as for the dense models; Qwen3 experts with `attention_bias` export for
  transformers but do not load in llama.cpp.
