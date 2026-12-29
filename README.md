<p align="center">
  <img alt="MixtureKit logo" src="https://raw.githubusercontent.com/MBZUAI-Paris/MixtureKit/main/logo.png" width="150">
</p>

<h1 align="center">MixtureKit</h1>

<p align="center">
  <b>Turn the fine-tuned models and LoRA adapters you already have into one Mixture-of-Experts model.</b><br>
  Compose on a laptop · Calibrate or train routers · Inspect &amp; steer tokens live · Export natively to GGUF, vLLM &amp; MLX.
</p>

<p align="center">
  <a href="https://pypi.org/project/mixturekit/"><img alt="PyPI" src="https://img.shields.io/pypi/v/mixturekit"></a>
  <a href="https://github.com/MBZUAI-Paris/MixtureKit/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/MBZUAI-Paris/MixtureKit/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://mbzuai-paris.github.io/MixtureKit/studio/"><img alt="Interactive Studio Demo" src="https://img.shields.io/badge/Studio-Interactive%20Demo-10b981"></a>
  <a href="https://mbzuai-paris.github.io/MixtureKit/"><img alt="Docs" src="https://img.shields.io/badge/docs-online-blue"></a>
  <a href="https://aclanthology.org/2026.acl-demo.15/"><img alt="ACL 2026 Demo" src="https://img.shields.io/badge/ACL%202026-System%20Demonstrations-red"></a>
  <a href="https://arxiv.org/abs/2512.12121"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2512.12121-b31b1b"></a>
  <a href="https://github.com/MBZUAI-Paris/MixtureKit/blob/main/LICENSE"><img alt="License: BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-green"></a>
  <a href="https://colab.research.google.com/github/MBZUAI-Paris/MixtureKit/blob/main/examples/build_your_own_moe.ipynb"><img alt="Open In Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
</p>

```bash
pip install "mixturekit[train,vis]"

mixturekit init --preset traditional                           # generate a starter YAML (or --preset lora-moe)
mixturekit build mixturekit.yaml                               # stream-merge on a laptop (O(1 tensor) RAM)
mixturekit calibrate models_merge/my_moe --method ridge        # fit routers in seconds (or: mixturekit train)
mixturekit studio models_merge/my_moe                          # 60fps React Studio: routing, SteerMoE & PNG cards
mixturekit export models_merge/my_moe my-moe-native --verify --gguf-script  # native Mixtral/Qwen/OLMoE -> GGUF/vLLM
```

```mermaid
flowchart LR
  A["Fine-Tunes / LoRAs / VLMs"] --> B["Build / Upcycle<br/>Traditional · BTX · BTS"]
  B --> C["Calibrate / Train<br/>Ridge · SFT · DeepSeek-V3 Bias"]
  C --> D["MixtureKit Studio<br/>60fps Routing · SteerMoE · Diff"]
  D --> E["Optimize &amp; Export<br/>Compress · Prune · GGUF · vLLM"]
```

<p align="center">
  <img alt="Token routing of a two-expert MoE of Nile 4B models: Latin-script (Arabizi) Egyptian tokens go to one expert, Arabic-script tokens to the other" src="https://raw.githubusercontent.com/MBZUAI-Paris/MixtureKit/main/examples/vis_example.png" width="560">
</p>

## Try It Right Now

| Experience | What You Get | Launch |
| --- | --- | --- |
| **Interactive Studio Demo** *(0ms, no GPU)* | 60fps layer scrubber, live SteerMoE sliders, Before/After diff & PNG card export | [Open MixtureKit Studio →](https://mbzuai-paris.github.io/MixtureKit/studio/) |
| **15-Minute Free GPU Quickstart** | Merge two Qwen3-0.6B checkpoints, train routers & visualize routing | [Open in Colab](https://colab.research.google.com/github/MBZUAI-Paris/MixtureKit/blob/main/examples/build_your_own_moe.ipynb) · [Tutorial](https://huggingface.co/blog/AC-723/build-your-own-mixture-of-experts-from-two-fine-tu) |
| **Unsloth → MixtureKit → GGUF / Ollama** | Fine-tune specialist LoRAs with Unsloth, compose MoE & export native GGUF | [Open in Colab](https://colab.research.google.com/github/MBZUAI-Paris/MixtureKit/blob/main/examples/unsloth_to_mixturekit_gguf.ipynb) · [Notebook](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/unsloth_to_mixturekit_gguf.ipynb) |
| **Hugging Face Cookbook (MixtureKit + TRL)** | End-to-end build, Ridge calibrate, TRL SFT + DeepSeek-V3 balancing, prune & export | [Notebook](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/huggingface_cookbook_mixturekit_trl.ipynb) |

## What Do You Want to Do?

| Goal | Command |
| --- | --- |
| **Merge PEFT LoRA adapters without merging to disk** | `mixturekit init --preset lora-moe && mixturekit build lora_to_moe.yaml` |
| **Merge 2–8 fine-tunes (DELLA / Multi-SLERP / RegMean)** | `mixturekit init --preset della && mixturekit build della_moe.yaml` |
| **Turn 1 dense model into a fine-grained MoE** | `mixturekit upcycle Qwen/Qwen3-0.6B qwen3_up --num-splits 4 --top-k 2 --shared-expert` |
| **Compose multimodal VLMs (keep vision tower intact)** | `mixturekit init --preset vlm && mixturekit build vlm_moe.yaml` |
| **Combine experts with different MLP widths** | `mixturekit init --preset heterogeneous && mixturekit build heterogeneous_moe.yaml` |
| **Calibrate routers in seconds (or full GPU SFT)** | `mixturekit calibrate MODEL --method ridge` *(or `mixturekit train train.yaml`)* |
| **Inspect routing, SteerMoE sliders & Before/After diff** | `mixturekit studio MODEL --compare MODEL_B` |
| **Discover behavioral experts & steer at inference** | `mixturekit steer MODEL --pos pos.txt --neg neg.txt` |
| **Compress experts 40–70% via Delta-SVD (D²-MoE)** | `mixturekit compress MODEL OUT --rank 16` |
| **Grow, prune, or merge redundant experts (Sub-MoE)** | `mixturekit expand` · `mixturekit prune` · `mixturekit merge-experts --method subspace_svd` |
| **Audit INT4 / OCP MXFP4 router sensitivity** | `mixturekit audit-quant MODEL --format mxfp4 --prompts examples/corpus_prompts.yaml` |
| **Export native GGUF / Ollama / vLLM / MLX** | `mixturekit export MODEL OUT --verify --verify-logits --gguf-script` |
| **Compare Traditional vs. BTX vs. BTS side-by-side** | `mixturekit ablate examples/ablation_matrix.yaml --output ablation_out` |

## Supported Models & Runtimes

| Model Family | Traditional / BTX / BTS | LoRA-to-MoE | VLM (`preserve_vision`) | Native Export Target | GGUF / Ollama / vLLM / MLX |
| --- | :---: | :---: | :---: | --- | :---: |
| **Llama 3 / 3.1 / 3.2** | Yes | Yes | — | `Mixtral` or `OLMoE` | Native (zero `trust_remote_code`) |
| **Mistral** | Yes | Yes | — | `Mixtral` | Native |
| **Qwen 2 / 2.5** | Yes (+ `shared_expert`) | Yes | — | `Qwen2-MoE` | Native |
| **Qwen 3** | Yes (+ `shared_expert`) | Yes | — | `Qwen3-MoE` or `OLMoE` | Native |
| **Qwen 3.5** | Yes | Yes | — | Transformers / vLLM plugin | `VLLM_PLUGINS=mixturekit` |
| **Granite** | Yes | Yes | — | `Granite-MoE` | Native |
| **Gemma 3 / Gemma 4** | Yes | Yes | Yes (`Gemma 3`) | Transformers / vLLM plugin | `VLLM_PLUGINS=mixturekit` |

All merged checkpoints load standalone with `AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)` (no MixtureKit dependency required) and are tested across **transformers 4.52–5.27+**.

## MixtureKit vs. MergeKit

| | MixtureKit | MergeKit (`mergekit-moe`) |
| --- | --- | --- |
| **MoE Architectures** | Traditional (+ `shared_expert` & heterogeneous widths), **BTX**, **BTS**, Upcycle, Expand, Delta-SVD, VLM | Mixtral / Qwen2-MoE / DeepSeek-style |
| **LoRA-to-MoE** | **Zero-disk streaming** (`base_model` + `adapter_id`, no `peft`) | Requires pre-merging LoRAs to disk |
| **Shared-Weight Merging** | FP32 `average`, `base`, `slerp`, `multi_slerp`, `ties`, `dare_ties`, `della`, `activation` (RegMean) + `align_vocabularies` | Broad dense weight-merge suite |
| **Router Calibration & Training** | Built-in (`calibrate` Ridge/Prototype + `train` SFT, DeepSeek-V3 bias, z-loss, `RouterHealthCallback`, LoRA) | Bring your own trainer |
| **Visualizer & Test-Time Steering** | **MixtureKit Studio** (60fps React/TS + FastAPI, live **SteerMoE** sliders, Before/After diff, Corpus Heatmap, PNG cards) | None |
| **Optimization & Quant Audit** | `compress` (Delta-SVD), `prune`, `merge-experts` (Sub-MoE), `audit-quant` (INT4 / OCP MXFP4), `ablate` | Separate tooling |
| **Native Export & Serving** | Verified Mixtral / Qwen2-MoE / Qwen3-MoE / Granite-MoE / OLMoE, 2-stage `imatrix` GGUF, vLLM plugin & `serve-config` | Writes native Mixtral/MoE directly |

## Composition Methods

| | BTX | Traditional | BTS |
| --- | --- | --- | --- |
| Kept per expert | the projections you choose | the feed-forward block | the whole model |
| Shared | everything else, merged | everything else, merged | nothing: experts run next to a hub |
| Trained | a router per routed projection | a router per layer | stitch layers |
| Compute per token | top-k routed projections | top-k feed-forward blocks | all the experts |

Start with **traditional** for fine-tunes of one base model. More in the [methods guide](https://mbzuai-paris.github.io/MixtureKit/methods.html).

## A Merge, in YAML or Python

```yaml
moe_method: traditional          # btx, traditional or bts
model_type: qwen3moe2x           # name of the merged model and its folder
num_experts_per_tok: 2
shared_weights: della            # average, base, slerp, multi_slerp, ties, dare_ties, della, activation
router_init: cheap_embed         # none, uniform, random, cheap_embed, hidden
experts:
  - {expert_name: base, model_id: Qwen/Qwen3-0.6B-Base, positive_prompts: ["Summarize this report."]}
  - {expert_name: chat, model_id: Qwen/Qwen3-0.6B, positive_prompts: ["Write a helpful step-by-step reply."]}
alpha: 0.01
```

```python
import torch
from MixtureKit import build_moe

config = {
    "moe_method": "traditional",
    "model_type": "qwen3moe2x",
    "experts": [
        {"expert_name": "base", "model_id": "Qwen/Qwen3-0.6B-Base"},
        {"expert_name": "chat", "model_id": "Qwen/Qwen3-0.6B"},
    ],
    "alpha": 0.01,
}
path = build_moe(config, torch_dtype=torch.bfloat16)   # models_merge/qwen3moe2x
```

Browse all starter configs in [`examples/configs/`](https://github.com/MBZUAI-Paris/MixtureKit/tree/main/examples/configs) or generate one with `mixturekit init --list`. Release history: [CHANGELOG.md](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/CHANGELOG.md).

## Documentation

**[mbzuai-paris.github.io/MixtureKit](https://mbzuai-paris.github.io/MixtureKit/)**:
[quickstart](https://mbzuai-paris.github.io/MixtureKit/quickstart.html) ·
[methods](https://mbzuai-paris.github.io/MixtureKit/methods.html) ·
[configuration](https://mbzuai-paris.github.io/MixtureKit/configuration.html) ·
[command line](https://mbzuai-paris.github.io/MixtureKit/cli.html) ·
[training](https://mbzuai-paris.github.io/MixtureKit/training.html) ·
[studio & visualizer](https://mbzuai-paris.github.io/MixtureKit/visualizer.html) ·
[export & GGUF](https://mbzuai-paris.github.io/MixtureKit/export.html) ·
[benchmarks](https://mbzuai-paris.github.io/MixtureKit/benchmark.html) ·
[API](https://mbzuai-paris.github.io/MixtureKit/api.html) ·
[`llms.txt`](https://mbzuai-paris.github.io/MixtureKit/llms.txt)

## Development

```bash
git clone https://github.com/MBZUAI-Paris/MixtureKit && cd MixtureKit
pip install -e ".[test,studio]"
pytest                                # CPU, tiny models, no download
ruff check MixtureKit tests
pip install -e ".[doc]" && sphinx-build -W docs docs/_build/html
```

Requirements: Python 3.10+, PyTorch 2.5+, transformers 4.52–5.27+.
Issues and pull requests are welcome — see [CONTRIBUTING.md](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/CONTRIBUTING.md) for **high-impact first PR ideas**.

## Citation

MixtureKit was published at **ACL 2026 (System Demonstrations)**. If it is useful in your work, please cite the [paper](https://aclanthology.org/2026.acl-demo.15/):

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

## Acknowledgements and license

MixtureKit builds on [Branch-Train-MiX](https://arxiv.org/abs/2403.07816) and
[Branch-Train-Stitch](https://arxiv.org/abs/2502.00075). It is released under the
[BSD 3-Clause License](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/LICENSE).
