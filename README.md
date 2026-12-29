<p align="center">
  <img alt="MixtureKit logo" src="https://raw.githubusercontent.com/MBZUAI-Paris/MixtureKit/main/logo.png" width="150">
</p>

<h1 align="center">MixtureKit</h1>

<p align="center">
  <b>Turn the fine-tuned models you already have into one Mixture-of-Experts model.</b><br>
  Merge Hugging Face checkpoints, train the routers, see which expert every token uses.
</p>

<p align="center">
  <a href="https://pypi.org/project/mixturekit/"><img alt="PyPI" src="https://img.shields.io/pypi/v/mixturekit"></a>
  <a href="https://github.com/MBZUAI-Paris/MixtureKit/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/MBZUAI-Paris/MixtureKit/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://mbzuai-paris.github.io/MixtureKit/"><img alt="Docs" src="https://img.shields.io/badge/docs-online-blue"></a>
  <a href="https://aclanthology.org/2026.acl-demo.15/"><img alt="ACL 2026 Demo" src="https://img.shields.io/badge/ACL%202026-System%20Demonstrations-red"></a>
  <a href="https://arxiv.org/abs/2512.12121"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2512.12121-b31b1b"></a>
  <a href="https://github.com/MBZUAI-Paris/MixtureKit/blob/main/LICENSE"><img alt="License: BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-green"></a>
  <a href="https://colab.research.google.com/github/MBZUAI-Paris/MixtureKit/blob/main/examples/build_your_own_moe.ipynb"><img alt="Open In Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
</p>

You have a base model and a few fine-tunes of it: one for math, one for code, one for a
language. MixtureKit composes them into a single Mixture-of-Experts model whose routers
learn, token by token, which expert to use, and shows you what they learned.

```bash
pip install "mixturekit[train,vis]"

mixturekit build examples/configs/traditional_qwen3.yaml --dry-run   # check sizes & RAM first
mixturekit build examples/configs/traditional_qwen3.yaml             # merge -> models_merge/qwen3moe2x
mixturekit calibrate models_merge/qwen3moe2x --method ridge --output qwen3moe2x-cal  # fast router fit
# or full gradient router training: mixturekit train my_training.yaml
mixturekit visualize qwen3moe2x-cal                                  # inspect routing & entropy
mixturekit export qwen3moe2x-cal qwen3moe2x-native --verify          # native Qwen3-MoE -> GGUF/vLLM
mixturekit push qwen3moe2x-cal my-org/my-moe                         # share it, with a model card
```

`my_training.yaml` starts from [`mixture_training/config_training.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/mixture_training/config_training.yaml)
(`model_id: models_merge/qwen3moe2x`, your dataset and `output_dir`). Merging runs on a
laptop; training the routers wants a GPU.

<p align="center">
  <img alt="Token routing of a two-expert MoE of Nile 4B models: Latin-script (Arabizi) Egyptian tokens go to one expert, Arabic-script tokens to the other" src="https://raw.githubusercontent.com/MBZUAI-Paris/MixtureKit/main/examples/vis_example.png" width="560">
</p>

**Try it in 15 minutes on a free GPU:** the [quick-start Colab notebook](https://colab.research.google.com/github/MBZUAI-Paris/MixtureKit/blob/main/examples/build_your_own_moe.ipynb)
merges two Qwen3-0.6B models, trains the routers and shows the routing (walkthrough in the
[tutorial](https://huggingface.co/blog/AC-723/build-your-own-mixture-of-experts-from-two-fine-tu)).
For a complete specialist pipeline from scratch, see the
[**Unsloth → MixtureKit → GGUF / Ollama notebook**](https://colab.research.google.com/github/MBZUAI-Paris/MixtureKit/blob/main/examples/unsloth_to_mixturekit_gguf.ipynb)
([source](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/unsloth_to_mixturekit_gguf.ipynb)).

## Why MixtureKit

* **Three composition methods** behind one config:
  [Branch-Train-MiX](https://arxiv.org/abs/2403.07816) (BTX), Mixtral-style MoE (with optional
  shared expert) and [Branch-Train-Stitch](https://arxiv.org/abs/2502.00075) (BTS).
* **Merges on a laptop**: the experts are read and the merged model written tensor by
  tensor in FP32 accumulation, so a merge needs memory for a few tensors at a time.
  Shared weights support `average` (weighted), `base`, `slerp`, `task_arithmetic` and `ties`.
* **Zero-shot & deterministic router initialization**: start routers from `uniform`, `random`,
  or prompt-guided `cheap_embed` / `hidden` semantic centroids before (or instead of) fine-tuning.
* **Plain transformers models**: the result loads with
  `AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)`, without MixtureKit,
  and is tested on transformers 4.52 to 5.19.
* **Fast router calibration & full training**: calibrate routers in seconds with
  `mixturekit calibrate` (closed-form `ridge` or `prototype` fitting in a single forward
  pass) or train routers (plus `shared_expert_gate` or BTS stitch layers) with
  `mixturekit train`, supporting auxiliary load balancing (`alpha`), DeepSeek-V3
  auxiliary-loss-free balancing (`router_bias_update_speed`), ST-MoE router z-loss
  (`router_z_loss_coef`), and optional LoRA on one GPU or many.
* **Routing visualizer, diagnostics & expert pruning**: an app, shareable HTML, JSON/CSV
  exports, routing health metrics (normalized entropy, load imbalance CV, dead-expert
  warnings), and `mixturekit prune` to drop dead or underused experts and compact checkpoints.
* **Pre-flight inspection & diagnostics**: `mixturekit build --dry-run`, `mixturekit inspect`,
  `mixturekit doctor`, and `mixturekit upgrade` check footprint, portability, and environment
  without downloading or loading weights.
* **Benchmarks & Hub ready**: `mixturekit benchmark` scores the merged model next to its
  experts with lm-evaluation-harness; `mixturekit push` uploads with an auto-generated card.
* **Runs everywhere**: `mixturekit export --verify` turns a traditional MoE of Llama, Mistral,
  Qwen2, Qwen3 or Granite experts into a native Mixtral, Qwen2-MoE, Qwen3-MoE or Granite-MoE
  model, ready for GGUF / llama.cpp, vLLM, SGLang or MLX.

Tested with Llama 3, Qwen 2 / 2.5, Qwen 3, Qwen 3.5, Granite, Gemma 3 and Gemma 4 experts
(multimodal checkpoints are merged through their language model).

## MixtureKit vs. MergeKit

Both tools help build MoE models from Hugging Face checkpoints, with different focuses:

| | MixtureKit | MergeKit (`mergekit-moe`) |
| --- | --- | --- |
| Primary focus | End-to-end MoE composition, router training, routing analysis & export | Dense model merging (SLERP, TIES, DARE, etc.) + MoE upcycling |
| MoE architectures | Traditional MoE (+ shared expert), BTX (per-projection routing), BTS (parallel streams + stitches) | Mixtral / Qwen2-MoE / DeepSeek-style MoE |
| Router initialization | `none`, `uniform`, `random`, `cheap_embed`, `hidden` (prompt centroids) | `random`, `cheap_embed`, `hidden`, `pseudo_gate` |
| Shared-weight merging | `average` (FP32 weighted), `base`, `slerp`, `task_arithmetic`, `ties` | Full dense merge library (two-step or inline) |
| Built-in router calibration & training | Yes (`mixturekit calibrate` in seconds + `mixturekit train`: SFT, aux-loss-free balancing, z-loss, LoRA) | Bring your own trainer |
| Routing visualizer, metrics & pruning | Yes (Streamlit app, HTML/JSON/CSV, entropy, CV, dead-expert detection, `mixturekit prune`) | No |
| Native export & verification | `mixturekit export --verify` (Mixtral, Qwen2-MoE, Qwen3-MoE, Granite-MoE) | Writes native Mixtral/MoE directly |

Use **MergeKit** when you primarily want dense weight-space merges across many algorithms; use
**MixtureKit** when you want BTX/BTS/traditional MoE composition, built-in router training,
token-level routing inspection, and verified native export in one workflow.

## Which method?

| | BTX | Traditional | BTS |
| --- | --- | --- | --- |
| Kept per expert | the projections you choose | the feed-forward block | the whole model |
| Shared | everything else, averaged | everything else, averaged | nothing: experts run next to a hub |
| Trained | a router per routed projection | a router per layer | stitch layers |
| Compute per token | top-k routed projections | top-k feed-forward blocks | all the experts |

Start with **traditional** for fine-tunes of one base model. More in the
[guide](https://mbzuai-paris.github.io/MixtureKit/methods.html).

## A merge, in YAML or Python

```yaml
moe_method: traditional          # btx, traditional or bts
model_type: qwen3moe2x           # the name of the merged model and of its folder
num_experts_per_tok: 2
experts:
  - {expert_name: base, model_id: Qwen/Qwen3-0.6B-Base}
  - {expert_name: chat, model_id: Qwen/Qwen3-0.6B}
alpha: 0.01                      # load balancing weight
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

More configurations in [`examples/configs/`](https://github.com/MBZUAI-Paris/MixtureKit/tree/main/examples/configs),
including flagship recipes:
[`qwen3_3x_coder_math_chat.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/qwen3_3x_coder_math_chat.yaml)
(3-expert Qwen3 with TIES shared merging + `cheap_embed` routers + z-loss) and
[`qwen2_shared_expert.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/qwen2_shared_expert.yaml)
(Qwen 2.5 with `shared_expert: 0` + DeepSeek-V3 `router_bias_update_speed`, ready for native
`Qwen2MoeForCausalLM` export). All the keys:
[Configuration](https://mbzuai-paris.github.io/MixtureKit/configuration.html). Release history:
[CHANGELOG.md](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/CHANGELOG.md).

## Documentation

**[mbzuai-paris.github.io/MixtureKit](https://mbzuai-paris.github.io/MixtureKit/)**:
[quickstart](https://mbzuai-paris.github.io/MixtureKit/quickstart.html) ·
[methods](https://mbzuai-paris.github.io/MixtureKit/methods.html) ·
[command line](https://mbzuai-paris.github.io/MixtureKit/cli.html) ·
[training](https://mbzuai-paris.github.io/MixtureKit/training.html) ·
[visualizer](https://mbzuai-paris.github.io/MixtureKit/visualizer.html) ·
[export and GGUF](https://mbzuai-paris.github.io/MixtureKit/export.html) ·
[benchmarks](https://mbzuai-paris.github.io/MixtureKit/benchmark.html) ·
[upgrading older models and limitations](https://mbzuai-paris.github.io/MixtureKit/upgrade.html) ·
[API](https://mbzuai-paris.github.io/MixtureKit/api.html)

## Development

```bash
git clone https://github.com/MBZUAI-Paris/MixtureKit && cd MixtureKit
pip install -e ".[test]"
pytest                                # CPU, tiny models, no download
pip install -e ".[doc]" && sphinx-build docs docs/_build/html
```

Requirements: Python 3.10 or later, PyTorch 2.5 or later, transformers 4.52 to 5.x.
Issues and pull requests are welcome: see [CONTRIBUTING.md](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/CONTRIBUTING.md).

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
