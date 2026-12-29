# MixtureKit

**Turn the fine-tuned models you already have into one Mixture-of-Experts model.**

MixtureKit merges Hugging Face checkpoints that share an architecture (e.g. a base model and its
math, code or language fine-tunes) into a single MoE model, trains the routers that pick the
experts for every token, and shows which expert every token uses.

```bash
pip install "mixturekit[train,vis]"
mixturekit build examples/configs/traditional_qwen3.yaml --dry-run  # preview sizes & RAM
mixturekit build examples/configs/traditional_qwen3.yaml            # merge -> models_merge/qwen3moe2x
# or upcycle a single dense model: mixturekit upcycle Qwen/Qwen3-0.6B qwen3_upcycled --num-splits 4 --top-k 2 --shared-expert
mixturekit calibrate models_merge/qwen3moe2x --method ridge --output qwen3moe2x-cal
# or full gradient router training: mixturekit train my_training.yaml
mixturekit visualize qwen3moe2x-cal                                 # inspect routing & entropy
mixturekit export qwen3moe2x-cal qwen3moe2x-native --verify --gguf-script
mixturekit serve-config qwen3moe2x-native qwen3moe2x-serve          # vLLM, SGLang, FastAPI & Ollama
```

- **Three ways to compose experts + dense-to-MoE upcycling**: Branch-Train-MiX (BTX),
  Mixtral-style MoE (with optional shared expert), Branch-Train-Stitch (BTS), and
  fine-grained sparse upcycling (`mixturekit upcycle`). See {doc}`methods`.
- **Low memory merges & flexible shared-weight strategies**: the experts are read and the merged
  model written tensor by tensor with FP32 accumulation (`average`, `base`, `slerp`,
  `task_arithmetic`, `ties`), plus optional zero-shot/deterministic `router_init`, nucleus
  routing (`router_top_p`), and Switch-style capacity caps (`expert_capacity_factor`).
- **Plain transformers models**: a merged model loads with
  `AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)`, MixtureKit not needed,
  tested on transformers 4.52–5.27+.
- **Fast router calibration & full training**: calibrate routers in seconds with
  `mixturekit calibrate` (closed-form `ridge` or `prototype` fitting) or run
  `mixturekit train` with load balancing (`alpha`), DeepSeek-V3 auxiliary-loss-free
  balancing (`router_bias_update_speed`), optional ST-MoE router z-loss
  (`router_z_loss_coef`), and optional LoRA on the experts.
- **Routing visualizer, diagnostics, pruning & automated ablations**: an app, shareable HTML,
  JSON/CSV export, entropy/CV/dead-expert metrics, `mixturekit prune` to drop dead or underused
  experts, `mixturekit ablate` for multi-variant comparison matrices, plus `mixturekit inspect`,
  `doctor`, and `upgrade`.
- **Hub ready**: `mixturekit push` uploads the model with a generated model card.
- **Native export & serving bundles**: a traditional MoE of Llama, Mistral, Qwen2, Qwen3 or
  Granite experts becomes a native Mixtral, Qwen2-MoE, Qwen3-MoE or Granite-MoE model
  (`--verify`, `--fused-experts`, and `--gguf-script` supported), and `mixturekit serve-config`
  generates ready-to-run vLLM, SGLang, FastAPI (`/v1/routing`), and Ollama / GGUF bundles.
  See {doc}`export`.

[Try it in Colab](https://colab.research.google.com/github/MBZUAI-Paris/MixtureKit/blob/main/examples/build_your_own_moe.ipynb):
merge two Qwen3-0.6B models, train the routers and look at the routing in about 15 minutes on a free GPU
(step-by-step [tutorial](https://huggingface.co/blog/AC-723/build-your-own-mixture-of-experts-from-two-fine-tu)).
For the full end-to-end practitioner workflow (Unsloth LoRA specialists → MixtureKit TIES MoE →
Ridge calibration → native `Qwen3MoeForCausalLM` → GGUF & Ollama), open the
[Unsloth → MixtureKit → GGUF notebook](https://colab.research.google.com/github/MBZUAI-Paris/MixtureKit/blob/main/examples/unsloth_to_mixturekit_gguf.ipynb)
or the [Hugging Face Cookbook (MixtureKit & TRL) notebook](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/huggingface_cookbook_mixturekit_trl.ipynb),
or start from the flagship configs
[`qwen3_3x_coder_math_chat.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/qwen3_3x_coder_math_chat.yaml),
[`qwen2_shared_expert.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/configs/qwen2_shared_expert.yaml),
[`upcycle_qwen3.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/upcycle_qwen3.yaml),
and [`ablation_matrix.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/examples/ablation_matrix.yaml).

```{toctree}
:maxdepth: 2
:caption: Guide

quickstart
methods
configuration
cli
training
visualizer
export
benchmark
upgrade
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
```

## Citation

MixtureKit was published at ACL 2026 (System Demonstrations): [paper](https://aclanthology.org/2026.acl-demo.15/), also on [arXiv](https://arxiv.org/abs/2512.12121).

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
