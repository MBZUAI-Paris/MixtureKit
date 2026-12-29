# Training

`mixturekit train` fine-tunes a merged model with trl's `SFTTrainer`. By default the experts
are frozen and only the **routers** (BTX, traditional — plus `shared_expert_gate` when
`shared_expert` is enabled) or the **stitch layers** (BTS) are trained. With `use_lora: true`,
LoRA adapters are also trained on the projections listed in `target_modules` (by default
`q_proj`, `k_proj`, `v_proj` and `o_proj`), while exact router / `shared_expert_gate` / stitch
module paths are preserved via `modules_to_save`.

```bash
pip install "mixturekit[train]"
mixturekit train config_training.yaml
```

## Data

A `datasets` table saved with `save_to_disk()`, with a `messages` column: a list of chat
turns `{"role": ..., "content": ...}`.

## Configuration

Start from
[`mixture_training/config_training.yaml`](https://github.com/MBZUAI-Paris/MixtureKit/blob/main/mixture_training/config_training.yaml).
The keys are the ones of trl's `SFTConfig`, plus the ones below.

```{important}
The templates of this file are Gemma's. For Qwen, use `response_template: "<|im_start|>assistant\n"`
and `instruction_template: "<|im_start|>user\n"`, or remove both. Routers alone usually need a
much larger learning rate than its `3.0e-6`, e.g. `1e-4` to `1e-3`.
```


| Key | Meaning |
| --- | --- |
| `model_id` | The merged model, a directory or a Hub id |
| `dataset_path` | The dataset of the previous step |
| `output_dir` | Where to save the trained model (or the LoRA adapters) |
| `use_lora` | `false`: routers or stitch layers only; `true`: also LoRA adapters (`r`, `lora_alpha`, `target_modules`, ...) |
| `response_template`, `instruction_template` | Compute the loss on the responses only; remove both to train on whole sequences |
| `chat_template` | Used when the tokenizer has none |
| `max_length` | Maximum sequence length |

The method is read from the merged model. Both the load balancing loss (weighted by `alpha`)
and optional ST-MoE router z-loss (weighted by `router_z_loss_coef`) are added to the loss.

## Several GPUs

```bash
accelerate launch --config_file mixture_training/deepspeed_config.yaml \
    -m MixtureKit.train mixture_training/config_training.yaml
```

Set `num_processes` in `deepspeed_config.yaml` to the number of GPUs.

## Output

For non-LoRA runs, the trained model is saved to `output_dir` with its modeling files and
`mixturekit_config.json`, so it loads, trains again and uploads like the merged model.
With LoRA (`use_lora: true`), `output_dir` stores the adapter weights only; merge the adapters
back into the base merged model and copy `mixturekit_config.json` (so `mixturekit card` / `push`
keeps the rebuild section):

```python
import os
import shutil
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from MixtureKit.training import mark_trained

merged_dir = "models_merge/qwen3moe2x"
base = AutoModelForCausalLM.from_pretrained(merged_dir, trust_remote_code=True)
model = PeftModel.from_pretrained(base, output_dir).merge_and_unload()
model.save_pretrained("trained")
AutoTokenizer.from_pretrained(output_dir).save_pretrained("trained")
if os.path.isfile(os.path.join(merged_dir, "mixturekit_config.json")):
    shutil.copy(os.path.join(merged_dir, "mixturekit_config.json"), "trained/mixturekit_config.json")
mark_trained("trained")  # the model card then says the routers are trained
```

## Your own training loop

A merged model is a transformers model: any trainer works. In training mode its `outputs.loss`
already includes the load balancing loss weighted by `alpha` and the optional router z-loss
weighted by `router_z_loss_coef`. To change either weight:

```python
model.set_load_balancing_alpha(0.02)
model.set_router_z_loss_coef(0.001)
```

If a trainer computes the loss itself instead of using `outputs.loss` (e.g. trl 1.x with
`compute_loss_func` unset and its fused loss), pass it
`compute_loss_func=MixtureKit.training.moe_loss_function(model)` (which adds both `aux_loss`
and `z_loss * router_z_loss_coef` across devices); with trl, also set `loss_type="nll"` in its
`SFTConfig` (its default chunked loss bypasses the model outputs).

```{note}
trl 1.15 and later need Triton, available on Linux. On macOS, use an earlier trl version or
your own training loop.
```
