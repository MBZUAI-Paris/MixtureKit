"""
Supervised fine-tuning of a merged MoE checkpoint built with MixtureKit.

By default the experts are frozen and only the routers (BTX, traditional) or the
stitch layers (BTS) are trained. With `use_lora: true`, LoRA adapters are also
trained on the projections of the experts, the routers or stitch layers staying
fully trainable.

Usage:
    mixturekit train config_training.yaml
    accelerate launch --config_file mixture_training/deepspeed_config.yaml \\
        -m MixtureKit.train config_training.yaml
"""

import argparse
from contextlib import nullcontext
from dataclasses import dataclass, field, fields
import logging
import os
import shutil
from typing import List, Optional

from datasets import DatasetDict, load_from_disk
import torch
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    TrainerCallback,
)
from trl import SFTConfig, SFTTrainer

import yaml

from MixtureKit._streaming import dtype_kwargs
from MixtureKit.training import (
    RouterHealthCallback,
    configure_router_balancing,
    mark_trained,
    moe_loss_function,
)

logger = logging.getLogger(__name__)


@dataclass
class LoraArguments:
    use_lora: bool = field(
        default=False,
        metadata={"help": "Also train LoRA adapters on the projections of the experts"},
    )
    r: int = field(default=8, metadata={"help": "Rank of the LoRA decomposition"})
    lora_alpha: int = field(default=16, metadata={"help": "Scaling factor for LoRA"})
    lora_dropout: float = field(
        default=0.05, metadata={"help": "Dropout probability for LoRA layers"}
    )
    bias: str = field(default="none", metadata={"help": "The bias for LoRA"})
    target_modules: Optional[List[str]] = field(
        default=None,
        metadata={"help": "Names of the projections receiving LoRA adapters, e.g. q_proj"},
    )
    modules_to_save: Optional[List[str]] = field(
        default=None,
        metadata={
            "help": "Extra modules to fully fine-tune and save with the adapters, "
            "the routers or stitch layers are always included"
        },
    )
    task_type: str = field(
        default="CAUSAL_LM", metadata={"help": "The task type for the LoRA adaptation"}
    )

    def to_dict(self):
        return {field.name: getattr(self, field.name) for field in fields(self)}


@dataclass
class ScriptArguments:
    chat_template: str = field(
        default=None,
        metadata={"help": "The chat template to include in SFT if missing from the tokenizer."},
    )
    dataset_path: str = field(
        default=None,
        metadata={"help": "Path to the dataset saved with `datasets.save_to_disk`"},
    )
    device_map: str = field(
        default=None,
        metadata={"help": "Whether to apply the model parallelism process"},
    )
    instruction_template: str = field(
        default=None,
        metadata={"help": "The instruction template for the CompletionOnlyLM"},
    )
    model_id: str = field(
        default=None, metadata={"help": "Path or HF Hub id of the merged MoE checkpoint"}
    )
    padding_side: str = field(
        default="right", metadata={"help": "The padding side for the tokenizer"}
    )
    response_template: str = field(
        default=None,
        metadata={
            "help": "The response template for the CompletionOnlyLM, "
            "the loss is computed on the whole sequence when it is not set"
        },
    )
    is_bts: Optional[bool] = field(
        default=None,
        metadata={"help": "Deprecated, the method is read from the model configuration"},
    )
    alpha: Optional[float] = field(
        default=None,
        metadata={
            "help": "Override the load balancing loss weight alpha on the loaded model "
            "(e.g. 0.0 for DeepSeek-V3 auxiliary-loss-free training)"
        },
    )
    router_z_loss_coef: Optional[float] = field(
        default=None,
        metadata={"help": "Override the ST-MoE router z-loss coefficient on the loaded model"},
    )
    router_bias_update_speed: Optional[float] = field(
        default=None,
        metadata={
            "help": "DeepSeek-V3 auxiliary-loss-free router bias update speed (gamma); "
            "calls model.set_router_bias_update_speed(speed) when specified"
        },
    )
    router_top_p: Optional[float] = field(
        default=None,
        metadata={
            "help": "Adaptive top-p dynamic routing threshold in (0.0, 1.0]; "
            "calls model.set_router_top_p(top_p) when specified"
        },
    )
    expert_capacity_factor: Optional[float] = field(
        default=None,
        metadata={
            "help": "Per-expert capacity factor (> 0) for deterministic overflow clipping; "
            "calls model.set_expert_capacity_factor(factor) when specified"
        },
    )


class ResponseOnlyCollator:
    """
    Pads the tokenized samples and computes the loss on the responses only: the labels
    are masked from each instruction template up to the end of the next response template.
    Works with every trl version (DataCollatorForCompletionOnlyLM was removed from trl).
    """

    def __init__(self, tokenizer, response_template, instruction_template=None):
        self.tokenizer = tokenizer
        if not response_template:
            raise ValueError("response_template must be a non-empty string")
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
        self.response = encode(response_template)
        if not self.response:
            raise ValueError(
                f"response_template {response_template!r} encoded to an empty token sequence"
            )
        self.instruction = encode(instruction_template) if instruction_template else None
        if instruction_template and not self.instruction:
            raise ValueError(
                f"instruction_template {instruction_template!r} encoded to an empty token sequence"
            )

    @staticmethod
    def _find(ids, pattern):
        if not pattern:
            return []
        n = len(pattern)
        return [i for i in range(len(ids) - n + 1) if ids[i : i + n] == pattern]

    def _labels(self, ids, boundaries=None):
        labels = [-100] * len(ids)
        responses = self._find(ids, self.response)
        if not responses:
            logger.warning(
                "ResponseOnlyCollator: response_template not found in a sample; all labels "
                "are masked (-100). Check max_length truncation or tokenization context."
            )
            return labels
        instructions = self._find(ids, self.instruction) if self.instruction else []
        if self.instruction is None and len(responses) > 1 and not boundaries:
            logger.warning(
                "ResponseOnlyCollator: multiple response_template occurrences found without "
                "instruction_template; subsequent user turns will not be masked. "
                "Set instruction_template for multi-turn conversations."
            )
        stops = sorted(set(instructions) | set(boundaries or ()))
        for start in responses:
            begin = start + len(self.response)
            end = min([i for i in stops if i >= begin], default=len(ids))
            labels[begin:end] = ids[begin:end]
        return labels

    def __call__(self, features):
        if not features:
            return {
                "input_ids": torch.empty((0, 0), dtype=torch.long),
                "attention_mask": torch.empty((0, 0), dtype=torch.long),
                "labels": torch.empty((0, 0), dtype=torch.long),
            }
        ids = [list(f["input_ids"]) for f in features]
        width = max((len(x) for x in ids), default=0)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        left = self.tokenizer.padding_side == "left"
        has_position_ids = all("position_ids" in f for f in features)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        if has_position_ids:
            batch["position_ids"] = []
        for feature, x in zip(features, ids):
            pad = width - len(x)
            arrange = (
                (lambda seq, value: [value] * pad + seq)
                if left
                else (lambda seq, value: seq + [value] * pad)
            )
            boundaries = None
            if has_position_ids:
                pos = list(feature["position_ids"])
                boundaries = [i for i in range(1, len(pos)) if pos[i] == 0]
                batch["position_ids"].append(arrange(pos, 0))
            batch["input_ids"].append(arrange(x, pad_id))
            batch["attention_mask"].append(arrange([1] * len(x), 0))
            batch["labels"].append(arrange(self._labels(x, boundaries=boundaries), -100))
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def is_router(name):
    """
    The routers of BTX (one per routed projection), traditional MoE (one per layer),
    and optional shared-expert gates.
    """
    parts = name.split(".")
    if len(parts) < 2:
        return False
    return (
        (parts[-2] == "gate" and parts[-1] == "weight")
        or (parts[-2] == "shared_expert_gate" and parts[-1] in ("weight", "bias"))
    )


def is_stitch(name):
    return ".stitches." in name or name.startswith("stitches.")


@torch.no_grad()
def init_missing_stitches(model, missing_keys):
    """
    Checkpoints built with older MixtureKit versions do not store the stitch layers:
    the projections start as identities and the gates at zero. Stitch layers saved
    with the checkpoint (new builds, previous training runs) are kept as they are.
    """
    missing = set(missing_keys)
    zero_gather = None
    for name, weight in model.named_parameters():
        if not is_stitch(name) or name not in missing:
            continue
        if hasattr(weight, "ds_id"):
            if zero_gather is None:
                from deepspeed.zero import GatheredParameters

                zero_gather = GatheredParameters
            ctx = zero_gather([weight], modifier_rank=0)
        else:
            ctx = nullcontext()
        with ctx:
            if weight.numel() == 0:
                continue
            if ".w_proj." in name and weight.ndim == 2 and weight.shape[0] == weight.shape[1]:
                weight.copy_(torch.eye(weight.shape[0], device=weight.device, dtype=weight.dtype))
            elif ".w_proj." in name:
                nn.init.xavier_uniform_(weight)
            else:
                nn.init.zeros_(weight)
        logger.warning("Initialized the missing stitch weight %s", name)


def router_modules_to_save(model, is_bts):
    """
    Exact full module names of the routers (plus optional shared-expert gates) or
    BTS stitch layers for PEFT's `modules_to_save`. Using exact paths prevents PEFT's
    substring matching from colliding bare `"gate"` with `"gate_proj"` adapters.
    """
    if is_bts:
        return [
            name
            for name, _ in model.named_modules()
            if name == "stitches" or name.endswith(".stitches")
        ]
    names = {id(module): name for name, module in model.named_modules()}
    routed = model.__dict__.get("_routed_modules") or [
        m for m in model.modules() if hasattr(m, "gate") and hasattr(m, "experts")
    ]
    modules = []
    for module in routed:
        prefix = names.get(id(module))
        if prefix is None:
            continue
        if hasattr(module, "gate") and module.gate is not None:
            modules.append(f"{prefix}.gate" if prefix else "gate")
        if hasattr(module, "shared_expert_gate") and module.shared_expert_gate is not None:
            modules.append(f"{prefix}.shared_expert_gate" if prefix else "shared_expert_gate")
    for name, _ in model.named_modules():
        if (name == "shared_expert_gate" or name.endswith(".shared_expert_gate")) and name not in modules:
            modules.append(name)
    return modules


def expert_lora_targets(model, target_modules):
    """
    The full names of the linear layers receiving LoRA adapters. A routed projection
    (e.g. mlp.up_proj.experts.expert_0) is matched by its projection name (up_proj).
    The routers and the stitch layers are never targeted.
    """
    try:
        from transformers.pytorch_utils import Conv1D

        linear_types = (nn.Linear, Conv1D)
    except ImportError:
        linear_types = (nn.Linear,)

    targets = []
    for name, module in model.named_modules():
        if not isinstance(module, linear_types):
            continue
        if is_router(name + ".weight") or is_stitch(name + "."):
            continue
        parts = name.split(".")
        projection = parts[-3] if len(parts) >= 3 and parts[-2] == "experts" else parts[-1]
        if projection in target_modules:
            targets.append(name)
    if not targets:
        raise ValueError(
            f"No LoRA target layers matched target_modules={list(target_modules)!r}. "
            "Check the projection names of your model (e.g. q_proj, k_proj, v_proj, o_proj)."
        )
    return targets


def _freeze_unused_bts_gates(model):
    """Keeps unused Hub-to-Expert w_gate[0] frozen so DDP never sees an unused trainable parameter."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if not hasattr(base, "get_decoder"):
        return
    for layer in base.get_decoder().layers:
        stitches = getattr(layer, "stitches", None)
        if stitches is None:
            continue
        candidates = [stitches]
        if hasattr(stitches, "modules_to_save"):
            candidates.extend(stitches.modules_to_save.values())
        if hasattr(stitches, "original_module"):
            candidates.append(stitches.original_module)
        for st in candidates:
            if not getattr(st, "merge_into_hub", True) and hasattr(st, "w_gate") and len(st.w_gate) > 0:
                st.w_gate[0].weight.requires_grad_(False)


def _save_lora_router_biases(model, output_dir):
    """
    PEFT's save_pretrained only serializes LoRA adapters and `modules_to_save` submodules,
    which omits parent-module `e_score_correction_bias` buffers. Save them alongside the
    adapter checkpoint when present so DeepSeek-V3 learned biases are preserved.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    bias_tensors = {
        name: buf.detach().cpu().float().contiguous()
        for name, buf in base.named_buffers()
        if (name == "e_score_correction_bias" or name.endswith(".e_score_correction_bias"))
        and not buf.is_meta
    }
    if not bias_tensors:
        return
    from safetensors.torch import save_file

    path = os.path.join(output_dir, "router_biases.safetensors")
    save_file(bias_tensors, path)
    logger.warning(
        "PEFT adapters do not store parent-module e_score_correction_bias buffers; "
        "saved %d router bias tensor(s) to %s.",
        len(bias_tensors),
        path,
    )


def training_function(lora_arguments, script_arguments, training_arguments):
    if not script_arguments.model_id:
        raise ValueError("model_id is required in the training configuration")
    if not script_arguments.dataset_path:
        raise ValueError("dataset_path is required in the training configuration")

    tokenizer = AutoTokenizer.from_pretrained(script_arguments.model_id)
    tokenizer.padding_side = script_arguments.padding_side
    if tokenizer.chat_template is None:
        tokenizer.chat_template = script_arguments.chat_template
    if tokenizer.pad_token is None:
        # Padding positions are removed from the labels: padding with the EOS token
        # would also remove EOS, and the model would not learn to stop
        tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token
        if tokenizer.pad_token == tokenizer.eos_token:
            logger.warning("The tokenizer has no pad token, the EOS token is used for padding.")

    if training_arguments.bf16:
        torch_dtype = torch.bfloat16
    elif training_arguments.fp16:
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    model, loading_info = AutoModelForCausalLM.from_pretrained(
        script_arguments.model_id,
        device_map=script_arguments.device_map,
        trust_remote_code=True,
        output_loading_info=True,
        **dtype_kwargs(torch_dtype),
    )
    is_bts = getattr(model.config, "moe_method", None) == "bts"
    if script_arguments.is_bts is not None and script_arguments.is_bts != is_bts:
        logger.warning("is_bts is ignored, the model configuration uses %s", model.config.moe_method)
    if is_bts:
        init_missing_stitches(model, loading_info["missing_keys"])

    configure_router_balancing(
        model,
        alpha=script_arguments.alpha,
        router_z_loss_coef=script_arguments.router_z_loss_coef,
        router_bias_update_speed=script_arguments.router_bias_update_speed,
        router_top_p=script_arguments.router_top_p,
        expert_capacity_factor=script_arguments.expert_capacity_factor,
    )

    is_trainable = is_stitch if is_bts else is_router
    for name, weight in model.named_parameters():
        weight.requires_grad_(is_trainable(name))
    if is_bts:
        _freeze_unused_bts_gates(model)

    if lora_arguments.use_lora:
        from peft import LoraConfig, get_peft_model

        target_modules = lora_arguments.target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"]
        modules_to_save = list(
            dict.fromkeys(
                router_modules_to_save(model, is_bts) + list(lora_arguments.modules_to_save or [])
            )
        )
        lora_config = LoraConfig(
            r=lora_arguments.r,
            lora_alpha=lora_arguments.lora_alpha,
            lora_dropout=lora_arguments.lora_dropout,
            bias=lora_arguments.bias,
            target_modules=expert_lora_targets(model, target_modules),
            # Exact router/stitch module paths stay fully trained and saved with the adapters
            modules_to_save=modules_to_save or None,
            task_type=lora_arguments.task_type,
        )
        model = get_peft_model(model, lora_config)
        if is_bts:
            _freeze_unused_bts_gates(model)

    # Ensure e_score_correction_bias buffers stay float32 and non-trainable (buffer, not param)
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    for module in base_model.__dict__.get("_routed_modules") or ():
        bias = getattr(module, "e_score_correction_bias", None)
        if isinstance(bias, torch.Tensor) and not bias.is_meta:
            if bias.dtype != torch.float32:
                bias = bias.float()
                module._buffers["e_score_correction_bias"] = bias
            if bias.requires_grad:
                bias.requires_grad_(False)

    # The frozen weights stay in low precision, the trained ones are kept in float32:
    # mixed precision computes in bf16/fp16 but the optimizer updates need float32.
    # DeepSpeed and FSDP manage mixed-precision master weights themselves.
    uses_deepspeed = bool(training_arguments.deepspeed) or (
        os.environ.get("ACCELERATE_USE_DEEPSPEED", "false").lower() == "true"
    )
    uses_fsdp = bool(getattr(training_arguments, "fsdp", None)) or (
        os.environ.get("ACCELERATE_USE_FSDP", "false").lower() == "true"
    )
    cast_trainable_to_fp32 = not uses_deepspeed and not uses_fsdp and torch_dtype != torch.float32
    if cast_trainable_to_fp32:
        for param in model.parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.float()

    if training_arguments.gradient_checkpointing:
        model.enable_input_require_grads()

    collator = None
    if script_arguments.response_template:
        collator = ResponseOnlyCollator(
            tokenizer,
            script_arguments.response_template,
            script_arguments.instruction_template,
        )

    loaded_dataset = load_from_disk(script_arguments.dataset_path)
    eval_dataset = None
    if isinstance(loaded_dataset, DatasetDict):
        if "train" not in loaded_dataset:
            raise ValueError(
                f"DatasetDict at {script_arguments.dataset_path!r} has no 'train' split "
                f"(available splits: {list(loaded_dataset.keys())})"
            )
        dataset = loaded_dataset["train"]
        eval_strategy = getattr(training_arguments, "eval_strategy", None)
        if eval_strategy is None:
            eval_strategy = getattr(training_arguments, "evaluation_strategy", "no")
        if str(eval_strategy) not in ("no", "IntervalStrategy.NO"):
            eval_dataset = loaded_dataset.get("validation") or loaded_dataset.get("test")
    else:
        dataset = loaded_dataset

    print(f"{'Parameter Name':<70} {'Requires Grad':<15} {'# Params':<10}")
    print("-" * 100)
    total_params, trainable_params = 0, 0
    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
            print(f"{name:<70} {str(param.requires_grad):<15} {param.numel():<10,}")
    print("-" * 100)
    print(f"{'Total parameters:':<85} {total_params:,}")
    print(f"{'Trainable parameters:':<85} {trainable_params:,}")

    # The loss below replaces trl's: its chunked loss (trl 1.x) swaps the model forward
    if getattr(training_arguments, "loss_type", "nll") == "chunked_nll":
        training_arguments.loss_type = "nll"

    modeling_callback = ModelingFilesCallback(
        script_arguments.model_id, copy_files=not lora_arguments.use_lora
    )
    router_health_callback = RouterHealthCallback(model)
    trainer = SFTTrainer(
        model=model,
        args=training_arguments,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=collator,
        compute_loss_func=moe_loss_function(model),
        callbacks=[modeling_callback, router_health_callback],
    )
    # Run RouterHealthCallback before reporting integrations (WandB, TensorBoard, console)
    # so injected router metrics appear in every logger on every log step.
    callbacks_list = getattr(getattr(trainer, "callback_handler", None), "callbacks", None)
    if isinstance(callbacks_list, list) and router_health_callback in callbacks_list:
        callbacks_list.remove(router_health_callback)
        callbacks_list.insert(0, router_health_callback)
    trainer.train(resume_from_checkpoint=training_arguments.resume_from_checkpoint)
    # Restore uniform checkpoint dtype before saving full non-LoRA checkpoints
    if cast_trainable_to_fp32 and not lora_arguments.use_lora:
        for param in model.parameters():
            if param.requires_grad and param.dtype != torch_dtype:
                param.data = param.data.to(torch_dtype)
    # Also saves the tokenizer (processing_class) from the main process
    trainer.save_model(training_arguments.output_dir)
    if trainer.is_world_process_zero():
        if not lora_arguments.use_lora:
            copy_modeling_files(
                script_arguments.model_id,
                training_arguments.output_dir,
                source=modeling_callback._source,
            )
            mark_trained(training_arguments.output_dir)
        else:
            _save_lora_router_biases(model, training_arguments.output_dir)


def _resolve_modeling_source(model_id):
    """Resolves the local directory holding modeling_*.py and mixturekit_config.json once."""
    if os.path.isdir(model_id):
        return model_id
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(
            model_id,
            allow_patterns=["*.py", "mixturekit_config.json"],
            local_files_only=True,
        )
    except Exception:
        return snapshot_download(model_id, allow_patterns=["*.py", "mixturekit_config.json"])


class ModelingFilesCallback(TrainerCallback):
    """Copies the modeling files into every saved checkpoint and marks it as trained."""

    def __init__(self, model_id, copy_files=True):
        self.model_id = model_id
        self.copy_files = copy_files
        self._source = _resolve_modeling_source(model_id) if copy_files else None

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            checkpoint = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            if os.path.isdir(checkpoint):
                if self.copy_files:
                    copy_modeling_files(self.model_id, checkpoint, source=self._source)
                mark_trained(checkpoint)


def copy_modeling_files(model_id, output_dir, source=None):
    """
    The merged model is loaded with trust_remote_code from its own modeling and
    configuration files, they are copied next to the trained weights so that the
    output can be loaded (or trained again) on its own.
    """
    source = source or _resolve_modeling_source(model_id)
    for file in os.listdir(source):
        keep = file.endswith(".py") or file == "mixturekit_config.json"
        if not keep:
            continue
        src = os.path.join(source, file)
        dst = os.path.join(output_dir, file)
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy2(src, dst)


def _normalize_training_config(config):
    """Keeps YAML training configs compatible across Transformers 4.x and 5.x."""
    normalized = dict(config)
    sft_fields = {f.name for f in fields(SFTConfig)}

    if "logging_dir" in normalized and "logging_dir" not in sft_fields:
        logging_dir = normalized.pop("logging_dir")
        if logging_dir:
            os.environ.setdefault("TENSORBOARD_LOGGING_DIR", str(logging_dir))
        logger.warning(
            "logging_dir is not supported by this transformers version; "
            "use the TENSORBOARD_LOGGING_DIR environment variable instead."
        )

    if "warmup_ratio" in normalized and "warmup_ratio" not in sft_fields:
        warmup_ratio = normalized.pop("warmup_ratio")
        if "warmup_steps" not in normalized and warmup_ratio is not None:
            normalized["warmup_steps"] = warmup_ratio
        logger.warning(
            "warmup_ratio is not supported by this transformers version; "
            "mapped to warmup_steps=%s.",
            warmup_ratio,
        )
    elif (
        "warmup_steps" in normalized
        and isinstance(normalized["warmup_steps"], float)
        and 0.0 < normalized["warmup_steps"] < 1.0
        and "warmup_ratio" in sft_fields
    ):
        warmup_ratio = normalized.pop("warmup_steps")
        normalized.setdefault("warmup_ratio", warmup_ratio)

    return normalized


def main(config_path):
    """Trains a merged model with the settings of a YAML file (see config_training.yaml)."""
    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"{config_path}: expected a YAML mapping")

    config = _normalize_training_config(config)
    parser = HfArgumentParser((LoraArguments, ScriptArguments, SFTConfig))
    lora_args, script_args, training_args = parser.parse_dict(config)
    training_function(lora_args, script_args, training_args)


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser(description="Train a merged MoE model with MixtureKit.")
    arg_parser.add_argument("config", help="Path to the YAML training configuration")
    arg_parser.add_argument("--local_rank", type=int, default=-1, help=argparse.SUPPRESS)
    cli_args, _ = arg_parser.parse_known_args()
    main(cli_args.config)
