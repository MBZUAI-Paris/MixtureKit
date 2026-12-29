"""Training helpers for models merged with MixtureKit."""

import json
import math
import os

import torch
import transformers

_TRANSFORMERS_MAJOR = int(transformers.__version__.split(".")[0])


def load_balancing_weight(labels, num_items_in_batch=None):
    """
    The weight of the load balancing loss of a batch: with gradient accumulation (or
    several devices), transformers divides the language modeling loss of each batch by the
    number of target tokens of all the accumulated batches (`num_items_in_batch`), and the
    load balancing loss gets the share of the target tokens of its batch, so that it is
    averaged over the accumulated batches instead of summed.
    """
    if num_items_in_batch is None:
        return 1.0
    # Counted like transformers counts num_items_in_batch: shifted labels from version 5
    targets = labels[..., 1:] if _TRANSFORMERS_MAJOR >= 5 else labels
    n_tokens = (targets != -100).sum()
    if not isinstance(num_items_in_batch, torch.Tensor):
        num_items_in_batch = torch.tensor(num_items_in_batch, device=n_tokens.device)
    else:
        num_items_in_batch = num_items_in_batch.to(n_tokens.device)
    # No target token in the accumulated batches: no loss, and no 0 / 0
    return n_tokens / num_items_in_batch.clamp(min=1)


def _has_target_tokens(labels):
    """Whether causal LM shifted labels contain at least one non-ignored (-100) token."""
    if labels is None or labels.numel() == 0 or labels.shape[-1] <= 1:
        return False
    return bool((labels[..., 1:] != -100).any().item())


def moe_loss_function(model):
    """
    A loss function for transformers' Trainer and trl's SFTTrainer (`compute_loss_func`):
    the language modeling loss plus the load balancing loss (and optional router z-loss)
    of the routers, all normalized over the accumulated batches. Computing the loss from
    the model outputs also makes recent trl versions call the forward of the merged model,
    which returns the load balancing loss.

    Parameters
    ----------
    model: PreTrainedModel
        The merged model (or a PEFT model wrapping it).
    """
    text_config = model.config.get_text_config()
    vocab_size = text_config.vocab_size

    def loss_function(outputs, labels, num_items_in_batch=None):
        logits = outputs["logits"]
        if _has_target_tokens(labels):
            loss = model.loss_function(
                logits, labels, vocab_size=vocab_size, num_items_in_batch=num_items_in_batch
            )
        else:
            # Avoid 0/0 NaN from cross_entropy when an entire batch is masked (-100)
            loss = logits.float().sum() * 0.0

        weight = None
        # The unweighted load balancing loss of the batch (the forward has no labels here)
        aux_loss = outputs.get("aux_loss")
        if aux_loss is not None:
            weight = load_balancing_weight(labels, num_items_in_batch)
            w = weight.to(loss.device, torch.float32) if torch.is_tensor(weight) else weight
            loss = loss + (aux_loss.to(loss.device, torch.float32) * w).to(loss.dtype)

        # Optional router z-loss, scaled by router_z_loss_coef when configured
        z_loss = outputs.get("z_loss")
        if z_loss is not None:
            z_coef = getattr(model.config, "router_z_loss_coef", None)
            if z_coef is None:
                z_coef = getattr(text_config, "router_z_loss_coef", 0.0)
            if z_coef:
                if weight is None:
                    weight = load_balancing_weight(labels, num_items_in_batch)
                w = weight.to(loss.device, torch.float32) if torch.is_tensor(weight) else weight
                loss = loss + (z_loss.to(loss.device, torch.float32) * float(z_coef) * w).to(loss.dtype)

        return loss

    return loss_function


def configure_router_balancing(
    model,
    alpha=None,
    router_z_loss_coef=None,
    router_bias_update_speed=None,
):
    """
    Applies optional training-time router balancing overrides (`alpha`,
    `router_z_loss_coef`, and DeepSeek-V3 auxiliary-loss-free
    `router_bias_update_speed`) to a loaded MixtureKit model (or PEFT wrapper).
    """
    target = model.get_base_model() if hasattr(model, "get_base_model") else model

    def _validate_non_negative(name, value):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
        return float(value)

    if alpha is not None:
        alpha_val = _validate_non_negative("alpha", alpha)
        if hasattr(target, "set_load_balancing_alpha"):
            target.set_load_balancing_alpha(alpha_val)
        else:
            target.config.alpha = alpha_val

    if router_z_loss_coef is not None:
        z_val = _validate_non_negative("router_z_loss_coef", router_z_loss_coef)
        if hasattr(target, "set_router_z_loss_coef"):
            target.set_router_z_loss_coef(z_val)
        else:
            target.config.router_z_loss_coef = z_val

    if router_bias_update_speed is not None:
        speed_val = _validate_non_negative("router_bias_update_speed", router_bias_update_speed)
        if hasattr(target, "set_router_bias_update_speed"):
            target.set_router_bias_update_speed(speed_val)
        else:
            target.config.router_bias_update_speed = speed_val

    # Keep e_score_correction_bias in float32 during training so small gamma updates
    # (e.g. 0.001) do not vanish under bf16/fp16 rounding.
    if float(getattr(target.config, "router_bias_update_speed", 0.0) or 0.0) > 0.0:
        for module in target.__dict__.get("_routed_modules") or ():
            bias = getattr(module, "e_score_correction_bias", None)
            if isinstance(bias, torch.Tensor) and not bias.is_meta and bias.dtype != torch.float32:
                module._buffers["e_score_correction_bias"] = bias.float()


def mark_trained(output_dir):
    """Records in the saved configuration that the routers or stitch layers were trained."""
    path = os.path.join(output_dir, "config.json")
    if not os.path.exists(path):  # LoRA adapters: the base model's config is unchanged
        return
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    config["mixturekit_trained"] = True
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
