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


def _unwrap_model(model):
    """Unwraps PEFT, DDP/DataParallel, and torch.compile wrappers to the underlying model."""
    current = model
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if hasattr(current, "_orig_mod") and current._orig_mod is not None:
            current = current._orig_mod
        elif hasattr(current, "module") and current.module is not None:
            current = current.module
        elif hasattr(current, "get_base_model"):
            base = current.get_base_model()
            if base is None or base is current:
                break
            current = base
        else:
            break
    return current


def _to_scalar_float(value):
    """Converts a scalar tensor or number to a detached Python float (zero graph retention)."""
    if value is None:
        return None
    if torch.is_tensor(value):
        return float(value.detach().float().item())
    return float(value)


def moe_loss_function(model):
    """
    A loss function for transformers' Trainer and trl's SFTTrainer (`compute_loss_func`):
    the language modeling loss plus the load balancing loss (and optional router z-loss)
    of the routers, all normalized over the accumulated batches. Computing the loss from
    the model outputs also makes recent trl versions call the forward of the merged model,
    which returns the load balancing loss.

    Attaches detached Python-float telemetry (`_last_router_metrics`) onto `model` so
    `RouterHealthCallback` logs live router health with zero extra forward passes and
    zero memory retention.

    Parameters
    ----------
    model: PreTrainedModel
        The merged model (or a PEFT model wrapping it).
    """
    text_config = model.config.get_text_config()
    vocab_size = text_config.vocab_size
    base_model = _unwrap_model(model)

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

        # Record detached scalar router telemetry on model for RouterHealthCallback
        metrics = {}
        if aux_loss is not None:
            metrics["aux_loss"] = _to_scalar_float(aux_loss)
        if z_loss is not None:
            metrics["z_loss"] = _to_scalar_float(z_loss)
        overflow_rate = outputs.get("router_overflow_rate")
        if overflow_rate is not None:
            metrics["router_overflow_rate"] = _to_scalar_float(overflow_rate)
        seq = getattr(model, "_router_metrics_seq", 0) + 1
        model._last_router_metrics = metrics
        model._router_metrics_seq = seq
        if base_model is not None and base_model is not model:
            base_model._last_router_metrics = metrics
            base_model._router_metrics_seq = seq

        return loss

    return loss_function


class RouterHealthCallback(transformers.TrainerCallback):
    """
    Lightweight Trainer callback that records recent router health metrics (`aux_loss`,
    `z_loss`, `router_overflow_rate`) and DeepSeek-V3 `e_score_correction_bias`
    statistics (`bias_min`, `bias_max`, `bias_std`) and injects them into `logs` during
    `on_log(...)` for WandB, TensorBoard, and console logging with zero extra forwards.
    """

    def __init__(self, model=None):
        self.model = model
        self._totals = {}
        self._counts = {}
        self._last_seq = None

    def _read_latest_metrics(self, model):
        candidates = []
        for candidate in (model, self.model):
            if candidate is not None:
                candidates.append(candidate)
                unwrapped = _unwrap_model(candidate)
                if unwrapped is not None and unwrapped is not candidate:
                    candidates.append(unwrapped)
        best_metrics = None
        best_seq = None
        for obj in candidates:
            metrics = getattr(obj, "_last_router_metrics", None)
            if isinstance(metrics, dict):
                seq = getattr(obj, "_router_metrics_seq", None)
                if best_metrics is None or (
                    seq is not None and (best_seq is None or seq > best_seq)
                ):
                    best_metrics = metrics
                    best_seq = seq
        return best_metrics, best_seq

    def _record_latest(self, model):
        metrics, seq = self._read_latest_metrics(model)
        if not metrics:
            return
        if seq is not None and seq == self._last_seq:
            return
        self._last_seq = seq
        for key, value in metrics.items():
            if value is None:
                continue
            val = float(value)
            self._totals[key] = self._totals.get(key, 0.0) + val
            self._counts[key] = self._counts.get(key, 0) + 1

    def _bias_stats(self, model):
        target = _unwrap_model(model or self.model)
        if target is None:
            return {}
        routed = target.__dict__.get("_routed_modules")
        if routed is None:
            routed = [m for m in target.modules() if hasattr(m, "e_score_correction_bias")]
        biases = []
        for module in routed:
            bias = getattr(module, "e_score_correction_bias", None)
            if isinstance(bias, torch.Tensor) and not bias.is_meta and bias.numel() > 0:
                biases.append(bias.detach().float().reshape(-1).cpu())
        if not biases:
            return {}
        flat = torch.cat(biases)
        return {
            "bias_min": float(flat.min().item()),
            "bias_max": float(flat.max().item()),
            "bias_std": float(flat.std(unbiased=False).item()) if flat.numel() > 1 else 0.0,
        }

    def on_substep_end(self, args, state, control, model=None, **kwargs):
        self._record_latest(model or self.model)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        self._record_latest(model or self.model)

    def on_log(self, args, state, control, logs=None, model=None, **kwargs):
        if logs is None:
            return
        # Skip evaluation-only or end-of-training summary logs
        if "loss" not in logs and (
            any(k.startswith("eval_") for k in logs) or "train_runtime" in logs
        ):
            return
        target = model or self.model
        self._record_latest(target)
        injected = {}
        if self._counts:
            for key, count in self._counts.items():
                injected[key] = self._totals[key] / count
            self._totals.clear()
            self._counts.clear()
        else:
            metrics, _ = self._read_latest_metrics(target)
            if metrics:
                for key, value in metrics.items():
                    if value is not None:
                        injected[key] = float(value)
        injected.update(self._bias_stats(target))
        if injected:
            logs.update(injected)
            # Trainer appends a shallow copy of `logs` to state.log_history before
            # invoking on_log callbacks; keep the latest history entry in sync too.
            log_history = getattr(state, "log_history", None) if state is not None else None
            if log_history and isinstance(log_history[-1], dict):
                if log_history[-1].get("step") == getattr(state, "global_step", None):
                    log_history[-1].update(injected)


def configure_router_balancing(
    model,
    alpha=None,
    router_z_loss_coef=None,
    router_bias_update_speed=None,
    router_top_p=None,
    expert_capacity_factor=None,
):
    """
    Applies optional training-time router overrides (`alpha`, `router_z_loss_coef`,
    DeepSeek-V3 auxiliary-loss-free `router_bias_update_speed`, `router_top_p`, and
    `expert_capacity_factor`) to a loaded MixtureKit model (or PEFT wrapper).
    """
    target = _unwrap_model(model)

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

    if router_top_p is not None:
        if (
            isinstance(router_top_p, bool)
            or not isinstance(router_top_p, (int, float))
            or not math.isfinite(router_top_p)
            or router_top_p <= 0.0
            or router_top_p > 1.0
        ):
            raise ValueError(
                f"router_top_p must be None or a finite number in (0.0, 1.0], got {router_top_p!r}"
            )
        top_p_val = float(router_top_p)
        if hasattr(target, "set_router_top_p"):
            target.set_router_top_p(top_p_val)
        else:
            target.config.router_top_p = top_p_val

    if expert_capacity_factor is not None:
        if (
            isinstance(expert_capacity_factor, bool)
            or not isinstance(expert_capacity_factor, (int, float))
            or not math.isfinite(expert_capacity_factor)
            or expert_capacity_factor <= 0.0
        ):
            raise ValueError(
                "expert_capacity_factor must be None or a positive finite number, "
                f"got {expert_capacity_factor!r}"
            )
        cap_val = float(expert_capacity_factor)
        if hasattr(target, "set_expert_capacity_factor"):
            target.set_expert_capacity_factor(cap_val)
        else:
            target.config.expert_capacity_factor = cap_val

    # Keep e_score_correction_bias in float32 with requires_grad=False so small gamma
    # updates (e.g. 0.001) do not vanish under bf16/fp16 rounding or enter autograd.
    for module in target.__dict__.get("_routed_modules") or ():
        bias = getattr(module, "e_score_correction_bias", None)
        if isinstance(bias, torch.Tensor) and not bias.is_meta:
            if bias.dtype != torch.float32:
                bias = bias.float()
                module._buffers["e_score_correction_bias"] = bias
            if bias.requires_grad:
                bias.requires_grad_(False)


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
