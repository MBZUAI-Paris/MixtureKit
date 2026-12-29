"""
Benchmarks of merged models against their experts, with lm-evaluation-harness.

    mixturekit benchmark benchmark.yaml

The configuration lists the models (the experts and the merged models, Hub ids or
directories) and the lm-evaluation-harness tasks. The scores and the parameters (total and
active per token) are written as a Markdown table; the raw results are kept in a JSON file,
and the models already evaluated there are skipped when the command runs again.
"""

from __future__ import annotations

import gc
import json
import math
import os
from typing import Any, Callable, Dict, Optional, Tuple

# The metric reported for a task: the first one found
METRICS = [
    "acc_norm,none",
    "acc,none",
    "exact_match,strict-match",
    "exact_match,flexible-extract",
    "exact_match,none",
    "f1,none",
    "pass@1,create_test",
]
# What changes the scores: a model evaluated with other settings is evaluated again
SCORE_SETTINGS = ("num_fewshot", "limit", "dtype", "apply_chat_template", "include_path")

DEFAULTS: Dict[str, Any] = {
    "num_fewshot": None,
    "batch_size": "auto",
    "limit": None,
    "dtype": "bfloat16",
    "apply_chat_template": False,
    "output": "benchmark.md",
    "include_path": None,
    "device": None,  # cuda, mps or cpu; the first one available by default
}

# Metrics that are NOT on a 0..1 fraction scale (must not be multiplied by 100)
_RAW_METRIC_EXACT = {
    "bleu",
    "chrf",
    "ter",
    "sacrebleu",
    "bits_per_byte",
    "bpb",
    "ppl",
    "perplexity",
    "loss",
    "mse",
    "mae",
    "rmse",
}
_RAW_METRIC_SUBSTRINGS = ("perplexity", "bits_per_byte")


def _is_valid_score(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_percent_metric(metric_name: Optional[str]) -> bool:
    if not metric_name:
        return True
    lower = metric_name.lower()
    if lower in _RAW_METRIC_EXACT:
        return False
    return not any(sub in lower for sub in _RAW_METRIC_SUBSTRINGS)


def _md_cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def main_metric(task_results: Dict[str, Any]) -> Tuple[Optional[str], Optional[float]]:
    """The name and value of the metric reported for a task, from its lm-eval results."""
    if not isinstance(task_results, dict):
        return None, None
    for metric in METRICS:
        value = task_results.get(metric)
        if _is_valid_score(value):
            return metric.split(",")[0], float(value)
    for metric, value in task_results.items():
        if _is_valid_score(value) and "stderr" not in metric and metric != "alias":
            return metric.split(",")[0], float(value)
    return None, None


def _instantiate_for_count(config: Any) -> Any:
    import torch
    import transformers
    from transformers import AutoModel, AutoModelForCausalLM

    with torch.device("meta"):
        try:
            return AutoModelForCausalLM.from_config(config, trust_remote_code=True)
        except ValueError:
            # Multimodal models (e.g. Gemma3, Mistral3) cannot be built with AutoModelForCausalLM
            for auto_name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
                auto_cls = getattr(transformers, auto_name, None)
                if auto_cls is not None:
                    try:
                        return auto_cls.from_config(config, trust_remote_code=True)
                    except ValueError:
                        pass
            try:
                return AutoModel.from_config(config, trust_remote_code=True)
            except ValueError:
                text_config = config.get_text_config() if hasattr(config, "get_text_config") else None
                if text_config is not None and text_config is not config:
                    return AutoModelForCausalLM.from_config(text_config, trust_remote_code=True)
                raise


def count_parameters(model_id: str) -> Tuple[int, int]:
    """
    The number of parameters of a model and the number used for every token: for BTX,
    traditional MoE, and native exported MoEs (e.g. Mixtral, Qwen3-MoE, Qwen2-MoE,
    Granite-MoE), the routed experts count num_experts_per_tok / num_experts times.
    """
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    model = _instantiate_for_count(config)
    total = shared = 0
    for name, param in model.named_parameters():
        total += param.numel()
        if ".experts." not in name:
            shared += param.numel()
    del model

    method = getattr(config, "moe_method", None)
    if method == "bts":
        active = total  # BTS runs every expert in parallel
    elif method in ("btx", "traditional"):
        n_experts = getattr(config, "num_experts", None)
        top_k = getattr(config, "num_experts_per_tok", None)
        if n_experts and top_k:
            active = shared + (total - shared) * top_k / n_experts
        else:
            active = total
    else:
        # Native MoE models (exported Mixtral, Qwen3-MoE, Qwen2-MoE, Granite-MoE, etc.)
        text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
        n_experts = (
            getattr(text_config, "num_local_experts", None)
            or getattr(text_config, "num_experts", None)
            or getattr(text_config, "n_routed_experts", None)
        )
        top_k = getattr(text_config, "num_experts_per_tok", None)
        if n_experts and top_k and total > shared:
            active = shared + (total - shared) * top_k / n_experts
        else:
            active = total
    return total, int(active)


def _clear_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if getattr(torch, "mps", None) is not None and getattr(torch.backends, "mps", None) is not None:
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
    except Exception:
        pass


def _evaluate(model_id: str, settings: Dict[str, Any]) -> Dict[str, Any]:
    import lm_eval

    # Pass dict so local paths containing commas or '=' are never misparsed
    model_args = {
        "pretrained": model_id,
        "trust_remote_code": True,
        "dtype": settings["dtype"],
    }
    task_manager = None
    if settings["include_path"]:  # a directory of your own task definitions
        from lm_eval.tasks import TaskManager

        task_manager = TaskManager(include_path=settings["include_path"])
    from .routing import default_device

    output = lm_eval.simple_evaluate(
        model="hf",
        model_args=model_args,
        device=settings["device"] or default_device(),
        tasks=list(settings["tasks"]),
        num_fewshot=settings["num_fewshot"],
        batch_size=settings["batch_size"],
        limit=settings["limit"],
        apply_chat_template=settings["apply_chat_template"],
        task_manager=task_manager,
    )
    if not output or "results" not in output:
        return {}
    return output["results"]


def _billions(n: int) -> str:
    return f"{n / 1e9:.2f}B" if n >= 1e8 else f"{n / 1e6:.1f}M"


def table(settings: Dict[str, Any], results: Dict[str, Any]) -> str:
    """The Markdown table of the scores, one row per model and one column per task."""
    tasks = list(settings["tasks"])
    header = ["Model", "Parameters", "Active"]
    task_metrics: Dict[str, Optional[str]] = {}
    for task in tasks:
        metric = next(
            (main_metric(r["tasks"].get(task, {}))[0] for r in results.values() if task in r.get("tasks", {})),
            None,
        )
        task_metrics[task] = metric
        header.append(_md_cell(f"{task} ({metric})" if metric else task))
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]

    any_pct = False
    any_raw = False
    for model in settings["models"]:
        result = results.get(model["name"])
        if result is None:
            continue
        row = [
            _md_cell(model["name"]),
            _billions(result["parameters"]),
            _billions(result["active_parameters"]),
        ]
        for task in tasks:
            metric_name, value = main_metric(result.get("tasks", {}).get(task, {}))
            if value is None:
                row.append("–")
            elif _is_percent_metric(metric_name or task_metrics.get(task)):
                any_pct = True
                row.append(f"{100 * value:.1f}")
            else:
                any_raw = True
                row.append(f"{value:.2f}" if abs(value) < 100 else f"{value:.1f}")
        lines.append("| " + " | ".join(row) + " |")

    notes = [
        f"{k}: {settings[k]}"
        for k in ("num_fewshot", "limit", "apply_chat_template")
        if settings[k] is not None and settings[k] is not False
    ]
    if any_raw and any_pct:
        scale = "Percentage metrics in %; perplexity/BLEU/chrF/TER/bits_per_byte in raw units"
    elif any_raw and not any_pct:
        scale = "Raw scores"
    else:
        scale = "Scores in %"
    footer = f"\n{scale}, lm-evaluation-harness" + (f" ({', '.join(notes)})" if notes else "") + ".\n"
    return "\n".join(lines) + "\n" + footer


def _validate_config(settings: Dict[str, Any]) -> None:
    models = settings.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("models must be a non-empty list of {name, model_id} mappings")
    names = []
    for idx, model in enumerate(models):
        if (
            not isinstance(model, dict)
            or not isinstance(model.get("name"), str)
            or not model["name"].strip()
            or not isinstance(model.get("model_id"), str)
            or not model["model_id"].strip()
        ):
            raise ValueError(f"models[{idx}] must be a mapping with non-empty 'name' and 'model_id'")
        names.append(model["name"])
    if len(set(names)) != len(names):
        raise ValueError("The models need different names")

    tasks = settings.get("tasks")
    if not isinstance(tasks, list) or not tasks or not all(isinstance(t, str) and t.strip() for t in tasks):
        raise ValueError("tasks must be a non-empty list of task names")


def run(
    config: Dict[str, Any],
    evaluate: Callable[[str, Dict[str, Any]], Dict[str, Any]] = _evaluate,
    parameters: Callable[[str], Tuple[int, int]] = count_parameters,
) -> str:
    """
    This function evaluates every model of the configuration that is not in the results
    file yet, and writes the results and the Markdown table. It returns the table.

    Parameters
    ----------
    config: dict
        `models` (a list of {name, model_id}), `tasks` (lm-evaluation-harness task names)
        and optionally num_fewshot, batch_size, limit, dtype, device, apply_chat_template,
        include_path (a directory of your own lm-evaluation-harness tasks) and output (the
        Markdown file; the results go next to it as .json).
    """
    if not isinstance(config, dict):
        raise ValueError("benchmark config must be a mapping")
    settings = DEFAULTS | config
    _validate_config(settings)

    output = settings["output"]
    output_parent = os.path.dirname(os.path.abspath(output))
    if output_parent:
        os.makedirs(output_parent, exist_ok=True)
    base, ext = os.path.splitext(output)
    results_file = base + ".results.json" if ext.lower() == ".json" else base + ".json"

    results: Dict[str, Any] = {}
    if os.path.exists(results_file):
        with open(results_file, encoding="utf-8") as f:
            results = json.load(f)

    score_settings = {key: settings[key] for key in SCORE_SETTINGS}
    for model in settings["models"]:
        done = results.get(model["name"], {})
        same_context = (
            done.get("model_id") == model["model_id"]
            and done.get("settings") == score_settings
        )
        done_tasks = done.get("tasks", {}) if same_context else {}
        missing_tasks = [t for t in settings["tasks"] if t not in done_tasks]
        if same_context and not missing_tasks:
            print(f"{model['name']}: already evaluated")
            continue

        if same_context and done_tasks:
            print(f"{model['name']}: evaluating {len(missing_tasks)} new task(s) on {model['model_id']}")
            total = done.get("parameters")
            active = done.get("active_parameters")
            if total is None or active is None:
                total, active = parameters(model["model_id"])
            eval_settings = {**settings, "tasks": missing_tasks}
        else:
            print(f"{model['name']}: evaluating {model['model_id']}")
            total, active = parameters(model["model_id"])
            eval_settings = settings

        try:
            new_tasks = evaluate(model["model_id"], eval_settings)
        finally:
            _clear_memory()

        merged_tasks = {**done_tasks, **(new_tasks or {})} if same_context else (new_tasks or {})
        results[model["name"]] = {
            "model_id": model["model_id"],
            "parameters": total,
            "active_parameters": active,
            "settings": score_settings,
            "tasks": merged_tasks,
        }
        # Saved after every model: a long run can be resumed
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str)

    markdown = table(settings, results)
    with open(output, "w", encoding="utf-8") as f:
        f.write(markdown)
    return markdown
