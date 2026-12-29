"""
The `mixturekit` command.

    mixturekit build config.yaml [--output DIR] [--dry-run] [--push-to-hub ORG/NAME]
    mixturekit inspect MODEL_OR_CONFIG [--json]
    mixturekit upgrade MODEL [--base-model-class CLS]
    mixturekit doctor [--json]
    mixturekit train config_training.yaml
    mixturekit calibrate MODEL [--data FILE] [--method ridge|prototype] [--output DIR]
    mixturekit prune MODEL [--output DIR] [--drop EXPERT ...] [--prompts FILE] [--dry-run]
    mixturekit merge-experts MODEL [--output DIR] [--pairs A,B ...] [--prompts FILE] [--num-merges 1] [--method average|slerp|subspace_svd] [--device DEV] [--dry-run] [--json]
    mixturekit audit-quant MODEL (--text TEXT | --prompts FILE) [--bits 4] [--group-size 64] [--format int|mxfp4] [--device DEV] [--json]
    mixturekit steer MODEL --pos FILE --neg FILE [--top-n 5] [--device DEV] [--json]
    mixturekit compress MODEL OUTPUT [--rank 16] [--base-strategy mean|expert_0] [--json]
    mixturekit expand MODEL OUTPUT [--add-experts 1] [--source EXPERT ...] [--prompts FILE] [--noise-std 1e-4] [--seed 42] [--device DEV] [--json]
    mixturekit studio [MODEL] [--compare MODEL_B] [--device DEV] [--host 127.0.0.1] [--port 7860] [--lock-model]
    mixturekit visualize MODEL [--compare OTHER] [--backend auto|studio|streamlit] [--text "..." | --prompts-file FILE] [--html routing.html --json out.json --csv out.csv]
    mixturekit card MODEL [--repo-id ORG/NAME]
    mixturekit push MODEL ORG/NAME [--private]
    mixturekit export MODEL OUTPUT [--target TARGET] [--verify] [--verify-logits] [--fused-experts] [--gguf-script]
    mixturekit upcycle MODEL MODEL_TYPE [--num-splits 4] [--top-k 2] [--strategy importance|contiguous]
    mixturekit ablate config.yaml [--output DIR] [--device DEV] [--json]
    mixturekit serve-config MODEL OUTPUT [--quant Q4_K_M] [--port 8000] [--tp 1] [--json]
    mixturekit benchmark benchmark.yaml
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import importlib.util
import inspect as py_inspect
import io
import json
import os
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

DEFAULT_TEXT = "Bonjour ! The integral of x^2 is x^3 / 3. صباح الخير يا صاحبي"
DTYPES = ("bfloat16", "float16", "float32")
VALID_METHODS = ("btx", "traditional", "bts")


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def _json_stdout_guard(as_json: bool) -> Any:
    """Redirect incidental stdout noise to stderr when emitting machine-readable JSON."""
    return contextlib.redirect_stdout(sys.stderr) if as_json else contextlib.nullcontext()


def _free_loaded_model() -> None:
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


def _format_compare_csv(trace: Any, other_trace: Any, diff: Dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["token_index", "token", "before_expert", "after_expert", "flipped"])
    dom_before = trace.dominant_experts()
    dom_after = other_trace.dominant_experts()
    flipped_set = set(diff.get("flipped_indices") or ())
    num_tokens = min(len(trace.tokens), len(other_trace.tokens))
    for idx in range(num_tokens):
        b_name = trace.experts[dom_before[idx]] if trace.experts and idx < len(dom_before) else ""
        a_name = (
            other_trace.experts[dom_after[idx]]
            if other_trace.experts and idx < len(dom_after)
            else ""
        )
        writer.writerow([idx, trace.tokens[idx], b_name, a_name, idx in flipped_set])
    return buf.getvalue()


def _print_compare_summary(model_before: str, model_after: str, diff: Dict[str, Any]) -> None:
    print(f"Routing diff · {model_before} → {model_after}")
    flip_rate = float(diff.get("flip_rate", 0.0))
    flipped_tokens = int(diff.get("flipped_tokens", 0))
    num_tokens = int(diff.get("num_tokens", 0))
    print(f"  Token flip rate:        {flip_rate:.1%} ({flipped_tokens}/{num_tokens} tokens)")

    ent_before = float(diff.get("entropy_before", 0.0))
    ent_after = float(diff.get("entropy_after", 0.0))
    ent_delta = float(diff.get("entropy_delta", ent_after - ent_before))
    print(f"  Mean entropy:           {ent_before:.3f} → {ent_after:.3f} ({ent_delta:+.3f})")

    cv_before = float(diff.get("load_imbalance_cv_before", 0.0))
    cv_after = float(diff.get("load_imbalance_cv_after", 0.0))
    cv_delta = float(diff.get("load_imbalance_cv_delta", cv_after - cv_before))
    print(f"  Load imbalance CV:      {cv_before:.3f} → {cv_after:.3f} ({cv_delta:+.3f})")

    recovered = list(diff.get("recovered_experts") or [])
    dead_before = list(diff.get("dead_experts_before") or [])
    dead_after = list(diff.get("dead_experts_after") or [])
    if recovered:
        names = ", ".join(str(e) for e in recovered)
        print(
            f"  Dead experts recovered: {len(recovered)} ({names}) "
            f"[{len(dead_before)} → {len(dead_after)} dead]"
        )
    else:
        print(f"  Dead experts recovered: 0 [{len(dead_before)} → {len(dead_after)} dead]")


def _format_trace_json(trace: Any) -> str:
    if hasattr(trace, "to_json"):
        payload = trace.to_json()
        return payload if isinstance(payload, str) else json.dumps(payload, indent=2)
    data = {
        "method": trace.method,
        "tokens": trace.tokens,
        "experts": trace.experts,
        "expert_share": trace.expert_share(),
        "layers": {name: weights.tolist() for name, weights in trace.layers.items()},
    }
    return json.dumps(data, indent=2)


def _format_trace_csv(trace: Any) -> str:
    if hasattr(trace, "to_csv"):
        return trace.to_csv()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["token_index", "token", "dominant_expert", *trace.experts])
    weights = trace.mean_weights().tolist()
    dominant = trace.dominant_experts()
    for idx, (tok, dom, row) in enumerate(zip(trace.tokens, dominant, weights)):
        writer.writerow([idx, tok, trace.experts[dom], *[f"{w:.6f}" for w in row]])
    return buf.getvalue()


def _print_trace_summary(trace: Any) -> None:
    if not hasattr(trace, "summary"):
        return
    try:
        summary = trace.summary()
    except Exception:
        return
    if not isinstance(summary, dict):
        return
    entropy = summary.get("normalized_entropy")
    if entropy is None:
        entropy = summary.get("mean_entropy", summary.get("entropy"))
    cv = summary.get("load_imbalance_cv")
    if isinstance(entropy, (int, float)) and isinstance(cv, (int, float)):
        print(f"  routing entropy: {entropy:.3f} · load imbalance CV: {cv:.3f}")
    elif isinstance(entropy, (int, float)):
        print(f"  routing entropy: {entropy:.3f}")
    dead = summary.get("dead_experts") or []
    if dead:
        names = [trace.experts[e] if isinstance(e, int) and 0 <= e < len(trace.experts) else str(e) for e in dead]
        print(f"  WARNING: dead experts (unused): {', '.join(names)}")


def _load_corpus_prompts_file(path: str) -> Union[Dict[str, List[str]], List[str]]:
    if not os.path.isfile(path):
        sys.exit(f"{path}: no such file")
    _, ext = os.path.splitext(path.lower())
    try:
        with open(path, encoding="utf-8") as f:
            raw_text = f.read()
    except OSError as error:
        sys.exit(f"{path}: {error}")

    if ext in (".json", ".yaml", ".yml"):
        try:
            if ext == ".json":
                parsed = json.loads(raw_text)
            else:
                import yaml

                parsed = yaml.safe_load(raw_text)
        except Exception as error:
            sys.exit(f"{path}: {error}")

        if isinstance(parsed, dict):
            domain_map: Dict[str, List[str]] = {}
            for domain, items in parsed.items():
                if isinstance(items, str):
                    cleaned = [items.strip()] if items.strip() else []
                elif isinstance(items, list) and all(isinstance(item, str) for item in items):
                    cleaned = [item.strip() for item in items if item.strip()]
                else:
                    sys.exit(
                        f"{path}: domain {domain!r} must map to a list of prompt strings"
                    )
                if cleaned:
                    domain_map[str(domain)] = cleaned
            if not domain_map:
                sys.exit(f"{path}: no prompts found")
            return domain_map

        if isinstance(parsed, list):
            if all(isinstance(item, str) for item in parsed):
                prompts = [item.strip() for item in parsed if item.strip()]
                if not prompts:
                    sys.exit(f"{path}: no prompts found")
                return prompts
            if all(isinstance(item, dict) for item in parsed):
                domain_map = {}
                for idx, item in enumerate(parsed):
                    text = item.get("prompt") if "prompt" in item else item.get("text")
                    if not isinstance(text, str) or not text.strip():
                        sys.exit(f"{path}: entry {idx} must include a non-empty 'prompt' or 'text' string")
                    domain = str(item.get("domain") or "default")
                    domain_map.setdefault(domain, []).append(text.strip())
                if not domain_map:
                    sys.exit(f"{path}: no prompts found")
                return domain_map
            sys.exit(f"{path}: expected a mapping {{domain: [prompts...]}} or list of prompt strings")

        sys.exit(f"{path}: expected a mapping {{domain: [prompts...]}} or list of prompt strings")

    prompts = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if not prompts:
        sys.exit(f"{path}: no prompts found")
    return prompts


def _corpus_summary_dict(corpus: Any) -> Dict[str, Any]:
    if isinstance(corpus, dict):
        return corpus
    if hasattr(corpus, "summary") and callable(corpus.summary):
        try:
            res = corpus.summary()
            if isinstance(res, dict):
                return res
        except Exception:
            pass
    return {}


def _extract_domain_expert_matrix(
    corpus: Any, summary: Dict[str, Any], experts: List[str]
) -> Dict[str, Dict[str, float]]:
    raw = None
    for attr in ("domain_expert_matrix", "domain_matrix", "domain_specialization"):
        fn = getattr(corpus, attr, None)
        if callable(fn):
            try:
                raw = fn()
                break
            except Exception:
                pass
    if raw is None:
        for key in (
            "domain_expert_matrix",
            "domain_matrix",
            "domain_specialization",
            "domain_expert_load",
            "domain_loads",
            "per_domain_load",
        ):
            if summary.get(key) is not None:
                raw = summary[key]
                break

    if raw is None:
        return {}

    if isinstance(raw, dict):
        out: Dict[str, Dict[str, float]] = {}
        for domain, row in raw.items():
            if isinstance(row, dict):
                out[str(domain)] = {str(k): float(v) for k, v in row.items()}
            else:
                vals = row.tolist() if hasattr(row, "tolist") else list(row)
                labels = experts if len(experts) == len(vals) else [f"expert {i}" for i in range(len(vals))]
                out[str(domain)] = {name: float(v) for name, v in zip(labels, vals)}
        return out

    rows = raw.tolist() if hasattr(raw, "tolist") else list(raw)
    domains = list(
        summary.get("domains")
        or getattr(corpus, "domains", None)
        or getattr(corpus, "domain_names", None)
        or [f"domain_{i}" for i in range(len(rows))]
    )
    out = {}
    for domain, row in zip(domains, rows):
        vals = row.tolist() if hasattr(row, "tolist") else list(row)
        labels = experts if len(experts) == len(vals) else [f"expert {i}" for i in range(len(vals))]
        out[str(domain)] = {name: float(v) for name, v in zip(labels, vals)}
    return out


def _print_corpus_summary(corpus: Any) -> None:
    summary = _corpus_summary_dict(corpus)
    method = str(getattr(corpus, "method", None) or summary.get("method") or "moe").upper()
    experts = list(getattr(corpus, "experts", None) or summary.get("experts") or [])
    num_prompts = summary.get("num_prompts")
    if num_prompts is None and hasattr(corpus, "traces"):
        try:
            num_prompts = len(corpus.traces)
        except Exception:
            num_prompts = None
    num_tokens = summary.get("num_tokens", summary.get("total_tokens"))
    header_parts = [f"{method} corpus"]
    if num_prompts is not None:
        header_parts.append(f"{num_prompts} prompts")
    if num_tokens is not None:
        header_parts.append(f"{num_tokens} tokens")
    print(" · ".join(header_parts))

    matrix = _extract_domain_expert_matrix(corpus, summary, experts)
    if matrix:
        print("  Domain x Expert specialization:")
        width = max(len(d) for d in matrix) + 1
        for domain, row in matrix.items():
            if not row:
                continue
            parts = "  ".join(f"{name}={val:.1%}" for name, val in row.items())
            dom_expert = max(row, key=row.__getitem__)
            print(f"    {domain:<{width}} {parts}  [dominant: {dom_expert}]")

    purity = summary.get("domain_purity")
    if purity is None:
        purity = summary.get("mean_domain_purity")
    if purity is None and hasattr(corpus, "domain_purity") and callable(corpus.domain_purity):
        try:
            purity = corpus.domain_purity()
        except Exception:
            purity = None
    if isinstance(purity, (int, float)) and not isinstance(purity, bool):
        print(f"  Domain purity:      {float(purity):.3f} ({float(purity):.1%})")
    elif isinstance(purity, dict) and purity:
        overall = purity.get("overall", purity.get("mean", purity.get("score")))
        if isinstance(overall, (int, float)) and not isinstance(overall, bool):
            print(f"  Domain purity:      {float(overall):.3f} ({float(overall):.1%})")
        else:
            numeric = {k: float(v) for k, v in purity.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            if numeric:
                mean_p = sum(numeric.values()) / len(numeric)
                detail = ", ".join(f"{k}={v:.1%}" for k, v in numeric.items())
                print(f"  Domain purity:      {mean_p:.3f} ({detail})")

    entropy = summary.get("mean_entropy")
    if entropy is None:
        entropy = summary.get("normalized_entropy", summary.get("entropy"))
    if entropy is None and hasattr(corpus, "mean_entropy") and callable(corpus.mean_entropy):
        try:
            entropy = corpus.mean_entropy()
        except Exception:
            entropy = None
    cv = summary.get("load_imbalance_cv")
    if isinstance(entropy, (int, float)) and not isinstance(entropy, bool):
        if isinstance(cv, (int, float)) and not isinstance(cv, bool):
            print(f"  Mean entropy:       {float(entropy):.3f} · load imbalance CV: {float(cv):.3f}")
        else:
            print(f"  Mean entropy:       {float(entropy):.3f}")

    dead = summary.get("dead_experts")
    if dead is None and hasattr(corpus, "dead_experts") and callable(corpus.dead_experts):
        try:
            dead = corpus.dead_experts()
        except Exception:
            dead = None
    if dead:
        names = [
            experts[e] if isinstance(e, int) and 0 <= e < len(experts) else str(e)
            for e in dead
        ]
        print(f"  Dead experts:       {', '.join(names)}")
    else:
        print("  Dead experts:       none")


def _format_corpus_html(corpus: Any, title: str) -> str:
    for method_name in ("to_report_html", "to_html"):
        fn = getattr(corpus, method_name, None)
        if callable(fn):
            try:
                sig = py_inspect.signature(fn)
                params = sig.parameters
                has_var_kw = any(p.kind == py_inspect.Parameter.VAR_KEYWORD for p in params.values())
                if "title" in params or has_var_kw:
                    return str(fn(title=title))
                return str(fn())
            except (TypeError, ValueError):
                return str(fn())
    raise ValueError("RoutingCorpus does not implement to_report_html()")


def _format_corpus_json(corpus: Any) -> str:
    if hasattr(corpus, "to_json") and callable(corpus.to_json):
        payload = corpus.to_json()
        return payload if isinstance(payload, str) else json.dumps(payload, indent=2, ensure_ascii=False)
    summary = _corpus_summary_dict(corpus)
    return json.dumps(summary, indent=2, ensure_ascii=False, default=str)


def _format_corpus_csv(corpus: Any) -> str:
    if hasattr(corpus, "to_csv") and callable(corpus.to_csv):
        return str(corpus.to_csv())
    summary = _corpus_summary_dict(corpus)
    experts = list(getattr(corpus, "experts", None) or summary.get("experts") or [])
    matrix = _extract_domain_expert_matrix(corpus, summary, experts)
    buf = io.StringIO()
    writer = csv.writer(buf)
    if matrix:
        cols = experts or list(next(iter(matrix.values())).keys())
        writer.writerow(["domain", *cols])
        for domain, row in matrix.items():
            writer.writerow([domain, *(f"{row.get(c, 0.0):.6f}" for c in cols)])
    else:
        writer.writerow(["domain"])
    return buf.getvalue()


def _studio_dist_index() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "_studio_dist", "index.html")


def _studio_missing_deps() -> List[str]:
    return [pkg for pkg in ("fastapi", "uvicorn") if importlib.util.find_spec(pkg) is None]


def _studio_available() -> bool:
    return not _studio_missing_deps() and os.path.isfile(_studio_dist_index())


def _launch_studio(
    *,
    model: Optional[str] = None,
    compare_model: Optional[str] = None,
    device: Optional[str] = None,
    host: str = "127.0.0.1",
    port: int = 7860,
    lock_model: Optional[bool] = None,
) -> int:
    missing = _studio_missing_deps()
    if missing:
        sys.exit(
            f'MixtureKit Studio needs {", ".join(missing)}: install the vis extra, '
            'pip install "mixturekit[vis]"'
        )
    try:
        from .studio_api import run_studio
    except ImportError as error:
        sys.exit(
            f'MixtureKit Studio could not be loaded ({error}): install the vis extra, '
            'pip install "mixturekit[vis]"'
        )

    params = py_inspect.signature(run_studio).parameters
    kwargs: Dict[str, Any] = {}
    for candidates, default_name, value in (
        (("default_model", "model", "model_id"), "default_model", model),
        (("compare_model", "compare", "model_b"), "compare_model", compare_model),
        (("device",), "device", device),
        (("host",), "host", host),
        (("port",), "port", port),
        (("lock_model", "locked"), "lock_model", lock_model),
    ):
        key = _pick_param(params, candidates, default_name)
        if key is not None:
            kwargs[key] = value

    try:
        result = run_studio(**kwargs)
    except KeyboardInterrupt:
        return 0
    except (ValueError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))
    return int(result) if isinstance(result, int) else 0


def _studio(args: argparse.Namespace) -> int:
    return _launch_studio(
        model=args.model,
        compare_model=args.compare,
        device=args.device,
        host=args.host,
        port=args.port,
        lock_model=True if args.lock_model else None,
    )


def _visualize(args: argparse.Namespace) -> int:
    prompts_file = getattr(args, "prompts_file", None)
    cli_mode = any(
        getattr(args, flag, None) is not None
        for flag in ("text", "prompts_file", "html", "json", "csv")
    )
    compare_model = getattr(args, "compare", None)
    if not cli_mode:
        backend = getattr(args, "backend", "auto") or "auto"
        use_studio = backend == "studio" or (backend == "auto" and _studio_available())
        if use_studio:
            studio_port = args.port if args.port is not None else 7860
            return _launch_studio(
                model=args.model,
                compare_model=compare_model,
                device=args.device,
                host="127.0.0.1",
                port=studio_port,
                lock_model=None,
            )

        streamlit_port = args.port if args.port is not None else 8501
        missing = [pkg for pkg in ("streamlit", "pandas") if importlib.util.find_spec(pkg) is None]
        if missing:
            sys.exit(
                f'The visualizer app needs {", ".join(missing)}: install the vis extra, '
                'pip install "mixturekit[vis]"'
            )
        app = os.path.join(os.path.dirname(os.path.abspath(__file__)), "visualizer_app.py")
        command = [sys.executable, "-m", "streamlit", "run", app, "--server.port", str(streamlit_port), "--"]
        command += [args.model] + (["--device", args.device] if args.device else [])
        call_kwargs: Dict[str, Any] = {}
        if compare_model:
            env = os.environ.copy()
            env["MIXTUREKIT_COMPARE_MODEL"] = compare_model
            call_kwargs["env"] = env
        try:
            return subprocess.call(command, **call_kwargs)
        except KeyboardInterrupt:
            return 0

    if prompts_file is not None:
        prompts = _load_corpus_prompts_file(prompts_file)
        try:
            with _json_stdout_guard(bool(args.json)):
                from .routing import load_model, trace_corpus

                sig = py_inspect.signature(trace_corpus)
                param_names = list(sig.parameters)
                first_is_varargs = bool(
                    param_names
                    and sig.parameters[param_names[0]].kind == py_inspect.Parameter.VAR_POSITIONAL
                )
                expects_model_and_tok = first_is_varargs or "tokenizer" in param_names or (
                    len(param_names) >= 3
                )
                if expects_model_and_tok:
                    model, tokenizer = load_model(args.model, device=args.device)
                    try:
                        corpus = trace_corpus(model, tokenizer, prompts)
                    finally:
                        del model, tokenizer
                        _free_loaded_model()
                else:
                    tc_kwargs: Dict[str, Any] = {}
                    if "device" in param_names and args.device is not None:
                        tc_kwargs["device"] = args.device
                    corpus = trace_corpus(args.model, prompts, **tc_kwargs)

                _print_corpus_summary(corpus)

                if args.html is not None or (args.json is None and args.csv is None):
                    html_path = args.html or "routing_report.html"
                    _ensure_parent_dir(html_path)
                    report_html = _format_corpus_html(
                        corpus, title=f"Routing report · {args.model}"
                    )
                    with open(html_path, "w", encoding="utf-8") as f:
                        if not report_html.lstrip().lower().startswith(("<!doctype", "<html")):
                            f.write("<!doctype html><meta charset='utf-8'><title>Routing report</title>")
                        f.write(report_html)
                    print(f"written to {html_path}")
                if args.csv is not None:
                    _ensure_parent_dir(args.csv)
                    with open(args.csv, "w", encoding="utf-8") as f:
                        f.write(_format_corpus_csv(corpus))
                    print(f"written to {args.csv}")
        except (ValueError, TypeError, OSError) as error:
            sys.exit(str(error))

        if args.json is not None:
            try:
                json_text = _format_corpus_json(corpus)
                if args.json == "-":
                    sys.stdout.write(json_text + ("\n" if not json_text.endswith("\n") else ""))
                else:
                    _ensure_parent_dir(args.json)
                    with open(args.json, "w", encoding="utf-8") as f:
                        f.write(json_text)
                    print(f"written to {args.json}", file=sys.stderr)
            except OSError as error:
                sys.exit(str(error))
        return 0

    from .routing import load_model, trace_routing

    text = args.text if args.text is not None else DEFAULT_TEXT

    if compare_model:
        try:
            model, tokenizer = load_model(args.model, device=args.device)
            trace = trace_routing(model, tokenizer, text)
            del model, tokenizer
            _free_loaded_model()

            other_model, other_tokenizer = load_model(compare_model, device=args.device)
            other_trace = trace_routing(other_model, other_tokenizer, text)
            del other_model, other_tokenizer
            _free_loaded_model()

            diff = trace.compare(other_trace)
        except (ValueError, TypeError, OSError) as error:
            sys.exit(str(error))

        _print_compare_summary(args.model, compare_model, diff)

        try:
            if args.html is not None or (args.json is None and args.csv is None):
                html_path = args.html or "routing_diff.html"
                _ensure_parent_dir(html_path)
                card = trace.compare_html(
                    other_trace,
                    title_before=args.model,
                    title_after=compare_model,
                    title=f"Routing diff · {args.model} → {compare_model}",
                )
                with open(html_path, "w", encoding="utf-8") as f:
                    if not card.lstrip().lower().startswith(("<!doctype", "<html")):
                        f.write("<!doctype html><meta charset='utf-8'><title>Routing diff</title>")
                    f.write(card)
                print(f"written to {html_path}")
            if args.json is not None:
                _ensure_parent_dir(args.json)
                with open(args.json, "w", encoding="utf-8") as f:
                    f.write(json.dumps(diff, indent=2, ensure_ascii=False))
                print(f"written to {args.json}")
            if args.csv is not None:
                _ensure_parent_dir(args.csv)
                with open(args.csv, "w", encoding="utf-8") as f:
                    f.write(_format_compare_csv(trace, other_trace, diff))
                print(f"written to {args.csv}")
        except OSError as error:
            sys.exit(str(error))
        return 0

    try:
        model, tokenizer = load_model(args.model, device=args.device)
        trace = trace_routing(model, tokenizer, text)
    except (ValueError, TypeError, OSError) as error:
        sys.exit(str(error))

    share = trace.expert_share()
    print(f"{trace.method.upper()} · {len(trace.tokens)} tokens · {len(trace.layers)} layers")
    for name, fraction in zip(trace.experts, share):
        print(f"  {fraction:6.1%}  {name}")
    _print_trace_summary(trace)

    try:
        # Write HTML when requested, or as the default output when only --text is given
        if args.html is not None or (args.json is None and args.csv is None):
            html_path = args.html or "routing.html"
            _ensure_parent_dir(html_path)
            with open(html_path, "w", encoding="utf-8") as f:
                f.write("<!doctype html><meta charset='utf-8'><title>Token routing</title>")
                f.write(trace.to_html(title=f"Token routing · {args.model}"))
            print(f"written to {html_path}")
        if args.json is not None:
            _ensure_parent_dir(args.json)
            with open(args.json, "w", encoding="utf-8") as f:
                f.write(_format_trace_json(trace))
            print(f"written to {args.json}")
        if args.csv is not None:
            _ensure_parent_dir(args.csv)
            with open(args.csv, "w", encoding="utf-8") as f:
                f.write(_format_trace_csv(trace))
            print(f"written to {args.csv}")
    except OSError as error:
        sys.exit(str(error))
    return 0


def _load_yaml_file(path: str) -> Any:
    import yaml

    if not os.path.isfile(path):
        sys.exit(f"{path}: no such file")
    try:
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    except (yaml.YAMLError, OSError) as error:
        sys.exit(f"{path}: {error}")


def _validate_build_config(config: Any, source: str) -> Dict[str, Any]:
    missing = [
        key for key in ("moe_method", "model_type", "experts")
        if not isinstance(config, dict) or key not in config or config[key] is None
    ]
    if missing:
        sys.exit(f"{source}: missing {', '.join(missing)} (see examples/configs)")
    if config["moe_method"] not in VALID_METHODS:
        sys.exit(f"{source}: moe_method must be one of {', '.join(VALID_METHODS)}, got {config['moe_method']!r}")
    if not isinstance(config["model_type"], str) or not config["model_type"].strip():
        sys.exit(f"{source}: model_type must be a non-empty string")
    base_model = config.get("base_model")
    if base_model is not None and (not isinstance(base_model, str) or not base_model.strip()):
        sys.exit(f"{source}: base_model must be a non-empty string")
    experts = config["experts"]
    if not isinstance(experts, list) or not experts:
        sys.exit(f"{source}: experts must be a non-empty list")
    for idx, entry in enumerate(experts):
        if not isinstance(entry, dict):
            sys.exit(f"{source}: experts[{idx}] must be a mapping with a string 'model_id'")
        model_id = entry.get("model_id")
        if model_id is None:
            if not base_model:
                sys.exit(
                    f"{source}: experts[{idx}] must be a mapping with a string 'model_id' "
                    "(or set top-level 'base_model')"
                )
        elif not isinstance(model_id, str) or not model_id.strip():
            sys.exit(f"{source}: experts[{idx}] must be a mapping with a string 'model_id'")
        adapter_id = entry.get("adapter_id")
        if adapter_id is not None and (not isinstance(adapter_id, str) or not adapter_id.strip()):
            sys.exit(f"{source}: experts[{idx}]['adapter_id'] must be a non-empty string")

    # Normalize explicit YAML null values as well as missing keys
    if config.get("router_layers") is None:
        config["router_layers"] = []
    if config.get("router_layers_index") is None:
        config["router_layers_index"] = []
    if config.get("num_experts_per_tok") is None:
        config["num_experts_per_tok"] = 2

    if config["moe_method"] in ("btx", "traditional"):
        top_k = config["num_experts_per_tok"]
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= len(experts)):
            sys.exit(
                f"{source}: num_experts_per_tok must be an integer between 1 and {len(experts)}, got {top_k!r}"
            )
    return config


def _build(args: argparse.Namespace) -> int:
    import torch

    from . import build_moe

    config = _validate_build_config(_load_yaml_file(args.config), args.config)

    # Options of the build itself may sit in the file; the command line wins
    file_dtype = config.pop("dtype", None)
    file_output = config.pop("output_dir", None)
    file_streaming = config.pop("streaming", True)
    if file_streaming is None:
        file_streaming = True
    if not isinstance(file_streaming, bool):
        sys.exit(f"{args.config}: streaming must be true or false")
    dtype = args.dtype or file_dtype or "bfloat16"
    output = args.output or file_output
    streaming = file_streaming and not args.no_streaming
    if dtype not in DTYPES:
        sys.exit(f"dtype must be one of {', '.join(DTYPES)}")

    if args.dry_run:
        from .inspect import format_inspect_report, inspect_config

        try:
            report = inspect_config(config, dtype=dtype)
        except (ValueError, FileNotFoundError, OSError) as error:
            sys.exit(str(error))
        report["source"] = args.config
        print(format_inspect_report(report))
        return 0

    try:
        path = build_moe(config, torch_dtype=getattr(torch, dtype), streaming=streaming, output_dir=output)
    except (ValueError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))

    # The configuration it was built from, with the datatype actually used
    saved = os.path.join(path, "mixturekit_config.json")
    with open(saved, encoding="utf-8") as f:
        build_config = json.load(f)
    build_config["dtype"] = dtype
    with open(saved, "w", encoding="utf-8") as f:
        json.dump(build_config, f, indent=2)
    print(f"merged model: {path}")
    if args.push_to_hub:
        from .hub import push_to_hub

        try:
            push_to_hub(path, args.push_to_hub, private=args.private)
        except (ValueError, OSError) as error:
            sys.exit(str(error))
        print(f"uploaded to https://huggingface.co/{args.push_to_hub}")
    return 0


def _inspect(args: argparse.Namespace) -> int:
    import yaml

    try:
        with _json_stdout_guard(args.json):
            from .inspect import format_inspect_report, inspect_target

            report = inspect_target(args.target, dtype=args.dtype)
    except (ValueError, FileNotFoundError, OSError, yaml.YAMLError) as error:
        sys.exit(str(error))
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(format_inspect_report(report))
    return 0


def _suggest_base_model_class(model_dir: str) -> Optional[str]:
    config_file = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_file):
        return None
    try:
        with open(config_file, encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    if config.get("base_model_class"):
        return str(config["base_model_class"])

    import transformers
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING

    for arch in config.get("architectures") or []:
        if arch != "MixtureKitForCausalLM" and hasattr(transformers, arch):
            return str(arch)

    model_type = str(config.get("model_type") or "")
    candidates = [model_type]
    if model_type.endswith("_text"):
        candidates.append(model_type[: -len("_text")])
    for cand in candidates:
        if cand in CONFIG_MAPPING:
            cfg_cls = CONFIG_MAPPING[cand]
            model_cls = MODEL_FOR_CAUSAL_LM_MAPPING.get(cfg_cls)
            if model_cls is not None:
                return model_cls.__name__
    return None


def _upgrade(args: argparse.Namespace) -> int:
    from .upgrade import upgrade_checkpoint

    if not os.path.isdir(args.model):
        sys.exit(f"{args.model}: directory does not exist")

    base_cls = args.base_model_class
    if not base_cls:
        config_file = os.path.join(args.model, "config.json")
        existing_base = None
        if os.path.isfile(config_file):
            try:
                with open(config_file, encoding="utf-8") as f:
                    existing_base = json.load(f).get("base_model_class")
            except (OSError, json.JSONDecodeError):
                pass
        if existing_base:
            base_cls = existing_base
        else:
            suggestion = _suggest_base_model_class(args.model)
            hint = f" (suggested: --base-model-class {suggestion})" if suggestion else " (e.g. --base-model-class Qwen3ForCausalLM)"
            sys.exit(f"{args.model}: --base-model-class is required to upgrade this checkpoint{hint}")

    try:
        upgrade_checkpoint(args.model, base_cls)
    except (ValueError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))
    return 0


def _doctor(args: argparse.Namespace) -> int:
    with _json_stdout_guard(args.json):
        from .inspect import doctor_report, format_doctor_report

        report = doctor_report()
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(format_doctor_report(report))
    return 0


def _train(args: argparse.Namespace) -> int:
    if not os.path.isfile(args.config):
        sys.exit(f"{args.config}: no such file")
    missing = [pkg for pkg in ("trl", "datasets") if importlib.util.find_spec(pkg) is None]
    if missing:
        sys.exit(
            f'Training needs {", ".join(missing)}: install the training dependencies, '
            'pip install "mixturekit[train]"'
        )
    from .train import main as train

    try:
        train(args.config)
    except (ValueError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))
    return 0


def _card(args: argparse.Namespace) -> int:
    from .hub import write_model_card

    try:
        print(write_model_card(args.model, repo_id=args.repo_id, overwrite=True))
    except (ValueError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))
    return 0


def _push(args: argparse.Namespace) -> int:
    from .hub import push_to_hub

    try:
        push_to_hub(args.model, args.repo_id, private=args.private)
    except (ValueError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))
    print(f"uploaded to https://huggingface.co/{args.repo_id}")
    return 0


def _pick_param(
    params: Any,
    candidates: Sequence[str],
    default: str,
) -> Optional[str]:
    for name in candidates:
        if name in params:
            return name
    has_var_kw = any(p.kind == py_inspect.Parameter.VAR_KEYWORD for p in params.values())
    return default if has_var_kw else None


def _export(args: argparse.Namespace) -> int:
    from .export import export_native

    try:
        params = py_inspect.signature(export_native).parameters
        has_var_kw = any(p.kind == py_inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs: Dict[str, Any] = {}
        for flag_name, arg_val, param_name in (
            ("--verify", args.verify, "verify"),
            ("--verify-logits", args.verify_logits, "verify_logits"),
            ("--fused-experts", args.fused_experts, "fused_experts"),
            ("--gguf-script", args.gguf_script, "write_gguf_script"),
        ):
            if arg_val:
                if param_name not in params and not has_var_kw:
                    raise ValueError(f"This version of export_native does not support {flag_name}")
                kwargs[param_name] = True
            elif param_name in params or has_var_kw:
                kwargs[param_name] = False
        if args.target is not None:
            if "target" not in params and not has_var_kw:
                raise ValueError("This version of export_native does not support --target")
            kwargs["target"] = args.target
        elif "target" in params or has_var_kw:
            kwargs["target"] = None
        path = export_native(args.model, args.output, **kwargs)
    except (ValueError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))
    print(f"native model: {path}")
    return 0


def _print_upcycle_summary(result: Any) -> None:
    if not isinstance(result, dict):
        print(f"upcycled model: {result}")
        return
    output_dir = result.get("output_dir") or result.get("model_dir") or result.get("path")
    header = "upcycled model"
    if output_dir:
        header += f": {output_dir}"
    print(header)
    n_experts = result.get("num_experts", result.get("num_splits"))
    top_k = result.get("num_experts_per_tok", result.get("top_k"))
    strategy = result.get("strategy")
    if n_experts is not None:
        details = [f"{n_experts} experts"]
        if top_k is not None:
            details.append(f"top-{top_k}")
        if strategy:
            details.append(str(strategy))
        if result.get("shared_expert") or result.get("has_shared_expert"):
            details.append("shared expert")
        print(f"  configuration: {' · '.join(details)}")
    inter = result.get("expert_intermediate_size", result.get("intermediate_size"))
    if inter is not None:
        print(f"  expert intermediate size: {inter}")


def _upcycle(args: argparse.Namespace) -> int:
    try:
        with _json_stdout_guard(args.json):
            import torch

            from .upcycle import upcycle_dense_to_moe

            params = py_inspect.signature(upcycle_dense_to_moe).parameters
            kwargs: Dict[str, Any] = {}
            mappings = (
                (("num_splits", "num_experts"), "num_splits", args.num_splits),
                (("num_experts_per_tok", "top_k"), "num_experts_per_tok", args.top_k),
                (("strategy", "split_strategy"), "strategy", args.strategy),
                (("router_init",), "router_init", args.router_init),
                (("output_dir", "output"), "output_dir", args.output),
            )
            for candidates, default_name, value in mappings:
                key = _pick_param(params, candidates, default_name)
                if key is not None:
                    kwargs[key] = value

            shared_key = _pick_param(
                params,
                ("shared_expert_splits", "shared_expert", "include_shared_expert", "has_shared_expert"),
                "shared_expert_splits",
            )
            if shared_key == "shared_expert_splits":
                kwargs[shared_key] = 1 if args.shared_expert else 0
            elif shared_key is not None:
                kwargs[shared_key] = bool(args.shared_expert)

            dtype_param = _pick_param(params, ("torch_dtype", "dtype"), "torch_dtype")
            if dtype_param == "torch_dtype":
                kwargs[dtype_param] = getattr(torch, args.dtype)
            elif dtype_param == "dtype":
                param_obj = params.get("dtype")
                wants_str = param_obj is not None and (
                    isinstance(param_obj.default, str)
                    or (
                        isinstance(param_obj.annotation, str)
                        and "str" in param_obj.annotation
                        and "torch.dtype" not in param_obj.annotation
                    )
                )
                kwargs[dtype_param] = args.dtype if wants_str else getattr(torch, args.dtype)

            result = upcycle_dense_to_moe(args.model, args.model_type, **kwargs)
    except (ValueError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))

    if args.json:
        payload = (
            result
            if isinstance(result, dict)
            else {"output_dir": str(result), "model_type": args.model_type}
        )
        print(json.dumps(payload, indent=2, default=str))
    else:
        _print_upcycle_summary(result)
    return 0


def _ablate(args: argparse.Namespace) -> int:
    try:
        with _json_stdout_guard(args.json):
            from .ablation import run_ablation

            params = py_inspect.signature(run_ablation).parameters
            param_list = list(params.values())
            config_arg: Any = args.config
            if param_list:
                ann = param_list[0].annotation
                ann_str = ann if isinstance(ann, str) else getattr(ann, "__name__", str(ann))
                outer_ann = re.sub(r"\b(?:Dict|dict|Mapping)\[[^\]]*\]", "Mapping", ann_str)
                expects_mapping_only = (
                    ann is not py_inspect.Parameter.empty
                    and any(tok in outer_ann for tok in ("Dict", "dict", "Mapping"))
                    and not any(tok in outer_ann for tok in ("str", "Path", "PathLike", "Any"))
                )
                if expects_mapping_only:
                    config_arg = _load_yaml_file(args.config)

            kwargs: Dict[str, Any] = {}
            out_key = _pick_param(params, ("output_dir", "output"), "output_dir")
            if out_key is not None:
                out_param = params.get(out_key)
                if args.output is not None or out_param is None or out_param.default is None:
                    kwargs[out_key] = args.output
            dev_key = _pick_param(params, ("device",), "device")
            if dev_key is not None:
                dev_param = params.get(dev_key)
                if args.device is not None or dev_param is None or dev_param.default is None:
                    kwargs[dev_key] = args.device

            result = run_ablation(config_arg, **kwargs)
    except (ValueError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))

    if args.json:
        payload = result if isinstance(result, dict) else {"result": result}
        print(json.dumps(payload, indent=2, default=str))
    elif isinstance(result, str):
        print(result)
    elif isinstance(result, dict):
        table = result.get("markdown") or result.get("markdown_table") or result.get("table")
        if isinstance(table, str):
            print(table)
        else:
            print(json.dumps(result, indent=2, default=str))
    elif hasattr(result, "to_markdown"):
        print(result.to_markdown())
    else:
        print(result)
    return 0


def _print_serve_summary(result: Any, output_dir: str) -> None:
    if not isinstance(result, dict):
        print(f"serving bundle: {result}")
        return
    dest = result.get("output_dir") or result.get("path") or output_dir
    print(f"serving bundle: {dest}")
    files = result.get("files") or result.get("artifacts")
    if isinstance(files, dict):
        for label, path in files.items():
            print(f"  {label}: {path}")
    elif isinstance(files, list):
        for path in files:
            print(f"  {path}")


def _serve_config(args: argparse.Namespace) -> int:
    try:
        with _json_stdout_guard(args.json):
            from .serve import generate_serving_bundle

            params = py_inspect.signature(generate_serving_bundle).parameters
            kwargs: Dict[str, Any] = {}
            for candidates, default_name, value in (
                (("quant", "quantization", "gguf_quant"), "quant", args.quant),
                (("port",), "port", args.port),
                (("tensor_parallel_size", "tp"), "tensor_parallel_size", args.tp),
            ):
                key = _pick_param(params, candidates, default_name)
                if key is not None:
                    kwargs[key] = value

            result = generate_serving_bundle(args.model, args.output, **kwargs)
    except (ValueError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))

    if args.json:
        payload = result if isinstance(result, dict) else {"output_dir": str(result)}
        print(json.dumps(payload, indent=2, default=str))
    else:
        _print_serve_summary(result, args.output)
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    config = _load_yaml_file(args.config)
    if not isinstance(config, dict) or not config.get("models") or not config.get("tasks"):
        sys.exit(f"{args.config}: needs models and tasks (see examples/benchmark.yaml)")
    if importlib.util.find_spec("lm_eval") is None:
        sys.exit(
            'Benchmarks need lm-evaluation-harness: install the bench extra, pip install "mixturekit[bench]"'
        )
    from .benchmark import run

    try:
        print(run(config))
    except (ValueError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))
    return 0


def _load_prompts_file(path: str) -> List[str]:
    if not os.path.isfile(path):
        sys.exit(f"{path}: no such file")
    _, ext = os.path.splitext(path.lower())
    try:
        with open(path, encoding="utf-8") as f:
            raw_text = f.read()
    except OSError as error:
        sys.exit(f"{path}: {error}")

    prompts: List[str] = []
    if ext in (".json", ".yaml", ".yml"):
        try:
            if ext == ".json":
                parsed = json.loads(raw_text)
            else:
                import yaml

                parsed = yaml.safe_load(raw_text)
        except Exception as error:
            sys.exit(f"{path}: {error}")
        if isinstance(parsed, dict) and isinstance(parsed.get("prompts"), list):
            parsed = parsed["prompts"]
        if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
            sys.exit(f"{path}: expected a list of prompt strings")
        prompts = [item.strip() for item in parsed if item.strip()]
    else:
        prompts = [line.strip() for line in raw_text.splitlines() if line.strip()]

    if not prompts:
        sys.exit(f"{path}: no prompts found")
    return prompts


def _print_calibrate_summary(result: Any, method: str) -> None:
    if not isinstance(result, dict):
        print(f"calibrated model ({method}): {result}")
        return
    output_dir = result.get("output_dir") or result.get("model_dir") or result.get("path")
    used_method = result.get("method", method)
    header = f"calibrated model ({used_method})"
    if output_dir:
        header += f": {output_dir}"
    print(header)
    n_routers = result.get(
        "num_layers_calibrated",
        result.get("num_routers", result.get("calibrated_routers", result.get("num_layers"))),
    )
    if n_routers is not None:
        print(f"  routers calibrated: {n_routers}")
    prompts_per_expert = result.get("prompts_per_expert")
    if isinstance(prompts_per_expert, dict) and prompts_per_expert:
        total = sum(prompts_per_expert.values())
        detail = ", ".join(f"{name}={count}" for name, count in prompts_per_expert.items())
        print(f"  calibration prompts: {total} ({detail})")
    else:
        n_samples = result.get("num_samples", result.get("num_prompts"))
        n_tokens = result.get("num_tokens")
        if n_samples is not None or n_tokens is not None:
            parts = []
            if n_samples is not None:
                parts.append(f"{n_samples} samples")
            if n_tokens is not None:
                parts.append(f"{n_tokens} tokens")
            print(f"  calibration data: {', '.join(parts)}")
    accuracy = result.get(
        "mean_train_accuracy",
        result.get("accuracy", result.get("train_accuracy", result.get("mean_accuracy"))),
    )
    if isinstance(accuracy, (int, float)):
        print(f"  router fit accuracy: {accuracy:.1%}")
    entropy = result.get("mean_entropy")
    if isinstance(entropy, (int, float)):
        print(f"  mean routing entropy: {entropy:.3f}")


def _calibrate(args: argparse.Namespace) -> int:
    try:
        with _json_stdout_guard(args.json):
            from .calibrate import calibrate_routers

            result = calibrate_routers(
                args.model,
                data=args.data,
                method=args.method,
                ridge_alpha=args.ridge_alpha,
                output_dir=args.output,
                device=args.device,
                max_length=args.max_length,
            )
    except (ValueError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))

    if args.json:
        payload = result if isinstance(result, dict) else {"output_dir": str(result), "method": args.method}
        print(json.dumps(payload, indent=2, default=str))
    else:
        _print_calibrate_summary(result, args.method)
    return 0


def _print_prune_summary(result: Any, dry_run: bool) -> None:
    if not isinstance(result, dict):
        prefix = "prune plan (dry-run)" if dry_run else "pruned model"
        print(f"{prefix}: {result}")
        return

    is_dry = bool(result.get("dry_run", dry_run))
    output_dir = result.get("output_dir") or result.get("path")
    if is_dry:
        print("Expert pruning plan (dry-run)")
    elif output_dir:
        print(f"pruned model: {output_dir}")
    else:
        print("Expert utilization analysis")

    # Expert loads (dict or list paired with expert names)
    loads = result.get("expert_loads") or result.get("expert_load") or result.get("loads")
    experts = result.get("experts") or result.get("expert_names")
    if isinstance(loads, dict) and loads:
        print("  expert loads:")
        for name, val in loads.items():
            if isinstance(val, (int, float)):
                print(f"    {val:6.1%}  {name}")
            else:
                print(f"    {val}  {name}")
    elif isinstance(loads, list) and loads:
        labels = experts if isinstance(experts, list) and len(experts) == len(loads) else [f"expert {i}" for i in range(len(loads))]
        print("  expert loads:")
        for name, val in zip(labels, loads):
            if isinstance(val, (int, float)):
                print(f"    {val:6.1%}  {name}")
            else:
                print(f"    {val}  {name}")

    dead = result.get("dead_experts")
    if dead is not None:
        threshold = result.get("threshold")
        suffix = f" (<{threshold:.1%})" if isinstance(threshold, (int, float)) else ""
        if dead:
            print(f"  dead experts{suffix}: {', '.join(str(e) for e in dead)}")
        else:
            print(f"  dead experts{suffix}: none")

    mean_entropy = result.get("mean_entropy")
    if isinstance(mean_entropy, (int, float)):
        print(f"  mean routing entropy: {mean_entropy:.3f}")

    dropped = result.get("dropped_experts", result.get("drop_experts", result.get("pruned_experts")))
    if dropped is not None:
        label = "would drop" if is_dry else "dropped"
        print(f"  {label}: {', '.join(str(e) for e in dropped) if dropped else 'none'}")

    kept = result.get("kept_experts", result.get("remaining_experts"))
    if kept is not None:
        label = "would keep" if is_dry else "kept"
        print(f"  {label}: {', '.join(str(e) for e in kept) if kept else 'none'}")

    coact = result.get("coactivation_scores")
    if isinstance(coact, dict) and coact:
        scores_str = ", ".join(
            f"{k}={v:.3f}" if isinstance(v, (int, float)) else f"{k}={v}"
            for k, v in coact.items()
        )
        print(f"  coactivation scores: {scores_str}")

    before = result.get("old_num_experts", result.get("num_experts_before"))
    after = result.get("new_num_experts", result.get("num_experts_after"))
    if before is not None and after is not None:
        top_k = result.get("num_experts_per_tok")
        top_k_note = f" (top-{top_k})" if top_k is not None else ""
        print(f"  experts: {before} -> {after}{top_k_note}")

    p_before = result.get("parameters_before", result.get("params_before"))
    p_after = result.get("parameters_after", result.get("params_after"))
    if isinstance(p_before, (int, float)) and isinstance(p_after, (int, float)):
        print(f"  parameters: {p_before:,} -> {p_after:,}")


def _prune(args: argparse.Namespace) -> int:
    prompts = _load_prompts_file(args.prompts) if args.prompts else None
    drop_experts: Optional[List[Any]] = None
    if args.drop:
        drop_experts = [int(item) if item.isdigit() else item for item in args.drop]

    analyze_only = args.output is None and prompts is not None and not drop_experts
    is_dry = bool(args.dry_run or analyze_only)

    if not analyze_only and not args.dry_run and args.output is None:
        sys.exit("Specify --output DIR to write the pruned model, or pass --dry-run / --prompts FILE to analyze.")
    if not analyze_only and not drop_experts and not prompts:
        sys.exit("Provide --drop EXPERT ... or --prompts FILE to select experts to prune.")

    try:
        with _json_stdout_guard(args.json):
            from .prune import analyze_experts, prune_experts

            if analyze_only:
                result = analyze_experts(
                    args.model,
                    prompts,
                    threshold=args.threshold,
                    device=args.device,
                )
            else:
                result = prune_experts(
                    args.model,
                    args.output,
                    drop_experts=drop_experts,
                    prompts=prompts,
                    threshold=args.threshold,
                    device=args.device,
                    dry_run=bool(args.dry_run),
                )
    except (ValueError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))

    if args.json:
        payload = result if isinstance(result, dict) else {"output_dir": str(result), "dry_run": is_dry}
        print(json.dumps(payload, indent=2, default=str))
    else:
        _print_prune_summary(result, dry_run=is_dry)
    return 0


def _parse_expert_pair(spec: str) -> Tuple[Any, Any]:
    parts = [part.strip() for part in spec.split(",")]
    if len(parts) != 2 or not parts[0] or not parts[1]:
        sys.exit(
            f"Invalid --pairs entry {spec!r}: expected two comma-separated expert indices or names (e.g. 0,1)"
        )
    first: Any = int(parts[0]) if parts[0].isdigit() else parts[0]
    second: Any = int(parts[1]) if parts[1].isdigit() else parts[1]
    return (first, second)


def _print_merge_experts_summary(result: Any, dry_run: bool) -> None:
    if not isinstance(result, dict):
        prefix = "expert merge plan (dry-run)" if dry_run else "merged-experts model"
        print(f"{prefix}: {result}")
        return

    is_dry = bool(result.get("dry_run", dry_run))
    output_dir = result.get("output_dir") or result.get("path")
    if is_dry:
        print("Expert merge plan (dry-run)")
    elif output_dir:
        print(f"merged-experts model: {output_dir}")
    else:
        print("Expert merge summary")

    method = result.get("method") or result.get("merge_method")
    if method:
        print(f"  method: {method}")

    merged_pairs = result.get("merged_pairs") or result.get("pairs") or result.get("merges")
    if isinstance(merged_pairs, list) and merged_pairs:
        formatted_pairs: List[str] = []
        for pair in merged_pairs:
            if isinstance(pair, dict):
                a = pair.get("a", pair.get("expert_a", pair.get("first", pair.get("source"))))
                b = pair.get("b", pair.get("expert_b", pair.get("second", pair.get("target"))))
                sim = pair.get("similarity", pair.get("score"))
                entry = f"({a}, {b})"
                if isinstance(sim, (int, float)) and not isinstance(sim, bool):
                    entry += f" [sim={sim:.3f}]"
                formatted_pairs.append(entry)
            elif isinstance(pair, (list, tuple)) and len(pair) >= 2:
                formatted_pairs.append(f"({pair[0]}, {pair[1]})")
            else:
                formatted_pairs.append(str(pair))
        label = "would merge pairs" if is_dry else "merged pairs"
        print(f"  {label}: {', '.join(formatted_pairs)}")

    coact = result.get("coactivation_scores")
    if isinstance(coact, dict) and coact:
        scores_str = ", ".join(
            f"{k}={v:.3f}" if isinstance(v, (int, float)) else f"{k}={v}"
            for k, v in coact.items()
        )
        print(f"  coactivation scores: {scores_str}")

    before = result.get("old_num_experts", result.get("num_experts_before"))
    after = result.get("new_num_experts", result.get("num_experts_after"))
    if before is not None and after is not None:
        top_k = result.get("num_experts_per_tok")
        top_k_note = f" (top-{top_k})" if top_k is not None else ""
        print(f"  experts: {before} -> {after}{top_k_note}")

    kept = (
        result.get("kept_experts")
        or result.get("new_experts")
        or result.get("experts")
        or result.get("expert_names")
    )
    if isinstance(kept, list) and kept:
        label = "resulting experts" if not is_dry else "projected experts"
        print(f"  {label}: {', '.join(str(e) for e in kept)}")

    p_before = result.get("parameters_before", result.get("params_before"))
    p_after = result.get("parameters_after", result.get("params_after"))
    if isinstance(p_before, (int, float)) and isinstance(p_after, (int, float)):
        print(f"  parameters: {p_before:,} -> {p_after:,}")


def _merge_experts(args: argparse.Namespace) -> int:
    if args.num_merges <= 0:
        sys.exit(f"--num-merges must be a positive integer, got {args.num_merges}")

    pairs = [_parse_expert_pair(spec) for spec in args.pairs] if args.pairs else None
    prompts = _load_prompts_file(args.prompts) if args.prompts else None

    if not args.dry_run and args.output is None:
        sys.exit(
            "Specify --output DIR to write the merged-experts model, or pass --dry-run to preview."
        )
    if pairs is None and prompts is None:
        sys.exit("Provide --pairs A,B ... or --prompts FILE to select expert pairs to merge.")

    try:
        with _json_stdout_guard(args.json):
            from .prune import merge_redundant_experts

            params = py_inspect.signature(merge_redundant_experts).parameters
            param_list = list(params.values())
            call_args: List[Any] = [args.model]
            kwargs: Dict[str, Any] = {}

            if (
                len(param_list) >= 2
                and param_list[1].kind
                in (
                    py_inspect.Parameter.POSITIONAL_ONLY,
                    py_inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
                and param_list[1].name in ("output_dir", "output")
            ):
                call_args.append(args.output)
            else:
                out_key = _pick_param(params, ("output_dir", "output"), "output_dir")
                if out_key is not None:
                    kwargs[out_key] = args.output

            for candidates, default_name, value in (
                (("pairs", "merge_pairs"), "pairs", pairs),
                (("prompts",), "prompts", prompts),
                (("num_merges", "n_merges"), "num_merges", args.num_merges),
                (("method", "merge_method"), "method", args.method),
                (("device",), "device", args.device),
                (("dry_run",), "dry_run", bool(args.dry_run)),
            ):
                key = _pick_param(params, candidates, default_name)
                if key is not None:
                    kwargs[key] = value

            result = merge_redundant_experts(*call_args, **kwargs)
    except (ValueError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))

    if args.json:
        payload = (
            result
            if isinstance(result, dict)
            else {"output_dir": str(result), "dry_run": bool(args.dry_run)}
        )
        print(json.dumps(payload, indent=2, default=str))
    else:
        _print_merge_experts_summary(result, dry_run=bool(args.dry_run))
    return 0


def _md_escape(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _format_audit_cell(key: str, value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        lower = key.lower()
        if any(tok in lower for tok in ("rate", "ratio", "pct", "percent", "share")):
            return f"{value:.1%}"
        return f"{value:.4f}"
    if isinstance(value, (list, tuple)):
        return _md_escape(", ".join(str(v) for v in value))
    return _md_escape(value)


def _format_quant_audit_markdown(result: Any) -> str:
    if isinstance(result, str):
        return result
    if hasattr(result, "to_markdown") and callable(result.to_markdown):
        return str(result.to_markdown())
    if not isinstance(result, dict):
        return str(result)

    for key in ("markdown", "markdown_table", "table"):
        if isinstance(result.get(key), str):
            return str(result[key])

    sections: List[str] = []

    # Summary scalar metrics table
    scalar_rows = [
        (k, v)
        for k, v in result.items()
        if not isinstance(v, (dict, list, tuple))
    ]
    if scalar_rows:
        lines = ["| Metric | Value |", "| --- | --- |"]
        for k, v in scalar_rows:
            lines.append(f"| {_md_escape(k)} | {_format_audit_cell(k, v)} |")
        sections.append("\n".join(lines))

    # Mode comparison dict-of-dicts (e.g. all_quantized vs router_fp32)
    nested_dicts = {
        k: v
        for k, v in result.items()
        if isinstance(v, dict) and v and all(not isinstance(sv, (dict, list)) for sv in v.values())
    }
    if nested_dicts:
        cols: List[str] = []
        for sub in nested_dicts.values():
            for col in sub:
                if col not in cols:
                    cols.append(col)
        header = ["Mode", *cols]
        lines = [
            "| " + " | ".join(_md_escape(c) for c in header) + " |",
            "| " + " | ".join(["---"] * len(header)) + " |",
        ]
        for mode_name, sub in nested_dicts.items():
            row = [_md_escape(mode_name)] + [
                _format_audit_cell(c, sub[c]) if c in sub else "–" for c in cols
            ]
            lines.append("| " + " | ".join(row) + " |")
        sections.append("\n".join(lines))

    # List-of-dicts tables (e.g. per-layer breakdown or mode rows)
    for list_key in ("layers", "per_layer", "results", "modes", "scenarios", "rows"):
        items = result.get(list_key)
        if isinstance(items, list) and items and all(isinstance(row, dict) for row in items):
            cols = []
            for row in items:
                for col in row:
                    if col not in cols:
                        cols.append(col)
            lines = [
                "| " + " | ".join(_md_escape(c) for c in cols) + " |",
                "| " + " | ".join(["---"] * len(cols)) + " |",
            ]
            for row in items:
                vals = [
                    _format_audit_cell(c, row[c]) if c in row else "–" for c in cols
                ]
                lines.append("| " + " | ".join(vals) + " |")
            sections.append("\n".join(lines))

    if sections:
        return "\n\n".join(sections)
    return json.dumps(result, indent=2, default=str)


def _audit_quant(args: argparse.Namespace) -> int:
    prompts_list = [args.text] if args.text is not None else _load_prompts_file(args.prompts)

    try:
        with _json_stdout_guard(args.json):
            from .quant_audit import audit_quantization

            params = py_inspect.signature(audit_quantization).parameters
            param_list = list(params.values())
            call_args: List[Any] = [args.model]
            kwargs: Dict[str, Any] = {}

            if "text" in params and "prompts" in params:
                if args.text is not None:
                    kwargs["text"] = args.text
                else:
                    kwargs["prompts"] = prompts_list
            elif (
                len(param_list) >= 2
                and param_list[1].kind
                in (
                    py_inspect.Parameter.POSITIONAL_ONLY,
                    py_inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ):
                if param_list[1].name == "text" and args.text is not None:
                    call_args.append(args.text)
                else:
                    call_args.append(prompts_list)
            elif (
                param_list
                and param_list[0].kind == py_inspect.Parameter.VAR_POSITIONAL
            ):
                call_args.append(prompts_list)
            else:
                prompt_key = _pick_param(params, ("prompts", "texts", "text"), "prompts")
                if prompt_key == "text" and args.text is not None:
                    kwargs[prompt_key] = args.text
                elif prompt_key is not None:
                    kwargs[prompt_key] = prompts_list

            for candidates, default_name, value in (
                (("bits", "n_bits", "num_bits"), "bits", args.bits),
                (("group_size",), "group_size", args.group_size),
                (("device",), "device", args.device),
            ):
                key = _pick_param(params, candidates, default_name)
                if key is not None:
                    kwargs[key] = value

            fmt_key = _pick_param(params, ("quant_format", "format"), "quant_format")
            if fmt_key is not None:
                kwargs[fmt_key] = args.format
            elif args.format != "int":
                raise ValueError(
                    f"This version of audit_quantization does not support --format {args.format}"
                )

            result = audit_quantization(*call_args, **kwargs)
    except (ValueError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))

    if args.json:
        if hasattr(result, "to_dict") and callable(result.to_dict):
            payload = result.to_dict()
        elif isinstance(result, dict):
            payload = result
        else:
            payload = {"result": result}
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(_format_quant_audit_markdown(result))
    return 0


def _json_safe(obj: Any) -> Any:
    """Recursively normalize objects (e.g. tuple dict keys, tensors) for JSON serialization."""
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(k, tuple):
                key_str = ":".join(str(part) for part in k)
            elif isinstance(k, (str, int, float, bool)) or k is None:
                key_str = k
            else:
                key_str = str(k)
            out[key_str] = _json_safe(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_json_safe(item) for item in obj]
    if hasattr(obj, "tolist") and callable(obj.tolist):
        try:
            return obj.tolist()
        except Exception:
            pass
    return obj


def _format_steer_entry(entry: Any) -> str:
    if isinstance(entry, dict):
        layer = entry.get("layer", entry.get("layer_index", entry.get("layer_idx", entry.get("layer_name"))))
        exp = entry.get("expert_name", entry.get("expert", entry.get("expert_index", entry.get("expert_idx"))))
        score = entry.get(
            "delta",
            entry.get("score", entry.get("diff", entry.get("activation_delta"))),
        )
        z_score = entry.get("z_score")
        pos_v = entry.get(
            "positive_mean",
            entry.get("pos_load", entry.get("pos_prob", entry.get("pos_mean"))),
        )
        neg_v = entry.get(
            "negative_mean",
            entry.get("neg_load", entry.get("neg_prob", entry.get("neg_mean"))),
        )
        parts = []
        if layer is not None:
            parts.append(f"layer={layer}")
        if exp is not None:
            parts.append(f"expert={exp}")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            parts.append(f"delta={score:+.4f}")
        elif score is not None:
            parts.append(f"delta={score}")
        if isinstance(z_score, (int, float)) and not isinstance(z_score, bool):
            parts.append(f"z={z_score:+.2f}")
        if (
            isinstance(pos_v, (int, float))
            and not isinstance(pos_v, bool)
            and isinstance(neg_v, (int, float))
            and not isinstance(neg_v, bool)
        ):
            parts.append(f"(pos={pos_v:.3f}, neg={neg_v:.3f})")
        return "  ".join(parts)
    if isinstance(entry, (list, tuple)):
        return ", ".join(str(x) for x in entry)
    return str(entry)


def _print_steer_summary(result: Any, top_n: int) -> None:
    if not isinstance(result, dict):
        print(f"behavioral experts: {result}")
        return

    header_parts = ["Behavioral expert discovery"]
    n_pos = result.get("num_positive", result.get("num_pos_prompts", result.get("num_positive_prompts")))
    n_neg = result.get("num_negative", result.get("num_neg_prompts", result.get("num_negative_prompts")))
    if n_pos is not None and n_neg is not None:
        header_parts.append(f"{n_pos} pos / {n_neg} neg prompts")
    n_layers = result.get("num_layers")
    if n_layers is not None:
        header_parts.append(f"{n_layers} layers")
    method = result.get("moe_method") or result.get("method")
    if method:
        header_parts.append(str(method).upper())
    print(" · ".join(header_parts))

    top_pos = result.get("top_positive_experts")
    top_neg = result.get("top_negative_experts")
    if isinstance(top_pos, list) and top_pos:
        print(f"  Top {min(len(top_pos), top_n)} positive behavioral experts:")
        for idx, entry in enumerate(top_pos[:top_n], start=1):
            print(f"    {idx}. {_format_steer_entry(entry)}")
    if isinstance(top_neg, list) and top_neg:
        print(f"  Top {min(len(top_neg), top_n)} negative behavioral experts:")
        for idx, entry in enumerate(top_neg[:top_n], start=1):
            print(f"    {idx}. {_format_steer_entry(entry)}")

    if not top_pos and not top_neg:
        top_experts = (
            result.get("top_experts")
            or result.get("behavioral_experts")
            or result.get("ranked_experts")
        )
        if isinstance(top_experts, list) and top_experts:
            print(f"  Top {min(len(top_experts), top_n)} behavioral experts:")
            for idx, entry in enumerate(top_experts[:top_n], start=1):
                print(f"    {idx}. {_format_steer_entry(entry)}")

    experts_list = result.get("experts") if isinstance(result.get("experts"), list) else []
    steering = (
        result.get("suggested_steering")
        or result.get("steering_vector")
        or result.get("steering_spec")
        or result.get("recommended_steering")
        or result.get("steering")
    )
    if steering is not None:
        print("  Suggested steering vector:")
        if isinstance(steering, dict):
            if not steering:
                print("    (empty)")
            else:
                for k, v in steering.items():
                    label = str(k)
                    if isinstance(k, int) and 0 <= k < len(experts_list):
                        label = f"expert {k} ({experts_list[k]})"
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        print(f"    {label}: {v:+.4f}")
                    else:
                        print(f"    {label}: {v}")
        elif isinstance(steering, list):
            for item in steering:
                print(f"    {item}")
        else:
            print(f"    {steering}")


def _steer(args: argparse.Namespace) -> int:
    if args.top_n <= 0:
        sys.exit(f"--top-n must be a positive integer, got {args.top_n}")

    pos_prompts = _load_prompts_file(args.pos)
    neg_prompts = _load_prompts_file(args.neg)

    try:
        with _json_stdout_guard(args.json):
            from .routing import load_model
            from .steer import discover_behavioral_experts

            params = py_inspect.signature(discover_behavioral_experts).parameters
            kwargs: Dict[str, Any] = {}
            top_key = _pick_param(params, ("top_n", "top_k", "n"), "top_n")
            if top_key is not None:
                kwargs[top_key] = args.top_n

            model, tokenizer = load_model(args.model, device=args.device)
            try:
                result = discover_behavioral_experts(
                    model, tokenizer, pos_prompts, neg_prompts, **kwargs
                )
            finally:
                del model, tokenizer
                _free_loaded_model()
    except (ValueError, TypeError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))

    if args.json:
        payload = result if isinstance(result, dict) else {"result": result}
        print(json.dumps(_json_safe(payload), indent=2, default=str))
    else:
        _print_steer_summary(result, top_n=args.top_n)
    return 0


def _print_compress_summary(result: Any, output_dir: str) -> None:
    if not isinstance(result, dict):
        print(f"compressed model: {result}")
        return

    dest = result.get("output_dir") or result.get("path") or output_dir
    print(f"compressed model (delta_svd): {dest}")

    rank = result.get("rank", result.get("expert_compression_rank"))
    base_strategy = result.get("base_strategy", result.get("strategy"))
    cfg_parts = []
    if rank is not None:
        cfg_parts.append(f"rank={rank}")
    if base_strategy:
        cfg_parts.append(f"base_strategy={base_strategy}")
    if cfg_parts:
        print(f"  configuration: {' · '.join(cfg_parts)}")

    ratio = result.get(
        "compression_ratio",
        result.get("expert_compression_ratio", result.get("overall_compression_ratio")),
    )
    if isinstance(ratio, (int, float)) and not isinstance(ratio, bool):
        print(f"  compression ratio: {ratio:.2f}x")
    elif ratio is not None:
        print(f"  compression ratio: {ratio}")

    p_before = result.get(
        "original_expert_params",
        result.get("expert_params_before", result.get("parameters_before", result.get("original_params"))),
    )
    p_after = result.get(
        "compressed_expert_params",
        result.get("expert_params_after", result.get("parameters_after", result.get("compressed_params"))),
    )
    if isinstance(p_before, (int, float)) and isinstance(p_after, (int, float)):
        print(f"  parameters: {int(p_before):,} -> {int(p_after):,}")

    b_before = result.get("original_expert_bytes")
    b_after = result.get("compressed_expert_bytes")
    if isinstance(b_before, (int, float)) and isinstance(b_after, (int, float)):
        print(f"  expert bytes: {int(b_before):,} -> {int(b_after):,}")

    rec_err = result.get(
        "mean_relative_error",
        result.get(
            "reconstruction_error",
            result.get("mean_reconstruction_error", result.get("relative_error")),
        ),
    )
    max_err = result.get("max_relative_error", result.get("max_reconstruction_error"))
    if isinstance(rec_err, (int, float)) and not isinstance(rec_err, bool):
        err_line = f"  reconstruction error: {rec_err:.6f}"
        if isinstance(max_err, (int, float)) and not isinstance(max_err, bool):
            err_line += f" (max: {max_err:.6f})"
        print(err_line)
    elif rec_err is not None:
        print(f"  reconstruction error: {rec_err}")


def _compress(args: argparse.Namespace) -> int:
    if args.rank <= 0:
        sys.exit(f"--rank must be a positive integer, got {args.rank}")

    try:
        with _json_stdout_guard(args.json):
            from .compress import compress_experts_svd

            params = py_inspect.signature(compress_experts_svd).parameters
            kwargs: Dict[str, Any] = {}
            for candidates, default_name, value in (
                (("rank", "svd_rank"), "rank", args.rank),
                (("base_strategy", "strategy"), "base_strategy", args.base_strategy),
            ):
                key = _pick_param(params, candidates, default_name)
                if key is not None:
                    kwargs[key] = value

            result = compress_experts_svd(args.model, args.output, **kwargs)
    except (ValueError, TypeError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))

    if args.json:
        payload = (
            result
            if isinstance(result, dict)
            else {
                "output_dir": str(result),
                "rank": args.rank,
                "base_strategy": args.base_strategy,
            }
        )
        print(json.dumps(_json_safe(payload), indent=2, default=str))
    else:
        _print_compress_summary(result, output_dir=args.output)
    return 0


def _print_expand_summary(result: Any, output_dir: str) -> None:
    if not isinstance(result, dict):
        print(f"expanded model: {result}")
        return

    dest = result.get("output_dir") or result.get("path") or output_dir
    print(f"expanded model: {dest}")

    before = result.get("old_num_experts", result.get("num_experts_before"))
    after = result.get("new_num_experts", result.get("num_experts_after"))
    if before is not None and after is not None:
        top_k = result.get("num_experts_per_tok")
        top_k_note = f" (top-{top_k})" if top_k is not None else ""
        print(f"  experts: {before} -> {after}{top_k_note}")

    added = result.get("added_experts") or result.get("cloned_experts") or result.get("new_experts")
    sources = result.get("source_experts")
    if isinstance(added, list) and added:
        formatted = []
        for idx, item in enumerate(added):
            if isinstance(item, dict):
                name = item.get("name", item.get("expert_name", item.get("new_name")))
                src = item.get("source", item.get("source_expert", item.get("from")))
                if name is not None and src is not None:
                    formatted.append(f"{name} (from {src})")
                else:
                    formatted.append(str(item))
            elif isinstance(sources, list) and len(sources) == len(added):
                formatted.append(f"{item} (from {sources[idx]})")
            else:
                formatted.append(str(item))
        print(f"  added experts: {', '.join(formatted)}")
    elif isinstance(sources, list) and sources:
        print(f"  source experts: {', '.join(str(s) for s in sources)}")

    noise_std = result.get("noise_std")
    seed = result.get("seed")
    if noise_std is not None or seed is not None:
        parts = []
        if noise_std is not None:
            parts.append(f"noise_std={noise_std}")
        if seed is not None:
            parts.append(f"seed={seed}")
        print(f"  perturbation: {' · '.join(parts)}")

    p_before = result.get("parameters_before", result.get("params_before"))
    p_after = result.get("parameters_after", result.get("params_after"))
    if isinstance(p_before, (int, float)) and isinstance(p_after, (int, float)):
        print(f"  parameters: {int(p_before):,} -> {int(p_after):,}")

    b_before = result.get("original_expert_bytes")
    b_after = result.get("compressed_expert_bytes")
    if isinstance(b_before, (int, float)) and isinstance(b_after, (int, float)):
        print(f"  expert bytes: {int(b_before):,} -> {int(b_after):,}")


def _expand(args: argparse.Namespace) -> int:
    source_experts: Optional[List[Any]] = None
    if args.source:
        source_experts = [int(item) if item.isdigit() else item for item in args.source]

    add_experts = (
        args.add_experts
        if args.add_experts is not None
        else (len(source_experts) if source_experts else 1)
    )
    if add_experts <= 0:
        sys.exit(f"--add-experts must be a positive integer, got {add_experts}")
    if args.noise_std < 0:
        sys.exit(f"--noise-std must be non-negative, got {args.noise_std}")

    prompts = _load_prompts_file(args.prompts) if args.prompts else None

    try:
        with _json_stdout_guard(args.json):
            from .expand import expand_experts

            params = py_inspect.signature(expand_experts).parameters
            kwargs: Dict[str, Any] = {}
            for candidates, default_name, value in (
                (
                    ("add_experts", "num_new_experts", "num_add", "n_add", "num_experts_to_add"),
                    "add_experts",
                    add_experts,
                ),
                (("source_experts", "sources", "source"), "source_experts", source_experts),
                (("prompts",), "prompts", prompts),
                (("noise_std", "perturbation_std"), "noise_std", args.noise_std),
                (("seed",), "seed", args.seed),
                (("device",), "device", args.device),
            ):
                key = _pick_param(params, candidates, default_name)
                if key is not None:
                    kwargs[key] = value

            result = expand_experts(args.model, args.output, **kwargs)
    except (ValueError, TypeError, FileNotFoundError, OSError) as error:
        sys.exit(str(error))

    if args.json:
        payload = result if isinstance(result, dict) else {"output_dir": str(result)}
        print(json.dumps(_json_safe(payload), indent=2, default=str))
    else:
        _print_expand_summary(result, output_dir=args.output)
    return 0


def _init(args: argparse.Namespace) -> int:
    from .init_cmd import list_presets, write_preset_config

    if args.list:
        presets = list_presets()
        if args.json:
            print(json.dumps(presets, indent=2))
        else:
            print("Available MixtureKit starter presets:")
            width = max(len(name) for name in presets) + 2
            for name, desc in presets.items():
                print(f"  {name:<{width}} {desc}")
        return 0

    try:
        result = write_preset_config(args.preset, args.output, force=bool(args.force))
    except (ValueError, FileExistsError, OSError) as error:
        sys.exit(str(error))

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Wrote {result['preset']} starter config to {result['path']}")
        print("\nNext steps:")
        for step in result["next_steps"]:
            print(f"  {step}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="mixturekit", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    from .init_cmd import PRESETS

    init_cmd = commands.add_parser(
        "init", help="generate a commented starter YAML config for common MoE workflows"
    )
    init_cmd.add_argument(
        "--preset",
        choices=tuple(PRESETS.keys()),
        default="traditional",
        help="workflow preset to scaffold (default: traditional)",
    )
    init_cmd.add_argument("--output", help="where to write the YAML file (default depends on preset)")
    init_cmd.add_argument("--list", action="store_true", help="list available presets and exit")
    init_cmd.add_argument("--force", action="store_true", help="overwrite an existing file")
    init_cmd.add_argument("--json", action="store_true", help="print result as JSON")
    init_cmd.set_defaults(handler=_init)

    build = commands.add_parser("build", help="merge experts into a Mixture-of-Experts")
    build.add_argument("config", help="a YAML file with the build_moe configuration")
    build.add_argument("--output", help="the output directory (default: models_merge/<model_type>)")
    build.add_argument("--dtype", choices=DTYPES, help="weights datatype (default: bfloat16)")
    build.add_argument("--no-streaming", action="store_true", help="load the full experts")
    build.add_argument("--dry-run", action="store_true", help="validate config and estimate sizes without loading weights")
    build.add_argument("--push-to-hub", metavar="ORG/NAME", help="upload the merged model with its card")
    build.add_argument("--private", action="store_true", help="create the Hub repository as private")
    build.set_defaults(handler=_build)

    inspect_cmd = commands.add_parser(
        "inspect", help="inspect a YAML build config or a merged model checkpoint without loading weights"
    )
    inspect_cmd.add_argument("target", help="a merged model directory or a YAML build config")
    inspect_cmd.add_argument("--dtype", choices=DTYPES, help="override dtype when inspecting a YAML config")
    inspect_cmd.add_argument("--json", action="store_true", help="print the inspection report as JSON")
    inspect_cmd.set_defaults(handler=_inspect)

    upgrade = commands.add_parser(
        "upgrade", help="upgrade a merged model checkpoint to the current MixtureKit modeling files"
    )
    upgrade.add_argument("model", help="the directory of the merged model")
    upgrade.add_argument(
        "--base-model-class",
        help="transformers causal LM class of the experts, e.g. Qwen3ForCausalLM or Gemma3ForCausalLM",
    )
    upgrade.set_defaults(handler=_upgrade)

    doctor = commands.add_parser(
        "doctor", help="check Python, PyTorch, transformers, devices, optional extras, and Hub auth"
    )
    doctor.add_argument("--json", action="store_true", help="print diagnostics as JSON")
    doctor.set_defaults(handler=_doctor)

    train = commands.add_parser("train", help="train the routers (or stitch layers) of a merged model")
    train.add_argument("config", help="a YAML training configuration (see config_training.yaml)")
    train.set_defaults(handler=_train)

    calibrate = commands.add_parser(
        "calibrate", help="calibrate routers in closed form without gradient training (ridge or prototype)"
    )
    calibrate.add_argument("model", help="the directory of the merged model")
    calibrate.add_argument("--data", help="JSON/YAML/JSONL calibration prompts file (defaults to expert prompts)")
    calibrate.add_argument(
        "--method",
        choices=("ridge", "prototype"),
        default="ridge",
        help="closed-form router calibration solver (default: ridge)",
    )
    calibrate.add_argument(
        "--ridge-alpha",
        type=float,
        default=1.0,
        help="L2 regularization strength for ridge calibration (default: 1.0)",
    )
    calibrate.add_argument("--output", help="output directory for the calibrated checkpoint (default: in-place)")
    calibrate.add_argument("--device", help="cuda, mps or cpu (default: the first available)")
    calibrate.add_argument("--max-length", type=int, default=512, help="maximum sequence length (default: 512)")
    calibrate.add_argument("--json", action="store_true", help="print calibration summary as JSON")
    calibrate.set_defaults(handler=_calibrate)

    prune = commands.add_parser(
        "prune", help="analyze expert utilization and prune dead or selected experts from a merged model"
    )
    prune.add_argument("model", help="the directory of the merged model")
    prune.add_argument("--output", help="output directory for the pruned checkpoint")
    prune.add_argument(
        "--drop",
        action="extend",
        nargs="+",
        metavar="EXPERT",
        help="expert index or name to remove (repeatable)",
    )
    prune.add_argument(
        "--prompts",
        help="text, JSON, or YAML file of prompts used to measure expert utilization",
    )
    prune.add_argument(
        "--threshold",
        type=float,
        default=0.01,
        help="average load threshold below which an expert is considered dead (default: 0.01)",
    )
    prune.add_argument("--device", help="cuda, mps or cpu (default: the first available)")
    prune.add_argument("--dry-run", action="store_true", help="print expert loads and pruning plan without writing files")
    prune.add_argument("--json", action="store_true", help="print analysis or pruning summary as JSON")
    prune.set_defaults(handler=_prune)

    merge_experts = commands.add_parser(
        "merge-experts",
        help="merge redundant or selected expert pairs in a merged model to reduce expert count",
    )
    merge_experts.add_argument("model", help="the directory of the merged model")
    merge_experts.add_argument("--output", help="output directory for the merged-experts checkpoint")
    merge_experts.add_argument(
        "--pairs",
        action="extend",
        nargs="+",
        metavar="A,B",
        help="comma-separated expert pair (indices or names) to merge, e.g. 0,1 (repeatable)",
    )
    merge_experts.add_argument(
        "--prompts",
        help="text, JSON, or YAML file of prompts used to discover redundant expert pairs",
    )
    merge_experts.add_argument(
        "--num-merges",
        type=int,
        default=1,
        help="number of redundant expert pairs to merge when using --prompts (default: 1)",
    )
    merge_experts.add_argument(
        "--method",
        choices=("average", "slerp", "subspace_svd"),
        default="average",
        help="weight merging method for expert pairs (default: average)",
    )
    merge_experts.add_argument("--device", help="cuda, mps or cpu (default: the first available)")
    merge_experts.add_argument(
        "--dry-run",
        action="store_true",
        help="compute similarity and merge plan without writing files",
    )
    merge_experts.add_argument("--json", action="store_true", help="print merge summary as JSON")
    merge_experts.set_defaults(handler=_merge_experts)

    audit_quant = commands.add_parser(
        "audit-quant",
        help="audit MoE routing sensitivity to weight quantization (all-quantized vs FP32 routers)",
    )
    audit_quant.add_argument(
        "model", help="a local directory or Hub id of a merged or native MoE model"
    )
    audit_input = audit_quant.add_mutually_exclusive_group(required=True)
    audit_input.add_argument(
        "--text", help="single prompt text to audit quantization routing sensitivity on"
    )
    audit_input.add_argument(
        "--prompts",
        help="text, JSON, or YAML file of prompts to audit quantization routing sensitivity on",
    )
    audit_quant.add_argument(
        "--bits",
        type=int,
        default=4,
        help="simulated quantization bit-width (default: 4)",
    )
    audit_quant.add_argument(
        "--group-size",
        type=int,
        default=64,
        help="quantization group size (default: 64)",
    )
    audit_quant.add_argument(
        "--format",
        choices=("int", "mxfp4"),
        default="int",
        help="quantization format to simulate: symmetric integer or OCP MXFP4 (default: int)",
    )
    audit_quant.add_argument("--device", help="cuda, mps or cpu (default: the first available)")
    audit_quant.add_argument(
        "--json", action="store_true", help="print quantization audit report as JSON"
    )
    audit_quant.set_defaults(handler=_audit_quant)

    steer = commands.add_parser(
        "steer",
        help="discover behavior-associated MoE experts and suggest router steering vectors",
    )
    steer.add_argument("model", help="a local directory or Hub id of a MixtureKit MoE model")
    steer.add_argument(
        "--pos",
        required=True,
        metavar="FILE",
        help="text, JSON, or YAML file of positive-behavior prompts",
    )
    steer.add_argument(
        "--neg",
        required=True,
        metavar="FILE",
        help="text, JSON, or YAML file of negative/baseline prompts",
    )
    steer.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="number of top behavioral experts to display (default: 5)",
    )
    steer.add_argument("--device", help="cuda, mps or cpu (default: the first available)")
    steer.add_argument(
        "--json", action="store_true", help="print behavioral expert discovery report as JSON"
    )
    steer.set_defaults(handler=_steer)

    compress = commands.add_parser(
        "compress",
        help="compress MoE expert weights via Delta-SVD (shared base + low-rank per-expert deltas)",
    )
    compress.add_argument("model", help="the directory of the merged model")
    compress.add_argument("output", help="output directory for the Delta-SVD compressed checkpoint")
    compress.add_argument(
        "--rank",
        type=int,
        default=16,
        help="low-rank SVD delta rank per expert projection (default: 16)",
    )
    compress.add_argument(
        "--base-strategy",
        choices=("mean", "expert_0"),
        default="mean",
        help="shared base weight strategy before delta SVD (default: mean)",
    )
    compress.add_argument(
        "--json", action="store_true", help="print compression summary as JSON"
    )
    compress.set_defaults(handler=_compress)

    expand = commands.add_parser(
        "expand",
        help="expand an MoE checkpoint by cloning/splitting experts with symmetry-breaking noise",
    )
    expand.add_argument("model", help="the directory of the merged model")
    expand.add_argument("output", help="output directory for the expanded checkpoint")
    expand.add_argument(
        "--add-experts",
        type=int,
        default=None,
        help="number of new experts to add via expert splitting (default: 1)",
    )
    expand.add_argument(
        "--source",
        action="extend",
        nargs="+",
        metavar="EXPERT",
        help="source expert index or name to clone/split (repeatable)",
    )
    expand.add_argument(
        "--prompts",
        help="text, JSON, or YAML file of prompts used to auto-select source experts by load",
    )
    expand.add_argument(
        "--noise-std",
        type=float,
        default=1e-4,
        help="Gaussian symmetry-breaking noise std added to cloned experts (default: 1e-4)",
    )
    expand.add_argument(
        "--seed",
        type=int,
        default=42,
        help="random seed for symmetry-breaking noise (default: 42)",
    )
    expand.add_argument("--device", help="cuda, mps or cpu (default: the first available)")
    expand.add_argument(
        "--json", action="store_true", help="print expansion summary as JSON"
    )
    expand.set_defaults(handler=_expand)

    studio = commands.add_parser(
        "studio",
        help="launch MixtureKit Studio (React + FastAPI interactive MoE routing workbench)",
    )
    studio.add_argument(
        "model",
        nargs="?",
        default=None,
        help="optional local directory or Hub id of a merged model to pre-load",
    )
    studio.add_argument(
        "--compare",
        metavar="MODEL_B",
        help="optional second model (local directory or Hub id) for Before-vs-After routing diff",
    )
    studio.add_argument("--device", help="cuda, mps or cpu (default: the first available)")
    studio.add_argument(
        "--host",
        default="127.0.0.1",
        help="host interface to bind (default: 127.0.0.1)",
    )
    studio.add_argument(
        "--port",
        type=int,
        default=7860,
        help="port of MixtureKit Studio (default: 7860)",
    )
    studio.add_argument(
        "--lock-model",
        action="store_true",
        help="lock the pre-loaded model so visitors cannot load arbitrary checkpoints",
    )
    studio.set_defaults(handler=_studio)

    visualize = commands.add_parser(
        "visualize", help="see which experts every token is routed to"
    )
    visualize.add_argument("model", help="a local directory or a Hub id of a merged model")
    visualize.add_argument(
        "--compare",
        metavar="OTHER_MODEL",
        help="optional second model (local directory or Hub id) for Before-vs-After routing diff",
    )
    visualize.add_argument(
        "--backend",
        choices=("auto", "studio", "streamlit"),
        default="auto",
        help="interactive UI backend when launching the app: auto (Studio if available, else Streamlit), studio, or streamlit (default: auto)",
    )
    visualize.add_argument("--text", help="route this text and write an HTML view instead of opening the app")
    visualize.add_argument(
        "--prompts-file",
        metavar="FILE",
        help="YAML/JSON dict {domain: [prompts...]} or list/text file of prompts for multi-prompt corpus routing analysis",
    )
    visualize.add_argument(
        "--html",
        help="where to write the HTML view (default: routing.html, routing_diff.html, or routing_report.html)",
    )
    visualize.add_argument(
        "--json",
        help="write the routing trace (or comparison diff / corpus report) as JSON to this path",
    )
    visualize.add_argument(
        "--csv",
        help="write the routing trace (or domain x expert matrix) as CSV to this path",
    )
    visualize.add_argument("--device", help="cuda, mps or cpu (default: the first available)")
    visualize.add_argument(
        "--port",
        type=int,
        default=None,
        help="port of the app (default: 7860 for Studio, 8501 for Streamlit)",
    )
    visualize.set_defaults(handler=_visualize)

    card = commands.add_parser("card", help="write the model card (README.md) of a merged model")
    card.add_argument("model", help="the directory of the merged model")
    card.add_argument("--repo-id", help="its Hub id, used in the card's snippets")
    card.set_defaults(handler=_card)

    push = commands.add_parser("push", help="upload a merged model and its card to the Hub")
    push.add_argument("model", help="the directory of the merged model")
    push.add_argument("repo_id", metavar="ORG/NAME", help="the Hub repository")
    push.add_argument("--private", action="store_true", help="create the repository as private")
    push.set_defaults(handler=_push)

    export = commands.add_parser(
        "export",
        help="write a traditional MoE as a native Mixtral, Qwen2-MoE, Qwen3-MoE, Granite-MoE, or OLMoE model (GGUF, vLLM, ...)",
    )
    export.add_argument("model", help="the directory of the merged model")
    export.add_argument("output", help="the directory of the native model")
    export.add_argument(
        "--target",
        choices=("mixtral", "qwen2_moe", "qwen3_moe", "granite_moe", "olmoe"),
        default=None,
        help="target native MoE architecture (default: auto-detect from base_model_class)",
    )
    export.add_argument(
        "--verify",
        action="store_true",
        help="validate exported config and safetensors keys against the native target architecture",
    )
    export.add_argument(
        "--verify-logits",
        action="store_true",
        help="verify numerical logit parity between the MixtureKit checkpoint and the exported native checkpoint",
    )
    export.add_argument(
        "--fused-experts",
        action="store_true",
        help="write fused 3D expert tensors for transformers 5 / vLLM / SGLang",
    )
    export.add_argument(
        "--gguf-script",
        action="store_true",
        help="write a llama.cpp GGUF conversion and quantization helper script",
    )
    export.set_defaults(handler=_export)

    upcycle = commands.add_parser(
        "upcycle",
        help="sparse-upcycle a dense model into a fine-grained Mixture-of-Experts checkpoint",
    )
    upcycle.add_argument("model", help="local directory or Hub id of the dense base model")
    upcycle.add_argument("model_type", help="unique model_type identifier for the upcycled MoE")
    upcycle.add_argument(
        "--num-splits",
        type=int,
        default=4,
        help="number of fine-grained experts to split each MLP into (default: 4)",
    )
    upcycle.add_argument(
        "--top-k",
        type=int,
        default=2,
        help="number of active experts per token (default: 2)",
    )
    upcycle.add_argument(
        "--strategy",
        choices=("importance", "contiguous"),
        default="importance",
        help="neuron partitioning strategy across experts (default: importance)",
    )
    upcycle.add_argument(
        "--shared-expert",
        action="store_true",
        help="retain an always-active shared expert alongside routed experts",
    )
    upcycle.add_argument(
        "--router-init",
        choices=("random", "uniform", "none"),
        default="random",
        help="router gate initialization strategy (default: random)",
    )
    upcycle.add_argument(
        "--dtype",
        choices=DTYPES,
        default="bfloat16",
        help="weights datatype (default: bfloat16)",
    )
    upcycle.add_argument("--output", help="output directory (default: models_merge/<model_type>)")
    upcycle.add_argument("--json", action="store_true", help="print upcycling summary as JSON")
    upcycle.set_defaults(handler=_upcycle)

    ablate = commands.add_parser(
        "ablate",
        help="run a reproducible multi-variant MoE ablation sweep and emit Markdown/JSON results",
    )
    ablate.add_argument("config", help="a YAML or JSON ablation sweep configuration file")
    ablate.add_argument("--output", help="directory to store ablation artifacts and reports")
    ablate.add_argument("--device", help="cuda, mps or cpu (default: the first available)")
    ablate.add_argument("--json", action="store_true", help="print ablation results as JSON")
    ablate.set_defaults(handler=_ablate)

    serve_cfg = commands.add_parser(
        "serve-config",
        help="generate vLLM, SGLang, and llama.cpp serving configs and scripts for a model",
    )
    serve_cfg.add_argument("model", help="the directory of the merged or exported model")
    serve_cfg.add_argument("output", help="output directory for the generated serving bundle")
    serve_cfg.add_argument(
        "--quant",
        default="Q4_K_M",
        help="GGUF quantization type for llama.cpp (default: Q4_K_M)",
    )
    serve_cfg.add_argument(
        "--port",
        type=int,
        default=8000,
        help="HTTP serving port (default: 8000)",
    )
    serve_cfg.add_argument(
        "--tp",
        type=int,
        default=1,
        help="tensor parallel size (default: 1)",
    )
    serve_cfg.add_argument("--json", action="store_true", help="print serving bundle summary as JSON")
    serve_cfg.set_defaults(handler=_serve_config)

    benchmark = commands.add_parser(
        "benchmark", help="score merged models and their experts with lm-evaluation-harness"
    )
    benchmark.add_argument("config", help="a YAML file with the models and tasks (see examples/benchmark.yaml)")
    benchmark.set_defaults(handler=_benchmark)

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
