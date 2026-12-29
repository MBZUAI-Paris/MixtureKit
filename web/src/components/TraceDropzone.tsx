import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Check,
  Code2,
  Copy,
  Download,
  FileJson,
  Upload,
  X,
} from "lucide-react";
import { buildTraceHtml, rebuildTraceMetrics } from "../math";
import { downloadBlob } from "../palette";
import type { TraceResponse, TraceSummary } from "../types";

export interface TraceDropzoneProps {
  onImportTrace: (trace: TraceResponse, label: string) => void;
  onClose: () => void;
}

const PYTHON_SNIPPET = `from mixturekit import trace_routing

trace = trace_routing(model, tokenizer, "Your prompt here")
# Export studio-ready JSON (works directly in MixtureKit Studio)
trace.to_studio_json("my_trace.json")

# Or from the CLI:
# mixturekit visualize --model <path> --prompt "..." --json my_trace.json`;

function buildSampleTraceJson(): TraceResponse {
  const tokens = [
    "def",
    " fib",
    "(n",
    "):",
    " return",
    " n",
    " if",
    " n",
    "<2",
    " else",
  ];
  const experts = ["code-expert", "math-expert", "chat-expert", "logic-expert"];
  const layerNames = ["layer 0 · mlp", "layer 1 · mlp", "layer 2 · mlp", "layer 3 · mlp"];
  const layers: number[][][] = layerNames.map((_, l) =>
    tokens.map((tok, t) => {
      const isCode = tok.includes("def") || tok.includes("return") || tok.includes("fib");
      const isMath = tok.includes("n") || tok.includes("2");
      const base = isCode
        ? [0.64, 0.14, 0.08, 0.14]
        : isMath
          ? [0.18, 0.58, 0.09, 0.15]
          : [0.28, 0.22, 0.16, 0.34];
      const shift = ((l + t) % 3) * 0.03;
      const raw = base.map((v, e) => Math.max(0.02, v + (e === l % 4 ? shift : -shift / 3)));
      const sum = raw.reduce((a, b) => a + b, 0);
      return raw.map((v) => Number((v / sum).toFixed(4)));
    })
  );
  return rebuildTraceMetrics(
    "btx",
    tokens,
    experts,
    layerNames,
    layers,
    "Sample MixtureKit Studio Trace"
  );
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function hasValidSummary(
  summary: unknown,
  experts: string[],
  layerNames: string[]
): summary is TraceSummary {
  if (!isPlainObject(summary)) return false;
  if (!isPlainObject(summary.expert_share)) return false;
  if (typeof summary.mean_entropy !== "number" || !Number.isFinite(summary.mean_entropy)) return false;
  if (!isPlainObject(summary.layer_entropy)) return false;
  if (typeof summary.load_imbalance_cv !== "number" || !Number.isFinite(summary.load_imbalance_cv)) {
    return false;
  }
  if (!Array.isArray(summary.dead_experts)) return false;
  if (!Array.isArray(summary.coactivation_matrix)) return false;
  if (
    summary.coactivation_matrix.length > 0 &&
    summary.coactivation_matrix.length !== experts.length
  ) {
    return false;
  }
  if (Object.keys(summary.layer_entropy).length === 0 && layerNames.length > 0) {
    return false;
  }
  return true;
}

/**
 * Parses and validates both:
 * 1. Full TraceResponse / `trace.to_studio_json()` format
 * 2. Raw `trace.to_json()` format (`layers: Record<string, number[][]>`) from `mixturekit visualize --json`
 * Also unwraps `{ trace: ... }` wrappers (e.g. from `/api/trace-generation`).
 */
export function parseUniversalTraceJson(
  rawText: string,
  fallbackLabel = "Imported Trace"
): { trace: TraceResponse; label: string } {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch (err) {
    const msg = err instanceof Error ? err.message : "Invalid JSON";
    throw new Error(`Invalid JSON syntax: ${msg}`);
  }

  if (!isPlainObject(parsed)) {
    throw new Error("Expected a top-level JSON object representing a MixtureKit routing trace.");
  }

  // Gracefully unwrap `{ trace: { ... } }` envelopes (e.g. generation responses)
  const payload = isPlainObject(parsed.trace) ? parsed.trace : parsed;

  if (!Array.isArray(payload.tokens) || payload.tokens.length === 0) {
    throw new Error("Missing or empty 'tokens' array. Expected an array of token strings.");
  }
  const tokens = payload.tokens.map((tok, i) => {
    if (typeof tok === "string") return tok;
    if (typeof tok === "number" || typeof tok === "boolean") return String(tok);
    throw new Error(`Invalid token at index ${i}: expected a string.`);
  });
  const T = tokens.length;

  // Parse `layers`: either 3D array (studio format) or Record<string, number[][]> (raw to_json format)
  let layerNames: string[] = [];
  let rawLayers3d: unknown[][][] = [];

  if (Array.isArray(payload.layers)) {
    if (payload.layers.length === 0) {
      throw new Error("'layers' array is empty. At least one layer is required.");
    }
    rawLayers3d = payload.layers as unknown[][][];
    if (
      Array.isArray(payload.layer_names) &&
      payload.layer_names.length === rawLayers3d.length
    ) {
      layerNames = payload.layer_names.map((n, i) =>
        typeof n === "string" && n.trim() ? n : `layer ${i}`
      );
    } else {
      layerNames = rawLayers3d.map((_, i) => `layer ${i}`);
    }
  } else if (isPlainObject(payload.layers)) {
    const entries = Object.entries(payload.layers);
    if (entries.length === 0) {
      throw new Error("'layers' object has no layer entries.");
    }
    layerNames = entries.map(([name]) => name);
    rawLayers3d = entries.map(([, matrix]) => matrix as unknown[][]);
  } else {
    throw new Error(
      "Missing or invalid 'layers' field. Expected a 3D array [L][T][E] (to_studio_json) or an object mapping layer names to [T][E] matrices (to_json)."
    );
  }

  // Infer expert count from first valid token row if experts list is omitted
  let inferredE = 0;
  for (let l = 0; l < rawLayers3d.length; l++) {
    const layerMatrix = rawLayers3d[l];
    if (!Array.isArray(layerMatrix)) {
      throw new Error(`Layer '${layerNames[l]}' must be a 2D array of [tokens][experts] weights.`);
    }
    if (layerMatrix.length !== T) {
      throw new Error(
        `Layer '${layerNames[l]}' has ${layerMatrix.length} token rows, expected ${T} to match 'tokens.length'.`
      );
    }
    if (inferredE === 0 && layerMatrix.length > 0 && Array.isArray(layerMatrix[0])) {
      inferredE = layerMatrix[0].length;
    }
  }

  let experts: string[];
  if (Array.isArray(payload.experts) && payload.experts.length > 0) {
    experts = payload.experts.map((e, i) =>
      typeof e === "string" && e.trim() ? e : `expert_${i}`
    );
  } else if (inferredE > 0) {
    experts = Array.from({ length: inferredE }, (_, i) => `expert_${i}`);
  } else {
    throw new Error("Could not determine experts: 'experts' array is missing and layer rows are empty.");
  }

  const E = experts.length;

  // Validate and sanitize every [L][T][E] numeric weight entry
  const layers3d: number[][][] = rawLayers3d.map((layerMatrix, l) =>
    layerMatrix.map((row, t) => {
      if (!Array.isArray(row)) {
        throw new Error(
          `Layer '${layerNames[l]}', token #${t}: expected an array of ${E} routing weights.`
        );
      }
      if (row.length !== E) {
        throw new Error(
          `Layer '${layerNames[l]}', token #${t}: found ${row.length} weights, expected ${E} to match experts.`
        );
      }
      const clean = new Array<number>(E);
      for (let e = 0; e < E; e++) {
        const val = Number(row[e]);
        clean[e] = Number.isFinite(val) && val >= 0 ? val : 0;
      }
      return clean;
    })
  );

  const method =
    typeof payload.method === "string" && payload.method.trim()
      ? payload.method.trim()
      : "moe";

  const label =
    typeof parsed.label === "string" && parsed.label.trim()
      ? parsed.label.trim()
      : typeof parsed.title === "string" && parsed.title.trim()
        ? parsed.title.trim()
        : fallbackLabel;

  // If full studio fields are already present and dimension-consistent, preserve them;
  // otherwise compute mean_weights, layer_load, summary, and html purely in TypeScript.
  const hasMeanWeights =
    Array.isArray(payload.mean_weights) &&
    payload.mean_weights.length === T &&
    Array.isArray(payload.mean_weights[0]) &&
    payload.mean_weights[0].length === E;

  const hasLayerLoad =
    Array.isArray(payload.layer_load) &&
    payload.layer_load.length === layers3d.length &&
    Array.isArray(payload.layer_load[0]) &&
    payload.layer_load[0].length === E;

  if (
    hasMeanWeights &&
    hasLayerLoad &&
    hasValidSummary(payload.summary, experts, layerNames)
  ) {
    const meanWeights = (payload.mean_weights as unknown[][]).map((row) =>
      row.map((v) => (Number.isFinite(Number(v)) ? Number(v) : 0))
    );
    const layerLoad = (payload.layer_load as unknown[][]).map((row) =>
      row.map((v) => (Number.isFinite(Number(v)) ? Number(v) : 0))
    );
    const baseTrace: TraceResponse = {
      method,
      tokens,
      experts,
      layer_names: layerNames,
      layers: layers3d,
      mean_weights: meanWeights,
      layer_load: layerLoad,
      summary: payload.summary,
      html: typeof payload.html === "string" && payload.html.length > 0 ? payload.html : "",
    };
    if (!baseTrace.html) {
      baseTrace.html = buildTraceHtml(baseTrace, label);
    }
    return { trace: baseTrace, label };
  }

  const rebuilt = rebuildTraceMetrics(method, tokens, experts, layerNames, layers3d, label);
  return { trace: rebuilt, label };
}

export const TraceDropzone: React.FC<TraceDropzoneProps> = ({ onImportTrace, onClose }) => {
  const [isDragging, setIsDragging] = useState(false);
  const [pastedJson, setPastedJson] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [copiedSnippet, setCopiedSnippet] = useState(false);
  const [activeInputTab, setActiveInputTab] = useState<"upload" | "paste">("upload");

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Close modal on Escape key
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  const handleParsedText = useCallback(
    (text: string, label: string) => {
      setError(null);
      try {
        const result = parseUniversalTraceJson(text, label);
        onImportTrace(result.trace, result.label);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to parse trace JSON.");
      }
    },
    [onImportTrace]
  );

  const handleFile = useCallback(
    (file: File) => {
      setError(null);
      if (file.size > 50 * 1024 * 1024) {
        setError("File exceeds 50 MB limit. Please export a smaller trace or fewer tokens.");
        return;
      }
      const reader = new FileReader();
      reader.onload = () => {
        const content = typeof reader.result === "string" ? reader.result : "";
        const cleanLabel = file.name.replace(/\.json$/i, "") || "Imported Trace";
        handleParsedText(content, cleanLabel);
      };
      reader.onerror = () => {
        setError("Could not read the selected file.");
      };
      reader.readAsText(file);
    },
    [handleParsedText]
  );

  const handleDrop = useCallback(
    (e: React.DragEvent<HTMLDivElement>) => {
      e.preventDefault();
      e.stopPropagation();
      setIsDragging(false);
      const file = e.dataTransfer.files?.[0];
      if (!file) {
        setError("No file detected in drop payload.");
        return;
      }
      handleFile(file);
    },
    [handleFile]
  );

  const handleDownloadSample = () => {
    const sample = buildSampleTraceJson();
    downloadBlob(
      JSON.stringify(sample, null, 2),
      "mixturekit-sample-trace.json",
      "application/json"
    );
  };

  const handleCopySnippet = async () => {
    try {
      await navigator.clipboard.writeText(PYTHON_SNIPPET);
      setCopiedSnippet(true);
      window.setTimeout(() => setCopiedSnippet(false), 2000);
    } catch {
      setError("Clipboard permission denied — copy the Python snippet manually below.");
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/70 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="trace-dropzone-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="studio-card w-full max-w-2xl rounded-2xl p-6 shadow-2xl max-h-[90vh] overflow-y-auto space-y-5">
        {/* Header */}
        <div className="flex items-start justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <FileJson className="w-5 h-5 text-indigo-400" />
              <h2
                id="trace-dropzone-title"
                className="text-base font-semibold text-studio-primary"
              >
                Import Routing Trace JSON
              </h2>
            </div>
            <p className="text-xs text-studio-secondary mt-1">
              Load traces exported via{" "}
              <code className="font-mono text-indigo-400">trace.to_studio_json()</code> or{" "}
              <code className="font-mono text-indigo-400">mixturekit visualize --json</code> — parsed
              100% locally in your browser.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-studio-muted hover:text-studio-primary hover:bg-slate-500/15 transition"
            aria-label="Close trace importer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Input Mode Tabs */}
        <div className="flex items-center gap-2">
          <div className="inline-flex rounded-lg p-0.5 studio-card-elevated">
            <button
              type="button"
              onClick={() => {
                setActiveInputTab("upload");
                setError(null);
              }}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                activeInputTab === "upload"
                  ? "bg-indigo-600 text-white shadow-sm"
                  : "text-studio-secondary hover:text-studio-primary"
              }`}
            >
              <Upload className="w-3.5 h-3.5" />
              <span>Drop or Browse File</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setActiveInputTab("paste");
                setError(null);
              }}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                activeInputTab === "paste"
                  ? "bg-indigo-600 text-white shadow-sm"
                  : "text-studio-secondary hover:text-studio-primary"
              }`}
            >
              <Code2 className="w-3.5 h-3.5" />
              <span>Paste JSON</span>
            </button>
          </div>
        </div>

        {/* Dropzone OR Paste Textarea */}
        {activeInputTab === "upload" ? (
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            className={`rounded-xl border-2 border-dashed p-8 text-center cursor-pointer transition ${
              isDragging
                ? "border-indigo-400 bg-indigo-500/12"
                : "border-slate-500/30 hover:border-indigo-400/60 studio-card-elevated"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".json,application/json"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) handleFile(file);
                e.target.value = "";
              }}
            />
            <div className="mx-auto w-11 h-11 rounded-xl bg-indigo-500/15 border border-indigo-500/25 flex items-center justify-center mb-3">
              <Upload className="w-5 h-5 text-indigo-400" />
            </div>
            <p className="text-sm font-medium text-studio-primary">
              {isDragging ? "Drop your JSON trace file here" : "Drag & drop a trace .json file"}
            </p>
            <p className="text-xs text-studio-secondary mt-1">
              or click to browse · supports arbitrary layer count, token length, and expert count (8–512+)
            </p>
            <div className="mt-3 flex flex-wrap items-center justify-center gap-2 text-[11px] font-mono text-studio-muted">
              <span className="px-2 py-0.5 rounded bg-slate-500/10">to_studio_json()</span>
              <span className="px-2 py-0.5 rounded bg-slate-500/10">to_json()</span>
              <span className="px-2 py-0.5 rounded bg-slate-500/10">/api/trace-generation</span>
            </div>
          </div>
        ) : (
          <div className="space-y-2.5">
            <textarea
              value={pastedJson}
              onChange={(e) => setPastedJson(e.target.value)}
              rows={8}
              placeholder={`{\n  "tokens": ["Hello", " world"],\n  "experts": ["expert_0", "expert_1"],\n  "layers": { "layer 0": [[0.8, 0.2], [0.3, 0.7]] }\n}`}
              className="studio-input w-full rounded-xl p-3 font-mono text-xs resize-y"
              spellCheck={false}
            />
            <div className="flex justify-end">
              <button
                type="button"
                disabled={!pastedJson.trim()}
                onClick={() => handleParsedText(pastedJson, "Pasted Trace")}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-45 disabled:cursor-not-allowed px-4 py-2 text-xs font-semibold text-white shadow-sm transition"
              >
                <FileJson className="w-3.5 h-3.5" />
                <span>Import Pasted JSON</span>
              </button>
            </div>
          </div>
        )}

        {/* Validation Error Alert */}
        {error && (
          <div className="flex items-start gap-2.5 rounded-xl p-3.5 bg-rose-500/12 border border-rose-500/30 text-xs text-rose-400">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <div className="min-w-0">
              <div className="font-semibold">Unable to import trace</div>
              <p className="mt-0.5 text-rose-300/90 break-words">{error}</p>
            </div>
          </div>
        )}

        {/* Researcher Export Helper Box */}
        <div className="studio-card-elevated rounded-xl p-4 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold text-studio-primary">
              Export from any cluster or notebook
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleDownloadSample}
                className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[11px] font-medium studio-input text-studio-secondary hover:text-studio-primary transition"
              >
                <Download className="w-3.5 h-3.5 text-emerald-400" />
                <span>Download Sample Trace JSON</span>
              </button>
              <button
                type="button"
                onClick={handleCopySnippet}
                className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[11px] font-medium studio-input text-studio-secondary hover:text-studio-primary transition"
              >
                {copiedSnippet ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-400" />
                    <span className="text-emerald-400">Copied!</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5 text-indigo-400" />
                    <span>Copy Python Snippet</span>
                  </>
                )}
              </button>
            </div>
          </div>
          <pre className="rounded-lg p-3 text-[11px] font-mono text-studio-secondary bg-slate-950/50 border studio-divider overflow-x-auto leading-relaxed">
            {PYTHON_SNIPPET}
          </pre>
        </div>
      </div>
    </div>
  );
};
