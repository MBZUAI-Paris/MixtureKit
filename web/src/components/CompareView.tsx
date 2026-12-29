import React, { useEffect, useState } from "react";
import {
  ArrowRight,
  Download,
  Filter,
  GitCompareArrows,
  Loader2,
  Play,
  Sparkles,
} from "lucide-react";
import { fetchCompare } from "../api";
import { argmax, computeClientCompare } from "../math";
import { downloadBlob, expertRgba, formatPercent, getExpertColor } from "../palette";
import type { CompareResponse, DemoPreset, ThemeMode, TraceResponse } from "../types";

interface CompareViewProps {
  isDemoMode: boolean;
  activeDemo: DemoPreset;
  modelId: string;
  compareModelDefault: string;
  device: string;
  lockModel: boolean;
  theme: ThemeMode;
  initialPrompt: string;
}

function DeltaBadge({
  delta,
  higherIsBetter,
  digits = 3,
}: {
  delta: number;
  higherIsBetter: boolean;
  digits?: number;
}) {
  if (Math.abs(delta) < 1e-6) {
    return (
      <span className="px-2 py-0.5 rounded-full text-[10px] font-mono bg-slate-500/15 text-studio-muted">
        0.000
      </span>
    );
  }
  const good = higherIsBetter ? delta > 0 : delta < 0;
  return (
    <span
      className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold border ${
        good
          ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/25"
          : "bg-rose-500/15 text-rose-400 border-rose-500/25"
      }`}
    >
      {delta > 0 ? "+" : ""}
      {delta.toFixed(digits)}
    </span>
  );
}

export const CompareView: React.FC<CompareViewProps> = ({
  isDemoMode,
  activeDemo,
  modelId,
  compareModelDefault,
  device,
  lockModel,
  theme,
  initialPrompt,
}) => {
  const [modelA, setModelA] = useState(
    isDemoMode ? activeDemo.compareBeforeLabel : modelId
  );
  const [modelB, setModelB] = useState(
    isDemoMode ? activeDemo.compareAfterLabel : compareModelDefault || modelId
  );
  const [text, setText] = useState(initialPrompt);
  const [highlightFlippedOnly, setHighlightFlippedOnly] = useState(false);
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<CompareResponse | null>(() =>
    isDemoMode
      ? computeClientCompare(
          activeDemo.compareBeforeTrace,
          activeDemo.trace,
          activeDemo.compareBeforeLabel,
          activeDemo.compareAfterLabel
        )
      : null
  );

  // Sync demo preset changes seamlessly
  useEffect(() => {
    if (isDemoMode) {
      setModelA(activeDemo.compareBeforeLabel);
      setModelB(activeDemo.compareAfterLabel);
      setText(activeDemo.prompt);
      setResult(
        computeClientCompare(
          activeDemo.compareBeforeTrace,
          activeDemo.trace,
          activeDemo.compareBeforeLabel,
          activeDemo.compareAfterLabel
        )
      );
      setError(null);
    } else {
      if (modelId) setModelA(modelId);
      if (compareModelDefault) setModelB(compareModelDefault);
    }
  }, [isDemoMode, activeDemo, modelId, compareModelDefault]);

  const handleRunCompare = async () => {
    setError(null);
    if (isDemoMode) {
      setResult(
        computeClientCompare(
          activeDemo.compareBeforeTrace,
          activeDemo.trace,
          modelA || activeDemo.compareBeforeLabel,
          modelB || activeDemo.compareAfterLabel
        )
      );
      return;
    }
    if (!modelA.trim() || !modelB.trim() || !text.trim()) {
      setError("Provide both Model A, Model B, and an input prompt.");
      return;
    }
    setLoading(true);
    try {
      const data = await fetchCompare({
        model_a: modelA.trim(),
        model_b: modelB.trim(),
        text,
        device: device || undefined,
      });
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to compare models.");
    } finally {
      setLoading(false);
    }
  };

  const handleDownloadHtml = () => {
    if (!result?.compare_html) return;
    downloadBlob(
      result.compare_html,
      "mixturekit-routing-diff.html",
      "text/html;charset=utf-8"
    );
  };

  const flippedSet = new Set(result?.diff.flipped_indices ?? []);
  const allExperts = (() => {
    if (!result) return [];
    const seen = new Set<string>(result.trace_a.experts);
    const list = [...result.trace_a.experts];
    for (const e of result.trace_b.experts) {
      if (!seen.has(e)) {
        seen.add(e);
        list.push(e);
      }
    }
    return list;
  })();

  const expertColorIndex = (name: string) => {
    const idx = allExperts.indexOf(name);
    return idx >= 0 ? idx : 0;
  };

  const renderRibbonPanel = (
    trace: TraceResponse,
    otherTrace: TraceResponse,
    label: string,
    isAfter: boolean
  ) => (
    <div className="studio-card rounded-2xl p-4 flex flex-col gap-3">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span
            className={`px-2 py-0.5 rounded-md text-[10px] font-semibold uppercase tracking-wider ${
              isAfter
                ? "bg-emerald-500/15 text-emerald-400 border border-emerald-500/25"
                : "bg-slate-500/15 text-studio-secondary border studio-divider"
            }`}
          >
            {isAfter ? "After" : "Before"}
          </span>
          <h3 className="text-sm font-semibold text-studio-primary truncate">{label}</h3>
        </div>
        <span className="text-[11px] font-mono text-studio-muted shrink-0">
          {trace.method.toUpperCase()} · {trace.layer_names.length}L
        </span>
      </div>

      <div
        dir="auto"
        className="rounded-xl p-3.5 border studio-divider leading-[2.3] text-[14px] min-h-[96px]"
        style={{
          backgroundColor:
            theme === "dark" ? "rgba(6, 10, 19, 0.65)" : "rgba(248, 250, 252, 0.85)",
        }}
      >
        {trace.tokens.map((tok, idx) => {
          const row = trace.mean_weights[idx] ?? [];
          const dom = argmax(row);
          const expName = trace.experts[dom] ?? "";
          const cIdx = expertColorIndex(expName);
          const conf = row[dom] ?? 0.5;
          const isFlipped = flippedSet.has(idx);
          const isHovered = hoveredIdx === idx;
          const dimmed = highlightFlippedOnly && !isFlipped;

          const otherRow = otherTrace.mean_weights[idx] ?? [];
          const otherDom = argmax(otherRow);
          const otherName = otherTrace.experts[otherDom] ?? "";

          const tip = isFlipped
            ? `FLIPPED: ${isAfter ? otherName : expName} → ${
                isAfter ? expName : otherName
              } (${formatPercent(conf, 1)})`
            : `${expName}: ${formatPercent(conf, 1)}`;

          return (
            <span
              key={`${idx}-${tok}`}
              title={tip}
              onMouseEnter={() => setHoveredIdx(idx)}
              onMouseLeave={() => setHoveredIdx(null)}
              className={`inline-block rounded-md px-1.5 py-0.5 mx-[2px] my-[2px] font-mono text-[13.5px] whitespace-pre-wrap transition-all duration-100 cursor-default ${
                isFlipped ? "font-semibold" : ""
              } ${isHovered ? "scale-105 z-10 relative" : ""}`}
              style={{
                backgroundColor: expertRgba(cIdx, dimmed ? 0.08 : 0.18 + 0.5 * conf),
                border: isFlipped
                  ? `2px solid ${theme === "dark" ? "#f8fafc" : "#0f172a"}`
                  : `1px solid ${expertRgba(cIdx, dimmed ? 0.12 : 0.38)}`,
                opacity: dimmed ? 0.35 : 1,
                color: theme === "dark" ? "#f8fafc" : "#0f172a",
                boxShadow:
                  isFlipped && isHovered
                    ? `0 0 12px ${expertRgba(cIdx, 0.7)}`
                    : undefined,
              }}
            >
              {tok === " " ? "·" : tok.replace(/\n/g, "↵")}
            </span>
          );
        })}
      </div>
    </div>
  );

  return (
    <div className="space-y-5">
      {/* Controls Card */}
      <section className="studio-card rounded-2xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <GitCompareArrows className="w-4 h-4 text-indigo-400" />
              <h2 className="text-base font-semibold text-studio-primary">
                Before-vs-After Routing Diff
              </h2>
            </div>
            <p className="text-xs text-studio-secondary mt-0.5">
              Compare router checkpoints, pre- vs post-calibration merges, or steered variants token-by-token.
            </p>
          </div>

          {result && (
            <button
              type="button"
              onClick={handleDownloadHtml}
              className="inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium studio-input text-studio-primary hover:border-indigo-500/50 transition cursor-pointer"
            >
              <Download className="w-3.5 h-3.5 text-indigo-400" />
              Download Diff HTML
            </button>
          )}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div>
            <label className="block text-[11px] font-medium text-studio-secondary mb-1">
              Model A (Before)
            </label>
            <input
              type="text"
              value={modelA}
              disabled={lockModel && !isDemoMode}
              onChange={(e) => setModelA(e.target.value)}
              placeholder="path/to/before_model or HF repo"
              className="studio-input w-full rounded-xl px-3 py-2 text-xs font-mono"
            />
          </div>
          <div>
            <label className="block text-[11px] font-medium text-studio-secondary mb-1">
              Model B (After)
            </label>
            <input
              type="text"
              value={modelB}
              disabled={lockModel && !isDemoMode}
              onChange={(e) => setModelB(e.target.value)}
              placeholder="path/to/after_model or HF repo"
              className="studio-input w-full rounded-xl px-3 py-2 text-xs font-mono"
            />
          </div>
        </div>

        <div className="flex flex-col sm:flex-row gap-3">
          <input
            type="text"
            dir="auto"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Enter prompt to compare routing..."
            className="studio-input flex-1 rounded-xl px-3.5 py-2.5 text-sm"
          />
          <button
            type="button"
            onClick={handleRunCompare}
            disabled={loading}
            className="inline-flex items-center justify-center gap-2 rounded-xl px-5 py-2.5 text-xs font-semibold text-white bg-indigo-600 hover:bg-indigo-500 shadow-md shadow-indigo-600/25 disabled:opacity-50 transition cursor-pointer shrink-0"
          >
            {loading ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <Play className="w-3.5 h-3.5" />
            )}
            <span>Compare Routing</span>
          </button>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-300">
            {error}
          </div>
        )}
      </section>

      {/* Results */}
      {result && (
        <>
          {/* KPI Delta Strip */}
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
            <div className="studio-card rounded-xl p-4">
              <div className="text-xs text-studio-secondary font-medium mb-1.5">
                Token Flip Rate
              </div>
              <div className="text-2xl font-semibold font-mono text-studio-primary">
                {formatPercent(result.diff.flip_rate, 1)}
              </div>
              <div className="text-[11px] text-studio-muted mt-1">
                {result.diff.flipped_tokens} / {result.diff.num_tokens} tokens changed expert
              </div>
            </div>

            <div className="studio-card rounded-xl p-4">
              <div className="flex items-center justify-between text-xs text-studio-secondary font-medium mb-1.5">
                <span>Mean Entropy Δ</span>
                <DeltaBadge delta={result.diff.entropy_delta} higherIsBetter />
              </div>
              <div className="flex items-center gap-1.5 text-xl font-semibold font-mono text-studio-primary">
                <span>{result.diff.entropy_before.toFixed(3)}</span>
                <ArrowRight className="w-4 h-4 text-studio-muted" />
                <span>{result.diff.entropy_after.toFixed(3)}</span>
              </div>
              <div className="text-[11px] text-studio-muted mt-1">
                Higher entropy = healthier router diversity
              </div>
            </div>

            <div className="studio-card rounded-xl p-4">
              <div className="flex items-center justify-between text-xs text-studio-secondary font-medium mb-1.5">
                <span>Load Imbalance CV Δ</span>
                <DeltaBadge
                  delta={result.diff.load_imbalance_cv_delta}
                  higherIsBetter={false}
                />
              </div>
              <div className="flex items-center gap-1.5 text-xl font-semibold font-mono text-studio-primary">
                <span>{result.diff.load_imbalance_cv_before.toFixed(3)}</span>
                <ArrowRight className="w-4 h-4 text-studio-muted" />
                <span>{result.diff.load_imbalance_cv_after.toFixed(3)}</span>
              </div>
              <div className="text-[11px] text-studio-muted mt-1">
                Lower CV = better balanced experts
              </div>
            </div>

            <div className="studio-card rounded-xl p-4">
              <div className="flex items-center justify-between text-xs text-studio-secondary font-medium mb-1.5">
                <span>Recovered Dead Experts</span>
                {result.diff.recovered_experts.length > 0 && (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium bg-emerald-500/15 text-emerald-400 border border-emerald-500/25">
                    <Sparkles className="w-2.5 h-2.5" /> Recovered
                  </span>
                )}
              </div>
              <div className="text-2xl font-semibold font-mono text-studio-primary">
                {result.diff.recovered_experts.length}
              </div>
              <div className="text-[11px] text-studio-muted mt-1 truncate">
                {result.diff.recovered_experts.length > 0
                  ? result.diff.recovered_experts.join(", ")
                  : `Dead: ${result.diff.dead_experts_before.length} → ${result.diff.dead_experts_after.length}`}
              </div>
            </div>
          </div>

          {/* Shared Legend + Flipped Filter */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              {allExperts.map((name, idx) => (
                <span
                  key={`${name}-${idx}`}
                  className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs border"
                  style={{
                    backgroundColor: expertRgba(idx, 0.12),
                    borderColor: expertRgba(idx, 0.3),
                  }}
                >
                  <span
                    className="w-2.5 h-2.5 rounded-[3px]"
                    style={{ backgroundColor: getExpertColor(idx).hex }}
                  />
                  <span className="text-studio-primary font-medium">{name}</span>
                </span>
              ))}
              <span className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs studio-card-elevated text-studio-secondary">
                <span
                  className="w-3 h-3 rounded-[3px] inline-block"
                  style={{
                    border: `2px solid ${theme === "dark" ? "#f8fafc" : "#0f172a"}`,
                  }}
                />
                Outlined = Flipped token
              </span>
            </div>

            <button
              type="button"
              onClick={() => setHighlightFlippedOnly((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium border transition cursor-pointer ${
                highlightFlippedOnly
                  ? "bg-indigo-500/15 border-indigo-500/40 text-indigo-400"
                  : "studio-input text-studio-secondary hover:text-studio-primary"
              }`}
            >
              <Filter className="w-3.5 h-3.5" />
              <span>Highlight Flipped Only</span>
            </button>
          </div>

          {/* Side-by-Side Token Ribbons */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {renderRibbonPanel(result.trace_a, result.trace_b, modelA || "Before", false)}
            {renderRibbonPanel(result.trace_b, result.trace_a, modelB || "After", true)}
          </div>

          {/* Per-Expert Share Shift Bars */}
          <section className="studio-card rounded-2xl p-5">
            <h3 className="text-sm font-semibold text-studio-primary mb-3">
              Expert Share Shift (Before → After)
            </h3>
            <div className="space-y-3">
              {allExperts.map((name, idx) => {
                const before = result.diff.expert_share_before[name] ?? 0;
                const after = result.diff.expert_share_after[name] ?? 0;
                const delta = after - before;
                const color = getExpertColor(idx);
                return (
                  <div key={`${name}-${idx}`} className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="inline-flex items-center gap-2 font-medium text-studio-primary">
                        <span
                          className="w-2.5 h-2.5 rounded-[3px]"
                          style={{ backgroundColor: color.hex }}
                        />
                        {name}
                      </span>
                      <span className="font-mono text-studio-secondary">
                        {formatPercent(before, 1)} →{" "}
                        <strong className="text-studio-primary">
                          {formatPercent(after, 1)}
                        </strong>{" "}
                        <span
                          className={
                            delta > 0.005
                              ? "text-emerald-400"
                              : delta < -0.005
                                ? "text-rose-400"
                                : "text-studio-muted"
                          }
                        >
                          ({delta >= 0 ? "+" : ""}
                          {(delta * 100).toFixed(1)}%)
                        </span>
                      </span>
                    </div>
                    <div className="space-y-1">
                      <div className="h-2 rounded-full bg-slate-500/15 overflow-hidden">
                        <div
                          className="h-full rounded-full transition-all duration-300"
                          style={{
                            width: `${Math.max(0.5, before * 100)}%`,
                            backgroundColor: expertRgba(idx, 0.45),
                          }}
                          title={`Before: ${formatPercent(before, 1)}`}
                        />
                      </div>
                      <div className="h-2.5 rounded-full bg-slate-500/15 overflow-hidden">
                        <div
                          className="h-full rounded-full transition-all duration-300"
                          style={{
                            width: `${Math.max(0.5, after * 100)}%`,
                            backgroundColor: color.hex,
                          }}
                          title={`After: ${formatPercent(after, 1)}`}
                        />
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        </>
      )}
    </div>
  );
};
