import React, { useEffect, useState } from "react";
import {
  Download,
  FileJson,
  Grid,
  Loader2,
  Play,
  Sparkles,
} from "lucide-react";
import { fetchCorpus } from "../api";
import { computeClientCorpus } from "../math";
import { downloadBlob, expertRgba, formatPercent, getExpertColor } from "../palette";
import type { CorpusResponse, DemoPreset, ThemeMode } from "../types";

interface CorpusViewProps {
  isDemoMode: boolean;
  activeDemo: DemoPreset;
  modelId: string;
  device: string;
  theme: ThemeMode;
}

function parseDomainPrompts(raw: string): Record<string, string[]> {
  const result: Record<string, string[]> = {};
  const lines = raw.split(/\r?\n/);
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const colonIdx = trimmed.indexOf(":");
    if (colonIdx > 0) {
      const domain = trimmed.slice(0, colonIdx).trim();
      const prompt = trimmed.slice(colonIdx + 1).trim();
      if (domain && prompt) {
        if (!result[domain]) result[domain] = [];
        result[domain].push(prompt);
      }
    } else {
      if (!result["general"]) result["general"] = [];
      result["general"].push(trimmed);
    }
  }
  return result;
}

export const CorpusView: React.FC<CorpusViewProps> = ({
  isDemoMode,
  activeDemo,
  modelId,
  device,
  theme,
}) => {
  const [inputText, setInputText] = useState(activeDemo.corpusPromptsText);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<CorpusResponse | null>(() =>
    isDemoMode
      ? computeClientCorpus(
          activeDemo.trace.experts,
          parseDomainPrompts(activeDemo.corpusPromptsText)
        )
      : null
  );

  useEffect(() => {
    if (isDemoMode) {
      setInputText(activeDemo.corpusPromptsText);
      setResult(
        computeClientCorpus(
          activeDemo.trace.experts,
          parseDomainPrompts(activeDemo.corpusPromptsText)
        )
      );
      setError(null);
    }
  }, [isDemoMode, activeDemo]);

  const handleRunCorpus = async () => {
    setError(null);
    const parsed = parseDomainPrompts(inputText);
    const totalPrompts = Object.values(parsed).reduce((acc, arr) => acc + arr.length, 0);
    if (totalPrompts === 0) {
      setError('Add at least one "domain: prompt" line to analyze.');
      return;
    }

    if (isDemoMode) {
      setResult(computeClientCorpus(activeDemo.trace.experts, parsed));
      return;
    }

    if (!modelId.trim()) {
      setError("Select or load a model first.");
      return;
    }

    setLoading(true);
    try {
      const data = await fetchCorpus({
        model_id: modelId.trim(),
        prompts_by_domain: parsed,
        device: device || undefined,
      });
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Corpus analysis failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleDownloadReport = () => {
    if (!result?.report_html) return;
    downloadBlob(
      result.report_html,
      "mixturekit-corpus-report.html",
      "text/html;charset=utf-8"
    );
  };

  const handleDownloadJson = () => {
    if (!result) return;
    downloadBlob(
      JSON.stringify(result.summary, null, 2),
      "mixturekit-corpus-summary.json",
      "application/json;charset=utf-8"
    );
  };

  const summary = result?.summary ?? null;
  const domains = summary ? Object.keys(summary.specialization_matrix) : [];
  const purity = summary ? summary.domain_purity : 0;
  const ringRadius = 32;
  const ringCircumference = 2 * Math.PI * ringRadius;
  const ringOffset = ringCircumference * (1 - Math.max(0, Math.min(1, purity)));

  return (
    <div className="space-y-5">
      {/* Editable Prompt Box */}
      <section className="studio-card rounded-2xl p-5 space-y-3.5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <Grid className="w-4 h-4 text-indigo-400" />
              <h2 className="text-base font-semibold text-studio-primary">
                Domain × Expert Specialization Heatmap
              </h2>
            </div>
            <p className="text-xs text-studio-secondary mt-0.5">
              Enter one <span className="font-mono">domain: prompt</span> per line to measure expert specialization &amp; domain purity.
            </p>
          </div>

          <div className="flex items-center gap-2">
            {result && (
              <>
                <button
                  type="button"
                  onClick={handleDownloadReport}
                  className="inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium studio-input text-studio-primary hover:border-indigo-500/50 transition cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5 text-indigo-400" />
                  HTML Report
                </button>
                <button
                  type="button"
                  onClick={handleDownloadJson}
                  className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium studio-input text-studio-secondary hover:text-studio-primary transition cursor-pointer"
                >
                  <FileJson className="w-3.5 h-3.5" />
                  JSON
                </button>
              </>
            )}
          </div>
        </div>

        <textarea
          rows={6}
          dir="auto"
          value={inputText}
          onChange={(e) => setInputText(e.target.value)}
          placeholder={"code: def fib(n): ...\nmath: Prove that sqrt(2) is irrational.\nchat: Explain how espresso is brewed."}
          className="studio-input w-full rounded-xl p-3.5 text-xs font-mono leading-relaxed resize-y"
        />

        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-[11px] text-studio-muted">
            Format: <code className="text-indigo-400">domain_name: your prompt text</code> (lines without a colon default to <code>general</code>)
          </span>

          <button
            type="button"
            onClick={handleRunCorpus}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-xl px-5 py-2 text-xs font-semibold text-white bg-indigo-600 hover:bg-indigo-500 shadow-md shadow-indigo-600/25 disabled:opacity-50 transition cursor-pointer"
          >
            {loading ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Play className="w-3.5 h-3.5" />
            )}
            <span>Analyze Corpus</span>
          </button>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-300">
            {error}
          </div>
        )}
      </section>

      {/* Results */}
      {summary && (
        <>
          {/* Top KPI Row with Domain Purity Progress Ring */}
          <div className="grid grid-cols-1 md:grid-cols-12 gap-4">
            {/* Purity Ring Card */}
            <div className="md:col-span-5 studio-card rounded-2xl p-5 flex items-center gap-5">
              <div className="relative w-20 h-20 shrink-0">
                <svg className="w-20 h-20 -rotate-90" viewBox="0 0 80 80">
                  <circle
                    cx="40"
                    cy="40"
                    r={ringRadius}
                    fill="none"
                    stroke="rgba(148, 163, 184, 0.16)"
                    strokeWidth="7"
                  />
                  <circle
                    cx="40"
                    cy="40"
                    r={ringRadius}
                    fill="none"
                    stroke="url(#purityGrad)"
                    strokeWidth="7"
                    strokeLinecap="round"
                    strokeDasharray={ringCircumference}
                    strokeDashoffset={ringOffset}
                    className="transition-all duration-500"
                  />
                  <defs>
                    <linearGradient id="purityGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                      <stop offset="0%" stopColor="#6366f1" />
                      <stop offset="100%" stopColor="#10b981" />
                    </linearGradient>
                  </defs>
                </svg>
                <div className="absolute inset-0 flex items-center justify-center">
                  <span className="font-mono text-sm font-bold text-studio-primary">
                    {formatPercent(purity, 0)}
                  </span>
                </div>
              </div>

              <div>
                <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-indigo-400 mb-1">
                  <Sparkles className="w-3.5 h-3.5" />
                  Domain Purity Score
                </div>
                <div className="text-xl font-bold font-mono text-studio-primary">
                  {purity.toFixed(3)}
                </div>
                <p className="text-[11px] text-studio-secondary mt-1 leading-snug">
                  Normalized specialization across {domains.length} domains (0 = uniform, 1 = 100% single-expert separation).
                </p>
              </div>
            </div>

            {/* Secondary KPIs */}
            <div className="md:col-span-7 grid grid-cols-3 gap-3">
              <div className="studio-card rounded-2xl p-4 flex flex-col justify-between">
                <span className="text-xs text-studio-secondary font-medium">Prompts</span>
                <div>
                  <div className="text-2xl font-semibold font-mono text-studio-primary">
                    {summary.num_prompts}
                  </div>
                  <div className="text-[11px] text-studio-muted mt-0.5">
                    {summary.total_tokens} total tokens
                  </div>
                </div>
              </div>

              <div className="studio-card rounded-2xl p-4 flex flex-col justify-between">
                <span className="text-xs text-studio-secondary font-medium">Mean Entropy</span>
                <div>
                  <div className="text-2xl font-semibold font-mono text-studio-primary">
                    {summary.mean_entropy.toFixed(3)}
                  </div>
                  <div className="text-[11px] text-studio-muted mt-0.5">
                    0 = collapsed · 1 = uniform
                  </div>
                </div>
              </div>

              <div className="studio-card rounded-2xl p-4 flex flex-col justify-between">
                <span className="text-xs text-studio-secondary font-medium">Dead Experts</span>
                <div>
                  <div className="text-2xl font-semibold font-mono text-studio-primary">
                    {summary.dead_experts.length}
                  </div>
                  <div className="text-[11px] text-studio-muted mt-0.5 truncate">
                    {summary.dead_experts.length > 0
                      ? summary.dead_experts.join(", ")
                      : "All experts active"}
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Heatmap Table */}
          <section className="studio-card rounded-2xl p-5 overflow-x-auto">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-semibold text-studio-primary">
                Specialization Matrix
              </h3>
              <span className="text-[11px] text-studio-muted">
                Outlined cell = domain&apos;s primary expert
              </span>
            </div>

            <table className="w-full border-separate border-spacing-1.5 text-xs">
              <thead>
                <tr>
                  <th className="text-left px-3 py-2 text-studio-secondary font-medium">
                    Domain
                  </th>
                  {summary.experts.map((exp, idx) => (
                    <th key={`${exp}-${idx}`} className="text-center px-3 py-2 font-semibold text-studio-primary">
                      <span className="inline-flex items-center gap-1.5">
                        <span
                          className="w-2.5 h-2.5 rounded-[3px]"
                          style={{ backgroundColor: getExpertColor(idx).hex }}
                        />
                        {exp}
                      </span>
                    </th>
                  ))}
                  <th className="text-left px-3 py-2 text-studio-secondary font-medium">
                    Primary Expert
                  </th>
                </tr>
              </thead>
              <tbody>
                {domains.map((domain) => {
                  const row = summary.specialization_matrix[domain] ?? {};
                  let bestExp = "";
                  let bestVal = -1;
                  for (const e of summary.experts) {
                    const v = row[e] ?? 0;
                    if (v > bestVal) {
                      bestVal = v;
                      bestExp = e;
                    }
                  }
                  const bestIdx = summary.experts.indexOf(bestExp);

                  return (
                    <tr key={domain}>
                      <td className="px-3 py-2.5 font-semibold text-studio-primary">
                        <span className="px-2.5 py-1 rounded-md studio-card-elevated font-mono text-[11px]">
                          {domain}
                        </span>
                      </td>
                      {summary.experts.map((exp, eIdx) => {
                        const val = row[exp] ?? 0;
                        const isOwner = exp === bestExp && bestVal > 0;
                        const alpha = 0.08 + 0.78 * Math.max(0, Math.min(1, val));
                        return (
                          <td
                            key={`${domain}-${exp}`}
                            className="px-3 py-2.5 text-center font-mono font-semibold rounded-lg transition"
                            style={{
                              backgroundColor: expertRgba(eIdx, alpha),
                              color:
                                val >= 0.45
                                  ? "#ffffff"
                                  : theme === "dark"
                                    ? "#e2e8f0"
                                    : "#0f172a",
                              boxShadow: isOwner
                                ? `inset 0 0 0 2px ${theme === "dark" ? "#f8fafc" : "#0f172a"}`
                                : undefined,
                            }}
                            title={`${domain} → ${exp}: ${formatPercent(val, 1)}`}
                          >
                            {formatPercent(val, 1)}
                          </td>
                        );
                      })}
                      <td className="px-3 py-2.5 whitespace-nowrap">
                        {bestExp && (
                          <span className="inline-flex items-center gap-1.5 font-medium text-studio-primary">
                            <span
                              className="w-2.5 h-2.5 rounded-full"
                              style={{ backgroundColor: getExpertColor(bestIdx).hex }}
                            />
                            {bestExp}
                          </span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
              <tfoot>
                <tr>
                  <td className="px-3 py-2.5 font-semibold text-studio-secondary border-t studio-divider">
                    Corpus Overall
                  </td>
                  {summary.experts.map((exp, eIdx) => {
                    const val = summary.expert_share[exp] ?? 0;
                    return (
                      <td
                        key={`overall-${exp}`}
                        className="px-3 py-2.5 text-center font-mono font-bold rounded-lg border-t studio-divider"
                        style={{
                          backgroundColor: expertRgba(eIdx, 0.14 + 0.5 * val),
                          color: theme === "dark" ? "#f8fafc" : "#0f172a",
                        }}
                      >
                        {formatPercent(val, 1)}
                      </td>
                    );
                  })}
                  <td className="px-3 py-2.5 text-studio-muted font-mono text-[11px] border-t studio-divider">
                    {summary.total_tokens} tok
                  </td>
                </tr>
              </tfoot>
            </table>
          </section>

          {/* Per-Prompt Breakdown */}
          {summary.per_prompt && summary.per_prompt.length > 0 && (
            <section className="studio-card rounded-2xl p-5">
              <h3 className="text-sm font-semibold text-studio-primary mb-3">
                Per-Prompt Routing Breakdown
              </h3>
              <div className="space-y-2 max-h-[320px] overflow-y-auto pr-1">
                {summary.per_prompt.map((item) => {
                  const domIdx = Math.max(0, summary.experts.indexOf(item.dominant_expert));
                  return (
                    <div
                      key={item.index}
                      className="studio-card-elevated rounded-xl px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs"
                    >
                      <div className="flex items-center gap-2.5 min-w-0 flex-1">
                        <span className="px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-400 font-mono text-[10px] shrink-0">
                          {item.label}
                        </span>
                        <span dir="auto" className="text-studio-primary truncate">
                          {item.prompt}
                        </span>
                      </div>
                      <div className="flex items-center gap-3 shrink-0 font-mono text-[11px]">
                        <span className="text-studio-muted">{item.num_tokens} tok</span>
                        <span className="text-studio-secondary">
                          H={item.mean_entropy.toFixed(2)}
                        </span>
                        <span
                          className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md font-sans font-medium"
                          style={{
                            backgroundColor: expertRgba(domIdx, 0.16),
                            color: getExpertColor(domIdx).hex,
                          }}
                        >
                          <span
                            className="w-1.5 h-1.5 rounded-full"
                            style={{ backgroundColor: getExpertColor(domIdx).hex }}
                          />
                          {item.dominant_expert}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
};
