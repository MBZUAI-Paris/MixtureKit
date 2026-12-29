import React, { useEffect, useState } from "react";
import {
  ArrowUpRight,
  Compass,
  Loader2,
  Play,
  Sparkles,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import { fetchDiscover } from "../api";
import { computeClientDiscover } from "../math";
import { expertRgba, formatPercent, getExpertColor } from "../palette";
import type { DemoPreset, DiscoverResponse, DiscoveryRecord } from "../types";

interface DiscoverViewProps {
  isDemoMode: boolean;
  activeDemo: DemoPreset;
  modelId: string;
  device: string;
  onApplySuggestedSteering: (steering: Record<number, number>) => void;
}

export const DiscoverView: React.FC<DiscoverViewProps> = ({
  isDemoMode,
  activeDemo,
  modelId,
  device,
  onApplySuggestedSteering,
}) => {
  const [positiveText, setPositiveText] = useState(
    activeDemo.discoverPreset.positive.join("\n")
  );
  const [negativeText, setNegativeText] = useState(
    activeDemo.discoverPreset.negative.join("\n")
  );
  const [topN, setTopN] = useState(6);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DiscoverResponse | null>(() =>
    isDemoMode
      ? computeClientDiscover(
          activeDemo.trace.experts,
          activeDemo.trace.layer_names.length,
          activeDemo.discoverPreset.positive,
          activeDemo.discoverPreset.negative,
          6
        )
      : null
  );

  useEffect(() => {
    if (isDemoMode) {
      setPositiveText(activeDemo.discoverPreset.positive.join("\n"));
      setNegativeText(activeDemo.discoverPreset.negative.join("\n"));
      setResult(
        computeClientDiscover(
          activeDemo.trace.experts,
          activeDemo.trace.layer_names.length,
          activeDemo.discoverPreset.positive,
          activeDemo.discoverPreset.negative,
          topN
        )
      );
      setError(null);
    }
  }, [isDemoMode, activeDemo, topN]);

  const handleRunDiscover = async () => {
    setError(null);
    const pos = positiveText
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    const neg = negativeText
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);

    if (pos.length === 0 || neg.length === 0) {
      setError("Provide at least one positive prompt and one negative prompt.");
      return;
    }

    if (isDemoMode) {
      setResult(
        computeClientDiscover(
          activeDemo.trace.experts,
          activeDemo.trace.layer_names.length,
          pos,
          neg,
          topN
        )
      );
      return;
    }

    if (!modelId.trim()) {
      setError("Select or load a model first.");
      return;
    }

    setLoading(true);
    try {
      const data = await fetchDiscover({
        model_id: modelId.trim(),
        positive_prompts: pos,
        negative_prompts: neg,
        top_n: topN,
        device: device || undefined,
      });
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Discovery request failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleApply = () => {
    if (!result) return;
    const mapped: Record<number, number> = {};
    for (const [key, val] of Object.entries(result.suggested_steering)) {
      const idx = Number(key);
      if (!Number.isNaN(idx)) {
        mapped[idx] = Math.max(-5, Math.min(5, Math.round(val * 4) / 4));
      }
    }
    onApplySuggestedSteering(mapped);
  };

  const maxAbsDelta = result
    ? Math.max(
        0.05,
        ...result.top_positive_experts.map((r) => Math.abs(r.delta)),
        ...result.top_negative_experts.map((r) => Math.abs(r.delta))
      )
    : 1;

  const maxGlobalAbs = result
    ? Math.max(0.05, ...Object.values(result.global_disparity).map((v) => Math.abs(v)))
    : 1;

  const renderRecordList = (records: DiscoveryRecord[], positive: boolean) => (
    <div className="space-y-2.5">
      {records.map((rec, i) => {
        const widthPct = Math.min(100, (Math.abs(rec.delta) / maxAbsDelta) * 100);
        const color = getExpertColor(rec.expert_index);
        return (
          <div
            key={`${rec.layer}-${rec.expert_index}-${i}`}
            className="studio-card-elevated rounded-xl p-3 space-y-1.5"
          >
            <div className="flex items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-2 min-w-0">
                <span className="font-mono text-[11px] px-1.5 py-0.5 rounded bg-slate-500/15 text-studio-secondary shrink-0">
                  L{rec.layer_index}
                </span>
                <span
                  className="w-2.5 h-2.5 rounded-[3px] shrink-0"
                  style={{ backgroundColor: color.hex }}
                />
                <span className="font-semibold text-studio-primary truncate">
                  {rec.expert}
                </span>
              </div>
              <div className="flex items-center gap-2 font-mono text-[11px] shrink-0">
                <span className={positive ? "text-emerald-400 font-semibold" : "text-rose-400 font-semibold"}>
                  {rec.delta >= 0 ? "+" : ""}
                  {(rec.delta * 100).toFixed(1)}%
                </span>
                <span className="text-studio-muted">z={rec.z_score.toFixed(2)}</span>
              </div>
            </div>

            <div className="h-2 rounded-full bg-slate-500/15 overflow-hidden">
              <div
                className="h-full rounded-full transition-all duration-300"
                style={{
                  width: `${Math.max(3, widthPct)}%`,
                  backgroundColor: positive ? "#10b981" : "#f43f5e",
                }}
              />
            </div>

            <div className="flex items-center justify-between text-[10px] font-mono text-studio-muted">
              <span>Pos mean: {formatPercent(rec.positive_mean, 1)}</span>
              <span>Neg mean: {formatPercent(rec.negative_mean, 1)}</span>
            </div>
          </div>
        );
      })}
    </div>
  );

  return (
    <div className="space-y-5">
      {/* Contrastive Prompt Input Card */}
      <section className="studio-card rounded-2xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <Compass className="w-4 h-4 text-indigo-400" />
              <h2 className="text-base font-semibold text-studio-primary">
                SteerMoE Contrastive Behavioral Discovery
              </h2>
              <span className="text-[10px] font-mono uppercase tracking-wider px-2 py-0.5 rounded-full bg-violet-500/15 text-violet-400 border border-violet-500/25">
                ICLR 2026
              </span>
            </div>
            <p className="text-xs text-studio-secondary mt-0.5">
              Contrast target behavior prompts against baseline prompts to pinpoint behavior-controlling{" "}
              <span className="font-mono">(layer, expert)</span> pairs.
            </p>
          </div>

          <div className="flex items-center gap-2">
            <label className="inline-flex items-center gap-1.5 text-xs text-studio-secondary">
              <span>Top N</span>
              <select
                value={topN}
                onChange={(e) => setTopN(Number(e.target.value))}
                className="studio-input rounded-lg px-2 py-1 text-xs font-mono"
              >
                <option value={5}>5</option>
                <option value={6}>6</option>
                <option value={10}>10</option>
              </select>
            </label>

            <button
              type="button"
              onClick={handleRunDiscover}
              disabled={loading}
              className="inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-semibold text-white bg-indigo-600 hover:bg-indigo-500 shadow-md shadow-indigo-600/25 disabled:opacity-50 transition cursor-pointer"
            >
              {loading ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Play className="w-3.5 h-3.5" />
              )}
              <span>Discover Experts</span>
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label className="flex items-center justify-between text-xs font-medium text-emerald-400 mb-1.5">
              <span className="inline-flex items-center gap-1.5">
                <TrendingUp className="w-3.5 h-3.5" />
                Positive Behavior Prompts (one per line)
              </span>
              <span className="text-[10px] font-mono text-studio-muted">Target</span>
            </label>
            <textarea
              rows={5}
              dir="auto"
              value={positiveText}
              onChange={(e) => setPositiveText(e.target.value)}
              className="studio-input w-full rounded-xl p-3 text-xs leading-relaxed resize-y"
              placeholder="Prompts exhibiting the desired behavior..."
            />
          </div>

          <div>
            <label className="flex items-center justify-between text-xs font-medium text-rose-400 mb-1.5">
              <span className="inline-flex items-center gap-1.5">
                <TrendingDown className="w-3.5 h-3.5" />
                Negative / Baseline Prompts (one per line)
              </span>
              <span className="text-[10px] font-mono text-studio-muted">Contrast</span>
            </label>
            <textarea
              rows={5}
              dir="auto"
              value={negativeText}
              onChange={(e) => setNegativeText(e.target.value)}
              className="studio-input w-full rounded-xl p-3 text-xs leading-relaxed resize-y"
              placeholder="Baseline prompts without the behavior..."
            />
          </div>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-300">
            {error}
          </div>
        )}
      </section>

      {/* Discovery Results */}
      {result && (
        <>
          {/* Suggested Steering Banner + Global Disparity */}
          <section className="studio-card rounded-2xl p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-studio-primary flex items-center gap-2">
                  <Sparkles className="w-4 h-4 text-amber-400" />
                  Global Expert Disparity &amp; Suggested Steering Vector
                </h3>
                <p className="text-xs text-studio-secondary mt-0.5">
                  Across {result.num_layers} layers ({result.num_positive} positive vs{" "}
                  {result.num_negative} negative prompts)
                </p>
              </div>

              <button
                type="button"
                onClick={handleApply}
                className="inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-semibold text-white bg-gradient-to-r from-emerald-600 to-indigo-600 hover:from-emerald-500 hover:to-indigo-500 shadow-lg shadow-indigo-600/25 transition cursor-pointer"
              >
                <span>Apply Suggested Steering</span>
                <ArrowUpRight className="w-4 h-4" />
              </button>
            </div>

            {/* Diverging global disparity bars */}
            <div className="space-y-3">
              {result.experts.map((name, idx) => {
                const disp = result.global_disparity[name] ?? 0;
                const suggested = result.suggested_steering[String(idx)] ?? 0;
                const barPct = Math.min(50, (Math.abs(disp) / maxGlobalAbs) * 50);
                const isPos = disp >= 0;

                return (
                  <div key={`${name}-${idx}`} className="grid grid-cols-12 items-center gap-3 text-xs">
                    <div className="col-span-4 sm:col-span-3 flex items-center gap-2 min-w-0">
                      <span
                        className="w-2.5 h-2.5 rounded-[3px] shrink-0"
                        style={{ backgroundColor: getExpertColor(idx).hex }}
                      />
                      <span className="font-semibold text-studio-primary truncate">{name}</span>
                    </div>

                    {/* Center-zero diverging bar */}
                    <div className="col-span-5 sm:col-span-6 relative h-5 flex items-center">
                      <div className="w-full h-2.5 rounded-full bg-slate-500/15 relative overflow-hidden">
                        <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-400/40" />
                        <div
                          className="absolute top-0 bottom-0 rounded-full transition-all duration-300"
                          style={{
                            left: isPos ? "50%" : `${50 - barPct}%`,
                            width: `${Math.max(1.5, barPct)}%`,
                            backgroundColor: isPos ? "#10b981" : "#f43f5e",
                          }}
                        />
                      </div>
                    </div>

                    <div className="col-span-3 flex items-center justify-end gap-2 font-mono text-[11px]">
                      <span className={isPos ? "text-emerald-400" : "text-rose-400"}>
                        {disp >= 0 ? "+" : ""}
                        {(disp * 100).toFixed(1)}%
                      </span>
                      <span
                        className="px-1.5 py-0.5 rounded border text-[10px]"
                        style={{
                          backgroundColor: expertRgba(idx, 0.14),
                          borderColor: expertRgba(idx, 0.32),
                        }}
                        title="Suggested logit bias"
                      >
                        bias {suggested >= 0 ? "+" : ""}
                        {suggested.toFixed(2)}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          {/* Ranked Positive vs Negative (Layer, Expert) Pairs */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <section className="studio-card rounded-2xl p-5">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-sm font-semibold text-emerald-400 flex items-center gap-1.5">
                  <TrendingUp className="w-4 h-4" />
                  Top Positive (Layer, Expert) Pairs
                </h3>
                <span className="text-[11px] text-studio-muted">Activated by target</span>
              </div>
              {renderRecordList(result.top_positive_experts, true)}
            </section>

            <section className="studio-card rounded-2xl p-5">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-sm font-semibold text-rose-400 flex items-center gap-1.5">
                  <TrendingDown className="w-4 h-4" />
                  Top Negative (Layer, Expert) Pairs
                </h3>
                <span className="text-[11px] text-studio-muted">Suppressed by target</span>
              </div>
              {renderRecordList(result.top_negative_experts, false)}
            </section>
          </div>
        </>
      )}
    </div>
  );
};
