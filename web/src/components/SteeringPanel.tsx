import React, { useEffect, useMemo, useState } from "react";
import {
  Ban,
  ChevronDown,
  ChevronUp,
  Flame,
  Loader2,
  Pin,
  RotateCcw,
  Search,
  Sliders,
  Sparkles,
  VolumeX,
  Wand2,
  X,
  Zap,
} from "lucide-react";
import { expertRgba, formatPercent, getExpertColor } from "../palette";
import type { SteerGenerateResponse } from "../types";

type ExpertSortMode = "load" | "biased" | "index";

const DEFAULT_COLLAPSED_LIMIT = 12;

interface SteeringPanelProps {
  experts: string[];
  expertShare: Record<string, number>;
  steering: Record<number, number>;
  disabledExperts: number[];
  isDemoMode: boolean;
  isTracing: boolean;
  isGenerating: boolean;
  generationResult: SteerGenerateResponse | null;
  generationError: string | null;
  maxNewTokens: number;
  onMaxNewTokensChange: (val: number) => void;
  onChangeBias: (expertIdx: number, value: number) => void;
  onToggleDisable: (expertIdx: number) => void;
  onReset: () => void;
  onRunGenerate: () => void;
}

function normalizeShareList(
  shares: number[] | Record<string, number>,
  experts: string[]
): number[] {
  if (Array.isArray(shares)) {
    return experts.map((_, i) => shares[i] ?? 0);
  }
  return experts.map((name) => shares[name] ?? 0);
}

export const SteeringPanel: React.FC<SteeringPanelProps> = ({
  experts,
  expertShare,
  steering,
  disabledExperts,
  isDemoMode,
  isTracing,
  isGenerating,
  generationResult,
  generationError,
  maxNewTokens,
  onMaxNewTokensChange,
  onChangeBias,
  onToggleDisable,
  onReset,
  onRunGenerate,
}) => {
  const activeBiasCount = Object.values(steering).filter((v) => Math.abs(v) > 1e-6).length;
  const hasAnySteering = activeBiasCount > 0 || disabledExperts.length > 0;
  const disabledSet = useMemo(() => new Set(disabledExperts), [disabledExperts]);
  const isManyExperts = experts.length > 8;
  const canCollapse = experts.length > DEFAULT_COLLAPSED_LIMIT;

  const [searchQuery, setSearchQuery] = useState("");
  const [sortBy, setSortBy] = useState<ExpertSortMode>("load");
  const [showAll, setShowAll] = useState(false);

  // Reset scalable view filters when switching to a model with a different expert count
  useEffect(() => {
    setSearchQuery("");
    setSortBy("load");
    setShowAll(false);
  }, [experts.length]);

  const expertItems = useMemo(() => {
    return experts.map((name, idx) => {
      const bias = steering[idx] ?? 0;
      const isDisabled = disabledSet.has(idx);
      const share = expertShare[name] ?? 0;
      const isModified = Math.abs(bias) > 1e-6 || isDisabled;
      return { idx, name, bias, isDisabled, share, isModified };
    });
  }, [experts, steering, disabledSet, expertShare]);

  // Highest-load active (non-disabled) expert for 1-click macro actions
  const topActiveExpert = useMemo(() => {
    if (expertItems.length === 0) return null;
    const active = expertItems.filter((item) => !item.isDisabled);
    const pool = active.length > 0 ? active : expertItems;
    let best = pool[0];
    for (let i = 1; i < pool.length; i++) {
      if (pool[i].share > best.share) {
        best = pool[i];
      }
    }
    return best;
  }, [expertItems]);

  const { visibleItems, totalMatching, hiddenCount, pinnedOverflowIds } = useMemo(() => {
    if (!isManyExperts) {
      return {
        visibleItems: expertItems,
        totalMatching: expertItems.length,
        hiddenCount: 0,
        pinnedOverflowIds: new Set<number>(),
      };
    }

    const q = searchQuery.trim().toLowerCase();
    const numericQ = q.startsWith("#") ? q.slice(1) : q;

    const filtered = q
      ? expertItems.filter(
          (item) =>
            item.name.toLowerCase().includes(q) ||
            `#${item.idx}`.includes(q) ||
            (numericQ.length > 0 && String(item.idx).includes(numericQ))
        )
      : expertItems;

    const sorted = [...filtered].sort((a, b) => {
      if (sortBy === "load") {
        if (Math.abs(b.share - a.share) > 1e-9) return b.share - a.share;
        return a.idx - b.idx;
      }
      if (sortBy === "biased") {
        if (a.isModified !== b.isModified) return a.isModified ? -1 : 1;
        const absDiff = Math.abs(b.bias) - Math.abs(a.bias);
        if (Math.abs(absDiff) > 1e-9) return absDiff;
        if (Math.abs(b.share - a.share) > 1e-9) return b.share - a.share;
        return a.idx - b.idx;
      }
      return a.idx - b.idx;
    });

    const pinnedOverflow = new Set<number>();
    if (!canCollapse || showAll || q.length > 0) {
      return {
        visibleItems: sorted,
        totalMatching: sorted.length,
        hiddenCount: 0,
        pinnedOverflowIds: pinnedOverflow,
      };
    }

    const topSlice = sorted.slice(0, DEFAULT_COLLAPSED_LIMIT);
    const extraPinned = sorted.slice(DEFAULT_COLLAPSED_LIMIT).filter((item) => item.isModified);
    extraPinned.forEach((item) => pinnedOverflow.add(item.idx));

    const combined = [...extraPinned, ...topSlice];
    return {
      visibleItems: combined,
      totalMatching: sorted.length,
      hiddenCount: Math.max(0, sorted.length - combined.length),
      pinnedOverflowIds: pinnedOverflow,
    };
  }, [isManyExperts, expertItems, searchQuery, sortBy, canCollapse, showAll]);

  const handleBoostTop1 = () => {
    if (!topActiveExpert) return;
    if (topActiveExpert.isDisabled) {
      onToggleDisable(topActiveExpert.idx);
    }
    onChangeBias(topActiveExpert.idx, 2.5);
  };

  const handleMuteTop1 = () => {
    if (!topActiveExpert || topActiveExpert.isDisabled) return;
    if (disabledExperts.length >= experts.length - 1) return;
    onToggleDisable(topActiveExpert.idx);
  };

  return (
    <section className="studio-card rounded-2xl p-5 flex flex-col gap-4">
      {/* Header */}
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <Sliders className="w-4 h-4 text-indigo-400" />
            <h3 className="text-sm font-semibold text-studio-primary">
              SteerMoE Live Intervention
            </h3>
            <span className="text-[10px] font-mono uppercase tracking-wider px-2 py-0.5 rounded-full bg-violet-500/15 text-violet-400 border border-violet-500/25">
              ICLR 2026
            </span>
          </div>
          <p className="text-xs text-studio-secondary mt-1">
            Add router logit biases (<span className="font-mono">-5.0 .. +5.0</span>) or mask experts to{" "}
            <span className="font-mono">-∞</span> at test time.
          </p>
        </div>

        <button
          type="button"
          onClick={onReset}
          disabled={!hasAnySteering}
          className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium studio-input text-studio-secondary hover:text-studio-primary disabled:opacity-40 disabled:cursor-not-allowed transition"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          Reset
        </button>
      </div>

      {/* Mode status chip */}
      <div className="flex items-center justify-between text-[11px] px-3 py-2 rounded-lg studio-card-elevated">
        <span className="inline-flex items-center gap-1.5 text-studio-secondary">
          <Zap className="w-3.5 h-3.5 text-amber-400" />
          {isDemoMode
            ? "Client-side logit-softmax re-weighting (0ms)"
            : isTracing
              ? "Updating live model router..."
              : "Live router hook active via /api/trace"}
        </span>
        {hasAnySteering && (
          <span className="font-mono text-indigo-400 font-medium">
            {activeBiasCount} biased · {disabledExperts.length} masked
          </span>
        )}
      </div>

      {/* Scalable controls for many-expert models (> 8 experts) */}
      {isManyExperts && (
        <div className="space-y-2.5">
          {/* Search input */}
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-studio-muted absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Filter experts by name or #index..."
              aria-label="Filter experts by name or index"
              className="w-full studio-input rounded-xl pl-8 pr-8 py-1.5 text-xs text-studio-primary placeholder:text-studio-muted focus:outline-none focus:border-indigo-500/50 transition"
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => setSearchQuery("")}
                className="absolute right-2.5 top-1/2 -translate-y-1/2 text-studio-muted hover:text-studio-primary transition"
                aria-label="Clear expert filter"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>

          {/* Sort pills + 1-click macro action chips */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="inline-flex items-center gap-1 p-0.5 rounded-lg studio-card-elevated">
              {(
                [
                  { id: "load", label: "Active Load" },
                  { id: "biased", label: "Biased" },
                  { id: "index", label: "Index" },
                ] as { id: ExpertSortMode; label: string }[]
              ).map((pill) => {
                const active = sortBy === pill.id;
                return (
                  <button
                    key={pill.id}
                    type="button"
                    onClick={() => setSortBy(pill.id)}
                    className={`px-2 py-1 rounded-md text-[11px] font-medium transition cursor-pointer ${
                      active
                        ? "bg-indigo-500/20 text-indigo-300 border border-indigo-500/35"
                        : "text-studio-secondary hover:text-studio-primary border border-transparent"
                    }`}
                  >
                    {pill.label}
                    {pill.id === "biased" && hasAnySteering && (
                      <span className="ml-1 font-mono text-[10px] text-indigo-400">
                        ({activeBiasCount + disabledExperts.length})
                      </span>
                    )}
                  </button>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={handleBoostTop1}
                disabled={!topActiveExpert}
                title={
                  topActiveExpert
                    ? `Boost ${topActiveExpert.name} (#${topActiveExpert.idx}) logit bias to +2.5`
                    : undefined
                }
                className="inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] font-medium bg-emerald-500/12 text-emerald-400 border border-emerald-500/30 hover:bg-emerald-500/20 disabled:opacity-40 transition cursor-pointer"
              >
                <Flame className="w-3 h-3" />
                Boost Top-1 (+2.5)
              </button>
              <button
                type="button"
                onClick={handleMuteTop1}
                disabled={
                  !topActiveExpert ||
                  topActiveExpert.isDisabled ||
                  disabledExperts.length >= experts.length - 1
                }
                title={
                  topActiveExpert
                    ? `Mute highest-load expert ${topActiveExpert.name} (#${topActiveExpert.idx})`
                    : undefined
                }
                className="inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] font-medium bg-rose-500/12 text-rose-400 border border-rose-500/30 hover:bg-rose-500/20 disabled:opacity-40 transition cursor-pointer"
              >
                <VolumeX className="w-3 h-3" />
                Mute Top-1
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Per-Expert Sliders */}
      <div
        className={`space-y-3 ${
          isManyExperts ? "max-h-[480px] overflow-y-auto pr-1" : ""
        }`}
      >
        {visibleItems.length === 0 ? (
          <div className="rounded-xl p-4 text-center text-xs text-studio-muted studio-card-elevated">
            No experts match <span className="font-mono text-studio-primary">"{searchQuery}"</span>.
          </div>
        ) : (
          visibleItems.map(({ name, idx, bias, isDisabled, share }) => {
            const color = getExpertColor(idx);
            const canDisable = isDisabled || disabledExperts.length < experts.length - 1;
            const isPinnedOverflow = pinnedOverflowIds.has(idx);

            return (
              <div
                key={`${name}-${idx}`}
                className={`rounded-xl p-3 border transition ${
                  isDisabled
                    ? "opacity-60 border-rose-500/30 bg-rose-500/5"
                    : Math.abs(bias) > 1e-6
                      ? "studio-card-elevated border-indigo-500/35"
                      : "studio-card-elevated"
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <span
                      className="w-2.5 h-2.5 rounded-[3px] shrink-0"
                      style={{ backgroundColor: color.hex }}
                    />
                    {isManyExperts && (
                      <span className="text-[10px] font-mono text-studio-muted shrink-0">
                        #{idx}
                      </span>
                    )}
                    <span className="text-xs font-semibold text-studio-primary truncate">
                      {name}
                    </span>
                    <span className="text-[11px] font-mono text-studio-muted shrink-0">
                      {formatPercent(share, isManyExperts ? 1 : 0)}
                    </span>
                    {isPinnedOverflow && (
                      <span
                        className="inline-flex items-center gap-0.5 text-[10px] font-mono px-1.5 py-0.5 rounded bg-indigo-500/15 text-indigo-300 border border-indigo-500/25 shrink-0"
                        title="Pinned visible because this expert has active steering or is masked"
                      >
                        <Pin className="w-2.5 h-2.5" />
                        Pinned
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    <span
                      className={`font-mono text-xs font-semibold px-1.5 py-0.5 rounded ${
                        isDisabled
                          ? "bg-rose-500/15 text-rose-400"
                          : bias > 0
                            ? "bg-emerald-500/15 text-emerald-400"
                            : bias < 0
                              ? "bg-amber-500/15 text-amber-400"
                              : "text-studio-muted"
                      }`}
                    >
                      {isDisabled ? "-∞" : bias > 0 ? `+${bias.toFixed(2)}` : bias.toFixed(2)}
                    </span>

                    <button
                      type="button"
                      disabled={!canDisable}
                      onClick={() => onToggleDisable(idx)}
                      className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium border transition ${
                        isDisabled
                          ? "bg-rose-500/20 border-rose-500/45 text-rose-300"
                          : "studio-input text-studio-secondary hover:text-rose-400 hover:border-rose-500/35 disabled:opacity-35"
                      }`}
                      title={isDisabled ? "Re-enable expert" : "Mask expert logits to -infinity"}
                    >
                      <Ban className="w-3 h-3" />
                      {isDisabled ? "Masked" : "Disable"}
                    </button>
                  </div>
                </div>

                {/* Bias slider */}
                <div className="flex items-center gap-2.5">
                  <span className="text-[10px] font-mono text-studio-muted w-6 text-right">-5</span>
                  <input
                    type="range"
                    className="studio-range flex-1"
                    min={-5}
                    max={5}
                    step={0.25}
                    value={bias}
                    disabled={isDisabled}
                    onChange={(e) => onChangeBias(idx, Number(e.target.value))}
                    aria-label={`Logit bias for ${name}`}
                  />
                  <span className="text-[10px] font-mono text-studio-muted w-6">+5</span>
                </div>
              </div>
            );
          })
        )}
      </div>

      {/* Show Top-N / All toggle for > 12 experts */}
      {isManyExperts && canCollapse && !searchQuery.trim() && (
        <div className="flex items-center justify-between gap-2 pt-0.5">
          <span className="text-[11px] font-mono text-studio-muted px-2 py-0.5 rounded-md studio-card-elevated">
            Showing {visibleItems.length} of {totalMatching}
          </span>
          <button
            type="button"
            onClick={() => setShowAll((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium studio-input text-indigo-400 hover:text-indigo-300 hover:border-indigo-500/40 transition cursor-pointer"
          >
            {showAll ? (
              <>
                <ChevronUp className="w-3.5 h-3.5" />
                Show top {DEFAULT_COLLAPSED_LIMIT}
              </>
            ) : (
              <>
                <ChevronDown className="w-3.5 h-3.5" />
                Show all {experts.length} experts
                {hiddenCount > 0 && (
                  <span className="font-mono text-[10px] px-1.5 py-0.2 rounded-full bg-indigo-500/15 text-indigo-300">
                    +{hiddenCount}
                  </span>
                )}
              </>
            )}
          </button>
        </div>
      )}

      {/* Compare Steered Generation CTA */}
      <div className="pt-2 border-t studio-divider space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <label className="inline-flex items-center gap-2 text-xs text-studio-secondary">
            <span>Max tokens</span>
            <select
              value={maxNewTokens}
              onChange={(e) => onMaxNewTokensChange(Number(e.target.value))}
              className="studio-input rounded-lg px-2 py-1 text-xs font-mono"
            >
              <option value={32}>32</option>
              <option value={64}>64</option>
              <option value={128}>128</option>
            </select>
          </label>

          <button
            type="button"
            onClick={onRunGenerate}
            disabled={isGenerating}
            className="inline-flex items-center justify-center gap-2 rounded-xl px-4 py-2 text-xs font-semibold text-white bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 shadow-lg shadow-indigo-600/25 disabled:opacity-50 transition cursor-pointer"
          >
            {isGenerating ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Wand2 className="w-3.5 h-3.5" />
            )}
            <span>Compare Steered Generation</span>
          </button>
        </div>

        {generationError && (
          <div className="rounded-lg border border-rose-500/35 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
            {generationError}
          </div>
        )}

        {/* Side-by-side Baseline vs Steered Output */}
        {generationResult && (
          <div className="space-y-2.5 pt-1">
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <span className="inline-flex items-center gap-1.5 font-semibold text-indigo-400">
                <Sparkles className="w-3.5 h-3.5" />
                Generation Diff
              </span>
              <div className="flex items-center gap-2 font-mono">
                <span className="px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300 border border-indigo-500/25">
                  Flip {formatPercent(generationResult.routing_diff.flip_rate, 1)}
                </span>
                <span className="px-2 py-0.5 rounded studio-card-elevated text-studio-secondary">
                  ΔH{" "}
                  {generationResult.routing_diff.entropy_delta >= 0 ? "+" : ""}
                  {generationResult.routing_diff.entropy_delta.toFixed(3)}
                </span>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-2.5">
              <div className="rounded-xl p-3 border studio-divider studio-card-elevated">
                <div className="text-[10px] font-semibold uppercase tracking-wider text-studio-muted mb-1.5">
                  Baseline Output
                </div>
                <pre
                  dir="auto"
                  className="text-xs font-mono whitespace-pre-wrap text-studio-secondary leading-relaxed"
                >
                  {generationResult.baseline_text}
                </pre>
              </div>

              <div
                className="rounded-xl p-3 border"
                style={{
                  borderColor: "rgba(99, 102, 241, 0.42)",
                  backgroundColor: "rgba(99, 102, 241, 0.08)",
                }}
              >
                <div className="text-[10px] font-semibold uppercase tracking-wider text-indigo-400 mb-1.5">
                  Steered Output
                </div>
                <pre
                  dir="auto"
                  className="text-xs font-mono whitespace-pre-wrap text-studio-primary leading-relaxed"
                >
                  {generationResult.steered_text}
                </pre>
              </div>
            </div>

            {/* Share delta pills */}
            <div className="flex flex-wrap gap-1.5">
              {(() => {
                const before = normalizeShareList(generationResult.baseline_share, experts);
                const after = normalizeShareList(generationResult.steered_share, experts);
                const indexed = experts.map((name, i) => ({
                  name,
                  i,
                  before: before[i],
                  after: after[i],
                  delta: after[i] - before[i],
                }));
                const shown = isManyExperts
                  ? [...indexed]
                      .sort(
                        (a, b) =>
                          Math.abs(b.delta) - Math.abs(a.delta) ||
                          Math.max(b.after, b.before) - Math.max(a.after, a.before)
                      )
                      .slice(0, 10)
                  : indexed;
                const omitted = indexed.length - shown.length;

                return (
                  <>
                    {shown.map(({ name, i, before: bVal, after: aVal, delta }) => (
                      <span
                        key={`${name}-${i}`}
                        className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[10px] font-mono border"
                        style={{
                          backgroundColor: expertRgba(i, 0.1),
                          borderColor: expertRgba(i, 0.3),
                        }}
                      >
                        <span className="text-studio-primary">{name}:</span>
                        <span className="text-studio-secondary">
                          {formatPercent(bVal, 0)}→{formatPercent(aVal, 0)}
                        </span>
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
                          {(delta * 100).toFixed(0)}%)
                        </span>
                      </span>
                    ))}
                    {omitted > 0 && (
                      <span className="inline-flex items-center rounded-md px-2 py-0.5 text-[10px] font-mono studio-card-elevated text-studio-muted">
                        +{omitted} other experts
                      </span>
                    )}
                  </>
                );
              })()}
            </div>
          </div>
        )}
      </div>
    </section>
  );
};
