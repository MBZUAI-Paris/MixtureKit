import React, { useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Grid3X3,
  Scale,
} from "lucide-react";
import { expertRgba, formatPercent, getExpertColor } from "../palette";
import type { ThemeMode, TraceResponse } from "../types";

type TopKChoice = 8 | 10 | 12 | 16 | "all";
const TOP_K_OPTIONS: { value: TopKChoice; label: string }[] = [
  { value: 8, label: "Top 8" },
  { value: 10, label: "Top 10" },
  { value: 12, label: "Top 12" },
  { value: 16, label: "Top 16" },
  { value: "all", label: "All" },
];
const MATRIX_TOP_K_OPTIONS = [8, 12, 16] as const;

interface LayerBalanceChartProps {
  trace: TraceResponse;
  theme: ThemeMode;
  selectedLayer: number | null;
  onSelectLayer: (layer: number | null) => void;
}

export const LayerBalanceChart: React.FC<LayerBalanceChartProps> = ({
  trace,
  theme,
  selectedLayer,
  onSelectLayer,
}) => {
  const [hoveredLayer, setHoveredLayer] = useState<number | null>(null);
  const [showCoactivation, setShowCoactivation] = useState(false);
  const [topK, setTopK] = useState<TopKChoice>(10);
  const [matrixTopK, setMatrixTopK] = useState<number>(12);

  const { summary, experts, layer_names: layerNames, layer_load: layerLoad } = trace;
  const isManyExperts = experts.length > 12;
  const deadCount = summary.dead_experts.length;
  const entropyPct = Math.round(summary.mean_entropy * 100);
  const entropyStatus =
    summary.mean_entropy >= 0.72
      ? { label: "Healthy", cls: "text-emerald-400 bg-emerald-500/15 border-emerald-500/25" }
      : summary.mean_entropy >= 0.45
        ? { label: "Specialized", cls: "text-indigo-400 bg-indigo-500/15 border-indigo-500/25" }
        : { label: "Skewed", cls: "text-amber-400 bg-amber-500/15 border-amber-500/25" };

  const cvStatus =
    summary.load_imbalance_cv <= 0.25
      ? { label: "Balanced", cls: "text-emerald-400 bg-emerald-500/15 border-emerald-500/25" }
      : summary.load_imbalance_cv <= 0.55
        ? { label: "Moderate", cls: "text-amber-400 bg-amber-500/15 border-amber-500/25" }
        : { label: "Imbalanced", cls: "text-rose-400 bg-rose-500/15 border-rose-500/25" };

  // Compute mean load per expert across layers for scalable Top-K ranking
  const { meanExpertLoad, rankedIndices } = useMemo(() => {
    const E = experts.length;
    const L = layerLoad.length;
    const avg = new Array<number>(E).fill(0);
    if (L > 0) {
      for (let l = 0; l < L; l++) {
        const row = layerLoad[l];
        if (!row) continue;
        for (let e = 0; e < E; e++) {
          avg[e] += (row[e] ?? 0) / L;
        }
      }
    } else {
      for (let e = 0; e < E; e++) {
        avg[e] = summary.expert_load?.[experts[e]] ?? summary.expert_share[experts[e]] ?? 0;
      }
    }

    const indices = Array.from({ length: E }, (_, i) => i).sort((a, b) => {
      const loadDiff = avg[b] - avg[a];
      if (Math.abs(loadDiff) > 1e-9) return loadDiff;
      const shareDiff =
        (summary.expert_share[experts[b]] ?? 0) - (summary.expert_share[experts[a]] ?? 0);
      if (Math.abs(shareDiff) > 1e-9) return shareDiff;
      return a - b;
    });

    return { meanExpertLoad: avg, rankedIndices: indices };
  }, [experts, layerLoad, summary.expert_load, summary.expert_share]);

  // Displayed Top-K indices & aggregated "Other" indices for the stacked SVG chart
  const { displayedChartIndices, otherChartIndices } = useMemo(() => {
    if (!isManyExperts || topK === "all" || topK >= experts.length) {
      return {
        displayedChartIndices: Array.from({ length: experts.length }, (_, i) => i),
        otherChartIndices: [] as number[],
      };
    }
    return {
      displayedChartIndices: rankedIndices.slice(0, topK),
      otherChartIndices: rankedIndices.slice(topK),
    };
  }, [isManyExperts, topK, experts.length, rankedIndices]);

  // Top-K indices for the Co-Activation submatrix ranked by diagonal activation rate
  const coactIndices = useMemo(() => {
    const matrix = summary.coactivation_matrix;
    if (!matrix || matrix.length === 0) return [];
    if (!isManyExperts) {
      return Array.from({ length: experts.length }, (_, i) => i);
    }
    const k = Math.min(matrixTopK, experts.length);
    return Array.from({ length: experts.length }, (_, i) => i)
      .sort((a, b) => {
        const rateA = matrix[a]?.[a] ?? 0;
        const rateB = matrix[b]?.[b] ?? 0;
        if (Math.abs(rateB - rateA) > 1e-9) return rateB - rateA;
        const loadDiff = (meanExpertLoad[b] ?? 0) - (meanExpertLoad[a] ?? 0);
        if (Math.abs(loadDiff) > 1e-9) return loadDiff;
        return a - b;
      })
      .slice(0, k);
  }, [summary.coactivation_matrix, isManyExperts, experts.length, matrixTopK, meanExpertLoad]);

  const previewLayerIdx = hoveredLayer ?? selectedLayer;
  const previewLoad =
    previewLayerIdx !== null && layerLoad[previewLayerIdx]
      ? layerLoad[previewLayerIdx]
      : null;

  // For >12 experts, summarize hovered/selected layer as Top-6 active experts + "Other" sum
  const previewLayerBreakdown = useMemo(() => {
    if (!previewLoad) return null;
    if (!isManyExperts) {
      return {
        items: experts.map((name, idx) => ({ idx, name, val: previewLoad[idx] ?? 0 })),
        otherSum: 0,
        otherCount: 0,
      };
    }
    const sorted = experts
      .map((name, idx) => ({ idx, name, val: previewLoad[idx] ?? 0 }))
      .sort((a, b) => b.val - a.val || a.idx - b.idx);
    const top6 = sorted.slice(0, 6);
    const rest = sorted.slice(6);
    const otherSum = rest.reduce((acc, item) => acc + item.val, 0);
    return { items: top6, otherSum, otherCount: rest.length };
  }, [previewLoad, isManyExperts, experts]);

  const otherSegmentFill = theme === "dark" ? "#475569" : "#94a3b8";

  // SVG stacked bar geometry
  const rowHeight = 20;
  const rowGap = 5;
  const labelWidth = 108;
  const rightPad = 54;
  const svgWidth = 680;
  const barAreaWidth = svgWidth - labelWidth - rightPad;
  const svgHeight = Math.max(80, layerLoad.length * (rowHeight + rowGap) + 8);
  const needsVerticalScroll = layerLoad.length > 16;

  return (
    <div className="space-y-4">
      {/* Health KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
        {/* Mean Entropy */}
        <div className="studio-card rounded-xl p-4">
          <div className="flex items-center justify-between text-xs text-studio-secondary mb-2">
            <span className="inline-flex items-center gap-1.5 font-medium">
              <Activity className="w-3.5 h-3.5 text-indigo-400" />
              Mean Entropy
            </span>
            <span className={`px-2 py-0.5 rounded-full text-[10px] font-medium border ${entropyStatus.cls}`}>
              {entropyStatus.label}
            </span>
          </div>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-semibold font-mono text-studio-primary">
              {summary.mean_entropy.toFixed(3)}
            </span>
            <span className="text-xs text-studio-muted">/ 1.000</span>
          </div>
          <div className="h-1.5 rounded-full bg-slate-500/15 mt-2.5 overflow-hidden">
            <div
              className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-emerald-400 transition-all duration-300"
              style={{ width: `${Math.max(2, entropyPct)}%` }}
            />
          </div>
        </div>

        {/* Load Imbalance CV */}
        <div className="studio-card rounded-xl p-4">
          <div className="flex items-center justify-between text-xs text-studio-secondary mb-2">
            <span className="inline-flex items-center gap-1.5 font-medium">
              <Scale className="w-3.5 h-3.5 text-cyan-400" />
              Load Imbalance CV
            </span>
            <span className={`px-2 py-0.5 rounded-full text-[10px] font-medium border ${cvStatus.cls}`}>
              {cvStatus.label}
            </span>
          </div>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-semibold font-mono text-studio-primary">
              {summary.load_imbalance_cv.toFixed(3)}
            </span>
            <span className="text-xs text-studio-muted">lower is better</span>
          </div>
          <div className="text-[11px] text-studio-muted mt-2">
            Std / mean across {experts.length} experts
          </div>
        </div>

        {/* Dead Experts */}
        <div className="studio-card rounded-xl p-4">
          <div className="flex items-center justify-between text-xs text-studio-secondary mb-2">
            <span className="inline-flex items-center gap-1.5 font-medium">
              {deadCount > 0 ? (
                <AlertTriangle className="w-3.5 h-3.5 text-rose-400" />
              ) : (
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
              )}
              Dead Experts
            </span>
            <span
              className={`px-2 py-0.5 rounded-full text-[10px] font-medium border ${
                deadCount > 0
                  ? "text-rose-400 bg-rose-500/15 border-rose-500/25"
                  : "text-emerald-400 bg-emerald-500/15 border-emerald-500/25"
              }`}
            >
              {deadCount > 0 ? "Collapse Alert" : "All Active"}
            </span>
          </div>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-semibold font-mono text-studio-primary">
              {deadCount}
            </span>
            <span className="text-xs text-studio-muted">of {experts.length} (&lt;1% load)</span>
          </div>
          <div className="text-[11px] text-studio-muted mt-2 truncate">
            {deadCount > 0 ? summary.dead_experts.join(", ") : "Zero collapsed experts"}
          </div>
        </div>

        {/* Expert Shares */}
        <div className="studio-card rounded-xl p-4">
          <div className="flex items-center justify-between text-xs text-studio-secondary mb-2">
            <span className="inline-flex items-center gap-1.5 font-medium">
              <BarChart3 className="w-3.5 h-3.5 text-amber-400" />
              Expert Shares
            </span>
            <span className="text-[11px] font-mono text-studio-muted">
              {layerNames.length} layers
            </span>
          </div>
          {/* Compact stacked distribution bar */}
          <div className="flex h-3 rounded-full overflow-hidden bg-slate-500/15 mb-2.5">
            {isManyExperts ? (
              <>
                {rankedIndices.slice(0, 6).map((idx) => {
                  const share = meanExpertLoad[idx] ?? 0;
                  return (
                    <div
                      key={`${experts[idx]}-${idx}`}
                      style={{
                        width: `${share * 100}%`,
                        backgroundColor: getExpertColor(idx).hex,
                      }}
                      title={`${experts[idx]}: ${formatPercent(share, 1)}`}
                    />
                  );
                })}
                {rankedIndices.length > 6 && (() => {
                  const otherShare = rankedIndices
                    .slice(6)
                    .reduce((acc, idx) => acc + (meanExpertLoad[idx] ?? 0), 0);
                  return (
                    <div
                      style={{
                        width: `${otherShare * 100}%`,
                        backgroundColor: otherSegmentFill,
                      }}
                      title={`Other (${rankedIndices.length - 6} experts): ${formatPercent(otherShare, 1)}`}
                    />
                  );
                })()}
              </>
            ) : (
              experts.map((name, idx) => {
                const share = summary.expert_share[name] ?? 0;
                return (
                  <div
                    key={`${name}-${idx}`}
                    style={{
                      width: `${share * 100}%`,
                      backgroundColor: getExpertColor(idx).hex,
                    }}
                    title={`${name}: ${formatPercent(share, 1)}`}
                  />
                );
              })
            )}
          </div>
          <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px]">
            {isManyExperts ? (
              <>
                {rankedIndices.slice(0, 5).map((idx) => (
                  <span key={`${experts[idx]}-${idx}`} className="inline-flex items-center gap-1">
                    <span
                      className="w-2 h-2 rounded-full"
                      style={{ backgroundColor: getExpertColor(idx).hex }}
                    />
                    <span className="text-studio-secondary truncate max-w-[75px]">
                      {experts[idx]}
                    </span>
                    <span className="font-mono text-studio-primary font-medium">
                      {formatPercent(meanExpertLoad[idx] ?? 0, 1)}
                    </span>
                  </span>
                ))}
                <span className="inline-flex items-center gap-1 text-studio-muted">
                  <span
                    className="w-2 h-2 rounded-full"
                    style={{ backgroundColor: otherSegmentFill }}
                  />
                  <span>+{experts.length - 5} more</span>
                </span>
              </>
            ) : (
              experts.map((name, idx) => (
                <span key={`${name}-${idx}`} className="inline-flex items-center gap-1">
                  <span
                    className="w-2 h-2 rounded-full"
                    style={{ backgroundColor: getExpertColor(idx).hex }}
                  />
                  <span className="text-studio-secondary truncate max-w-[85px]">{name}</span>
                  <span className="font-mono text-studio-primary font-medium">
                    {formatPercent(summary.expert_share[name] ?? 0, 0)}
                  </span>
                </span>
              ))
            )}
          </div>
        </div>
      </div>

      {/* Stacked Per-Layer Balance SVG Chart */}
      <section className="studio-card rounded-2xl p-5">
        <div className="flex flex-wrap items-start justify-between gap-2 mb-3">
          <div>
            <h3 className="text-sm font-semibold text-studio-primary">
              Layer-by-Layer Expert Routing Balance
            </h3>
            <p className="text-xs text-studio-secondary">
              Click any layer row to lock the Token Ribbon scrubber to that layer
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {isManyExperts && (
              <div className="inline-flex items-center gap-1.5 text-[11px]">
                <span className="text-studio-muted font-medium">Top-K Experts:</span>
                <div className="inline-flex items-center gap-0.5 p-0.5 rounded-lg studio-card-elevated">
                  {TOP_K_OPTIONS.map((opt) => {
                    const active = topK === opt.value;
                    return (
                      <button
                        key={String(opt.value)}
                        type="button"
                        onClick={() => setTopK(opt.value)}
                        className={`px-2 py-0.5 rounded-md font-medium transition cursor-pointer ${
                          active
                            ? "bg-indigo-500/20 text-indigo-300 border border-indigo-500/35"
                            : "text-studio-secondary hover:text-studio-primary border border-transparent"
                        }`}
                      >
                        {opt.label}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {previewLayerBreakdown && previewLayerIdx !== null && (
              <div className="flex flex-wrap items-center gap-2 text-xs font-mono studio-card-elevated px-3 py-1.5 rounded-lg">
                <span className="font-semibold text-indigo-400">
                  {layerNames[previewLayerIdx] ?? `layer ${previewLayerIdx}`}
                </span>
                {previewLayerBreakdown.items.map(({ name, idx, val }) => (
                  <span
                    key={`${name}-${idx}`}
                    className="inline-flex items-center gap-1"
                    title={`${name}: ${formatPercent(val, 1)}`}
                  >
                    <span
                      className="w-2 h-2 rounded-sm shrink-0"
                      style={{ backgroundColor: getExpertColor(idx).hex }}
                    />
                    {isManyExperts && (
                      <span className="text-studio-muted text-[10px]">#{idx}</span>
                    )}
                    <span className="text-studio-primary">{formatPercent(val, 1)}</span>
                  </span>
                ))}
                {previewLayerBreakdown.otherCount > 0 && (
                  <span
                    className="inline-flex items-center gap-1"
                    title={`Other (${previewLayerBreakdown.otherCount} experts): ${formatPercent(previewLayerBreakdown.otherSum, 1)}`}
                  >
                    <span
                      className="w-2 h-2 rounded-sm shrink-0"
                      style={{ backgroundColor: otherSegmentFill }}
                    />
                    <span className="text-studio-muted text-[10px]">Other</span>
                    <span className="text-studio-secondary">
                      {formatPercent(previewLayerBreakdown.otherSum, 1)}
                    </span>
                  </span>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Compact Top-K legend when aggregating >12 experts */}
        {isManyExperts && otherChartIndices.length > 0 && (
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] mb-3 px-2.5 py-1.5 rounded-lg studio-card-elevated">
            {displayedChartIndices.map((idx) => (
              <span key={idx} className="inline-flex items-center gap-1">
                <span
                  className="w-2 h-2 rounded-sm shrink-0"
                  style={{ backgroundColor: getExpertColor(idx).hex }}
                />
                <span className="text-studio-secondary">{experts[idx]}</span>
                <span className="font-mono text-[10px] text-studio-muted">
                  {formatPercent(meanExpertLoad[idx] ?? 0, 1)}
                </span>
              </span>
            ))}
            <span className="inline-flex items-center gap-1 text-studio-muted">
              <span
                className="w-2 h-2 rounded-sm shrink-0"
                style={{ backgroundColor: otherSegmentFill }}
              />
              <span>Other ({otherChartIndices.length} experts)</span>
            </span>
          </div>
        )}

        <div className={needsVerticalScroll ? "max-h-[420px] overflow-y-auto pr-1" : "pr-1"}>
          <svg
            viewBox={`0 0 ${svgWidth} ${svgHeight}`}
            className="w-full h-auto block select-none"
            role="img"
            aria-label="Per-layer expert load stacked horizontal bar chart"
          >
            {layerLoad.map((row, lIdx) => {
              const y = lIdx * (rowHeight + rowGap) + 4;
              const name = layerNames[lIdx] ?? `layer ${lIdx}`;
              const shortLabel = name.replace(" · mlp", "").replace("layer ", "L");
              const isSelected = selectedLayer === lIdx;
              const isHovered = hoveredLayer === lIdx;
              const ent = summary.layer_entropy[name];

              const otherVal =
                otherChartIndices.length > 0
                  ? otherChartIndices.reduce((acc, eIdx) => acc + (row[eIdx] ?? 0), 0)
                  : 0;
              const hasOtherSeg = otherChartIndices.length > 0 && otherVal * barAreaWidth >= 0.5;

              let cursorX = labelWidth;
              return (
                <g
                  key={`${name}-${lIdx}`}
                  className="cursor-pointer"
                  onMouseEnter={() => setHoveredLayer(lIdx)}
                  onMouseLeave={() => setHoveredLayer(null)}
                  onClick={() => onSelectLayer(selectedLayer === lIdx ? null : lIdx)}
                >
                  {/* Row highlight backdrop */}
                  {(isSelected || isHovered) && (
                    <rect
                      x={0}
                      y={y - 2}
                      width={svgWidth}
                      height={rowHeight + 4}
                      rx={6}
                      fill={
                        isSelected
                          ? "rgba(99, 102, 241, 0.18)"
                          : theme === "dark"
                            ? "rgba(148, 163, 184, 0.08)"
                            : "rgba(15, 23, 42, 0.05)"
                      }
                    />
                  )}

                  {/* Layer label */}
                  <text
                    x={8}
                    y={y + rowHeight / 2 + 4}
                    fontSize={11}
                    fontFamily="JetBrains Mono, monospace"
                    fontWeight={isSelected ? 700 : 500}
                    fill={
                      isSelected
                        ? "#818cf8"
                        : theme === "dark"
                          ? "#94a3b8"
                          : "#475569"
                    }
                  >
                    {shortLabel.length > 14 ? `${shortLabel.slice(0, 14)}…` : shortLabel}
                  </text>

                  {/* Stacked bar track */}
                  <rect
                    x={labelWidth}
                    y={y + 2}
                    width={barAreaWidth}
                    height={rowHeight - 4}
                    rx={4}
                    fill={theme === "dark" ? "rgba(30, 41, 59, 0.7)" : "rgba(226, 232, 240, 0.8)"}
                  />

                  {/* Stacked Top-K segments */}
                  {displayedChartIndices.map((eIdx, segIdx) => {
                    const val = row[eIdx] ?? 0;
                    const segW = Math.max(0, val * barAreaWidth);
                    const x = cursorX;
                    cursorX += segW;
                    if (segW < 0.5) return null;
                    const isFirst = segIdx === 0;
                    const isLast = !hasOtherSeg && segIdx === displayedChartIndices.length - 1;
                    return (
                      <rect
                        key={eIdx}
                        x={x}
                        y={y + 2}
                        width={segW}
                        height={rowHeight - 4}
                        rx={isFirst || isLast ? 3 : 0}
                        fill={getExpertColor(eIdx).hex}
                        opacity={isSelected || isHovered || selectedLayer === null ? 0.92 : 0.55}
                      >
                        <title>{`${name} · ${experts[eIdx]}: ${formatPercent(val, 1)}`}</title>
                      </rect>
                    );
                  })}

                  {/* Aggregated "Other (N experts)" neutral slate segment */}
                  {hasOtherSeg && (
                    <rect
                      x={cursorX}
                      y={y + 2}
                      width={Math.max(0, Math.min(otherVal * barAreaWidth, labelWidth + barAreaWidth - cursorX))}
                      height={rowHeight - 4}
                      rx={3}
                      fill={otherSegmentFill}
                      opacity={isSelected || isHovered || selectedLayer === null ? 0.78 : 0.45}
                    >
                      <title>{`${name} · Other (${otherChartIndices.length} experts): ${formatPercent(otherVal, 1)}`}</title>
                    </rect>
                  )}

                  {/* Layer entropy readout */}
                  <text
                    x={svgWidth - 6}
                    y={y + rowHeight / 2 + 4}
                    textAnchor="end"
                    fontSize={10.5}
                    fontFamily="JetBrains Mono, monospace"
                    fill={theme === "dark" ? "#64748b" : "#64748b"}
                  >
                    {ent !== undefined ? ent.toFixed(2) : ""}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        {/* Collapsible Co-Activation Matrix */}
        {summary.coactivation_matrix && summary.coactivation_matrix.length > 0 && (
          <div className="mt-4 pt-3.5 border-t studio-divider">
            <button
              type="button"
              onClick={() => setShowCoactivation((v) => !v)}
              className="flex items-center justify-between w-full text-left group cursor-pointer"
            >
              <span className="inline-flex items-center gap-2 text-xs font-semibold text-studio-primary group-hover:text-indigo-400 transition">
                {showCoactivation ? (
                  <ChevronDown className="w-4 h-4" />
                ) : (
                  <ChevronRight className="w-4 h-4" />
                )}
                <Grid3X3 className="w-3.5 h-3.5 text-indigo-400" />
                Expert Co-Activation Matrix
              </span>
              <span className="text-[11px] text-studio-muted">
                {isManyExperts
                  ? `Top ${coactIndices.length} × ${coactIndices.length} of ${experts.length} experts`
                  : `${experts.length} × ${experts.length} joint routing rate`}
              </span>
            </button>

            {showCoactivation && (
              <div className="mt-3 space-y-2.5">
                {isManyExperts && (
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] px-2.5 py-1.5 rounded-lg studio-card-elevated">
                    <span className="text-studio-secondary">
                      Showing top <span className="font-mono font-semibold text-studio-primary">{coactIndices.length}</span> of{" "}
                      <span className="font-mono font-semibold text-studio-primary">{experts.length}</span> experts by activation rate
                    </span>
                    <div className="inline-flex items-center gap-1">
                      {MATRIX_TOP_K_OPTIONS.map((k) => (
                        <button
                          key={k}
                          type="button"
                          onClick={() => setMatrixTopK(k)}
                          className={`px-1.5 py-0.5 rounded font-mono text-[10px] transition cursor-pointer ${
                            matrixTopK === k
                              ? "bg-indigo-500/20 text-indigo-300 border border-indigo-500/35"
                              : "text-studio-muted hover:text-studio-primary border border-transparent"
                          }`}
                        >
                          {k}×{k}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                <div className="overflow-x-auto">
                  <table
                    className={`w-full border-collapse font-mono ${
                      isManyExperts ? "text-[11px]" : "text-xs"
                    }`}
                  >
                    <thead>
                      <tr>
                        <th className="p-2 text-left text-studio-muted font-normal">Expert</th>
                        {coactIndices.map((idx) => (
                          <th
                            key={`${experts[idx]}-${idx}`}
                            className={`${isManyExperts ? "p-1.5" : "p-2"} text-center font-medium text-studio-primary whitespace-nowrap`}
                          >
                            <span className="inline-flex items-center gap-1">
                              <span
                                className="w-2 h-2 rounded-sm shrink-0"
                                style={{ backgroundColor: getExpertColor(idx).hex }}
                              />
                              {experts[idx]}
                            </span>
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {coactIndices.map((rIdx) => {
                        const row = summary.coactivation_matrix[rIdx] ?? [];
                        return (
                          <tr key={rIdx} className="border-t studio-divider">
                            <td
                              className={`${isManyExperts ? "p-1.5" : "p-2"} font-medium text-studio-primary whitespace-nowrap`}
                            >
                              <span className="inline-flex items-center gap-1.5">
                                <span
                                  className="w-2 h-2 rounded-sm shrink-0"
                                  style={{ backgroundColor: getExpertColor(rIdx).hex }}
                                />
                                {experts[rIdx]}
                              </span>
                            </td>
                            {coactIndices.map((cIdx) => {
                              const val = row[cIdx] ?? 0;
                              const intensity = Math.max(0.06, Math.min(0.88, val));
                              const isDiag = rIdx === cIdx;
                              return (
                                <td
                                  key={cIdx}
                                  className={`${isManyExperts ? "p-1.5" : "p-2"} text-center rounded-sm transition`}
                                  style={{
                                    backgroundColor: isDiag
                                      ? expertRgba(rIdx, intensity * 0.72)
                                      : `rgba(99, 102, 241, ${(intensity * 0.65).toFixed(3)})`,
                                    color:
                                      intensity > 0.55
                                        ? "#ffffff"
                                        : theme === "dark"
                                          ? "#e2e8f0"
                                          : "#0f172a",
                                  }}
                                  title={`${experts[rIdx]} ∩ ${experts[cIdx]}: ${formatPercent(val, 1)}`}
                                >
                                  {formatPercent(val, 1)}
                                </td>
                              );
                            })}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
};
