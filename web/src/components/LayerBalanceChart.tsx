import React, { useState } from "react";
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

  const { summary, experts, layer_names: layerNames, layer_load: layerLoad } = trace;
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

  const previewLayerIdx = hoveredLayer ?? selectedLayer;
  const previewLoad =
    previewLayerIdx !== null && layerLoad[previewLayerIdx]
      ? layerLoad[previewLayerIdx]
      : null;

  // SVG stacked bar geometry
  const rowHeight = 20;
  const rowGap = 5;
  const labelWidth = 108;
  const rightPad = 54;
  const svgWidth = 680;
  const barAreaWidth = svgWidth - labelWidth - rightPad;
  const svgHeight = Math.max(80, layerLoad.length * (rowHeight + rowGap) + 8);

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
            {experts.map((name, idx) => {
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
            })}
          </div>
          <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px]">
            {experts.map((name, idx) => (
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
            ))}
          </div>
        </div>
      </div>

      {/* Stacked Per-Layer Balance SVG Chart */}
      <section className="studio-card rounded-2xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h3 className="text-sm font-semibold text-studio-primary">
              Layer-by-Layer Expert Routing Balance
            </h3>
            <p className="text-xs text-studio-secondary">
              Click any layer row to lock the Token Ribbon scrubber to that layer
            </p>
          </div>
          {previewLoad && previewLayerIdx !== null && (
            <div className="flex flex-wrap items-center gap-2 text-xs font-mono studio-card-elevated px-3 py-1.5 rounded-lg">
              <span className="font-semibold text-indigo-400">
                {layerNames[previewLayerIdx] ?? `layer ${previewLayerIdx}`}
              </span>
              {experts.map((name, idx) => (
                <span key={`${name}-${idx}`} className="inline-flex items-center gap-1">
                  <span
                    className="w-2 h-2 rounded-sm"
                    style={{ backgroundColor: getExpertColor(idx).hex }}
                  />
                  <span className="text-studio-primary">
                    {formatPercent(previewLoad[idx] ?? 0, 1)}
                  </span>
                </span>
              ))}
            </div>
          )}
        </div>

        <div className="max-h-[380px] overflow-y-auto pr-1">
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

                  {/* Stacked segments */}
                  {row.map((val, eIdx) => {
                    const segW = Math.max(0, val * barAreaWidth);
                    const x = cursorX;
                    cursorX += segW;
                    if (segW < 0.5) return null;
                    return (
                      <rect
                        key={eIdx}
                        x={x}
                        y={y + 2}
                        width={segW}
                        height={rowHeight - 4}
                        rx={eIdx === 0 || eIdx === row.length - 1 ? 3 : 0}
                        fill={getExpertColor(eIdx).hex}
                        opacity={isSelected || isHovered || selectedLayer === null ? 0.92 : 0.55}
                      >
                        <title>{`${name} · ${experts[eIdx]}: ${formatPercent(val, 1)}`}</title>
                      </rect>
                    );
                  })}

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
              className="flex items-center justify-between w-full text-left group"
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
                {experts.length} × {experts.length} joint routing rate
              </span>
            </button>

            {showCoactivation && (
              <div className="mt-3 overflow-x-auto">
                <table className="w-full border-collapse text-xs font-mono">
                  <thead>
                    <tr>
                      <th className="p-2 text-left text-studio-muted font-normal">Expert</th>
                      {experts.map((name, idx) => (
                        <th key={`${name}-${idx}`} className="p-2 text-center font-medium text-studio-primary">
                          <span className="inline-flex items-center gap-1.5">
                            <span
                              className="w-2 h-2 rounded-sm"
                              style={{ backgroundColor: getExpertColor(idx).hex }}
                            />
                            {name}
                          </span>
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {summary.coactivation_matrix.map((row, rIdx) => (
                      <tr key={rIdx} className="border-t studio-divider">
                        <td className="p-2 font-medium text-studio-primary whitespace-nowrap">
                          <span className="inline-flex items-center gap-1.5">
                            <span
                              className="w-2 h-2 rounded-sm"
                              style={{ backgroundColor: getExpertColor(rIdx).hex }}
                            />
                            {experts[rIdx]}
                          </span>
                        </td>
                        {row.map((val, cIdx) => {
                          const intensity = Math.max(0.06, Math.min(0.88, val));
                          const isDiag = rIdx === cIdx;
                          return (
                            <td
                              key={cIdx}
                              className="p-2 text-center rounded-sm transition"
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
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
};
