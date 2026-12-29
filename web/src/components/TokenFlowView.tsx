import React, { useMemo, useState } from "react";
import {
  Activity,
  ChevronLeft,
  ChevronRight,
  GitBranch,
  Repeat,
  Sparkles,
  Target,
  Zap,
} from "lucide-react";
import { argmax, computeNormalizedEntropy } from "../math";
import { expertRgba, formatPercent, getExpertColor } from "../palette";
import type { ThemeMode, TraceResponse } from "../types";

export interface TokenFlowViewProps {
  trace: TraceResponse;
  theme: ThemeMode;
  selectedToken: number | null;
  onSelectToken: (token: number | null) => void;
  selectedLayer: number | null;
  onSelectLayer: (layer: number | null) => void;
}

interface TokenTrajectorySummary {
  tokenIdx: number;
  switches: number;
  meanDom: number;
  meanEntropy: number;
}

function formatChipToken(tok: string): string {
  if (tok === " ") return "␣";
  if (tok === "\n") return "↵";
  const clean = tok.replace(/\n/g, "↵");
  return clean.length > 14 ? `${clean.slice(0, 13)}…` : clean || "∅";
}

function formatLayerTick(name: string, idx: number): string {
  const cleaned = name
    .replace(/\s*·\s*mlp$/i, "")
    .replace(/^model\.layers\./i, "L")
    .replace(/^layers?\./i, "L")
    .replace(/^layer\s+/i, "L");
  return cleaned.length > 6 ? `L${idx}` : cleaned || `L${idx}`;
}

export const TokenFlowView: React.FC<TokenFlowViewProps> = ({
  trace,
  theme,
  selectedToken,
  onSelectToken,
  selectedLayer,
  onSelectLayer,
}) => {
  const [hoveredLayer, setHoveredLayer] = useState<number | null>(null);

  const L = trace.layers.length;
  const T = trace.tokens.length;
  const E = trace.experts.length;

  // Precompute per-token switch counts & pick most dynamic token as default fallback
  const { tokenSummaries, mostDynamicIdx } = useMemo(() => {
    const summaries: TokenTrajectorySummary[] = [];
    let bestIdx = 0;
    let bestSwitches = -1;
    let bestEntropy = -1;

    for (let t = 0; t < T; t++) {
      let switches = 0;
      let prevDom = -1;
      let entSum = 0;

      for (let l = 0; l < L; l++) {
        const probs = trace.layers[l]?.[t] ?? [];
        const dom = argmax(probs);
        if (prevDom !== -1 && dom !== prevDom) {
          switches++;
        }
        prevDom = dom;
        entSum += computeNormalizedEntropy(probs);
      }

      const meanEntropy = L > 0 ? entSum / L : 0;
      const meanDom = argmax(trace.mean_weights[t] ?? []);
      summaries.push({ tokenIdx: t, switches, meanDom, meanEntropy });

      if (switches > bestSwitches || (switches === bestSwitches && meanEntropy > bestEntropy)) {
        bestSwitches = switches;
        bestEntropy = meanEntropy;
        bestIdx = t;
      }
    }

    return { tokenSummaries: summaries, mostDynamicIdx: bestIdx };
  }, [trace.layers, trace.mean_weights, L, T]);

  const activeTokenIdx =
    selectedToken !== null && selectedToken >= 0 && selectedToken < T
      ? selectedToken
      : T > 0
        ? mostDynamicIdx
        : null;

  // Extract detailed layer-by-layer trajectory for the active token
  const trajectory = useMemo(() => {
    if (activeTokenIdx === null || L === 0 || E === 0) {
      return null;
    }

    const domPerLayer: number[] = [];
    const domWeightPerLayer: number[] = [];
    const entPerLayer: number[] = [];
    const cumulativeWeight = new Float64Array(E);
    const domVisitCount = new Uint32Array(E);

    let switches = 0;
    let peakConfidence = 0;
    let peakLayer = 0;
    let entSum = 0;

    for (let l = 0; l < L; l++) {
      const probs = trace.layers[l]?.[activeTokenIdx] ?? [];
      const dom = argmax(probs);
      const w = probs[dom] ?? 0;
      const ent = computeNormalizedEntropy(probs);

      domPerLayer.push(dom);
      domWeightPerLayer.push(w);
      entPerLayer.push(ent);
      entSum += ent;

      if (dom < E) {
        domVisitCount[dom] += 1;
      }
      if (l > 0 && dom !== domPerLayer[l - 1]) {
        switches++;
      }
      if (w > peakConfidence) {
        peakConfidence = w;
        peakLayer = l;
      }
      for (let e = 0; e < E; e++) {
        cumulativeWeight[e] += probs[e] ?? 0;
      }
    }

    // Auto-filter Y-axis to top 8 experts visited by this token (prioritizing dominant hits + total mass)
    const maxDisplayed = Math.min(8, E);
    const rankedExperts = Array.from({ length: E }, (_, e) => ({
      e,
      domHits: domVisitCount[e],
      mass: cumulativeWeight[e],
    }))
      .sort((a, b) => b.domHits - a.domHits || b.mass - a.mass || a.e - b.e)
      .slice(0, maxDisplayed)
      .map((item) => item.e);

    // Ensure primary expert is clear
    const primaryExpert = rankedExperts[0] ?? 0;
    const primaryShare = L > 0 ? domVisitCount[primaryExpert] / L : 0;

    const expertRowMap = new Map<number, number>();
    rankedExperts.forEach((eIdx, rowIdx) => expertRowMap.set(eIdx, rowIdx));

    return {
      domPerLayer,
      domWeightPerLayer,
      entPerLayer,
      displayedExperts: rankedExperts,
      expertRowMap,
      switches,
      primaryExpert,
      primaryShare,
      peakConfidence,
      peakLayer,
      meanEntropy: L > 0 ? entSum / L : 0,
    };
  }, [activeTokenIdx, trace.layers, L, E]);

  // SVG Layout geometry
  const svgGeo = useMemo(() => {
    const numRows = trajectory?.displayedExperts.length ?? 1;
    const leftPad = 128;
    const rightPad = 24;
    const topPad = 24;
    const bottomPad = 32;
    const rowStep = 36;
    const colStep = L <= 16 ? 48 : L <= 32 ? 32 : 24;

    const plotW = Math.max(240, Math.max(1, L - 1) * colStep);
    const width = leftPad + plotW + rightPad;
    const height = topPad + Math.max(1, numRows - 1) * rowStep + bottomPad + 20;

    return {
      leftPad,
      rightPad,
      topPad,
      bottomPad,
      rowStep,
      colStep,
      plotW,
      width,
      height,
      xForLayer: (l: number) =>
        L <= 1 ? leftPad + plotW / 2 : leftPad + (l / (L - 1)) * plotW,
      yForRow: (rowIdx: number) => topPad + 10 + rowIdx * rowStep,
    };
  }, [trajectory?.displayedExperts.length, L]);

  const inspectedLayer = hoveredLayer ?? selectedLayer;
  const inspectedLayerProbs = useMemo(() => {
    if (activeTokenIdx === null || inspectedLayer === null) return null;
    const probs = trace.layers[inspectedLayer]?.[activeTokenIdx];
    if (!probs) return null;
    return probs
      .map((weight, expertIdx) => ({ expertIdx, weight }))
      .sort((a, b) => b.weight - a.weight)
      .slice(0, 5);
  }, [activeTokenIdx, inspectedLayer, trace.layers]);

  if (T === 0 || L === 0 || activeTokenIdx === null || !trajectory) {
    return (
      <section className="studio-card rounded-2xl p-5">
        <p className="text-sm text-studio-muted">No token trajectory data available.</p>
      </section>
    );
  }

  const activeTokenText = trace.tokens[activeTokenIdx] ?? "";
  const primaryColor = getExpertColor(trajectory.primaryExpert);
  const isDark = theme === "dark";

  return (
    <section className="studio-card rounded-2xl p-5 space-y-4">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-semibold text-studio-primary inline-flex items-center gap-1.5">
              <GitBranch className="w-4 h-4 text-indigo-400" />
              Token Trajectory Across Depth
            </h3>
            <span className="font-mono text-xs px-2 py-0.5 rounded-md bg-indigo-500/15 text-indigo-400 border border-indigo-500/25 font-semibold">
              {activeTokenText === " " ? "␣ (space)" : JSON.stringify(activeTokenText)} · #{activeTokenIdx}
            </span>
            {selectedToken === null && (
              <span className="text-[11px] text-studio-muted">
                (auto-selected most dynamic)
              </span>
            )}
          </div>
          <p className="text-xs text-studio-secondary mt-0.5">
            Tracks dominant routing path and secondary top-k co-activations across all {L} layers
            {E > trajectory.displayedExperts.length
              ? ` · showing top ${trajectory.displayedExperts.length} of ${E} experts visited`
              : ""}
          </p>
        </div>

        {/* Navigation + Most Dynamic Button */}
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => onSelectToken(mostDynamicIdx)}
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium border transition ${
              activeTokenIdx === mostDynamicIdx
                ? "bg-indigo-500/15 border-indigo-500/35 text-indigo-400"
                : "studio-card-elevated text-studio-secondary hover:text-studio-primary"
            }`}
            title={`Jump to token #${mostDynamicIdx} with highest layer-switch activity`}
          >
            <Zap className="w-3.5 h-3.5 text-amber-400" />
            <span>Most dynamic token</span>
          </button>

          <button
            type="button"
            onClick={() => onSelectToken((activeTokenIdx - 1 + T) % T)}
            className="p-1.5 rounded-lg studio-card-elevated text-studio-secondary hover:text-studio-primary transition"
            aria-label="Previous token"
          >
            <ChevronLeft className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={() => onSelectToken((activeTokenIdx + 1) % T)}
            className="p-1.5 rounded-lg studio-card-elevated text-studio-secondary hover:text-studio-primary transition"
            aria-label="Next token"
          >
            <ChevronRight className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Compact Token Selector Strip */}
      <div className="flex items-center gap-1.5 overflow-x-auto pb-1.5">
        {tokenSummaries.map((item) => {
          const isSelected = item.tokenIdx === activeTokenIdx;
          const color = getExpertColor(item.meanDom);
          return (
            <button
              key={item.tokenIdx}
              type="button"
              onClick={() => onSelectToken(item.tokenIdx)}
              className={`shrink-0 inline-flex items-center gap-1.5 rounded-lg px-2 py-1 text-xs font-mono transition border cursor-pointer ${
                isSelected
                  ? "ring-2 ring-indigo-500/70 font-semibold"
                  : "hover:brightness-110 opacity-85 hover:opacity-100"
              }`}
              style={{
                backgroundColor: expertRgba(item.meanDom, isSelected ? 0.28 : isDark ? 0.12 : 0.1),
                borderColor: expertRgba(item.meanDom, isSelected ? 0.75 : 0.28),
                color: isDark ? "#f1f5f9" : "#0f172a",
              }}
              title={`Token #${item.tokenIdx}: ${JSON.stringify(trace.tokens[item.tokenIdx])} (${item.switches} switches)`}
            >
              <span
                className="w-1.5 h-1.5 rounded-full shrink-0"
                style={{ backgroundColor: color.hex }}
              />
              <span>{formatChipToken(trace.tokens[item.tokenIdx] ?? "")}</span>
              {item.switches > 0 && (
                <span className="text-[10px] opacity-65">{item.switches}⇄</span>
              )}
            </button>
          );
        })}
      </div>

      {/* Summary Badges */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-2.5">
        <div className="studio-card-elevated rounded-xl px-3.5 py-2.5">
          <div className="flex items-center gap-1.5 text-[11px] text-studio-secondary mb-1">
            <Repeat className="w-3.5 h-3.5 text-amber-400" />
            <span>Expert Switches</span>
          </div>
          <div className="flex items-baseline gap-1.5">
            <span className="text-lg font-semibold font-mono text-studio-primary">
              {trajectory.switches}
            </span>
            <span className="text-[11px] text-studio-muted font-mono">
              / {Math.max(0, L - 1)} transitions
            </span>
          </div>
        </div>

        <div className="studio-card-elevated rounded-xl px-3.5 py-2.5">
          <div className="flex items-center gap-1.5 text-[11px] text-studio-secondary mb-1">
            <Target className="w-3.5 h-3.5 text-indigo-400" />
            <span>Primary Expert</span>
          </div>
          <div className="flex items-center gap-1.5 min-w-0">
            <span
              className="w-2.5 h-2.5 rounded-sm shrink-0"
              style={{ backgroundColor: primaryColor.hex }}
            />
            <span className="text-sm font-semibold text-studio-primary truncate">
              {trace.experts[trajectory.primaryExpert] ?? `E${trajectory.primaryExpert}`}
            </span>
            <span className="text-[11px] font-mono text-studio-muted shrink-0">
              {formatPercent(trajectory.primaryShare, 0)}
            </span>
          </div>
        </div>

        <div className="studio-card-elevated rounded-xl px-3.5 py-2.5">
          <div className="flex items-center gap-1.5 text-[11px] text-studio-secondary mb-1">
            <Sparkles className="w-3.5 h-3.5 text-emerald-400" />
            <span>Peak Confidence</span>
          </div>
          <div className="flex items-baseline gap-1.5">
            <span className="text-lg font-semibold font-mono text-studio-primary">
              {formatPercent(trajectory.peakConfidence, 1)}
            </span>
            <span className="text-[11px] font-mono text-studio-muted">
              @ {formatLayerTick(trace.layer_names[trajectory.peakLayer] ?? "", trajectory.peakLayer)}
            </span>
          </div>
        </div>

        <div className="studio-card-elevated rounded-xl px-3.5 py-2.5">
          <div className="flex items-center gap-1.5 text-[11px] text-studio-secondary mb-1">
            <Activity className="w-3.5 h-3.5 text-cyan-400" />
            <span>Mean Token Entropy</span>
          </div>
          <div className="flex items-baseline gap-1.5">
            <span className="text-lg font-semibold font-mono text-studio-primary">
              {trajectory.meanEntropy.toFixed(3)}
            </span>
            <span className="text-[11px] text-studio-muted">/ 1.000</span>
          </div>
        </div>
      </div>

      {/* SVG Layer-by-Layer Trajectory Ribbon / Flow Graph */}
      <div
        className="w-full overflow-x-auto rounded-xl border studio-divider p-2"
        style={{
          backgroundColor: isDark ? "rgba(6, 10, 19, 0.65)" : "rgba(248, 250, 252, 0.9)",
        }}
      >
        <svg
          width={svgGeo.width}
          height={svgGeo.height}
          viewBox={`0 0 ${svgGeo.width} ${svgGeo.height}`}
          className="block select-none min-w-full"
          role="img"
          aria-label={`Expert routing trajectory across layers for token ${activeTokenText}`}
        >
          <defs>
            {trajectory.domPerLayer.slice(0, -1).map((fromDom, l) => {
              const toDom = trajectory.domPerLayer[l + 1];
              return (
                <linearGradient
                  key={`grad-${l}`}
                  id={`flow-seg-${activeTokenIdx}-${l}`}
                  x1="0%"
                  y1="0%"
                  x2="100%"
                  y2="0%"
                >
                  <stop offset="0%" stopColor={getExpertColor(fromDom).hex} />
                  <stop offset="100%" stopColor={getExpertColor(toDom).hex} />
                </linearGradient>
              );
            })}
          </defs>

          {/* Horizontal Expert Track Guides & Y-Axis Labels */}
          {trajectory.displayedExperts.map((eIdx, rowIdx) => {
            const y = svgGeo.yForRow(rowIdx);
            const color = getExpertColor(eIdx);
            const expName = trace.experts[eIdx] ?? `E${eIdx}`;
            return (
              <g key={`row-${eIdx}`}>
                <line
                  x1={svgGeo.leftPad}
                  y1={y}
                  x2={svgGeo.width - svgGeo.rightPad}
                  y2={y}
                  stroke={isDark ? "rgba(148, 163, 184, 0.12)" : "rgba(15, 23, 42, 0.08)"}
                  strokeDasharray="3 4"
                />
                <rect
                  x={10}
                  y={y - 5}
                  width={9}
                  height={9}
                  rx={2.5}
                  fill={color.hex}
                />
                <text
                  x={25}
                  y={y + 3.5}
                  fontSize={11}
                  fontFamily="JetBrains Mono, monospace"
                  fontWeight={eIdx === trajectory.primaryExpert ? 700 : 500}
                  fill={
                    eIdx === trajectory.primaryExpert
                      ? isDark
                        ? "#f1f5f9"
                        : "#0f172a"
                      : isDark
                        ? "#94a3b8"
                        : "#475569"
                  }
                >
                  {expName.length > 13 ? `${expName.slice(0, 12)}…` : expName}
                </text>
              </g>
            );
          })}

          {/* Clickable Vertical Layer Columns */}
          {Array.from({ length: L }, (_, l) => {
            const x = svgGeo.xForLayer(l);
            const colW = Math.max(18, L > 1 ? svgGeo.plotW / (L - 1) : 48);
            const isSelected = selectedLayer === l;
            const isHovered = hoveredLayer === l;
            const showTick = L <= 24 || l % 2 === 0 || l === L - 1 || isSelected || isHovered;

            return (
              <g
                key={`col-${l}`}
                className="cursor-pointer"
                onMouseEnter={() => setHoveredLayer(l)}
                onMouseLeave={() => setHoveredLayer(null)}
                onClick={() => onSelectLayer(selectedLayer === l ? null : l)}
              >
                <rect
                  x={x - colW / 2}
                  y={8}
                  width={colW}
                  height={svgGeo.height - 16}
                  rx={6}
                  fill={
                    isSelected
                      ? "rgba(99, 102, 241, 0.16)"
                      : isHovered
                        ? isDark
                          ? "rgba(148, 163, 184, 0.08)"
                          : "rgba(15, 23, 42, 0.05)"
                        : "transparent"
                  }
                />
                {(isSelected || isHovered) && (
                  <line
                    x1={x}
                    y1={14}
                    x2={x}
                    y2={svgGeo.height - svgGeo.bottomPad + 4}
                    stroke={isSelected ? "#818cf8" : "rgba(148, 163, 184, 0.35)"}
                    strokeWidth={isSelected ? 1.5 : 1}
                  />
                )}
                {showTick && (
                  <text
                    x={x}
                    y={svgGeo.height - 10}
                    textAnchor="middle"
                    fontSize={10}
                    fontFamily="JetBrains Mono, monospace"
                    fontWeight={isSelected || isHovered ? 700 : 500}
                    fill={
                      isSelected
                        ? "#818cf8"
                        : isHovered
                          ? isDark
                            ? "#e2e8f0"
                            : "#0f172a"
                          : "#64748b"
                    }
                  >
                    {formatLayerTick(trace.layer_names[l] ?? "", l)}
                  </text>
                )}
              </g>
            );
          })}

          {/* Smooth Cubic Bezier Connectors Between Consecutive Dominant Experts */}
          {trajectory.domPerLayer.slice(0, -1).map((fromDom, l) => {
            const toDom = trajectory.domPerLayer[l + 1];
            const fromRow = trajectory.expertRowMap.get(fromDom);
            const toRow = trajectory.expertRowMap.get(toDom);
            if (fromRow === undefined || toRow === undefined) return null;

            const x1 = svgGeo.xForLayer(l);
            const y1 = svgGeo.yForRow(fromRow);
            const x2 = svgGeo.xForLayer(l + 1);
            const y2 = svgGeo.yForRow(toRow);
            const cx = (x1 + x2) / 2;

            const avgWeight = (trajectory.domWeightPerLayer[l] + trajectory.domWeightPerLayer[l + 1]) / 2;
            const strokeW = 2 + avgWeight * 4.5;
            const opacity = 0.42 + avgWeight * 0.55;

            return (
              <path
                key={`curve-${l}`}
                d={`M ${x1} ${y1} C ${cx} ${y1}, ${cx} ${y2}, ${x2} ${y2}`}
                fill="none"
                stroke={`url(#flow-seg-${activeTokenIdx}-${l})`}
                strokeWidth={strokeW}
                strokeOpacity={opacity}
                strokeLinecap="round"
                className="pointer-events-none"
              />
            );
          })}

          {/* Secondary Top-K Dots & Primary Dominant Nodes */}
          {Array.from({ length: L }, (_, l) => {
            const x = svgGeo.xForLayer(l);
            const probs = trace.layers[l]?.[activeTokenIdx] ?? [];
            const dom = trajectory.domPerLayer[l];
            const isActiveCol = selectedLayer === l || hoveredLayer === l;

            return (
              <g key={`nodes-${l}`} className="pointer-events-none">
                {trajectory.displayedExperts.map((eIdx, rowIdx) => {
                  const weight = probs[eIdx] ?? 0;
                  const isDom = eIdx === dom;
                  if (!isDom && weight < 0.04) return null;

                  const y = svgGeo.yForRow(rowIdx);
                  const color = getExpertColor(eIdx);

                  if (isDom) {
                    const r = 4.2 + Math.min(1, weight) * 4.2;
                    return (
                      <g key={`dom-${l}-${eIdx}`}>
                        {isActiveCol && (
                          <circle
                            cx={x}
                            cy={y}
                            r={r + 4}
                            fill={color.hex}
                            opacity={0.25}
                          />
                        )}
                        <circle
                          cx={x}
                          cy={y}
                          r={r}
                          fill={color.hex}
                          stroke={isDark ? "#0f172a" : "#ffffff"}
                          strokeWidth={1.75}
                        />
                      </g>
                    );
                  }

                  // Secondary co-activated expert dot
                  const r = 2 + Math.min(1, weight) * 4;
                  return (
                    <circle
                      key={`sec-${l}-${eIdx}`}
                      cx={x}
                      cy={y}
                      r={r}
                      fill={color.hex}
                      opacity={0.28 + Math.min(1, weight) * 0.55}
                    />
                  );
                })}
              </g>
            );
          })}
        </svg>
      </div>

      {/* Inline Layer-Token Breakdown Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs studio-card-elevated rounded-xl px-3.5 py-2.5">
        {inspectedLayer !== null && inspectedLayerProbs ? (
          <>
            <div className="flex items-center gap-2 font-mono">
              <span className="font-semibold text-indigo-400">
                {trace.layer_names[inspectedLayer] ?? `layer ${inspectedLayer}`}
              </span>
              <span className="text-studio-muted">
                H={(trajectory.entPerLayer[inspectedLayer] ?? 0).toFixed(3)}
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2.5 font-mono">
              {inspectedLayerProbs.map(({ expertIdx, weight }, rank) => (
                <span key={expertIdx} className="inline-flex items-center gap-1">
                  <span
                    className="w-2 h-2 rounded-sm"
                    style={{ backgroundColor: getExpertColor(expertIdx).hex }}
                  />
                  <span
                    className={
                      rank === 0 ? "font-semibold text-studio-primary" : "text-studio-secondary"
                    }
                  >
                    {trace.experts[expertIdx] ?? `E${expertIdx}`}
                  </span>
                  <span className="text-studio-muted">{formatPercent(weight, 1)}</span>
                </span>
              ))}
            </div>
          </>
        ) : (
          <span className="text-studio-muted">
            Hover or click any layer column to lock the inspector and view top-k weights at that depth
          </span>
        )}
      </div>
    </section>
  );
};
