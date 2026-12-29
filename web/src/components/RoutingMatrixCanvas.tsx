import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Flame, Grid3X3, Layers, X } from "lucide-react";
import { argmax, computeNormalizedEntropy } from "../math";
import { formatPercent, getExpertColor, getTopActiveExperts } from "../palette";
import type { ThemeMode, TraceResponse } from "../types";

export interface RoutingMatrixCanvasProps {
  trace: TraceResponse;
  theme: ThemeMode;
  selectedLayer: number | null;
  selectedToken: number | null;
  onSelectLayer: (layer: number | null) => void;
  onSelectToken: (token: number | null) => void;
  colorMode?: "dominant" | "entropy";
}

interface HoveredCell {
  layer: number;
  token: number;
  /** Viewport-relative coords inside card for tooltip placement */
  x: number;
  y: number;
}

const ENTROPY_STOPS: Array<[number, [number, number, number]]> = [
  [0.0, [24, 24, 68]],    // Deep indigo (focused / collapsed)
  [0.25, [79, 46, 178]],  // Electric violet
  [0.5, [186, 45, 118]],  // Magenta rose
  [0.75, [242, 114, 38]], // Warm flame orange
  [1.0, [252, 211, 77]],  // Bright amber (high entropy / uniform)
];

function entropyToRgb(normEntropy: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, normEntropy));
  for (let i = 0; i < ENTROPY_STOPS.length - 1; i++) {
    const [t0, c0] = ENTROPY_STOPS[i];
    const [t1, c1] = ENTROPY_STOPS[i + 1];
    if (t >= t0 && t <= t1) {
      const f = (t - t0) / Math.max(1e-6, t1 - t0);
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * f),
        Math.round(c0[1] + (c1[1] - c0[1]) * f),
        Math.round(c0[2] + (c1[2] - c0[2]) * f),
      ];
    }
  }
  return ENTROPY_STOPS[ENTROPY_STOPS.length - 1][1];
}

function formatShortLayerLabel(name: string, idx: number): string {
  const cleaned = name
    .replace(/\s*·\s*mlp$/i, "")
    .replace(/^model\.layers\./i, "L")
    .replace(/^layers?\./i, "L")
    .replace(/^layer\s+/i, "L");
  if (!cleaned) return `L${idx}`;
  return cleaned.length > 9 ? `${cleaned.slice(0, 8)}…` : cleaned;
}

function formatShortToken(tok: string): string {
  if (tok === " ") return "␣";
  if (tok === "\n") return "↵";
  const clean = tok.replace(/\n/g, "↵").replace(/^\s+/, "·");
  return clean.length > 4 ? clean.slice(0, 4) : clean || "∅";
}

export const RoutingMatrixCanvas: React.FC<RoutingMatrixCanvasProps> = ({
  trace,
  theme,
  selectedLayer,
  selectedToken,
  onSelectLayer,
  onSelectToken,
  colorMode: controlledMode,
}) => {
  const [mode, setMode] = useState<"dominant" | "entropy">(controlledMode ?? "dominant");
  const [hovered, setHovered] = useState<HoveredCell | null>(null);
  const [containerWidth, setContainerWidth] = useState<number>(720);

  const cardRef = useRef<HTMLDivElement | null>(null);
  const scrollWrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (controlledMode) {
      setMode(controlledMode);
    }
  }, [controlledMode]);

  // Track available width for responsive non-scrolling fit when T <= 48
  useEffect(() => {
    const el = scrollWrapRef.current;
    if (!el) return;

    const updateWidth = () => {
      const w = el.clientWidth;
      if (w > 0) setContainerWidth(w);
    };
    updateWidth();

    if (typeof ResizeObserver !== "undefined") {
      const observer = new ResizeObserver(updateWidth);
      observer.observe(el);
      return () => observer.disconnect();
    }
    window.addEventListener("resize", updateWidth);
    return () => window.removeEventListener("resize", updateWidth);
  }, []);

  const L = trace.layers.length;
  const T = trace.tokens.length;
  const E = trace.experts.length;

  // Precompute dense typed arrays for 60fps Canvas redraws (handles 64+ layers × 256+ tokens smoothly)
  const matrixData = useMemo(() => {
    const total = L * T;
    const domIndices = new Uint16Array(total);
    const domWeights = new Float32Array(total);
    const entropies = new Float32Array(total);

    for (let l = 0; l < L; l++) {
      const layerRows = trace.layers[l];
      const rowOffset = l * T;
      for (let t = 0; t < T; t++) {
        const probs = layerRows?.[t];
        const cellIdx = rowOffset + t;
        if (!probs || probs.length === 0) {
          domIndices[cellIdx] = 0;
          domWeights[cellIdx] = 0;
          entropies[cellIdx] = 0;
          continue;
        }
        const dom = argmax(probs);
        domIndices[cellIdx] = dom;
        domWeights[cellIdx] = probs[dom] ?? 0;
        entropies[cellIdx] = computeNormalizedEntropy(probs);
      }
    }

    return { domIndices, domWeights, entropies };
  }, [trace.layers, L, T]);

  // Geometry computed dynamically for crisp scaling from tiny 4×10 up to 64×256+
  const layout = useMemo(() => {
    const labelW = 68;
    const topPad = 28;
    const rightPad = 14;
    const bottomPad = 12;

    const availW = Math.max(240, containerWidth - labelW - rightPad);
    let cellW: number;
    if (T === 0) {
      cellW = 16;
    } else if (T <= 48) {
      cellW = Math.max(12, Math.min(34, Math.floor(availW / T)));
    } else if (T <= 128) {
      cellW = Math.max(10, Math.min(16, Math.floor(availW / Math.min(T, 64))));
    } else {
      cellW = 9;
    }

    const cellH = L <= 14 ? 18 : L <= 28 ? 13 : L <= 48 ? 10 : 8;
    const gapX = cellW >= 12 ? 1.5 : 1;
    const gapY = cellH >= 12 ? 1.5 : 1;

    const gridW = T * cellW;
    const gridH = L * cellH;
    const cssWidth = Math.max(containerWidth, labelW + gridW + rightPad);
    const cssHeight = Math.max(110, topPad + gridH + bottomPad);

    return {
      labelW,
      topPad,
      rightPad,
      bottomPad,
      cellW,
      cellH,
      gapX,
      gapY,
      gridW,
      gridH,
      cssWidth,
      cssHeight,
    };
  }, [containerWidth, L, T]);

  // HiDPI 60fps Canvas Render
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const { cssWidth, cssHeight, labelW, topPad, cellW, cellH, gapX, gapY, gridW, gridH } = layout;

    const targetW = Math.round(cssWidth * dpr);
    const targetH = Math.round(cssHeight * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssWidth, cssHeight);

    const isDark = theme === "dark";
    ctx.fillStyle = isDark ? "rgba(6, 10, 19, 0.72)" : "rgba(248, 250, 252, 0.92)";
    ctx.fillRect(0, 0, cssWidth, cssHeight);

    if (L === 0 || T === 0) {
      ctx.fillStyle = isDark ? "#64748b" : "#94a3b8";
      ctx.font = "12px Inter, sans-serif";
      ctx.fillText("No routing matrix data available.", 16, 48);
      return;
    }

    const { domIndices, domWeights, entropies } = matrixData;

    // 1. Draw matrix cells
    const drawW = Math.max(1, cellW - gapX);
    const drawH = Math.max(1, cellH - gapY);

    for (let l = 0; l < L; l++) {
      const y = topPad + l * cellH;
      const rowOffset = l * T;
      const rowDimmed =
        selectedLayer !== null && selectedLayer !== l && hovered?.layer !== l;

      for (let t = 0; t < T; t++) {
        const x = labelW + t * cellW;
        const cellIdx = rowOffset + t;

        if (mode === "dominant") {
          const dom = domIndices[cellIdx];
          const weight = domWeights[cellIdx];
          const [r, g, b] = getExpertColor(dom).rgb;
          // Confidence scales alpha so uncertain routing is visibly dimmer
          const baseAlpha = 0.16 + 0.84 * Math.min(1, Math.max(0, weight));
          const finalAlpha = rowDimmed ? baseAlpha * 0.45 : baseAlpha;
          ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${finalAlpha.toFixed(3)})`;
        } else {
          const ent = entropies[cellIdx];
          const [r, g, b] = entropyToRgb(ent);
          const finalAlpha = rowDimmed ? 0.45 : 0.94;
          ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${finalAlpha.toFixed(3)})`;
        }

        ctx.fillRect(x, y, drawW, drawH);
      }
    }

    // 2. Draw Layer Y-axis labels (auto-thin when L is very large so labels never overlap)
    const labelStep = cellH >= 12 ? 1 : cellH >= 9 ? 2 : 4;
    ctx.font = "500 10px JetBrains Mono, monospace";
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";

    for (let l = 0; l < L; l++) {
      const isActiveLayer = selectedLayer === l || hovered?.layer === l;
      if (!isActiveLayer && l % labelStep !== 0 && l !== L - 1) continue;

      const yCenter = topPad + l * cellH + drawH / 2;
      const name = trace.layer_names[l] ?? `L${l}`;
      ctx.fillStyle = isActiveLayer
        ? "#818cf8"
        : isDark
          ? "#94a3b8"
          : "#475569";
      ctx.fillText(formatShortLayerLabel(name, l), labelW - 8, yCenter);
    }

    // 3. Draw Token X-axis labels/ticks
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    const showTextLabels = cellW >= 20;
    const tickStep = showTextLabels ? 1 : cellW >= 12 ? 4 : 8;

    for (let t = 0; t < T; t++) {
      const isActiveToken = selectedToken === t || hovered?.token === t;
      if (!isActiveToken && t % tickStep !== 0 && t !== T - 1) continue;

      const xCenter = labelW + t * cellW + drawW / 2;
      ctx.fillStyle = isActiveToken
        ? "#818cf8"
        : isDark
          ? "#64748b"
          : "#64748b";
      ctx.font = isActiveToken
        ? "700 10px JetBrains Mono, monospace"
        : "500 9.5px JetBrains Mono, monospace";

      const label = showTextLabels ? formatShortToken(trace.tokens[t] ?? "") : `${t}`;
      ctx.fillText(label, xCenter, topPad - 8);
    }

    // 4. Hover Crosshair bands
    if (hovered) {
      const hx = labelW + hovered.token * cellW;
      const hy = topPad + hovered.layer * cellH;

      ctx.fillStyle = isDark ? "rgba(255, 255, 255, 0.08)" : "rgba(15, 23, 42, 0.08)";
      ctx.fillRect(labelW, hy, gridW, drawH);
      ctx.fillRect(hx, topPad, drawW, gridH);

      ctx.strokeStyle = isDark ? "rgba(255, 255, 255, 0.9)" : "rgba(15, 23, 42, 0.9)";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(hx - 0.5, hy - 0.5, drawW + 1, drawH + 1);
    }

    // 5. Crisp selection reticles for selectedLayer / selectedToken
    if (selectedLayer !== null && selectedLayer >= 0 && selectedLayer < L) {
      const sy = topPad + selectedLayer * cellH;
      ctx.strokeStyle = "#818cf8";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(labelW - 1, sy - 1, gridW + 2, drawH + 2);
    }

    if (selectedToken !== null && selectedToken >= 0 && selectedToken < T) {
      const sx = labelW + selectedToken * cellW;
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(sx - 1, topPad - 1, drawW + 2, gridH + 2);
    }

    if (
      selectedLayer !== null &&
      selectedToken !== null &&
      selectedLayer >= 0 &&
      selectedLayer < L &&
      selectedToken >= 0 &&
      selectedToken < T
    ) {
      const sx = labelW + selectedToken * cellW;
      const sy = topPad + selectedLayer * cellH;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.strokeRect(sx - 1.5, sy - 1.5, drawW + 3, drawH + 3);
      ctx.strokeStyle = "#6366f1";
      ctx.lineWidth = 1;
      ctx.strokeRect(sx - 2.5, sy - 2.5, drawW + 5, drawH + 5);
    }
  }, [layout, matrixData, mode, theme, hovered, selectedLayer, selectedToken, trace.layer_names, trace.tokens, L, T]);

  const hitTestCell = useCallback(
    (clientX: number, clientY: number) => {
      const canvas = canvasRef.current;
      if (!canvas || L === 0 || T === 0) return null;
      const rect = canvas.getBoundingClientRect();
      const x = clientX - rect.left;
      const y = clientY - rect.top;

      const { labelW, topPad, cellW, cellH, gridW, gridH } = layout;

      // Inside grid
      if (x >= labelW && x < labelW + gridW && y >= topPad && y < topPad + gridH) {
        const token = Math.min(T - 1, Math.max(0, Math.floor((x - labelW) / cellW)));
        const layer = Math.min(L - 1, Math.max(0, Math.floor((y - topPad) / cellH)));
        return { kind: "cell" as const, layer, token };
      }

      // Left layer gutter click
      if (x >= 0 && x < labelW && y >= topPad && y < topPad + gridH) {
        const layer = Math.min(L - 1, Math.max(0, Math.floor((y - topPad) / cellH)));
        return { kind: "layer" as const, layer };
      }

      // Top token header click
      if (x >= labelW && x < labelW + gridW && y >= 0 && y < topPad) {
        const token = Math.min(T - 1, Math.max(0, Math.floor((x - labelW) / cellW)));
        return { kind: "token" as const, token };
      }

      return null;
    },
    [layout, L, T]
  );

  const handleMouseMove = useCallback(
    (e: React.MouseEvent<HTMLCanvasElement>) => {
      const hit = hitTestCell(e.clientX, e.clientY);
      if (!hit || hit.kind !== "cell") {
        setHovered(null);
        return;
      }

      const cardRect = cardRef.current?.getBoundingClientRect();
      const relX = cardRect ? e.clientX - cardRect.left : e.clientX;
      const relY = cardRect ? e.clientY - cardRect.top : e.clientY;
      setHovered({ layer: hit.layer, token: hit.token, x: relX, y: relY });
    },
    [hitTestCell]
  );

  const handleClick = useCallback(
    (e: React.MouseEvent<HTMLCanvasElement>) => {
      const hit = hitTestCell(e.clientX, e.clientY);
      if (!hit) return;

      if (hit.kind === "layer") {
        onSelectLayer(selectedLayer === hit.layer ? null : hit.layer);
        return;
      }
      if (hit.kind === "token") {
        onSelectToken(selectedToken === hit.token ? null : hit.token);
        return;
      }

      if (selectedLayer === hit.layer && selectedToken === hit.token) {
        onSelectLayer(null);
        onSelectToken(null);
      } else {
        onSelectLayer(hit.layer);
        onSelectToken(hit.token);
      }
    },
    [hitTestCell, onSelectLayer, onSelectToken, selectedLayer, selectedToken]
  );

  // Top-4 experts for hovered cell tooltip
  const tooltipInfo = useMemo(() => {
    if (!hovered) return null;
    const probs = trace.layers[hovered.layer]?.[hovered.token] ?? [];
    const ranked = probs
      .map((weight, expertIdx) => ({ expertIdx, weight }))
      .sort((a, b) => b.weight - a.weight)
      .slice(0, 4);

    const cellEntropy = matrixData.entropies[hovered.layer * T + hovered.token] ?? 0;
    return {
      layerName: trace.layer_names[hovered.layer] ?? `layer ${hovered.layer}`,
      tokenText: trace.tokens[hovered.token] ?? "",
      tokenIdx: hovered.token,
      layerIdx: hovered.layer,
      entropy: cellEntropy,
      top4: ranked,
    };
  }, [hovered, trace.layers, trace.layer_names, trace.tokens, matrixData.entropies, T]);

  // Top active experts for compact legend
  const legendExpertIndices = useMemo(
    () => getTopActiveExperts(trace.summary.expert_share, trace.experts, 8),
    [trace.summary.expert_share, trace.experts]
  );

  // Keep floating tooltip inside card bounds
  const tooltipStyle = useMemo<React.CSSProperties>(() => {
    if (!hovered) return {};
    const cardW = cardRef.current?.clientWidth ?? 720;
    const cardH = cardRef.current?.clientHeight ?? 420;
    const tipW = 248;
    const tipH = 178;

    const placeLeft = hovered.x + tipW + 20 > cardW;
    const placeAbove = hovered.y + tipH + 20 > cardH;

    return {
      left: `${Math.max(12, placeLeft ? hovered.x - tipW - 14 : hovered.x + 14)}px`,
      top: `${Math.max(12, placeAbove ? hovered.y - tipH - 10 : hovered.y + 12)}px`,
    };
  }, [hovered]);

  return (
    <section ref={cardRef} className="studio-card relative rounded-2xl p-5">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3 mb-3.5">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-semibold text-studio-primary inline-flex items-center gap-1.5">
              <Grid3X3 className="w-4 h-4 text-indigo-400" />
              2D Layer × Token Routing Matrix
            </h3>
            <span className="inline-flex items-center gap-1 rounded-full bg-indigo-500/12 px-2 py-0.5 text-[11px] font-mono text-indigo-400 border border-indigo-500/20">
              {L}L × {T}T × {E}E
            </span>
          </div>
          <p className="text-xs text-studio-secondary mt-0.5">
            {mode === "dominant"
              ? "Color = dominant expert · opacity scaled by routing confidence · click any cell to inspect"
              : "Thermal scale = normalized Shannon entropy per (layer, token) cell · bright amber signals high ambiguity"}
          </p>
        </div>

        {/* Mode Toggle + Clear Selection */}
        <div className="flex flex-wrap items-center gap-2">
          {(selectedLayer !== null || selectedToken !== null) && (
            <button
              type="button"
              onClick={() => {
                onSelectLayer(null);
                onSelectToken(null);
              }}
              className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium studio-card-elevated text-studio-secondary hover:text-studio-primary transition"
              title="Clear layer and token selection"
            >
              <X className="w-3.5 h-3.5" />
              <span>
                {selectedLayer !== null ? `L${selectedLayer}` : ""}
                {selectedLayer !== null && selectedToken !== null ? " · " : ""}
                {selectedToken !== null ? `#${selectedToken}` : ""}
              </span>
            </button>
          )}

          <div
            className="inline-flex rounded-lg p-0.5 studio-card-elevated"
            role="group"
            aria-label="Matrix color mode"
          >
            <button
              type="button"
              onClick={() => setMode("dominant")}
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition ${
                mode === "dominant"
                  ? "bg-indigo-600 text-white shadow-sm"
                  : "text-studio-secondary hover:text-studio-primary"
              }`}
            >
              <Layers className="w-3.5 h-3.5" />
              <span>Dominant Expert</span>
            </button>
            <button
              type="button"
              onClick={() => setMode("entropy")}
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition ${
                mode === "entropy"
                  ? "bg-indigo-600 text-white shadow-sm"
                  : "text-studio-secondary hover:text-studio-primary"
              }`}
            >
              <Flame className="w-3.5 h-3.5" />
              <span>Routing Entropy</span>
            </button>
          </div>
        </div>
      </div>

      {/* Legend Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3 text-[11px]">
        {mode === "dominant" ? (
          <div className="flex flex-wrap items-center gap-2">
            {legendExpertIndices.map((eIdx) => (
              <span
                key={eIdx}
                className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md studio-card-elevated"
              >
                <span
                  className="w-2.5 h-2.5 rounded-[3px] shrink-0"
                  style={{ backgroundColor: getExpertColor(eIdx).hex }}
                />
                <span className="text-studio-primary font-medium truncate max-w-[110px]">
                  {trace.experts[eIdx]}
                </span>
                <span className="font-mono text-studio-muted">
                  {formatPercent(trace.summary.expert_share[trace.experts[eIdx]] ?? 0, 0)}
                </span>
              </span>
            ))}
            {E > legendExpertIndices.length && (
              <span className="text-studio-muted font-mono">
                +{E - legendExpertIndices.length} more experts
              </span>
            )}
          </div>
        ) : (
          <div className="flex items-center gap-2.5">
            <span className="font-mono text-studio-secondary">0.00 (Focused)</span>
            <div
              className="h-2.5 w-40 rounded-full border border-white/10"
              style={{
                background:
                  "linear-gradient(90deg, #181844 0%, #4f2eb2 25%, #ba2d76 50%, #f27226 75%, #fcd34d 100%)",
              }}
            />
            <span className="font-mono text-studio-secondary">1.00 (Ambiguous)</span>
          </div>
        )}

        {T > 48 && (
          <span className="text-[11px] font-mono text-studio-muted">
            Scroll horizontally to pan all {T} tokens →
          </span>
        )}
      </div>

      {/* HiDPI Canvas Container (horizontal scroll when T > 48) */}
      <div
        ref={scrollWrapRef}
        className="w-full overflow-x-auto overflow-y-auto max-h-[540px] rounded-xl border studio-divider"
      >
        <canvas
          ref={canvasRef}
          style={{
            width: `${layout.cssWidth}px`,
            height: `${layout.cssHeight}px`,
            display: "block",
            cursor: hovered ? "crosshair" : "pointer",
          }}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHovered(null)}
          onClick={handleClick}
          aria-label="Layer by token routing heatmap matrix"
        />
      </div>

      {/* Floating Hover Tooltip */}
      {hovered && tooltipInfo && (
        <div
          className="pointer-events-none absolute z-40 w-[248px] rounded-xl p-3 shadow-2xl border backdrop-blur-xl"
          style={{
            ...tooltipStyle,
            backgroundColor:
              theme === "dark" ? "rgba(11, 17, 32, 0.96)" : "rgba(255, 255, 255, 0.98)",
            borderColor:
              theme === "dark" ? "rgba(148, 163, 184, 0.28)" : "rgba(15, 23, 42, 0.16)",
          }}
        >
          <div className="flex items-center justify-between gap-2 pb-2 mb-2 border-b studio-divider">
            <div className="min-w-0">
              <div className="flex items-center gap-1.5">
                <span className="font-mono text-xs font-semibold px-1.5 py-0.5 rounded bg-slate-500/15 text-studio-primary truncate max-w-[130px]">
                  {tooltipInfo.tokenText === " "
                    ? "␣ (space)"
                    : JSON.stringify(tooltipInfo.tokenText)}
                </span>
                <span className="font-mono text-[10px] text-studio-muted">
                  #{tooltipInfo.tokenIdx}
                </span>
              </div>
              <div className="font-mono text-[11px] text-indigo-400 mt-0.5 truncate">
                {tooltipInfo.layerName}
              </div>
            </div>
            <div className="text-right shrink-0">
              <div className="text-[10px] uppercase tracking-wider text-studio-muted">
                Entropy
              </div>
              <div className="font-mono text-xs font-semibold text-studio-primary">
                {tooltipInfo.entropy.toFixed(3)}
              </div>
            </div>
          </div>

          <div className="space-y-1.5">
            {tooltipInfo.top4.map(({ expertIdx, weight }, rank) => {
              const color = getExpertColor(expertIdx);
              return (
                <div key={expertIdx}>
                  <div className="flex items-center justify-between text-[11px] mb-0.5">
                    <span className="inline-flex items-center gap-1.5 min-w-0">
                      <span
                        className="w-2 h-2 rounded-[2px] shrink-0"
                        style={{ backgroundColor: color.hex }}
                      />
                      <span
                        className={`truncate max-w-[140px] ${
                          rank === 0
                            ? "font-semibold text-studio-primary"
                            : "text-studio-secondary"
                        }`}
                      >
                        {trace.experts[expertIdx] ?? `E${expertIdx}`}
                      </span>
                    </span>
                    <span
                      className={`font-mono ${
                        rank === 0
                          ? "font-semibold text-studio-primary"
                          : "text-studio-muted"
                      }`}
                    >
                      {formatPercent(weight, 1)}
                    </span>
                  </div>
                  <div className="h-1.5 rounded-full bg-slate-500/15 overflow-hidden">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${Math.max(2, weight * 100)}%`,
                        backgroundColor: color.hex,
                        opacity: rank === 0 ? 1 : 0.72,
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
};
