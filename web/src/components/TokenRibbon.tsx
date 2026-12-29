import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Eye,
  Layers,
  Pause,
  Play,
  Sparkles,
  X,
} from "lucide-react";
import { argmax, computeNormalizedEntropy } from "../math";
import { expertRgba, formatPercent, getExpertColor } from "../palette";
import type { ThemeMode, TraceResponse } from "../types";

interface TokenRibbonProps {
  trace: TraceResponse;
  theme: ThemeMode;
  selectedLayer: number | null;
  onSelectLayer: (layer: number | null) => void;
  title?: string;
  subtitle?: string;
  actions?: React.ReactNode;
}

interface ActivePopover {
  index: number;
  x: number;
  y: number;
  pinned: boolean;
}

export const TokenRibbon: React.FC<TokenRibbonProps> = ({
  trace,
  theme,
  selectedLayer,
  onSelectLayer,
  title = "Token Routing Ribbon",
  subtitle,
  actions,
}) => {
  const [confidenceOpacity, setConfidenceOpacity] = useState(true);
  const [isPlaying, setIsPlaying] = useState(false);
  const [popover, setPopover] = useState<ActivePopover | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  const numLayers = trace.layer_names.length;
  const effectiveLayer =
    selectedLayer !== null && selectedLayer >= 0 && selectedLayer < numLayers
      ? selectedLayer
      : null;

  // Auto-play layer scrubbing animation (smooth ~5fps step through layers)
  useEffect(() => {
    if (!isPlaying || numLayers === 0) return;
    const id = window.setInterval(() => {
      onSelectLayer(effectiveLayer === null ? 0 : (effectiveLayer + 1) % numLayers);
    }, 240);
    return () => window.clearInterval(id);
  }, [isPlaying, effectiveLayer, numLayers, onSelectLayer]);

  // Stop playback if trace changes layer count to 0
  useEffect(() => {
    if (numLayers === 0 && isPlaying) {
      setIsPlaying(false);
    }
  }, [numLayers, isPlaying]);

  // 0ms client-side weight slice for active layer or all-layer mean
  const activeWeights: number[][] = useMemo(() => {
    if (effectiveLayer !== null && trace.layers[effectiveLayer]) {
      return trace.layers[effectiveLayer];
    }
    return trace.mean_weights;
  }, [trace, effectiveLayer]);

  // Live dominant expert per token and share for the active layer
  const { dominantIndices, activeShares, activeEntropy } = useMemo(() => {
    const E = trace.experts.length;
    const T = trace.tokens.length;
    const doms = new Array<number>(T);
    const counts = new Array<number>(E).fill(0);
    const meanDist = new Array<number>(E).fill(0);

    for (let t = 0; t < T; t++) {
      const row = activeWeights[t] ?? [];
      const dom = argmax(row);
      doms[t] = dom;
      if (dom < E) counts[dom]++;
      for (let e = 0; e < E; e++) {
        meanDist[e] += (row[e] ?? 0) / Math.max(1, T);
      }
    }

    const shares = counts.map((c) => (T > 0 ? c / T : 0));
    const ent =
      effectiveLayer !== null
        ? computeNormalizedEntropy(meanDist)
        : trace.summary.mean_entropy;
    return { dominantIndices: doms, activeShares: shares, activeEntropy: ent };
  }, [activeWeights, trace, effectiveLayer]);

  const computePopoverCoords = (target: HTMLElement) => {
    const container = containerRef.current;
    if (!container) return { x: 16, y: 16 };
    const cRect = container.getBoundingClientRect();
    const tRect = target.getBoundingClientRect();
    const rawX = tRect.left - cRect.left + tRect.width / 2;
    const clampedX = Math.max(145, Math.min(cRect.width - 145, rawX));
    const rawY = tRect.bottom - cRect.top + 10;
    return { x: clampedX, y: rawY };
  };

  const handleTokenHover = (idx: number, e: React.MouseEvent<HTMLButtonElement>) => {
    if (popover?.pinned) return;
    const { x, y } = computePopoverCoords(e.currentTarget);
    setPopover({ index: idx, x, y, pinned: false });
  };

  const handleTokenClick = (idx: number, e: React.MouseEvent<HTMLButtonElement>) => {
    const { x, y } = computePopoverCoords(e.currentTarget);
    setPopover((prev) =>
      prev && prev.pinned && prev.index === idx
        ? null
        : { index: idx, x, y, pinned: true }
    );
  };

  const handleContainerLeave = () => {
    setPopover((prev) => (prev?.pinned ? prev : null));
  };

  const inspectedToken = popover ? trace.tokens[popover.index] : null;
  const inspectedWeights = popover ? (activeWeights[popover.index] ?? []) : [];
  const inspectedDom = popover ? (dominantIndices[popover.index] ?? 0) : 0;
  const inspectedEntropy = popover ? computeNormalizedEntropy(inspectedWeights) : 0;

  const activeLayerLabel =
    effectiveLayer === null
      ? `All ${numLayers} Layers (Avg)`
      : (trace.layer_names[effectiveLayer] ?? `layer ${effectiveLayer}`);

  return (
    <section
      ref={containerRef}
      onMouseLeave={handleContainerLeave}
      className="studio-card relative rounded-2xl p-5"
    >
      {/* Header row */}
      <div className="flex flex-wrap items-start justify-between gap-3 mb-4">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-base font-semibold tracking-tight text-studio-primary">
              {title}
            </h2>
            <span className="inline-flex items-center gap-1 rounded-full bg-indigo-500/15 px-2.5 py-0.5 text-[11px] font-medium text-indigo-400 border border-indigo-500/25 uppercase tracking-wider">
              {trace.method}
            </span>
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-mono font-medium text-emerald-400 border border-emerald-500/20">
              {trace.tokens.length} tokens
            </span>
          </div>
          {subtitle && (
            <p className="text-xs text-studio-secondary mt-1">{subtitle}</p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Confidence Opacity toggle */}
          <button
            type="button"
            onClick={() => setConfidenceOpacity((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium border transition ${
              confidenceOpacity
                ? "bg-indigo-500/15 border-indigo-500/35 text-indigo-400"
                : "studio-card-elevated text-studio-secondary hover:text-studio-primary"
            }`}
            title="Scale token pill saturation by dominant expert confidence"
          >
            <Eye className="w-3.5 h-3.5" />
            <span>Confidence Opacity</span>
          </button>
          {actions}
        </div>
      </div>

      {/* Instant 0ms Layer Scrubber Control Bar */}
      <div className="studio-card-elevated rounded-xl px-3.5 py-3 mb-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setIsPlaying(false);
                onSelectLayer(null);
              }}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                effectiveLayer === null
                  ? "bg-indigo-600 text-white shadow-sm shadow-indigo-600/30"
                  : "text-studio-secondary hover:text-studio-primary bg-transparent border border-transparent hover:border-slate-500/25"
              }`}
            >
              <Layers className="w-3.5 h-3.5" />
              <span>All Layers (Avg)</span>
            </button>

            <button
              type="button"
              onClick={() => {
                if (numLayers === 0) return;
                if (effectiveLayer === null) onSelectLayer(0);
                setIsPlaying((p) => !p);
              }}
              disabled={numLayers === 0}
              className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium border transition ${
                isPlaying
                  ? "bg-emerald-500/15 border-emerald-500/35 text-emerald-400"
                  : "studio-input text-studio-secondary hover:text-studio-primary"
              }`}
              title={isPlaying ? "Pause layer playback" : "Animate across layers"}
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              <span>{isPlaying ? "Pause" : "Scrub"}</span>
            </button>
          </div>

          {/* Slider + prev/next */}
          <div className="flex items-center gap-2.5 flex-1 min-w-[220px] max-w-xl">
            <button
              type="button"
              disabled={numLayers === 0}
              onClick={() => {
                setIsPlaying(false);
                if (effectiveLayer === null) onSelectLayer(numLayers - 1);
                else onSelectLayer((effectiveLayer - 1 + numLayers) % numLayers);
              }}
              className="p-1 rounded-md text-studio-secondary hover:text-studio-primary hover:bg-slate-500/15 transition"
              aria-label="Previous layer"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>

            <input
              type="range"
              className="studio-range flex-1"
              min={0}
              max={Math.max(0, numLayers - 1)}
              step={1}
              value={effectiveLayer ?? 0}
              disabled={numLayers === 0}
              onChange={(e) => {
                setIsPlaying(false);
                onSelectLayer(Number(e.target.value));
              }}
              aria-label="Layer scrubber"
            />

            <button
              type="button"
              disabled={numLayers === 0}
              onClick={() => {
                setIsPlaying(false);
                if (effectiveLayer === null) onSelectLayer(0);
                else onSelectLayer((effectiveLayer + 1) % numLayers);
              }}
              className="p-1 rounded-md text-studio-secondary hover:text-studio-primary hover:bg-slate-500/15 transition"
              aria-label="Next layer"
            >
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>

          {/* Active layer badge + live entropy */}
          <div className="flex items-center gap-2.5 text-xs font-mono">
            <span className="px-2.5 py-1 rounded-md bg-indigo-500/12 text-indigo-400 border border-indigo-500/20 font-medium">
              {activeLayerLabel}
            </span>
            <span className="text-studio-secondary" title="Normalized Shannon entropy (0=collapsed, 1=uniform)">
              H={activeEntropy.toFixed(3)}
            </span>
          </div>
        </div>
      </div>

      {/* Live Expert Legend */}
      <div className="flex flex-wrap items-center gap-2 mb-4">
        {trace.experts.map((expert, idx) => {
          const color = getExpertColor(idx);
          const share = activeShares[idx] ?? 0;
          return (
            <div
              key={`${expert}-${idx}`}
              className="inline-flex items-center gap-2 rounded-lg px-2.5 py-1 text-xs border"
              style={{
                backgroundColor: expertRgba(idx, theme === "dark" ? 0.12 : 0.1),
                borderColor: expertRgba(idx, 0.32),
              }}
            >
              <span
                className="w-2.5 h-2.5 rounded-[3px] shrink-0"
                style={{ backgroundColor: color.hex }}
              />
              <span className="font-medium text-studio-primary">{expert}</span>
              <span className="font-mono text-[11px] text-studio-secondary">
                {formatPercent(share, 1)}
              </span>
            </div>
          );
        })}
      </div>

      {/* Interactive Token Ribbon */}
      <div
        dir="auto"
        className="rounded-xl p-4 border studio-divider leading-[2.35] text-[15px] select-text min-h-[92px]"
        style={{
          backgroundColor:
            theme === "dark" ? "rgba(6, 10, 19, 0.65)" : "rgba(248, 250, 252, 0.85)",
        }}
      >
        {trace.tokens.length === 0 ? (
          <p className="text-sm text-studio-muted">No tokens traced.</p>
        ) : (
          trace.tokens.map((token, idx) => {
            const row = activeWeights[idx] ?? [];
            const dom = dominantIndices[idx] ?? 0;
            const confidence = row[dom] ?? 0.5;
            const isSelected = popover?.index === idx;
            const color = getExpertColor(dom);

            const bgAlpha = confidenceOpacity
              ? theme === "dark"
                ? 0.14 + 0.52 * confidence
                : 0.16 + 0.5 * confidence
              : theme === "dark"
                ? 0.34
                : 0.28;

            const borderAlpha = isSelected ? 0.95 : confidenceOpacity ? 0.24 + 0.42 * confidence : 0.45;
            const displayText = token.replace(/\n/g, "↵");
            const isPureSpace = token === " ";

            return (
              <button
                key={`${idx}-${token}`}
                type="button"
                onMouseEnter={(e) => handleTokenHover(idx, e)}
                onClick={(e) => handleTokenClick(idx, e)}
                className={`inline-block rounded-md px-1.5 py-0.5 mx-[2px] my-[2px] font-mono text-[14px] transition-[background-color,border-color,transform] duration-75 align-baseline whitespace-pre-wrap cursor-pointer ${
                  isSelected ? "ring-2 ring-white/80 dark:ring-white/80 scale-[1.04] z-10 relative" : "hover:brightness-110"
                }`}
                style={{
                  backgroundColor: expertRgba(dom, bgAlpha),
                  border: `1px solid ${expertRgba(dom, borderAlpha)}`,
                  color: theme === "dark" ? "#f8fafc" : "#0f172a",
                  boxShadow: isSelected ? `0 0 12px ${expertRgba(dom, 0.45)}` : undefined,
                }}
                aria-label={`Token ${idx}: ${token}, routed to ${trace.experts[dom] ?? "unknown"} (${formatPercent(
                  confidence,
                  1
                )})`}
              >
                {isPureSpace ? (
                  <span style={{ opacity: 0.35, color: color.hex }}>·</span>
                ) : (
                  displayText || "∅"
                )}
              </button>
            );
          })
        )}
      </div>

      {/* Subtle footer tip */}
      <div className="flex items-center justify-between text-[11px] text-studio-muted mt-2.5">
        <span className="inline-flex items-center gap-1.5">
          <Sparkles className="w-3 h-3 text-indigo-400" />
          Hover any token to inspect expert probabilities · Click to pin inspector
        </span>
        <span>0ms client-side layer scrubbing</span>
      </div>

      {/* Floating Token Inspector Popover */}
      {popover !== null && inspectedToken !== null && (
        <div
          className="absolute z-40 w-[290px] rounded-xl p-3.5 shadow-2xl border backdrop-blur-xl transition-opacity duration-100"
          style={{
            left: `${popover.x}px`,
            top: `${popover.y}px`,
            transform: "translateX(-50%)",
            backgroundColor:
              theme === "dark" ? "rgba(11, 17, 32, 0.96)" : "rgba(255, 255, 255, 0.98)",
            borderColor: expertRgba(inspectedDom, 0.45),
            pointerEvents: popover.pinned ? "auto" : "none",
          }}
        >
          <div className="flex items-start justify-between gap-2 pb-2.5 mb-2.5 border-b studio-divider">
            <div className="min-w-0">
              <div className="flex items-center gap-1.5">
                <span className="font-mono text-xs px-1.5 py-0.5 rounded bg-slate-500/15 text-studio-primary font-semibold truncate max-w-[165px]">
                  {inspectedToken === " " ? "␣ (space)" : JSON.stringify(inspectedToken)}
                </span>
                <span className="text-[10px] font-mono text-studio-muted">
                  #{popover.index}
                </span>
              </div>
              <div className="text-[11px] text-studio-secondary mt-1 truncate">
                {activeLayerLabel}
              </div>
            </div>
            {popover.pinned && (
              <button
                type="button"
                onClick={() => setPopover(null)}
                className="p-0.5 rounded text-studio-muted hover:text-studio-primary"
                aria-label="Close token inspector"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>

          {/* Dominant badge + Token Entropy */}
          <div className="flex items-center justify-between text-[11px] mb-2.5">
            <span className="inline-flex items-center gap-1.5 font-medium text-studio-primary">
              <span
                className="w-2 h-2 rounded-full"
                style={{ backgroundColor: getExpertColor(inspectedDom).hex }}
              />
              {trace.experts[inspectedDom] ?? "Unknown"}
            </span>
            <span className="font-mono text-studio-secondary">
              Entropy {inspectedEntropy.toFixed(3)}
            </span>
          </div>

          {/* Probability Bars for Every Expert */}
          <div className="space-y-2">
            {trace.experts.map((name, eIdx) => {
              const prob = inspectedWeights[eIdx] ?? 0;
              const isDom = eIdx === inspectedDom;
              const color = getExpertColor(eIdx);
              return (
                <div key={`${name}-${eIdx}`}>
                  <div className="flex items-center justify-between text-[11px] mb-0.5">
                    <span
                      className={`truncate max-w-[180px] ${
                        isDom ? "font-semibold text-studio-primary" : "text-studio-secondary"
                      }`}
                    >
                      {name}
                    </span>
                    <span
                      className={`font-mono ${
                        isDom ? "font-semibold text-studio-primary" : "text-studio-muted"
                      }`}
                    >
                      {formatPercent(prob, 1)}
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-slate-500/15 overflow-hidden">
                    <div
                      className="h-full rounded-full transition-all duration-150"
                      style={{
                        width: `${Math.max(1, prob * 100)}%`,
                        backgroundColor: color.hex,
                        opacity: isDom ? 1 : 0.65,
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
