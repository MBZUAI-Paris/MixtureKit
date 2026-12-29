import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Layers,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Sliders,
  Sparkles,
  Terminal,
  Zap,
} from "lucide-react";
import { applyClientSteering, argmax, computeNormalizedEntropy } from "../math";
import { expertRgba, formatPercent, getExpertColor, getTopActiveExperts } from "../palette";
import type { ThemeMode, TraceResponse } from "../types";

export interface GenerationTraceResponse {
  prompt: string;
  generated_text: string;
  prompt_token_count: number;
  generated_token_count: number;
  trace: TraceResponse;
  adapter?: string;
}

export interface LiveGenerateViewProps {
  isDemoMode: boolean;
  backendConnected: boolean;
  modelId: string;
  device: string;
  defaultPrompt: string;
  steering: Record<number, number>;
  disabledExperts: number[];
  theme: ThemeMode;
  demoTrace: TraceResponse;
  onGenerate?: (payload: {
    prompt: string;
    model_id: string;
    device: string;
    max_new_tokens: number;
    temperature: number;
    steering: Record<number, number>;
    disabled_experts: number[];
  }) => Promise<GenerationTraceResponse>;
}

async function postTraceGeneration(payload: {
  prompt: string;
  model_id: string;
  device: string;
  max_new_tokens: number;
  temperature: number;
  steering: Record<number, number>;
  disabled_experts: number[];
}): Promise<GenerationTraceResponse> {
  const res = await fetch("/api/trace-generation", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errJson = (await res.json()) as { detail?: string; error?: string };
      detail = errJson.detail || errJson.error || detail;
    } catch {
      const text = await res.text().catch(() => "");
      if (text) detail = text.slice(0, 220);
    }
    throw new Error(detail);
  }
  return (await res.json()) as GenerationTraceResponse;
}

function buildDemoGenerationResponse(
  baseTrace: TraceResponse,
  steering: Record<number, number>,
  disabledExperts: number[],
  promptFallback: string
): GenerationTraceResponse {
  const steered = applyClientSteering(baseTrace, steering, disabledExperts);
  const total = steered.tokens.length;
  // Split cleanly into ~38% prompt prefill and ~62% generated decode continuation
  const promptCount =
    total <= 2 ? Math.min(1, total) : Math.max(2, Math.min(total - 2, Math.round(total * 0.38)));
  const generatedCount = Math.max(0, total - promptCount);

  return {
    prompt: steered.tokens.slice(0, promptCount).join("") || promptFallback,
    generated_text: steered.tokens.slice(promptCount).join(""),
    prompt_token_count: promptCount,
    generated_token_count: generatedCount,
    trace: steered,
    adapter: "demo-simulator",
  };
}

export const LiveGenerateView: React.FC<LiveGenerateViewProps> = ({
  isDemoMode,
  backendConnected,
  modelId,
  device,
  defaultPrompt,
  steering,
  disabledExperts,
  theme,
  demoTrace,
  onGenerate,
}) => {
  const [prompt, setPrompt] = useState(defaultPrompt);
  const [maxNewTokens, setMaxNewTokens] = useState(32);
  const [temperature, setTemperature] = useState(0.0);

  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [liveResult, setLiveResult] = useState<GenerationTraceResponse | null>(null);

  // Demo simulated autoregressive playback state
  const [revealedDecodeCount, setRevealedDecodeCount] = useState<number>(Infinity);
  const [isPlayingDemo, setIsPlayingDemo] = useState(false);

  // Inspection state
  const [selectedLayer, setSelectedLayer] = useState<number | null>(null);
  const [selectedTokenIdx, setSelectedTokenIdx] = useState<number | null>(null);

  // Sync prompt when switching presets
  useEffect(() => {
    setPrompt(defaultPrompt);
  }, [defaultPrompt]);

  const useDemoSimulation = isDemoMode || !backendConnected;

  // Build reactive demo response so SteerMoE sliders visibly steer simulated decode playback
  const demoResult = useMemo(
    () => buildDemoGenerationResponse(demoTrace, steering, disabledExperts, prompt),
    [demoTrace, steering, disabledExperts, prompt]
  );

  const activeResult = useDemoSimulation ? demoResult : liveResult ?? demoResult;
  const activeTrace = activeResult.trace;
  const promptCount = Math.min(activeResult.prompt_token_count, activeTrace.tokens.length);
  const totalDecodeTokens = Math.max(0, activeTrace.tokens.length - promptCount);

  const effectiveDecodeVisible = useDemoSimulation
    ? Math.min(totalDecodeTokens, revealedDecodeCount)
    : totalDecodeTokens;

  const visibleTokenCount = promptCount + effectiveDecodeVisible;

  // Reset layer/token selection if trace shrinks
  useEffect(() => {
    if (selectedLayer !== null && selectedLayer >= activeTrace.layer_names.length) {
      setSelectedLayer(null);
    }
    if (selectedTokenIdx !== null && selectedTokenIdx >= activeTrace.tokens.length) {
      setSelectedTokenIdx(null);
    }
  }, [activeTrace.layer_names.length, activeTrace.tokens.length, selectedLayer, selectedTokenIdx]);

  // Animated 60ms/token autoregressive decode reveal in Demo Mode
  useEffect(() => {
    if (!useDemoSimulation || !isPlayingDemo) return;
    if (totalDecodeTokens === 0) {
      setIsPlayingDemo(false);
      return;
    }

    const id = window.setInterval(() => {
      setRevealedDecodeCount((prev) => {
        const current = Number.isFinite(prev) ? prev : 0;
        if (current >= totalDecodeTokens) {
          setIsPlayingDemo(false);
          return totalDecodeTokens;
        }
        const next = current + 1;
        if (next >= totalDecodeTokens) {
          setIsPlayingDemo(false);
        }
        return next;
      });
    }, 60);

    return () => window.clearInterval(id);
  }, [useDemoSimulation, isPlayingDemo, totalDecodeTokens]);

  const startDemoPlayback = useCallback(() => {
    setError(null);
    setRevealedDecodeCount(0);
    setIsPlayingDemo(true);
    setSelectedTokenIdx(null);
  }, []);

  const handleGenerateClick = async () => {
    if (useDemoSimulation) {
      startDemoPlayback();
      return;
    }

    const trimmed = prompt.trim();
    if (!trimmed) {
      setError("Please enter a prompt to generate and trace.");
      return;
    }

    setError(null);
    setIsLoading(true);
    try {
      const payload = {
        prompt: trimmed,
        model_id: modelId,
        device,
        max_new_tokens: maxNewTokens,
        temperature,
        steering,
        disabled_experts: disabledExperts,
      };
      const res = onGenerate ? await onGenerate(payload) : await postTraceGeneration(payload);
      setLiveResult(res);
      setSelectedTokenIdx(null);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Generation trace request failed. Verify the MixtureKit backend is running."
      );
    } finally {
      setIsLoading(false);
    }
  };

  // Active layer weights [T][E]
  const numLayers = activeTrace.layer_names.length;
  const effectiveLayer =
    selectedLayer !== null && selectedLayer >= 0 && selectedLayer < numLayers
      ? selectedLayer
      : null;

  const activeWeights: number[][] = useMemo(() => {
    if (effectiveLayer !== null && activeTrace.layers[effectiveLayer]) {
      return activeTrace.layers[effectiveLayer];
    }
    return activeTrace.mean_weights;
  }, [activeTrace, effectiveLayer]);

  // Compute Prefill vs Decode expert shares at the scrubbed layer (for visible tokens)
  const { prefillShares, decodeShares, activeEntropy, topComparedExperts } = useMemo(() => {
    const E = activeTrace.experts.length;
    const prefillCounts = new Array<number>(E).fill(0);
    const decodeCounts = new Array<number>(E).fill(0);
    const combinedDist = new Array<number>(E).fill(0);

    for (let t = 0; t < visibleTokenCount; t++) {
      const row = activeWeights[t] ?? [];
      const dom = argmax(row);
      if (dom < E) {
        if (t < promptCount) prefillCounts[dom]++;
        else decodeCounts[dom]++;
      }
      for (let e = 0; e < E; e++) {
        combinedDist[e] += (row[e] ?? 0) / Math.max(1, visibleTokenCount);
      }
    }

    const pShares = prefillCounts.map((c) => (promptCount > 0 ? c / promptCount : 0));
    const dShares = decodeCounts.map((c) =>
      effectiveDecodeVisible > 0 ? c / effectiveDecodeVisible : 0
    );

    // Combine shares to pick top active experts so even 128-expert models stay clean
    const combinedShareMap: Record<string, number> = {};
    activeTrace.experts.forEach((name, e) => {
      combinedShareMap[name] = Math.max(pShares[e] ?? 0, dShares[e] ?? 0);
    });
    const topExperts = getTopActiveExperts(combinedShareMap, activeTrace.experts, 8);

    return {
      prefillShares: pShares,
      decodeShares: dShares,
      activeEntropy: computeNormalizedEntropy(combinedDist),
      topComparedExperts: topExperts,
    };
  }, [activeWeights, activeTrace.experts, visibleTokenCount, promptCount, effectiveDecodeVisible]);

  // Selected token detail breakdown
  const selectedTokenDetail = useMemo(() => {
    if (selectedTokenIdx === null || selectedTokenIdx >= visibleTokenCount) return null;
    const row = activeWeights[selectedTokenIdx] ?? [];
    const dom = argmax(row);
    const ent = computeNormalizedEntropy(row);
    const ranked = row
      .map((weight, expertIdx) => ({ expertIdx, weight }))
      .sort((a, b) => b.weight - a.weight)
      .slice(0, 6);

    return {
      index: selectedTokenIdx,
      text: activeTrace.tokens[selectedTokenIdx] ?? "",
      isDecode: selectedTokenIdx >= promptCount,
      dominant: dom,
      entropy: ent,
      ranked,
    };
  }, [selectedTokenIdx, visibleTokenCount, activeWeights, activeTrace.tokens, promptCount]);

  const activeSteeringCount = Object.values(steering).filter((v) => Math.abs(v) > 1e-6).length;
  const isDark = theme === "dark";
  const activeLayerLabel =
    effectiveLayer === null
      ? `All ${numLayers} Layers (Avg)`
      : (activeTrace.layer_names[effectiveLayer] ?? `layer ${effectiveLayer}`);

  return (
    <div className="space-y-4">
      {/* Generation Controls Card */}
      <section className="studio-card rounded-2xl p-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-base font-semibold tracking-tight text-studio-primary inline-flex items-center gap-2">
                <Terminal className="w-4 h-4 text-indigo-400" />
                Live Autoregressive Decode Routing
              </h2>
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-medium border ${
                  useDemoSimulation
                    ? "bg-indigo-500/12 text-indigo-400 border-indigo-500/25"
                    : "bg-emerald-500/12 text-emerald-400 border-emerald-500/25"
                }`}
              >
                <Zap className="w-3 h-3" />
                {useDemoSimulation ? "Demo Playback" : `Live Backend · ${device}`}
              </span>
              {activeResult.adapter && !useDemoSimulation && (
                <span className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-mono bg-slate-500/15 text-studio-secondary">
                  <Cpu className="w-3 h-3" />
                  {activeResult.adapter}
                </span>
              )}
            </div>
            <p className="text-xs text-studio-secondary mt-1">
              {useDemoSimulation
                ? "Simulated token-by-token autoregressive decode playback using the active demo trace (live steering sliders apply immediately)."
                : "Generate new tokens from the connected MoE model and compare prefill vs. decode expert routing."}
            </p>
          </div>

          {(activeSteeringCount > 0 || disabledExperts.length > 0) && (
            <div className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs bg-amber-500/12 border border-amber-500/25 text-amber-400">
              <Sliders className="w-3.5 h-3.5" />
              <span>
                SteerMoE active: {activeSteeringCount} biased
                {disabledExperts.length > 0 ? `, ${disabledExperts.length} ablated` : ""}
              </span>
            </div>
          )}
        </div>

        {/* Prompt Input */}
        <div className="space-y-2">
          <label
            htmlFor="live-generate-prompt"
            className="block text-xs font-medium text-studio-secondary"
          >
            Prompt
          </label>
          <textarea
            id="live-generate-prompt"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            rows={3}
            placeholder="Enter a prompt to generate and trace routing..."
            className="studio-input w-full rounded-xl p-3 text-sm font-mono resize-y"
          />
        </div>

        {/* Generation Parameters + Action Button */}
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-wrap items-center gap-5 flex-1 min-w-[260px]">
            {/* max_new_tokens */}
            <div className="min-w-[170px] flex-1 max-w-[230px]">
              <div className="flex items-center justify-between text-xs mb-1.5">
                <span className="text-studio-secondary font-medium">Max New Tokens</span>
                <span className="font-mono font-semibold text-studio-primary">{maxNewTokens}</span>
              </div>
              <input
                type="range"
                className="studio-range w-full"
                min={8}
                max={128}
                step={4}
                value={maxNewTokens}
                onChange={(e) => setMaxNewTokens(Number(e.target.value))}
                aria-label="Max new tokens"
              />
            </div>

            {/* temperature */}
            <div className="min-w-[170px] flex-1 max-w-[230px]">
              <div className="flex items-center justify-between text-xs mb-1.5">
                <span className="text-studio-secondary font-medium">Temperature</span>
                <span className="font-mono font-semibold text-studio-primary">
                  {temperature === 0 ? "0.0 (Greedy)" : temperature.toFixed(1)}
                </span>
              </div>
              <input
                type="range"
                className="studio-range w-full"
                min={0}
                max={1.2}
                step={0.1}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                aria-label="Sampling temperature"
              />
            </div>
          </div>

          <button
            type="button"
            onClick={handleGenerateClick}
            disabled={isLoading}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-55 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-600/25 transition cursor-pointer"
          >
            {isLoading ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                <span>Generating & Tracing…</span>
              </>
            ) : (
              <>
                <Sparkles className="w-4 h-4" />
                <span>Generate & Trace</span>
              </>
            )}
          </button>
        </div>

        {/* Error Alert */}
        {error && (
          <div className="flex items-start gap-2.5 rounded-xl p-3.5 bg-rose-500/12 border border-rose-500/30 text-xs text-rose-400">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <div>
              <div className="font-semibold">Generation trace failed</div>
              <p className="mt-0.5 text-rose-300/90">{error}</p>
            </div>
          </div>
        )}
      </section>

      {/* Main Decode Routing Visualizer Card */}
      <section className="studio-card rounded-2xl p-5 space-y-4">
        {/* Playback + Inline Layer Scrubber Bar */}
        <div className="studio-card-elevated rounded-xl px-3.5 py-3 space-y-3">
          {/* Demo Playback Controls */}
          {useDemoSimulation && (
            <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b studio-divider">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    if (effectiveDecodeVisible >= totalDecodeTokens) {
                      startDemoPlayback();
                    } else {
                      setIsPlayingDemo((p) => !p);
                    }
                  }}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium border transition ${
                    isPlayingDemo
                      ? "bg-emerald-500/15 border-emerald-500/35 text-emerald-400"
                      : "bg-indigo-600 border-indigo-500 text-white"
                  }`}
                >
                  {isPlayingDemo ? (
                    <>
                      <Pause className="w-3.5 h-3.5" />
                      <span>Pause Decode</span>
                    </>
                  ) : (
                    <>
                      <Play className="w-3.5 h-3.5" />
                      <span>{effectiveDecodeVisible >= totalDecodeTokens ? "Play Decode" : "Resume"}</span>
                    </>
                  )}
                </button>

                <button
                  type="button"
                  onClick={startDemoPlayback}
                  className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium studio-input text-studio-secondary hover:text-studio-primary transition"
                  title="Replay simulated token-by-token decode from start"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  <span>Replay</span>
                </button>

                {effectiveDecodeVisible < totalDecodeTokens && (
                  <button
                    type="button"
                    onClick={() => {
                      setIsPlayingDemo(false);
                      setRevealedDecodeCount(totalDecodeTokens);
                    }}
                    className="rounded-lg px-2.5 py-1.5 text-xs font-medium text-studio-secondary hover:text-studio-primary transition"
                  >
                    Show All
                  </button>
                )}
              </div>

              <div className="flex items-center gap-2.5 text-xs font-mono text-studio-secondary">
                <span>
                  {effectiveDecodeVisible} / {totalDecodeTokens} decode tokens
                </span>
                <span className="text-studio-muted">· ~60ms/tok</span>
              </div>
            </div>
          )}

          {/* Layer Scrubber */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <button
              type="button"
              onClick={() => setSelectedLayer(null)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                effectiveLayer === null
                  ? "bg-indigo-600 text-white shadow-sm"
                  : "text-studio-secondary hover:text-studio-primary"
              }`}
            >
              <Layers className="w-3.5 h-3.5" />
              <span>All Layers (Avg)</span>
            </button>

            <div className="flex items-center gap-2 flex-1 min-w-[200px] max-w-lg">
              <button
                type="button"
                disabled={numLayers === 0}
                onClick={() =>
                  setSelectedLayer(
                    effectiveLayer === null
                      ? numLayers - 1
                      : (effectiveLayer - 1 + numLayers) % numLayers
                  )
                }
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
                onChange={(e) => setSelectedLayer(Number(e.target.value))}
                aria-label="Decode layer scrubber"
              />

              <button
                type="button"
                disabled={numLayers === 0}
                onClick={() =>
                  setSelectedLayer(effectiveLayer === null ? 0 : (effectiveLayer + 1) % numLayers)
                }
                className="p-1 rounded-md text-studio-secondary hover:text-studio-primary hover:bg-slate-500/15 transition"
                aria-label="Next layer"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>

            <div className="flex items-center gap-2 text-xs font-mono">
              <span className="px-2.5 py-1 rounded-md bg-indigo-500/12 text-indigo-400 border border-indigo-500/20 font-medium">
                {activeLayerLabel}
              </span>
              <span className="text-studio-secondary">H={activeEntropy.toFixed(3)}</span>
            </div>
          </div>
        </div>

        {/* Prefill + GENERATED → Decode Token Stream */}
        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-3">
              <span className="inline-flex items-center gap-1.5 font-medium text-studio-secondary">
                <span className="w-2 h-2 rounded-full bg-slate-400" />
                Prompt (Prefill): <strong className="font-mono text-studio-primary">{promptCount}</strong> tok
              </span>
              <span className="inline-flex items-center gap-1.5 font-medium text-studio-secondary">
                <span className="w-2 h-2 rounded-full bg-emerald-400" />
                Generated (Decode):{" "}
                <strong className="font-mono text-studio-primary">{effectiveDecodeVisible}</strong> tok
              </span>
            </div>
            <span className="text-[11px] text-studio-muted">
              Click any token to inspect its full expert probability breakdown
            </span>
          </div>

          <div
            dir="auto"
            className="rounded-xl p-4 border studio-divider leading-[2.4] text-[15px] min-h-[104px]"
            style={{
              backgroundColor: isDark ? "rgba(6, 10, 19, 0.65)" : "rgba(248, 250, 252, 0.88)",
            }}
          >
            {/* Prompt (Prefill) Tokens */}
            {activeTrace.tokens.slice(0, promptCount).map((token, idx) => {
              const row = activeWeights[idx] ?? [];
              const dom = argmax(row);
              const conf = row[dom] ?? 0.5;
              const isSelected = selectedTokenIdx === idx;
              const display = token.replace(/\n/g, "↵");

              return (
                <button
                  key={`pre-${idx}`}
                  type="button"
                  onClick={() => setSelectedTokenIdx(isSelected ? null : idx)}
                  className={`inline-block rounded-md px-1.5 py-0.5 mx-[2px] my-[2px] font-mono text-[13.5px] whitespace-pre-wrap transition cursor-pointer ${
                    isSelected ? "ring-2 ring-white scale-[1.04]" : "hover:brightness-110"
                  }`}
                  style={{
                    backgroundColor: expertRgba(dom, isDark ? 0.1 + 0.36 * conf : 0.12 + 0.34 * conf),
                    border: `1px dashed ${expertRgba(dom, isSelected ? 0.95 : 0.38)}`,
                    color: isDark ? "#e2e8f0" : "#1e293b",
                  }}
                  title={`Prefill #${idx}: ${activeTrace.experts[dom] ?? `E${dom}`} (${formatPercent(conf, 1)})`}
                >
                  {token === " " ? <span className="opacity-35">·</span> : display || "∅"}
                </button>
              );
            })}

            {/* Crisp GENERATED → Divider Badge */}
            <span
              className="inline-flex items-center gap-1 mx-2 my-1 px-2.5 py-0.5 rounded-full text-[10.5px] font-mono font-bold tracking-wider uppercase align-middle bg-emerald-500/18 text-emerald-400 border border-emerald-500/40 shadow-sm"
              aria-label="Generated tokens start here"
            >
              <span>GENERATED</span>
              <ArrowRight className="w-3 h-3" />
            </span>

            {/* Generated (Decode) Tokens */}
            {activeTrace.tokens.slice(promptCount, visibleTokenCount).map((token, offset) => {
              const idx = promptCount + offset;
              const row = activeWeights[idx] ?? [];
              const dom = argmax(row);
              const conf = row[dom] ?? 0.5;
              const isSelected = selectedTokenIdx === idx;
              const display = token.replace(/\n/g, "↵");

              return (
                <button
                  key={`dec-${idx}`}
                  type="button"
                  onClick={() => setSelectedTokenIdx(isSelected ? null : idx)}
                  className={`inline-block rounded-md px-1.5 py-0.5 mx-[2px] my-[2px] font-mono text-[14px] whitespace-pre-wrap transition cursor-pointer ${
                    isSelected ? "ring-2 ring-white scale-[1.04]" : "hover:brightness-110"
                  }`}
                  style={{
                    backgroundColor: expertRgba(dom, isDark ? 0.18 + 0.54 * conf : 0.2 + 0.5 * conf),
                    border: `1px solid ${expertRgba(dom, isSelected ? 0.95 : 0.35 + 0.4 * conf)}`,
                    color: isDark ? "#f8fafc" : "#0f172a",
                  }}
                  title={`Decode #${idx}: ${activeTrace.experts[dom] ?? `E${dom}`} (${formatPercent(conf, 1)})`}
                >
                  {token === " " ? <span className="opacity-40">·</span> : display || "∅"}
                </button>
              );
            })}

            {/* Pulsing Autoregressive Cursor While Decoding */}
            {isPlayingDemo && effectiveDecodeVisible < totalDecodeTokens && (
              <span className="inline-block w-2 h-4 ml-1 align-middle rounded-sm bg-emerald-400 animate-pulse" />
            )}
          </div>
        </div>

        {/* Clickable Token Breakdown Panel */}
        {selectedTokenDetail && (
          <div className="studio-card-elevated rounded-xl p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b studio-divider">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold uppercase tracking-wider border ${
                    selectedTokenDetail.isDecode
                      ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/30"
                      : "bg-slate-500/15 text-studio-secondary border-slate-500/25"
                  }`}
                >
                  {selectedTokenDetail.isDecode ? "Decode Token" : "Prefill Token"}
                </span>
                <span className="font-mono text-xs font-semibold px-2 py-0.5 rounded bg-slate-500/15 text-studio-primary">
                  {selectedTokenDetail.text === " "
                    ? "␣ (space)"
                    : JSON.stringify(selectedTokenDetail.text)}
                </span>
                <span className="font-mono text-xs text-studio-muted">
                  #{selectedTokenDetail.index}
                </span>
              </div>
              <div className="flex items-center gap-3 text-xs font-mono">
                <span className="text-indigo-400">{activeLayerLabel}</span>
                <span className="text-studio-secondary">
                  H={selectedTokenDetail.entropy.toFixed(3)}
                </span>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
              {selectedTokenDetail.ranked.map(({ expertIdx, weight }, rank) => {
                const color = getExpertColor(expertIdx);
                return (
                  <div key={expertIdx} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="inline-flex items-center gap-1.5 min-w-0">
                        <span
                          className="w-2 h-2 rounded-sm shrink-0"
                          style={{ backgroundColor: color.hex }}
                        />
                        <span
                          className={`truncate ${
                            rank === 0 ? "font-semibold text-studio-primary" : "text-studio-secondary"
                          }`}
                        >
                          {activeTrace.experts[expertIdx] ?? `E${expertIdx}`}
                        </span>
                      </span>
                      <span className="font-mono text-studio-primary">
                        {formatPercent(weight, 1)}
                      </span>
                    </div>
                    <div className="h-1.5 rounded-full bg-slate-500/15 overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all duration-150"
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

        {/* Prefill vs Decode Expert Share Comparison Bars */}
        <div className="pt-2 border-t studio-divider space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-studio-primary">
                Prefill vs. Decode Expert Share Shift
              </h3>
              <p className="text-xs text-studio-secondary">
                Compares dominant routing share during prompt prefill vs. autoregressive generation
                {activeTrace.experts.length > topComparedExperts.length
                  ? ` (top ${topComparedExperts.length} of ${activeTrace.experts.length} experts)`
                  : ""}
              </p>
            </div>
            <div className="flex items-center gap-4 text-[11px] text-studio-secondary">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-3 h-2 rounded-sm bg-slate-400/55 border border-slate-400/70" />
                Prefill
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-3 h-2 rounded-sm bg-indigo-500" />
                Decode
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {topComparedExperts.map((eIdx) => {
              const name = activeTrace.experts[eIdx] ?? `E${eIdx}`;
              const prefill = prefillShares[eIdx] ?? 0;
              const decode = decodeShares[eIdx] ?? 0;
              const delta = decode - prefill;
              const color = getExpertColor(eIdx);

              return (
                <div key={eIdx} className="studio-card-elevated rounded-xl p-3 space-y-2">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="inline-flex items-center gap-1.5 min-w-0 font-medium text-studio-primary">
                      <span
                        className="w-2.5 h-2.5 rounded-sm shrink-0"
                        style={{ backgroundColor: color.hex }}
                      />
                      <span className="truncate">{name}</span>
                    </span>
                    <span
                      className={`font-mono text-[11px] font-semibold px-1.5 py-0.5 rounded ${
                        Math.abs(delta) < 0.005
                          ? "text-studio-muted bg-slate-500/10"
                          : delta > 0
                            ? "text-emerald-400 bg-emerald-500/12"
                            : "text-rose-400 bg-rose-500/12"
                      }`}
                    >
                      {delta > 0 ? "+" : ""}
                      {(delta * 100).toFixed(1)}%
                    </span>
                  </div>

                  {/* Prefill Bar */}
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[11px] font-mono">
                      <span className="text-studio-muted">Prefill</span>
                      <span className="text-studio-secondary">{formatPercent(prefill, 1)}</span>
                    </div>
                    <div className="h-2 rounded-full bg-slate-500/15 overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all duration-200"
                        style={{
                          width: `${Math.max(1.5, prefill * 100)}%`,
                          backgroundColor: color.hex,
                          opacity: 0.45,
                        }}
                      />
                    </div>
                  </div>

                  {/* Decode Bar */}
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[11px] font-mono">
                      <span className="text-studio-secondary">Decode</span>
                      <span className="text-studio-primary font-semibold">
                        {formatPercent(decode, 1)}
                      </span>
                    </div>
                    <div className="h-2 rounded-full bg-slate-500/15 overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all duration-200"
                        style={{
                          width: `${Math.max(1.5, decode * 100)}%`,
                          backgroundColor: color.hex,
                          opacity: 0.96,
                        }}
                      />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </section>
    </div>
  );
};
