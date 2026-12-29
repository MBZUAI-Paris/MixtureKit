import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Compass,
  Cpu,
  GitCompareArrows,
  Grid,
  Layers,
  Loader2,
  Moon,
  Play,
  Radio,
  Sparkles,
  Sun,
} from "lucide-react";
import { fetchHealth, fetchSteerGenerate, fetchTrace } from "./api";
import { CompareView } from "./components/CompareView";
import { CorpusView } from "./components/CorpusView";
import { DiscoverView } from "./components/DiscoverView";
import { ExportCardButton } from "./components/ExportCardButton";
import { LayerBalanceChart } from "./components/LayerBalanceChart";
import { SteeringPanel } from "./components/SteeringPanel";
import { TokenRibbon } from "./components/TokenRibbon";
import { DEMO_PRESETS, getDemoPreset } from "./demoData";
import { applyClientSteering, computeClientSteeredGenerate } from "./math";
import type {
  HealthResponse,
  SteerGenerateResponse,
  StudioTab,
  ThemeMode,
  TraceResponse,
} from "./types";

const TABS: { id: StudioTab; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: "inspector", label: "Routing Inspector", icon: Layers },
  { id: "compare", label: "Compare & Diff", icon: GitCompareArrows },
  { id: "corpus", label: "Corpus Heatmap", icon: Grid },
  { id: "discover", label: "SteerMoE Discovery", icon: Compass },
];

export const App: React.FC = () => {
  const [theme, setTheme] = useState<ThemeMode>("dark");
  const [activeTab, setActiveTab] = useState<StudioTab>("inspector");

  // Backend health + live/demo mode state
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendConnected, setBackendConnected] = useState(false);
  const [isDemoMode, setIsDemoMode] = useState(true);
  const [activeDemoId, setActiveDemoId] = useState<string>(DEMO_PRESETS[0].id);

  // Live model & prompt controls
  const [modelId, setModelId] = useState<string>("");
  const [device, setDevice] = useState<string>("cpu");
  const [prompt, setPrompt] = useState<string>(DEMO_PRESETS[0].prompt);

  // Trace + 0ms layer scrubbing + SteerMoE steering state
  const [liveTrace, setLiveTrace] = useState<TraceResponse | null>(null);
  const [selectedLayer, setSelectedLayer] = useState<number | null>(null);
  const [steering, setSteering] = useState<Record<number, number>>({});
  const [disabledExperts, setDisabledExperts] = useState<number[]>([]);
  const [isTracing, setIsTracing] = useState(false);
  const [traceError, setTraceError] = useState<string | null>(null);

  // Steered generation state
  const [maxNewTokens, setMaxNewTokens] = useState(64);
  const [isGenerating, setIsGenerating] = useState(false);
  const [generationResult, setGenerationResult] = useState<SteerGenerateResponse | null>(null);
  const [generationError, setGenerationError] = useState<string | null>(null);

  const steerDebounceRef = useRef<number | null>(null);

  const activeDemo = useMemo(() => getDemoPreset(activeDemoId), [activeDemoId]);

  // Apply theme attribute to document root
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  // Probe /api/health on startup
  useEffect(() => {
    let cancelled = false;
    fetchHealth()
      .then((info) => {
        if (cancelled) return;
        setHealth(info);
        setBackendConnected(true);
        if (info.device) setDevice(info.device);
        if (info.default_model) {
          setModelId(info.default_model);
          setIsDemoMode(false);
          const firstPrompt = info.demo_prompts?.[0]?.text || DEMO_PRESETS[0].prompt;
          setPrompt(firstPrompt);
        }
      })
      .catch(() => {
        if (cancelled) return;
        setBackendConnected(false);
        setIsDemoMode(true);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Run live trace against /api/trace
  const runLiveTrace = useCallback(
    async (
      targetModel: string,
      targetPrompt: string,
      targetSteering: Record<number, number>,
      targetDisabled: number[],
      targetDevice: string
    ) => {
      if (!targetModel.trim() || !targetPrompt.trim()) {
        setTraceError("Enter both a model ID / path and an input prompt.");
        return;
      }
      setIsTracing(true);
      setTraceError(null);
      try {
        const activeSteeringEntries = Object.entries(targetSteering).filter(
          ([, v]) => Math.abs(v) > 1e-6
        );
        const steeringPayload =
          activeSteeringEntries.length > 0
            ? Object.fromEntries(activeSteeringEntries.map(([k, v]) => [Number(k), v]))
            : undefined;

        const data = await fetchTrace({
          model_id: targetModel.trim(),
          text: targetPrompt,
          device: targetDevice || undefined,
          steering: steeringPayload,
          disabled_experts: targetDisabled.length > 0 ? targetDisabled : undefined,
        });
        setLiveTrace(data);
      } catch (err) {
        setTraceError(err instanceof Error ? err.message : "Failed to trace routing.");
      } finally {
        setIsTracing(false);
      }
    },
    []
  );

  // Auto-trace once when switching into Live Mode with a default_model
  useEffect(() => {
    if (!isDemoMode && backendConnected && modelId && !liveTrace && !isTracing) {
      void runLiveTrace(modelId, prompt, steering, disabledExperts, device);
    }
    // Intentionally triggers only on mode / model activation
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isDemoMode, backendConnected, modelId]);

  // Compute the active trace displayed in Tab 1:
  // - In Demo mode: instant 0ms client-side SteerMoE logit-softmax re-weighting!
  // - In Live mode: live backend trace (falls back gracefully to activeDemo if not traced yet)
  const displayedTrace: TraceResponse = useMemo(() => {
    if (isDemoMode) {
      return applyClientSteering(activeDemo.trace, steering, disabledExperts);
    }
    return liveTrace ?? applyClientSteering(activeDemo.trace, steering, disabledExperts);
  }, [isDemoMode, activeDemo, steering, disabledExperts, liveTrace]);

  const activeModelLabel = isDemoMode
    ? `${activeDemo.name} (${activeDemo.subtitle})`
    : modelId || "No Model Selected";

  const handleSelectDemo = (demoId: string) => {
    const preset = getDemoPreset(demoId);
    setActiveDemoId(demoId);
    setIsDemoMode(true);
    setPrompt(preset.prompt);
    setSelectedLayer(null);
    setSteering({});
    setDisabledExperts([]);
    setGenerationResult(null);
    setGenerationError(null);
    setTraceError(null);
  };

  const triggerDebouncedLiveSteer = (
    nextSteering: Record<number, number>,
    nextDisabled: number[]
  ) => {
    if (isDemoMode || !backendConnected || !modelId.trim()) return;
    if (steerDebounceRef.current !== null) {
      window.clearTimeout(steerDebounceRef.current);
    }
    steerDebounceRef.current = window.setTimeout(() => {
      void runLiveTrace(modelId, prompt, nextSteering, nextDisabled, device);
    }, 220);
  };

  const handleChangeBias = (expertIdx: number, value: number) => {
    setSteering((prev) => {
      const next = { ...prev, [expertIdx]: value };
      triggerDebouncedLiveSteer(next, disabledExperts);
      return next;
    });
  };

  const handleToggleDisable = (expertIdx: number) => {
    setDisabledExperts((prev) => {
      const exists = prev.includes(expertIdx);
      const next = exists ? prev.filter((i) => i !== expertIdx) : [...prev, expertIdx];
      triggerDebouncedLiveSteer(steering, next);
      return next;
    });
  };

  const handleResetSteering = () => {
    setSteering({});
    setDisabledExperts([]);
    setGenerationResult(null);
    setGenerationError(null);
    triggerDebouncedLiveSteer({}, []);
  };

  const handleRunTraceClick = () => {
    if (isDemoMode) {
      // Demo mode is always live at 0ms; switching prompt subtly notifies user if needed
      setGenerationResult(null);
      return;
    }
    void runLiveTrace(modelId, prompt, steering, disabledExperts, device);
  };

  const handleRunSteeredGenerate = async () => {
    setGenerationError(null);
    if (isDemoMode) {
      const res = computeClientSteeredGenerate(
        activeDemo.id,
        prompt,
        steering,
        disabledExperts,
        activeDemo.trace,
        displayedTrace
      );
      setGenerationResult(res);
      return;
    }
    if (!modelId.trim() || !prompt.trim()) {
      setGenerationError("Enter a model ID and prompt first.");
      return;
    }
    setIsGenerating(true);
    try {
      const activeSteeringEntries = Object.entries(steering).filter(
        ([, v]) => Math.abs(v) > 1e-6
      );
      const steeringPayload =
        activeSteeringEntries.length > 0
          ? Object.fromEntries(activeSteeringEntries.map(([k, v]) => [Number(k), v]))
          : undefined;
      const data = await fetchSteerGenerate({
        model_id: modelId.trim(),
        prompt,
        steering: steeringPayload,
        disabled_experts: disabledExperts.length > 0 ? disabledExperts : undefined,
        max_new_tokens: maxNewTokens,
        device: device || undefined,
      });
      setGenerationResult(data);
    } catch (err) {
      setGenerationError(
        err instanceof Error ? err.message : "Steered generation failed."
      );
    } finally {
      setIsGenerating(false);
    }
  };

  const handleApplyDiscoveredSteering = (suggested: Record<number, number>) => {
    setSteering(suggested);
    setDisabledExperts([]);
    setGenerationResult(null);
    setActiveTab("inspector");
    triggerDebouncedLiveSteer(suggested, []);
  };

  const availableDevices = health?.available_devices?.length
    ? health.available_devices
    : ["cuda", "mps", "cpu"];

  return (
    <div className="studio-backdrop min-h-screen flex flex-col">
      {/* Top Studio Navigation Bar */}
      <header className="sticky top-0 z-30 border-b studio-divider backdrop-blur-xl bg-[var(--bg-surface)]">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          {/* Brand Logo */}
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-indigo-500 via-violet-500 to-emerald-500 flex items-center justify-center shadow-lg shadow-indigo-500/25 shrink-0">
              <svg viewBox="0 0 24 24" className="w-5 h-5" fill="none">
                <circle cx="5" cy="12" r="2.3" fill="#ffffff" />
                <circle cx="19" cy="6" r="2.3" fill="#d1fae5" />
                <circle cx="19" cy="12" r="2.3" fill="#e0e7ff" />
                <circle cx="19" cy="18" r="2.3" fill="#fef3c7" />
                <path
                  d="M7.3 12 C11.5 12 12 6 16.7 6 M7.3 12 L16.7 12 M7.3 12 C11.5 12 12 18 16.7 18"
                  stroke="#ffffff"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                />
              </svg>
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h1 className="text-sm sm:text-base font-bold tracking-tight text-studio-primary truncate">
                  MixtureKit Studio
                </h1>
                <span className="hidden sm:inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-mono font-medium bg-indigo-500/15 text-indigo-400 border border-indigo-500/25">
                  v{health?.version ?? "1.2.0"}
                </span>
              </div>
              <p className="text-[11px] text-studio-muted hidden md:block">
                MoE Routing Inspector &amp; SteerMoE Workbench
              </p>
            </div>
          </div>

          {/* Center 4-Tab Segmented Control */}
          <nav
            className="hidden lg:flex items-center gap-1 p-1 rounded-xl studio-card-elevated"
            aria-label="Studio views"
          >
            {TABS.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-medium transition cursor-pointer ${
                    isActive
                      ? "bg-indigo-600 text-white shadow-sm shadow-indigo-600/30"
                      : "text-studio-secondary hover:text-studio-primary"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </nav>

          {/* Right Controls: Mode Switcher + Theme Toggle */}
          <div className="flex items-center gap-2 shrink-0">
            {/* Instant Demo vs Live API Mode Toggle */}
            <div className="inline-flex items-center rounded-xl p-0.5 studio-card-elevated text-xs">
              <button
                type="button"
                onClick={() => setIsDemoMode(true)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg font-medium transition cursor-pointer ${
                  isDemoMode
                    ? "bg-amber-500/20 text-amber-400 border border-amber-500/35"
                    : "text-studio-secondary hover:text-studio-primary"
                }`}
              >
                <Sparkles className="w-3 h-3" />
                <span>Instant Demo</span>
              </button>

              <button
                type="button"
                onClick={() => {
                  if (backendConnected) setIsDemoMode(false);
                }}
                disabled={!backendConnected}
                title={
                  backendConnected
                    ? "Connected to MixtureKit Studio API"
                    : "Start MixtureKit Studio API (`mixturekit studio`) to trace live models"
                }
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg font-medium transition ${
                  !isDemoMode && backendConnected
                    ? "bg-emerald-500/20 text-emerald-400 border border-emerald-500/35 cursor-pointer"
                    : backendConnected
                      ? "text-studio-secondary hover:text-studio-primary cursor-pointer"
                      : "text-studio-muted opacity-50 cursor-not-allowed"
                }`}
              >
                <Radio className="w-3 h-3" />
                <span>Live API</span>
              </button>
            </div>

            {/* Dark / Light Theme Toggle */}
            <button
              type="button"
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
              className="p-2 rounded-xl studio-input text-studio-secondary hover:text-studio-primary transition cursor-pointer"
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            >
              {theme === "dark" ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {/* Mobile / Tablet Tabs */}
        <div className="lg:hidden border-t studio-divider px-4 py-2 flex items-center gap-1.5 overflow-x-auto">
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium whitespace-nowrap transition cursor-pointer ${
                  isActive
                    ? "bg-indigo-600 text-white"
                    : "studio-card-elevated text-studio-secondary"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>
      </header>

      {/* Main Content Container */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-5 space-y-5">
        {/* Global Model / Demo Selector Ribbon */}
        <section className="studio-card rounded-2xl p-4">
          {isDemoMode ? (
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-semibold text-amber-400 inline-flex items-center gap-1.5 mr-1">
                  <Sparkles className="w-3.5 h-3.5" />
                  Instant Demo Presets:
                </span>
                {DEMO_PRESETS.map((preset) => {
                  const selected = preset.id === activeDemo.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => handleSelectDemo(preset.id)}
                      className={`inline-flex items-center gap-2 rounded-xl px-3.5 py-2 text-xs transition cursor-pointer border ${
                        selected
                          ? "bg-indigo-600/20 border-indigo-500/50 text-studio-primary font-semibold shadow-sm"
                          : "studio-card-elevated text-studio-secondary hover:text-studio-primary"
                      }`}
                    >
                      <span>{preset.name}</span>
                      <span className="text-[10px] font-mono opacity-75">
                        {preset.subtitle}
                      </span>
                    </button>
                  );
                })}
              </div>

              <span className="text-[11px] text-studio-muted">
                {activeDemo.description}
              </span>
            </div>
          ) : (
            <div className="flex flex-wrap items-center gap-3">
              <div className="flex-1 min-w-[240px]">
                <label className="block text-[10px] font-semibold uppercase tracking-wider text-studio-muted mb-1">
                  Model ID or Local Checkpoint
                </label>
                <input
                  type="text"
                  value={modelId}
                  disabled={health?.lock_model}
                  onChange={(e) => setModelId(e.target.value)}
                  placeholder="e.g. models_merge/qwen3-btx or org/model-id"
                  className="studio-input w-full rounded-xl px-3 py-2 text-xs font-mono"
                />
              </div>

              <div className="w-32">
                <label className="block text-[10px] font-semibold uppercase tracking-wider text-studio-muted mb-1">
                  Device
                </label>
                <div className="relative">
                  <select
                    value={device}
                    disabled={Boolean(health?.lock_model)}
                    onChange={(e) => setDevice(e.target.value)}
                    className="studio-input w-full rounded-xl px-3 py-2 text-xs font-mono disabled:opacity-60"
                  >
                    {availableDevices.map((d) => (
                      <option key={d} value={d}>
                        {d}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              {health?.loaded_models && health.loaded_models.length > 0 && (
                <div className="flex items-center gap-1.5 text-[11px] text-emerald-400 self-end pb-2">
                  <Cpu className="w-3.5 h-3.5" />
                  <span className="font-mono">{health.loaded_models.length} loaded</span>
                </div>
              )}
            </div>
          )}
        </section>

        {/* TAB 1: Routing Inspector */}
        {activeTab === "inspector" && (
          <div className="space-y-5">
            {/* Prompt Bar (Live API editable + Demo Prompt quick pills) */}
            {!isDemoMode && (
              <section className="studio-card rounded-2xl p-4 space-y-3">
                <div className="flex flex-col sm:flex-row gap-3">
                  <input
                    type="text"
                    dir="auto"
                    value={prompt}
                    onChange={(e) => setPrompt(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey) {
                        e.preventDefault();
                        handleRunTraceClick();
                      }
                    }}
                    placeholder="Enter text to trace token routing across experts..."
                    className="studio-input flex-1 rounded-xl px-3.5 py-2.5 text-sm"
                  />
                  <button
                    type="button"
                    onClick={handleRunTraceClick}
                    disabled={isTracing}
                    className="inline-flex items-center justify-center gap-2 rounded-xl px-5 py-2.5 text-xs font-semibold text-white bg-indigo-600 hover:bg-indigo-500 shadow-md shadow-indigo-600/25 disabled:opacity-50 transition cursor-pointer shrink-0"
                  >
                    {isTracing ? (
                      <Loader2 className="w-4 h-4 animate-spin" />
                    ) : (
                      <Play className="w-3.5 h-3.5" />
                    )}
                    <span>Trace Routing</span>
                  </button>
                </div>

                {health?.demo_prompts && health.demo_prompts.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-[11px] text-studio-muted mr-1">Prompts:</span>
                    {health.demo_prompts.map((dp, i) => (
                      <button
                        key={`${dp.label}-${i}`}
                        type="button"
                        onClick={() => {
                          setPrompt(dp.text);
                          void runLiveTrace(modelId, dp.text, steering, disabledExperts, device);
                        }}
                        className="text-[11px] px-2.5 py-1 rounded-lg studio-card-elevated text-studio-secondary hover:text-studio-primary transition cursor-pointer"
                      >
                        {dp.label}
                      </button>
                    ))}
                  </div>
                )}

                {traceError && (
                  <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-3.5 py-2 text-xs text-rose-300">
                    {traceError}
                  </div>
                )}
              </section>
            )}

            {/* Main Token Routing Ribbon */}
            <TokenRibbon
              trace={displayedTrace}
              theme={theme}
              selectedLayer={selectedLayer}
              onSelectLayer={setSelectedLayer}
              title={activeModelLabel}
              subtitle={
                isDemoMode
                  ? "Interactive 60fps trace · Drag the layer scrubber or adjust SteerMoE sliders below"
                  : `Live router trace on ${device.toUpperCase()}`
              }
              actions={
                <ExportCardButton
                  trace={displayedTrace}
                  modelLabel={activeModelLabel}
                  selectedLayer={selectedLayer}
                />
              }
            />

            {/* Two-Column Workbench: Layer Balance & KPIs (left) + Live SteerMoE Panel (right) */}
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
              <div className="xl:col-span-7">
                <LayerBalanceChart
                  trace={displayedTrace}
                  theme={theme}
                  selectedLayer={selectedLayer}
                  onSelectLayer={setSelectedLayer}
                />
              </div>

              <div className="xl:col-span-5">
                <SteeringPanel
                  experts={displayedTrace.experts}
                  expertShare={displayedTrace.summary.expert_share}
                  steering={steering}
                  disabledExperts={disabledExperts}
                  isDemoMode={isDemoMode}
                  isTracing={isTracing}
                  isGenerating={isGenerating}
                  generationResult={generationResult}
                  generationError={generationError}
                  maxNewTokens={maxNewTokens}
                  onMaxNewTokensChange={setMaxNewTokens}
                  onChangeBias={handleChangeBias}
                  onToggleDisable={handleToggleDisable}
                  onReset={handleResetSteering}
                  onRunGenerate={handleRunSteeredGenerate}
                />
              </div>
            </div>
          </div>
        )}

        {/* TAB 2: Compare & Diff */}
        {activeTab === "compare" && (
          <CompareView
            isDemoMode={isDemoMode}
            activeDemo={activeDemo}
            modelId={modelId}
            compareModelDefault={health?.compare_model ?? ""}
            device={device}
            lockModel={Boolean(health?.lock_model)}
            theme={theme}
            initialPrompt={prompt}
          />
        )}

        {/* TAB 3: Corpus Heatmap */}
        {activeTab === "corpus" && (
          <CorpusView
            isDemoMode={isDemoMode}
            activeDemo={activeDemo}
            modelId={modelId}
            device={device}
            theme={theme}
          />
        )}

        {/* TAB 4: SteerMoE Discovery */}
        {activeTab === "discover" && (
          <DiscoverView
            isDemoMode={isDemoMode}
            activeDemo={activeDemo}
            modelId={modelId}
            device={device}
            onApplySuggestedSteering={handleApplyDiscoveredSteering}
          />
        )}
      </main>
    </div>
  );
};

export default App;
