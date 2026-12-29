import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlignLeft,
  ArrowRight,
  Compass,
  Cpu,
  FileJson,
  GitBranch,
  GitCompareArrows,
  Grid,
  Grid3X3,
  Layers,
  Loader2,
  Moon,
  Play,
  Radio,
  Sparkles,
  Sun,
  Terminal,
  Upload,
  X,
} from "lucide-react";
import {
  fetchHealth,
  fetchSteerGenerate,
  fetchTrace,
  fetchTraceGeneration,
} from "./api";
import { CompareView } from "./components/CompareView";
import { CorpusView } from "./components/CorpusView";
import { DiscoverView } from "./components/DiscoverView";
import { ExportCardButton } from "./components/ExportCardButton";
import { LayerBalanceChart } from "./components/LayerBalanceChart";
import { LiveGenerateView } from "./components/LiveGenerateView";
import { RoutingMatrixCanvas } from "./components/RoutingMatrixCanvas";
import { SteeringPanel } from "./components/SteeringPanel";
import { TokenFlowView } from "./components/TokenFlowView";
import { TokenRibbon } from "./components/TokenRibbon";
import { TraceDropzone } from "./components/TraceDropzone";
import { DEMO_PRESETS, getDemoPreset } from "./demoData";
import { applyClientSteering, computeClientSteeredGenerate } from "./math";
import type {
  HealthResponse,
  SteerGenerateResponse,
  StudioTab,
  ThemeMode,
  TraceResponse,
} from "./types";

type InspectorViewMode = "ribbon" | "matrix" | "flow";

const TABS: {
  id: StudioTab;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}[] = [
  { id: "inspector", label: "Routing Inspector", icon: Layers },
  { id: "generate", label: "Live Generation", icon: Terminal },
  { id: "compare", label: "Compare & Diff", icon: GitCompareArrows },
  { id: "corpus", label: "Corpus Heatmap", icon: Grid },
  { id: "discover", label: "SteerMoE Discovery", icon: Compass },
];

const INSPECTOR_VIEWS: {
  id: InspectorViewMode;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}[] = [
  { id: "ribbon", label: "Token Ribbon", icon: AlignLeft },
  { id: "matrix", label: "Layer × Token Matrix", icon: Grid3X3 },
  { id: "flow", label: "Token Flow", icon: GitBranch },
];

export const App: React.FC = () => {
  const [theme, setTheme] = useState<ThemeMode>("dark");
  const [activeTab, setActiveTab] = useState<StudioTab>("inspector");
  const [inspectorView, setInspectorView] = useState<InspectorViewMode>("ribbon");

  // Backend health + live/demo mode state
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendConnected, setBackendConnected] = useState(false);
  const [isDemoMode, setIsDemoMode] = useState(true);
  const [activeDemoId, setActiveDemoId] = useState<string>(DEMO_PRESETS[0].id);

  // Imported Trace JSON modal + loaded trace state (zero-backend inspection on GitHub Pages)
  const [showImportModal, setShowImportModal] = useState(false);
  const [importedTrace, setImportedTrace] = useState<TraceResponse | null>(null);
  const [importedLabel, setImportedLabel] = useState<string | null>(null);

  // Live model & prompt controls
  const [modelId, setModelId] = useState<string>("");
  const [device, setDevice] = useState<string>("cpu");
  const [prompt, setPrompt] = useState<string>(DEMO_PRESETS[0].prompt);

  // Trace + 0ms layer/token scrubbing + SteerMoE steering state
  const [liveTrace, setLiveTrace] = useState<TraceResponse | null>(null);
  const [selectedLayer, setSelectedLayer] = useState<number | null>(null);
  const [selectedToken, setSelectedToken] = useState<number | null>(null);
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
  const isImportedMode = importedTrace !== null;
  const isClientSteerMode = isImportedMode || isDemoMode;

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
    if (
      !isDemoMode &&
      !isImportedMode &&
      backendConnected &&
      modelId &&
      !liveTrace &&
      !isTracing
    ) {
      void runLiveTrace(modelId, prompt, steering, disabledExperts, device);
    }
    // Intentionally triggers only on mode / model activation
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isDemoMode, isImportedMode, backendConnected, modelId]);

  // Base unsteered trace (used for LiveGenerateView so steering isn't applied twice)
  const baseTrace: TraceResponse = useMemo(() => {
    if (importedTrace) return importedTrace;
    if (isDemoMode) return activeDemo.trace;
    return liveTrace ?? activeDemo.trace;
  }, [importedTrace, isDemoMode, activeDemo.trace, liveTrace]);

  // Active trace displayed in Tab 1:
  // - In Imported or Demo mode: instant 0ms client-side SteerMoE logit-softmax re-weighting!
  // - In Live mode: live backend trace (falls back gracefully to activeDemo if not traced yet)
  const displayedTrace: TraceResponse = useMemo(() => {
    if (importedTrace) {
      return applyClientSteering(importedTrace, steering, disabledExperts);
    }
    if (isDemoMode) {
      return applyClientSteering(activeDemo.trace, steering, disabledExperts);
    }
    return liveTrace ?? applyClientSteering(activeDemo.trace, steering, disabledExperts);
  }, [importedTrace, isDemoMode, activeDemo.trace, steering, disabledExperts, liveTrace]);

  const activeModelLabel = isImportedMode
    ? (importedLabel ?? "Imported Trace JSON")
    : isDemoMode
      ? `${activeDemo.name} (${activeDemo.subtitle})`
      : modelId || "No Model Selected";

  const architecturePillText = `${displayedTrace.experts.length} experts · ${displayedTrace.layer_names.length} layers`;
  const activeAdapter = displayedTrace.adapter;

  const resetInspectorInteractionState = useCallback(() => {
    setSelectedToken(null);
    setSelectedLayer(null);
    setSteering({});
    setDisabledExperts([]);
    setGenerationResult(null);
    setGenerationError(null);
    setTraceError(null);
  }, []);

  const handleSelectDemo = (demoId: string) => {
    const preset = getDemoPreset(demoId);
    setImportedTrace(null);
    setImportedLabel(null);
    setActiveDemoId(demoId);
    setIsDemoMode(true);
    setPrompt(preset.prompt);
    resetInspectorInteractionState();
  };

  const handleImportTrace = useCallback(
    (trace: TraceResponse, label: string) => {
      setImportedTrace(trace);
      setImportedLabel(label);
      setShowImportModal(false);
      resetInspectorInteractionState();
      if (activeTab !== "inspector" && activeTab !== "generate") {
        setActiveTab("inspector");
      }
    },
    [activeTab, resetInspectorInteractionState]
  );

  const handleClearImportedTrace = useCallback(() => {
    setImportedTrace(null);
    setImportedLabel(null);
    resetInspectorInteractionState();
  }, [resetInspectorInteractionState]);

  const triggerDebouncedLiveSteer = (
    nextSteering: Record<number, number>,
    nextDisabled: number[]
  ) => {
    if (isClientSteerMode || !backendConnected || !modelId.trim()) return;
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
    if (isClientSteerMode) {
      setGenerationResult(null);
      return;
    }
    void runLiveTrace(modelId, prompt, steering, disabledExperts, device);
  };

  const handleRunSteeredGenerate = async () => {
    setGenerationError(null);
    if (isClientSteerMode) {
      const res = computeClientSteeredGenerate(
        isImportedMode ? "imported" : activeDemo.id,
        isImportedMode ? baseTrace.tokens.join("") : prompt,
        steering,
        disabledExperts,
        baseTrace,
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

  const handleTraceGeneration = useCallback(
    (payload: {
      prompt: string;
      model_id: string;
      device: string;
      max_new_tokens: number;
      temperature: number;
      steering: Record<number, number>;
      disabled_experts: number[];
    }) => {
      const activeSteeringEntries = Object.entries(payload.steering).filter(
        ([, v]) => Math.abs(v) > 1e-6
      );
      const steeringPayload =
        activeSteeringEntries.length > 0
          ? Object.fromEntries(activeSteeringEntries.map(([k, v]) => [Number(k), v]))
          : undefined;

      return fetchTraceGeneration({
        model_id: payload.model_id,
        prompt: payload.prompt,
        device: payload.device || undefined,
        max_new_tokens: payload.max_new_tokens,
        temperature: payload.temperature,
        steering: steeringPayload,
        disabled_experts:
          payload.disabled_experts.length > 0 ? payload.disabled_experts : undefined,
      });
    },
    []
  );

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

  const selectedTokenPreview =
    selectedToken !== null && selectedToken >= 0 && selectedToken < displayedTrace.tokens.length
      ? displayedTrace.tokens[selectedToken]
      : null;

  return (
    <div className="studio-backdrop min-h-screen flex flex-col">
      {/* Top Studio Navigation Bar */}
      <header className="sticky top-0 z-30 border-b studio-divider backdrop-blur-xl bg-[var(--bg-surface)]">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-3">
          {/* Brand Logo */}
          <div className="flex items-center gap-2.5 min-w-0">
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
              <p className="text-[11px] text-studio-muted hidden 2xl:block">
                MoE Routing Inspector &amp; SteerMoE Workbench
              </p>
            </div>
          </div>

          {/* Center 5-Tab Segmented Control */}
          <nav
            className="hidden xl:flex items-center gap-1 p-1 rounded-xl studio-card-elevated"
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
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium whitespace-nowrap transition cursor-pointer ${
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

          {/* Right Controls: Import Trace JSON + Mode Switcher + Theme Toggle */}
          <div className="flex items-center gap-2 shrink-0">
            {/* Import Trace JSON CTA */}
            <button
              type="button"
              onClick={() => setShowImportModal(true)}
              className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium border transition cursor-pointer ${
                isImportedMode
                  ? "bg-indigo-500/20 border-indigo-500/45 text-indigo-300"
                  : "studio-input text-studio-secondary hover:text-studio-primary hover:border-indigo-500/45"
              }`}
              title="Import any MixtureKit routing trace JSON locally in your browser"
            >
              <Upload className="w-3.5 h-3.5 text-indigo-400" />
              <span className="hidden sm:inline">Import Trace JSON</span>
            </button>

            {/* Instant Demo vs Live API Mode Toggle */}
            <div className="inline-flex items-center rounded-xl p-0.5 studio-card-elevated text-xs">
              <button
                type="button"
                onClick={() => {
                  setImportedTrace(null);
                  setImportedLabel(null);
                  setIsDemoMode(true);
                  resetInspectorInteractionState();
                }}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg font-medium transition cursor-pointer ${
                  isDemoMode && !isImportedMode
                    ? "bg-amber-500/20 text-amber-400 border border-amber-500/35"
                    : "text-studio-secondary hover:text-studio-primary"
                }`}
              >
                <Sparkles className="w-3 h-3" />
                <span className="hidden md:inline">Instant Demo</span>
                <span className="md:hidden">Demo</span>
              </button>

              <button
                type="button"
                onClick={() => {
                  if (backendConnected) {
                    setImportedTrace(null);
                    setImportedLabel(null);
                    setIsDemoMode(false);
                    resetInspectorInteractionState();
                  }
                }}
                disabled={!backendConnected}
                title={
                  backendConnected
                    ? "Connected to MixtureKit Studio API"
                    : "Start MixtureKit Studio API (`mixturekit studio`) to trace live models"
                }
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg font-medium transition ${
                  !isDemoMode && !isImportedMode && backendConnected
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
        <div className="xl:hidden border-t studio-divider px-4 py-2 flex items-center gap-1.5 overflow-x-auto">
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
        {/* Global Model / Demo / Imported Trace Selector Ribbon */}
        <section className="studio-card rounded-2xl p-4">
          {isImportedMode ? (
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2.5 min-w-0">
                <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-semibold bg-indigo-500/18 text-indigo-300 border border-indigo-500/35">
                  <FileJson className="w-3.5 h-3.5" />
                  <span>Imported Trace</span>
                </span>
                <span className="text-sm font-semibold text-studio-primary truncate max-w-[320px]">
                  {importedLabel ?? "trace.json"}
                </span>
                {activeAdapter && (
                  <span className="inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-mono bg-emerald-500/12 text-emerald-400 border border-emerald-500/25">
                    adapter: {activeAdapter}
                  </span>
                )}
                <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-[11px] font-mono studio-card-elevated text-studio-secondary">
                  {architecturePillText}
                </span>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setShowImportModal(true)}
                  className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium studio-input text-studio-secondary hover:text-studio-primary transition cursor-pointer"
                >
                  <Upload className="w-3.5 h-3.5" />
                  <span>Load Another</span>
                </button>
                <button
                  type="button"
                  onClick={handleClearImportedTrace}
                  className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium bg-rose-500/12 text-rose-400 border border-rose-500/30 hover:bg-rose-500/20 transition cursor-pointer"
                  title="Clear imported trace and return to Demo/Live mode"
                >
                  <X className="w-3.5 h-3.5" />
                  <span>Exit Imported</span>
                </button>
              </div>
            </div>
          ) : isDemoMode ? (
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-semibold text-amber-400 inline-flex items-center gap-1.5 mr-1">
                  <Sparkles className="w-3.5 h-3.5" />
                  Instant Demo Presets:
                </span>
                {DEMO_PRESETS.map((preset) => {
                  const selected = preset.id === activeDemo.id;
                  const expertCount = preset.trace.experts.length;
                  const isLargeMoE = expertCount >= 16;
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
                      {isLargeMoE ? (
                        <span className="inline-flex items-center px-1.5 py-0.5 rounded-md text-[10px] font-mono font-bold bg-violet-500/20 text-violet-300 border border-violet-500/40">
                          {expertCount}E
                        </span>
                      ) : (
                        <span className="text-[10px] font-mono opacity-75">
                          {preset.subtitle}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {activeAdapter && (
                  <span className="inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-mono bg-emerald-500/12 text-emerald-400 border border-emerald-500/25">
                    adapter: {activeAdapter}
                  </span>
                )}
                <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-[11px] font-mono studio-card-elevated text-studio-secondary">
                  {architecturePillText}
                </span>
                <span className="text-[11px] text-studio-muted hidden xl:inline">
                  {activeDemo.description}
                </span>
              </div>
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
                  placeholder="e.g. allenai/OLMoE-1B-7B-0924 or models_merge/qwen3-btx"
                  className="studio-input w-full rounded-xl px-3 py-2 text-xs font-mono"
                />
              </div>

              <div className="w-32">
                <label className="block text-[10px] font-semibold uppercase tracking-wider text-studio-muted mb-1">
                  Device
                </label>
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

              <div className="flex flex-wrap items-center gap-2 self-end pb-1.5">
                {activeAdapter && (
                  <span className="inline-flex items-center px-2.5 py-1 rounded-full text-[11px] font-mono bg-emerald-500/12 text-emerald-400 border border-emerald-500/25">
                    adapter: {activeAdapter}
                  </span>
                )}
                <span className="inline-flex items-center px-2.5 py-1 rounded-full text-[11px] font-mono studio-card-elevated text-studio-secondary">
                  {architecturePillText}
                </span>
                {health?.loaded_models && health.loaded_models.length > 0 && (
                  <div className="flex items-center gap-1.5 text-[11px] text-emerald-400">
                    <Cpu className="w-3.5 h-3.5" />
                    <span className="font-mono">{health.loaded_models.length} loaded</span>
                  </div>
                )}
              </div>
            </div>
          )}
        </section>

        {/* TAB 1: Routing Inspector */}
        {activeTab === "inspector" && (
          <div className="space-y-5">
            {/* Prompt Bar (Live API editable + Demo Prompt quick pills) */}
            {!isClientSteerMode && (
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

            {/* 3-Way Inspector View Switcher Bar */}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div
                className="inline-flex flex-wrap items-center gap-1 p-1 rounded-xl studio-card"
                role="tablist"
                aria-label="Routing inspector visualization mode"
              >
                {INSPECTOR_VIEWS.map((view) => {
                  const Icon = view.icon;
                  const active = inspectorView === view.id;
                  return (
                    <button
                      key={view.id}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      onClick={() => setInspectorView(view.id)}
                      className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-medium transition cursor-pointer ${
                        active
                          ? "bg-indigo-600 text-white shadow-sm shadow-indigo-600/30"
                          : "text-studio-secondary hover:text-studio-primary"
                      }`}
                    >
                      <Icon className="w-3.5 h-3.5" />
                      <span>{view.label}</span>
                    </button>
                  );
                })}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {/* Active Token Quick-Jump Pill (jumps straight from Matrix into Token Flow) */}
                {selectedToken !== null && selectedTokenPreview !== null && (
                  <div className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1 text-xs studio-card border border-sky-500/35">
                    <span className="font-mono text-sky-400 font-semibold">
                      #{selectedToken}
                    </span>
                    <span className="font-mono text-studio-primary max-w-[110px] truncate">
                      {selectedTokenPreview === " "
                        ? "␣"
                        : JSON.stringify(selectedTokenPreview)}
                    </span>
                    {inspectorView !== "flow" && (
                      <button
                        type="button"
                        onClick={() => setInspectorView("flow")}
                        className="inline-flex items-center gap-1 ml-1 px-2 py-0.5 rounded-md bg-indigo-600 hover:bg-indigo-500 text-white text-[11px] font-medium transition cursor-pointer"
                      >
                        <span>Token Flow</span>
                        <ArrowRight className="w-3 h-3" />
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => setSelectedToken(null)}
                      className="p-0.5 rounded text-studio-muted hover:text-studio-primary transition cursor-pointer"
                      aria-label="Clear selected token"
                    >
                      <X className="w-3 h-3" />
                    </button>
                  </div>
                )}

                {inspectorView !== "ribbon" && (
                  <ExportCardButton
                    trace={displayedTrace}
                    modelLabel={activeModelLabel}
                    selectedLayer={selectedLayer}
                  />
                )}
              </div>
            </div>

            {/* Active Inspector View: Ribbon | 2D Matrix | Token Flow */}
            {inspectorView === "ribbon" && (
              <TokenRibbon
                trace={displayedTrace}
                theme={theme}
                selectedLayer={selectedLayer}
                onSelectLayer={setSelectedLayer}
                title={activeModelLabel}
                subtitle={
                  isImportedMode
                    ? `Imported trace JSON · ${architecturePillText} · 0ms client-side scrubbing & steering`
                    : isDemoMode
                      ? `Interactive 60fps trace · ${architecturePillText} · Drag the layer scrubber or adjust SteerMoE sliders below`
                      : `Live router trace on ${device.toUpperCase()} · ${
                          activeAdapter ? `adapter: ${activeAdapter} · ` : ""
                        }${architecturePillText}`
                }
                actions={
                  <ExportCardButton
                    trace={displayedTrace}
                    modelLabel={activeModelLabel}
                    selectedLayer={selectedLayer}
                  />
                }
              />
            )}

            {inspectorView === "matrix" && (
              <RoutingMatrixCanvas
                trace={displayedTrace}
                theme={theme}
                selectedLayer={selectedLayer}
                selectedToken={selectedToken}
                onSelectLayer={setSelectedLayer}
                onSelectToken={setSelectedToken}
              />
            )}

            {inspectorView === "flow" && (
              <TokenFlowView
                trace={displayedTrace}
                theme={theme}
                selectedToken={selectedToken}
                onSelectToken={setSelectedToken}
                selectedLayer={selectedLayer}
                onSelectLayer={setSelectedLayer}
              />
            )}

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
                  isDemoMode={isClientSteerMode}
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

        {/* TAB 2: Live Generation */}
        {activeTab === "generate" && (
          <LiveGenerateView
            isDemoMode={isClientSteerMode}
            backendConnected={backendConnected}
            modelId={modelId}
            device={device}
            defaultPrompt={isImportedMode ? baseTrace.tokens.join("") : prompt}
            steering={steering}
            disabledExperts={disabledExperts}
            theme={theme}
            demoTrace={baseTrace}
            onGenerate={handleTraceGeneration}
          />
        )}

        {/* TAB 3: Compare & Diff */}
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

        {/* TAB 4: Corpus Heatmap */}
        {activeTab === "corpus" && (
          <CorpusView
            isDemoMode={isDemoMode}
            activeDemo={activeDemo}
            modelId={modelId}
            device={device}
            theme={theme}
          />
        )}

        {/* TAB 5: SteerMoE Discovery */}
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

      {/* Trace JSON Dropzone Modal */}
      {showImportModal && (
        <TraceDropzone
          onImportTrace={handleImportTrace}
          onClose={() => setShowImportModal(false)}
        />
      )}
    </div>
  );
};

export default App;
