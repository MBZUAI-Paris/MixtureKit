export type ThemeMode = "dark" | "light";

export type StudioTab = "inspector" | "generate" | "compare" | "corpus" | "discover";

export interface DemoPrompt {
  label: string;
  text: string;
}

export interface HealthResponse {
  status: string;
  version: string;
  default_model: string | null;
  compare_model: string | null;
  device: string;
  available_devices: string[];
  lock_model: boolean;
  demo_prompts: DemoPrompt[];
  loaded_models: string[];
  adapters?: string[];
}

export interface TraceSummary {
  method?: string;
  num_tokens?: number;
  num_layers?: number;
  experts?: string[];
  expert_share: Record<string, number>;
  expert_load?: Record<string, number>;
  mean_entropy: number;
  layer_entropy: Record<string, number>;
  load_imbalance_cv: number;
  dead_experts: string[];
  coactivation_matrix: number[][];
}

export interface TraceResponse {
  method: string;
  tokens: string[];
  experts: string[];
  layer_names: string[];
  /** Shape: [num_layers][num_tokens][num_experts] */
  layers: number[][][];
  /** Shape: [num_tokens][num_experts] */
  mean_weights: number[][];
  /** Shape: [num_layers][num_experts] */
  layer_load: number[][];
  summary: TraceSummary;
  html: string;
  adapter?: string;
}

export interface GenerationTraceResponse {
  prompt: string;
  generated_text: string;
  prompt_token_count: number;
  generated_token_count: number;
  trace: TraceResponse;
  adapter?: string;
}

export interface RoutingDiff {
  num_tokens: number;
  tokens?: string[];
  flipped_tokens: number;
  flip_rate: number;
  flipped_indices: number[];
  entropy_before: number;
  entropy_after: number;
  entropy_delta: number;
  load_imbalance_cv_before: number;
  load_imbalance_cv_after: number;
  load_imbalance_cv_delta: number;
  dead_experts_before: string[];
  dead_experts_after: string[];
  recovered_experts: string[];
  expert_share_before: Record<string, number>;
  expert_share_after: Record<string, number>;
}

export interface CompareResponse {
  trace_a: TraceResponse;
  trace_b: TraceResponse;
  diff: RoutingDiff;
  compare_html: string;
}

export interface CorpusPerPrompt {
  index: number;
  label: string;
  prompt: string;
  num_tokens: number;
  mean_entropy: number;
  dominant_expert: string;
  expert_share: Record<string, number>;
}

export interface CorpusSummary {
  method: string;
  num_prompts: number;
  total_tokens: number;
  experts: string[];
  expert_share: Record<string, number>;
  mean_entropy: number;
  domain_purity: number;
  dead_experts: string[];
  specialization_matrix: Record<string, Record<string, number>>;
  coactivation_matrix: number[][];
  per_prompt: CorpusPerPrompt[];
}

export interface CorpusResponse {
  summary: CorpusSummary;
  report_html: string;
}

export interface SteerGenerateResponse {
  prompt: string;
  baseline_text: string;
  steered_text: string;
  routing_diff: RoutingDiff;
  baseline_share: number[] | Record<string, number>;
  steered_share: number[] | Record<string, number>;
}

export interface DiscoveryRecord {
  layer: string;
  layer_index: number;
  expert_index: number;
  expert: string;
  positive_mean: number;
  negative_mean: number;
  delta: number;
  z_score: number;
}

export interface DiscoverResponse {
  experts: string[];
  num_layers: number;
  num_positive: number;
  num_negative: number;
  top_positive_experts: DiscoveryRecord[];
  top_negative_experts: DiscoveryRecord[];
  global_disparity: Record<string, number>;
  suggested_steering: Record<string, number>;
}

export interface DemoPreset {
  id: string;
  name: string;
  subtitle: string;
  modelId: string;
  prompt: string;
  description: string;
  trace: TraceResponse;
  compareBeforeLabel: string;
  compareAfterLabel: string;
  compareBeforeTrace: TraceResponse;
  corpusPromptsText: string;
  discoverPreset: {
    label: string;
    positive: string[];
    negative: string[];
  };
}
