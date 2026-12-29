import type {
  CompareResponse,
  CorpusResponse,
  DiscoverResponse,
  GenerationTraceResponse,
  HealthResponse,
  SteerGenerateResponse,
  TraceResponse,
} from "./types";

async function postJson<T>(path: string, body: Record<string, unknown>): Promise<T> {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const err = (await response.json()) as { detail?: string; error?: string; message?: string };
      detail = err.detail || err.error || err.message || detail;
    } catch {
      const text = await response.text().catch(() => "");
      if (text) detail = text.slice(0, 240);
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 3500);
  try {
    const response = await fetch("/api/health", { signal: controller.signal });
    if (!response.ok) {
      throw new Error(`Health check failed (${response.status})`);
    }
    return (await response.json()) as HealthResponse;
  } finally {
    clearTimeout(timer);
  }
}

export interface TraceRequestPayload {
  model_id: string;
  text: string;
  device?: string;
  steering?: Record<number, number>;
  layer_steering?: Record<number, Record<number, number>>;
  disabled_experts?: number[];
  max_length?: number;
}

export function fetchTrace(payload: TraceRequestPayload): Promise<TraceResponse> {
  return postJson<TraceResponse>("/api/trace", payload as unknown as Record<string, unknown>);
}

export interface TraceGenerationPayload {
  model_id: string;
  prompt: string;
  device?: string;
  max_new_tokens?: number;
  temperature?: number;
  steering?: Record<number, number>;
  layer_steering?: Record<number, Record<number, number>>;
  disabled_experts?: number[];
}

export function fetchTraceGeneration(
  payload: TraceGenerationPayload
): Promise<GenerationTraceResponse> {
  return postJson<GenerationTraceResponse>(
    "/api/trace-generation",
    payload as unknown as Record<string, unknown>
  );
}

export interface CompareRequestPayload {
  model_a: string;
  model_b: string;
  text: string;
  device?: string;
}

export function fetchCompare(payload: CompareRequestPayload): Promise<CompareResponse> {
  return postJson<CompareResponse>("/api/compare", payload as unknown as Record<string, unknown>);
}

export interface CorpusRequestPayload {
  model_id: string;
  prompts_by_domain: Record<string, string[]>;
  device?: string;
}

export function fetchCorpus(payload: CorpusRequestPayload): Promise<CorpusResponse> {
  return postJson<CorpusResponse>("/api/corpus", payload as unknown as Record<string, unknown>);
}

export interface SteerGeneratePayload {
  model_id: string;
  prompt: string;
  steering?: Record<number, number>;
  disabled_experts?: number[];
  max_new_tokens?: number;
  device?: string;
}

export function fetchSteerGenerate(payload: SteerGeneratePayload): Promise<SteerGenerateResponse> {
  return postJson<SteerGenerateResponse>(
    "/api/steer/generate",
    payload as unknown as Record<string, unknown>
  );
}

export interface DiscoverRequestPayload {
  model_id: string;
  positive_prompts: string[];
  negative_prompts: string[];
  top_n?: number;
  device?: string;
}

export function fetchDiscover(payload: DiscoverRequestPayload): Promise<DiscoverResponse> {
  return postJson<DiscoverResponse>("/api/steer/discover", payload as unknown as Record<string, unknown>);
}
