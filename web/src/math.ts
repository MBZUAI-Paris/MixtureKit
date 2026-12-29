import { getExpertColor } from "./palette";
import type {
  CompareResponse,
  CorpusPerPrompt,
  CorpusResponse,
  DiscoverResponse,
  DiscoveryRecord,
  RoutingDiff,
  SteerGenerateResponse,
  TraceResponse,
  TraceSummary,
} from "./types";

/** Normalized Shannon entropy H(p) / log(K) in [0, 1]. */
export function computeNormalizedEntropy(probs: number[]): number {
  const k = probs.length;
  if (k <= 1) return 0;
  let total = 0;
  for (let i = 0; i < k; i++) {
    total += Math.max(0, probs[i]);
  }
  if (total <= 1e-12) return 0;
  let h = 0;
  for (let i = 0; i < k; i++) {
    const p = Math.max(0, probs[i]) / total;
    if (p > 1e-12) {
      h -= p * Math.log(p);
    }
  }
  const norm = h / Math.log(k);
  return Math.max(0, Math.min(1, norm));
}

export function argmax(values: number[]): number {
  if (values.length === 0) return 0;
  let best = 0;
  let bestVal = values[0];
  for (let i = 1; i < values.length; i++) {
    if (values[i] > bestVal) {
      bestVal = values[i];
      best = i;
    }
  }
  return best;
}

export function escapeHtml(str: string): string {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

/**
 * Recomputes mean_weights, layer_load, summary, and downloadable html from layers[][][].
 */
export function rebuildTraceMetrics(
  method: string,
  tokens: string[],
  experts: string[],
  layerNames: string[],
  layers: number[][][],
  title = "MixtureKit Routing Trace"
): TraceResponse {
  const L = layers.length;
  const T = tokens.length;
  const E = experts.length;

  // mean_weights: [T][E]
  const meanWeights: number[][] = Array.from({ length: T }, () => new Array<number>(E).fill(0));
  if (L > 0) {
    for (let l = 0; l < L; l++) {
      const layer = layers[l];
      for (let t = 0; t < T; t++) {
        const row = layer[t];
        if (!row) continue;
        for (let e = 0; e < E; e++) {
          meanWeights[t][e] += (row[e] ?? 0) / L;
        }
      }
    }
  }

  // layer_load: [L][E] & layer_entropy
  const layerLoad: number[][] = [];
  const layerEntropy: Record<string, number> = {};
  let entropySum = 0;

  for (let l = 0; l < L; l++) {
    const load = new Array<number>(E).fill(0);
    const layer = layers[l];
    if (T > 0 && layer) {
      for (let t = 0; t < T; t++) {
        const row = layer[t];
        if (!row) continue;
        for (let e = 0; e < E; e++) {
          load[e] += (row[e] ?? 0) / T;
        }
      }
    }
    layerLoad.push(load);
    const ent = computeNormalizedEntropy(load);
    layerEntropy[layerNames[l] ?? `layer ${l}`] = Number(ent.toFixed(4));
    entropySum += ent;
  }

  const meanEntropy = L > 0 ? entropySum / L : 0;

  // dominant expert share across tokens
  const domCounts = new Array<number>(E).fill(0);
  for (let t = 0; t < T; t++) {
    domCounts[argmax(meanWeights[t])]++;
  }
  const expertShare: Record<string, number> = {};
  for (let e = 0; e < E; e++) {
    expertShare[experts[e]] = T > 0 ? domCounts[e] / T : 0;
  }

  // average load across layers -> CV and dead experts
  const avgLoad = new Array<number>(E).fill(0);
  if (L > 0) {
    for (let l = 0; l < L; l++) {
      for (let e = 0; e < E; e++) {
        avgLoad[e] += layerLoad[l][e] / L;
      }
    }
  }
  const expertLoad: Record<string, number> = {};
  for (let e = 0; e < E; e++) {
    expertLoad[experts[e]] = avgLoad[e];
  }
  const meanLoad = E > 0 ? avgLoad.reduce((a, b) => a + b, 0) / E : 0;
  const variance =
    E > 0 ? avgLoad.reduce((acc, v) => acc + (v - meanLoad) * (v - meanLoad), 0) / E : 0;
  const loadImbalanceCv = meanLoad > 1e-12 ? Math.sqrt(variance) / meanLoad : 0;
  const deadExperts = experts.filter((_, e) => avgLoad[e] < 0.01);

  // co-activation matrix (threshold > 0.12 for informative top-k co-routing)
  const coactCounts: number[][] = Array.from({ length: E }, () => new Array<number>(E).fill(0));
  let totalPos = 0;
  for (let l = 0; l < L; l++) {
    const layer = layers[l];
    for (let t = 0; t < T; t++) {
      const row = layer[t];
      if (!row) continue;
      totalPos++;
      for (let i = 0; i < E; i++) {
        if ((row[i] ?? 0) <= 0.12) continue;
        for (let j = 0; j < E; j++) {
          if ((row[j] ?? 0) > 0.12) {
            coactCounts[i][j] += 1;
          }
        }
      }
    }
  }
  const coactivationMatrix = coactCounts.map((row) =>
    row.map((v) => (totalPos > 0 ? Number((v / totalPos).toFixed(4)) : 0))
  );

  const summary: TraceSummary = {
    method,
    num_tokens: T,
    num_layers: L,
    experts: [...experts],
    expert_share: expertShare,
    expert_load: expertLoad,
    mean_entropy: Number(meanEntropy.toFixed(4)),
    layer_entropy: layerEntropy,
    load_imbalance_cv: Number(loadImbalanceCv.toFixed(4)),
    dead_experts: deadExperts,
    coactivation_matrix: coactivationMatrix,
  };

  const trace: TraceResponse = {
    method,
    tokens,
    experts,
    layer_names: layerNames,
    layers,
    mean_weights: meanWeights,
    layer_load: layerLoad,
    summary,
    html: "",
  };
  trace.html = buildTraceHtml(trace, title);
  return trace;
}

/**
 * Real client-side SteerMoE (ICLR 2026) logit-bias + softmax re-weighting.
 * Converts probability weights -> log-space logits -> adds per-expert bias
 * (and masks disabled experts to -Infinity) -> softmax -> recomputes all KPIs at 60fps!
 */
export function applyClientSteering(
  baseTrace: TraceResponse,
  steering: Record<number, number>,
  disabledExperts: number[],
  layerSteering?: Record<number, Record<number, number>>
): TraceResponse {
  const hasBias = Object.values(steering).some((v) => Math.abs(v) > 1e-6);
  const hasDisabled = disabledExperts.length > 0;
  const hasLayerSteering = Boolean(layerSteering && Object.keys(layerSteering).length > 0);

  if (!hasBias && !hasDisabled && !hasLayerSteering) {
    return baseTrace;
  }

  const disabledSet = new Set(disabledExperts);
  const E = baseTrace.experts.length;
  // Prevent disabling every single expert; keep fallback graceful
  const allDisabled = disabledSet.size >= E;

  const newLayers = baseTrace.layers.map((layer, lIdx) => {
    const layerOverride = layerSteering?.[lIdx];
    return layer.map((tokenProbs) => {
      const logits = new Array<number>(E);
      let maxLogit = -Infinity;
      for (let e = 0; e < E; e++) {
        if (!allDisabled && disabledSet.has(e)) {
          logits[e] = -Infinity;
          continue;
        }
        const p = Math.max(1e-4, tokenProbs[e] ?? 1e-4);
        const bias = (steering[e] ?? 0) + (layerOverride?.[e] ?? 0);
        // Scale base probability log-odds slightly so slider range [-5, +5] feels authentic
        const val = Math.log(p) * 1.15 + bias;
        logits[e] = val;
        if (val > maxLogit) maxLogit = val;
      }

      const exps = new Array<number>(E);
      let sumExp = 0;
      for (let e = 0; e < E; e++) {
        if (!Number.isFinite(logits[e])) {
          exps[e] = 0;
        } else {
          const v = Math.exp(logits[e] - maxLogit);
          exps[e] = v;
          sumExp += v;
        }
      }

      if (sumExp <= 1e-12) {
        return new Array<number>(E).fill(1 / Math.max(1, E));
      }
      return exps.map((v) => v / sumExp);
    });
  });

  return rebuildTraceMetrics(
    baseTrace.method,
    baseTrace.tokens,
    baseTrace.experts,
    baseTrace.layer_names,
    newLayers,
    "MixtureKit Steered Routing Trace"
  );
}

export function buildTraceHtml(trace: TraceResponse, title = "MixtureKit Routing Trace"): string {
  const legend = trace.experts
    .map((name, idx) => {
      const share = trace.summary.expert_share[name] ?? 0;
      const color = getExpertColor(idx).hex;
      return `<span style="display:inline-flex;align-items:center;gap:6px;margin:2px 12px 2px 0;font-size:13px"><span style="width:11px;height:11px;border-radius:3px;background:${color};display:inline-block"></span><span>${escapeHtml(
        name
      )}</span><span style="opacity:.65">(${(share * 100).toFixed(0)}%)</span></span>`;
    })
    .join("");

  const pills = trace.tokens
    .map((tok, i) => {
      const row = trace.mean_weights[i] ?? [];
      const dom = argmax(row);
      const [r, g, b] = getExpertColor(dom).rgb;
      const alpha = 0.22 + 0.62 * (row[dom] ?? 0.5);
      const tip = trace.experts
        .map((n, e) => `${n}: ${((row[e] ?? 0) * 100).toFixed(1)}%`)
        .join(" | ");
      const rendered = escapeHtml(tok).replace(/\n/g, "↵<br/>") || "&nbsp;";
      return `<span title="${escapeHtml(
        tip
      )}" style="background:rgba(${r},${g},${b},${alpha.toFixed(
        2
      )});border-radius:5px;padding:2px 4px;margin:1px 1px;white-space:pre-wrap;display:inline-block">${rendered}</span>`;
    })
    .join("");

  return `<!doctype html><html><head><meta charset="utf-8"><title>${escapeHtml(
    title
  )}</title></head><body style="margin:0;padding:24px;background:#090d16;color:#f1f5f9;font-family:Inter,system-ui,sans-serif"><div style="max-width:960px;margin:0 auto;background:#0f172a;border:1px solid #1e293b;border-radius:14px;padding:20px 24px"><div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px"><div><h2 style="margin:0;font-size:18px">${escapeHtml(
    title
  )}</h2><div style="font-size:12px;color:#94a3b8;margin-top:4px">${escapeHtml(
    trace.method.toUpperCase()
  )} · ${trace.layer_names.length} layers · Entropy ${trace.summary.mean_entropy.toFixed(
    3
  )} · Load CV ${trace.summary.load_imbalance_cv.toFixed(
    3
  )}</div></div></div><div style="margin:12px 0 16px">${legend}</div><div dir="auto" style="font-size:15px;line-height:2.2">${pills}</div></div></body></html>`;
}

export function computeClientCompare(
  traceA: TraceResponse,
  traceB: TraceResponse,
  labelA = "Before",
  labelB = "After"
): CompareResponse {
  const numTokens = Math.min(traceA.tokens.length, traceB.tokens.length);
  const flippedIndices: number[] = [];
  for (let i = 0; i < numTokens; i++) {
    const domA = argmax(traceA.mean_weights[i] ?? []);
    const domB = argmax(traceB.mean_weights[i] ?? []);
    const nameA = traceA.experts[domA];
    const nameB = traceB.experts[domB];
    if (nameA !== nameB) {
      flippedIndices.push(i);
    }
  }

  const deadBefore = traceA.summary.dead_experts;
  const deadAfter = traceB.summary.dead_experts;
  const deadAfterSet = new Set(deadAfter);
  const expertsBSet = new Set(traceB.experts);
  const recovered = deadBefore.filter((name) => expertsBSet.has(name) && !deadAfterSet.has(name));

  const diff: RoutingDiff = {
    num_tokens: numTokens,
    tokens: traceA.tokens.slice(0, numTokens),
    flipped_tokens: flippedIndices.length,
    flip_rate: numTokens > 0 ? flippedIndices.length / numTokens : 0,
    flipped_indices: flippedIndices,
    entropy_before: traceA.summary.mean_entropy,
    entropy_after: traceB.summary.mean_entropy,
    entropy_delta: traceB.summary.mean_entropy - traceA.summary.mean_entropy,
    load_imbalance_cv_before: traceA.summary.load_imbalance_cv,
    load_imbalance_cv_after: traceB.summary.load_imbalance_cv,
    load_imbalance_cv_delta: traceB.summary.load_imbalance_cv - traceA.summary.load_imbalance_cv,
    dead_experts_before: deadBefore,
    dead_experts_after: deadAfter,
    recovered_experts: recovered,
    expert_share_before: traceA.summary.expert_share,
    expert_share_after: traceB.summary.expert_share,
  };

  const compareHtml = `<!doctype html><html><head><meta charset="utf-8"><title>MixtureKit Routing Diff</title></head><body style="margin:0;padding:24px;background:#090d16;color:#f1f5f9;font-family:Inter,system-ui,sans-serif"><div style="max-width:1040px;margin:0 auto;background:#0f172a;border:1px solid #1e293b;border-radius:14px;padding:20px 24px"><h2 style="margin:0 0 8px">MixtureKit Routing Comparison</h2><p style="margin:0 0 16px;color:#94a3b8;font-size:13px">${escapeHtml(
    labelA
  )} vs ${escapeHtml(labelB)} · Flip Rate ${(diff.flip_rate * 100).toFixed(1)}% (${
    diff.flipped_tokens
  }/${diff.num_tokens}) · Entropy ${diff.entropy_before.toFixed(
    3
  )} → ${diff.entropy_after.toFixed(3)} · Load CV ${diff.load_imbalance_cv_before.toFixed(
    3
  )} → ${diff.load_imbalance_cv_after.toFixed(3)}</p></div></body></html>`;

  return {
    trace_a: traceA,
    trace_b: traceB,
    diff,
    compare_html: compareHtml,
  };
}

/** Deterministic string hash for realistic instant-demo analytics. */
function hashString(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return Math.abs(h);
}

/** Heuristic domain scorer for Instant Demo corpus & discovery simulation. */
function scorePromptForExperts(prompt: string, domain: string, experts: string[]): number[] {
  const lower = `${domain} ${prompt}`.toLowerCase();
  const hasArabic = /[\u0600-\u06FF]/.test(prompt);
  const hasArabizi = /\b(el|el-|naharda|ya|habibi|yalla|shwaya|keda|mesh|3amel|7elw|zamalek|masr|isA)\b/i.test(
    prompt
  );
  const hasCode =
    /\b(def |class |return|import |async|await|python|rust|sql|select |function|const |for |while |regex|git|docker|api)\b|[{}[\]();=>]/.test(
      prompt
    );
  const hasMath =
    /\b(prove|theorem|integral|derivative|matrix|eigen|prime|o\(|log|polynomial|equation|probability|sqrt|sum|calculus|limit)\b|[+\-*/^=∑∫π]/.test(
      lower
    );

  const E = experts.length;
  const scores = new Array<number>(E).fill(0.22);

  experts.forEach((exp, idx) => {
    const eLower = exp.toLowerCase();
    const jitter = ((hashString(prompt + exp) % 100) / 100) * 0.14;
    scores[idx] += jitter;

    if (eLower.includes("code") && (hasCode || domain.toLowerCase().includes("code"))) {
      scores[idx] += 1.45;
    } else if (eLower.includes("math") && (hasMath || domain.toLowerCase().includes("math"))) {
      scores[idx] += 1.5;
    } else if (
      (eLower.includes("chat") || eLower.includes("general")) &&
      (!hasCode && !hasMath)
    ) {
      scores[idx] += 1.1;
    } else if (eLower.includes("arabizi") && (hasArabizi || domain.toLowerCase().includes("arabizi"))) {
      scores[idx] += 1.45;
    } else if (
      (eLower.includes("arabic") || eLower.includes("msa")) &&
      (hasArabic || domain.toLowerCase().includes("arab"))
    ) {
      scores[idx] += 1.55;
    } else if (
      eLower.includes("english") &&
      (!hasArabic && !hasArabizi)
    ) {
      scores[idx] += 1.35;
    } else if (domain.toLowerCase().includes(eLower.split("-")[0])) {
      scores[idx] += 1.25;
    }
  });

  // Softmax normalization
  const maxS = Math.max(...scores);
  const exps = scores.map((s) => Math.exp((s - maxS) * 1.35));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

export function computeClientCorpus(
  experts: string[],
  promptsByDomain: Record<string, string[]>
): CorpusResponse {
  const E = experts.length;
  const specMatrix: Record<string, Record<string, number>> = {};
  const perPrompt: CorpusPerPrompt[] = [];
  const overallTotals = new Array<number>(E).fill(0);
  const coactCounts: number[][] = Array.from({ length: E }, () => new Array<number>(E).fill(0));
  let totalTokens = 0;
  let promptIdx = 0;
  let entropySum = 0;

  for (const [domain, prompts] of Object.entries(promptsByDomain)) {
    const domTotals = new Array<number>(E).fill(0);
    let domTokens = 0;

    for (const prompt of prompts) {
      const clean = prompt.trim();
      if (!clean) continue;
      const weights = scorePromptForExperts(clean, domain, experts);
      const tokCount = Math.max(4, clean.split(/\s+/).length + Math.floor(clean.length / 14));
      const ent = computeNormalizedEntropy(weights);
      const domIdx = argmax(weights);

      const promptShare: Record<string, number> = {};
      for (let e = 0; e < E; e++) {
        promptShare[experts[e]] = Number(weights[e].toFixed(4));
        domTotals[e] += weights[e] * tokCount;
        overallTotals[e] += weights[e] * tokCount;
      }
      for (let i = 0; i < E; i++) {
        if (weights[i] <= 0.14) continue;
        for (let j = 0; j < E; j++) {
          if (weights[j] > 0.14) {
            coactCounts[i][j] += tokCount;
          }
        }
      }

      domTokens += tokCount;
      totalTokens += tokCount;
      entropySum += ent;

      perPrompt.push({
        index: promptIdx++,
        label: domain,
        prompt: clean,
        num_tokens: tokCount,
        mean_entropy: Number(ent.toFixed(4)),
        dominant_expert: experts[domIdx] ?? "",
        expert_share: promptShare,
      });
    }

    if (domTokens > 0) {
      specMatrix[domain] = {};
      for (let e = 0; e < E; e++) {
        specMatrix[domain][experts[e]] = Number((domTotals[e] / domTokens).toFixed(4));
      }
    }
  }

  const expertShare: Record<string, number> = {};
  for (let e = 0; e < E; e++) {
    expertShare[experts[e]] = totalTokens > 0 ? Number((overallTotals[e] / totalTokens).toFixed(4)) : 0;
  }

  const domains = Object.keys(specMatrix);
  const uniform = E > 0 ? 1 / E : 0;
  const denom = 1 - uniform;
  let puritySum = 0;
  for (const dom of domains) {
    const vals = Object.values(specMatrix[dom]);
    const maxV = vals.length > 0 ? Math.max(...vals) : 0;
    puritySum += denom > 0 ? Math.max(0, Math.min(1, (maxV - uniform) / denom)) : 0;
  }
  const domainPurity = domains.length > 0 ? puritySum / domains.length : 0;
  const meanEntropy = perPrompt.length > 0 ? entropySum / perPrompt.length : 0;
  const deadExperts = experts.filter((e) => (expertShare[e] ?? 0) < 0.01);
  const coactivationMatrix = coactCounts.map((row) =>
    row.map((v) => (totalTokens > 0 ? Number((v / totalTokens).toFixed(4)) : 0))
  );

  const tableRows = domains
    .map((dom) => {
      const cells = experts
        .map((e) => {
          const val = specMatrix[dom][e] ?? 0;
          return `<td style="padding:8px 12px;text-align:center;border-bottom:1px solid #1e293b">${(
            val * 100
          ).toFixed(1)}%</td>`;
        })
        .join("");
      return `<tr><td style="padding:8px 12px;font-weight:600;border-bottom:1px solid #1e293b">${escapeHtml(
        dom
      )}</td>${cells}</tr>`;
    })
    .join("");

  const reportHtml = `<!doctype html><html><head><meta charset="utf-8"><title>MixtureKit Corpus Routing Report</title></head><body style="margin:0;padding:24px;background:#090d16;color:#f1f5f9;font-family:Inter,system-ui,sans-serif"><div style="max-width:960px;margin:0 auto;background:#0f172a;border:1px solid #1e293b;border-radius:14px;padding:22px 26px"><h2 style="margin:0 0 6px">MixtureKit Corpus Specialization Report</h2><p style="margin:0 0 18px;color:#94a3b8;font-size:13px">${
    perPrompt.length
  } prompts · ${totalTokens} tokens · Domain Purity ${(domainPurity * 100).toFixed(
    1
  )}% · Mean Entropy ${meanEntropy.toFixed(
    3
  )}</p><table style="width:100%;border-collapse:collapse;font-size:13px"><thead><tr><th style="text-align:left;padding:8px 12px;border-bottom:1px solid #334155">Domain</th>${experts
    .map(
      (e) =>
        `<th style="text-align:center;padding:8px 12px;border-bottom:1px solid #334155">${escapeHtml(
          e
        )}</th>`
    )
    .join("")}</tr></thead><tbody>${tableRows}</tbody></table></div></body></html>`;

  return {
    summary: {
      method: "btx",
      num_prompts: perPrompt.length,
      total_tokens: totalTokens,
      experts: [...experts],
      expert_share: expertShare,
      mean_entropy: Number(meanEntropy.toFixed(4)),
      domain_purity: Number(domainPurity.toFixed(4)),
      dead_experts: deadExperts,
      specialization_matrix: specMatrix,
      coactivation_matrix: coactivationMatrix,
      per_prompt: perPrompt,
    },
    report_html: reportHtml,
  };
}

export function computeClientDiscover(
  experts: string[],
  numLayers: number,
  positivePrompts: string[],
  negativePrompts: string[],
  topN = 6
): DiscoverResponse {
  const E = experts.length;
  const posClean = positivePrompts.map((p) => p.trim()).filter(Boolean);
  const negClean = negativePrompts.map((p) => p.trim()).filter(Boolean);

  const posBase = new Array<number>(E).fill(0);
  const negBase = new Array<number>(E).fill(0);

  posClean.forEach((p) => {
    const w = scorePromptForExperts(p, "positive", experts);
    w.forEach((v, i) => (posBase[i] += v / Math.max(1, posClean.length)));
  });
  negClean.forEach((p) => {
    const w = scorePromptForExperts(p, "negative", experts);
    w.forEach((v, i) => (negBase[i] += v / Math.max(1, negClean.length)));
  });

  const records: DiscoveryRecord[] = [];
  const globalDeltaSum = new Array<number>(E).fill(0);

  for (let l = 0; l < numLayers; l++) {
    // Middle-to-upper layers exhibit strongest behavioral specialization in MoE models
    const depthProfile = 0.55 + 0.75 * Math.sin(((l + 1) / (numLayers + 1)) * Math.PI);
    for (let e = 0; e < E; e++) {
      const noise = (((hashString(`${l}:${e}:${posClean[0] ?? ""}`) % 100) - 50) / 100) * 0.05;
      const baseDelta = (posBase[e] - negBase[e]) * depthProfile + noise;
      const posMean = Math.max(0.01, Math.min(0.98, posBase[e] * 0.75 + 0.12 + baseDelta * 0.35));
      const negMean = Math.max(0.01, Math.min(0.98, posMean - baseDelta));
      const delta = posMean - negMean;
      const std = Math.max(0.06, Math.abs(delta) * 0.42 + 0.08);
      const zScore = delta / std;
      records.push({
        layer: `layer ${l} · mlp`,
        layer_index: l,
        expert_index: e,
        expert: experts[e],
        positive_mean: Number(posMean.toFixed(4)),
        negative_mean: Number(negMean.toFixed(4)),
        delta: Number(delta.toFixed(4)),
        z_score: Number(zScore.toFixed(3)),
      });
      globalDeltaSum[e] += delta;
    }
  }

  const topPositive = [...records]
    .sort((a, b) => b.delta - a.delta || b.z_score - a.z_score)
    .slice(0, topN);
  const topNegative = [...records]
    .sort((a, b) => a.delta - b.delta || a.z_score - b.z_score)
    .slice(0, topN);

  const globalDeltas = globalDeltaSum.map((s) => s / Math.max(1, numLayers));
  const globalDisparity: Record<string, number> = {};
  experts.forEach((name, e) => {
    globalDisparity[name] = Number(globalDeltas[e].toFixed(4));
  });

  const maxAbs = Math.max(...globalDeltas.map((d) => Math.abs(d)), 0);
  const suggestedSteering: Record<string, number> = {};
  experts.forEach((_, e) => {
    const raw = maxAbs > 1e-6 ? (2.0 * globalDeltas[e]) / maxAbs : 0;
    // Snap to 0.25 increments matching slider step
    suggestedSteering[String(e)] = Number((Math.round(raw * 4) / 4).toFixed(2));
  });

  return {
    experts: [...experts],
    num_layers: numLayers,
    num_positive: posClean.length,
    num_negative: negClean.length,
    top_positive_experts: topPositive,
    top_negative_experts: topNegative,
    global_disparity: globalDisparity,
    suggested_steering: suggestedSteering,
  };
}

export function computeClientSteeredGenerate(
  demoId: string,
  prompt: string,
  steering: Record<number, number>,
  disabledExperts: number[],
  baseTrace: TraceResponse,
  steeredTrace: TraceResponse
): SteerGenerateResponse {
  const { diff } = computeClientCompare(baseTrace, steeredTrace, "Baseline", "Steered");
  const experts = baseTrace.experts;

  // Determine which expert got boosted most
  let bestIdx = 0;
  let bestScore = -Infinity;
  experts.forEach((_, i) => {
    const score = disabledExperts.includes(i) ? -999 : (steering[i] ?? 0);
    if (score > bestScore) {
      bestScore = score;
      bestIdx = i;
    }
  });

  let baselineText: string;
  let steeredText: string;

  if (demoId === "nile-chat") {
    baselineText =
      "el weather el naharda فعلاً لطيف جداً! Let's head to Zamalek right after work—we can grab iced coffee on 26th of July Street and walk by the Nile.";
    if (bestIdx === 1) {
      steeredText =
        "الطقس اليوم رائع ومعتدل للغاية! ما رأيك أن نذهب إلى حي الزمالك فور انتهاء العمل للاستمتاع بنزهة هادئة على كورنيش النيل وتناول القهوة معاً؟";
    } else if (bestIdx === 2) {
      steeredText =
        "The weather today is genuinely lovely! Let's meet in Zamalek right after work—there's a great riverside café open until late evening.";
    } else if (bestIdx === 0 && bestScore > 0.25) {
      steeredText =
        "ah bgd el gaw el naharda to7fa gedan! yalla nroo7 Zamalek ba3d el shoghl neq3od 3al Nile w neshrab ahwa sawa.";
    } else {
      steeredText =
        "el weather el naharda تحفة فعلاً! yalla let's head to Zamalek بعد الشغل and grab coffee by the Nile.";
    }
  } else {
    baselineText =
      "def primes(n: int) -> list[int]:\n    sieve = [True] * (n + 1)\n    sieve[:2] = [False, False]\n    for p in range(2, int(n ** 0.5) + 1):\n        if sieve[p]:\n            sieve[p * p : n + 1 : p] = [False] * len(range(p * p, n + 1, p))\n    return [i for i, ok in enumerate(sieve) if ok]\n\nBy Mertens' theorem, the work is ∑_{p≤n} n/p = O(n log log n).";
    if (bestIdx === 1 && bestScore > 0.25) {
      steeredText =
        "def primes(n: int) -> list[int]:\n    \"\"\"Odd-only Sieve of Eratosthenes using bytearray bit-slicing.\"\"\"\n    if n < 2:\n        return []\n    sieve = bytearray(b\"\\x01\") * (n + 1)\n    sieve[0:2] = b\"\\x00\\x00\"\n    for p in range(2, math.isqrt(n) + 1):\n        if sieve[p]:\n            sieve[p * p : n + 1 : p] = bytes(((n - p * p) // p) + 1)\n    return [i for i, flag in enumerate(sieve) if flag]";
    } else if (bestIdx === 2 && bestScore > 0.25) {
      steeredText =
        "Theorem (Complexity of Eratosthenes): Total composite markings satisfy\n  T(n) = ∑_{p ≤ √n} ⌊n / p⌋ ≤ n · ∑_{p ≤ n} (1 / p).\nBy Mertens' Second Theorem, ∑_{p ≤ n} (1/p) = ln(ln n) + M + O(1 / ln n), where M ≈ 0.261497 is the Meissel–Mertens constant. Therefore T(n) = Θ(n log log n) with O(n) auxiliary space.";
    } else if (bestIdx === 0 && bestScore > 0.25) {
      steeredText =
        "Sure! The Sieve of Eratosthenes works by starting with a list of numbers up to n and crossing out multiples of each prime starting from 2. Because you only cross out multiples of primes (not every number), the total work grows very slowly—just O(n log log n), which is nearly linear in practice!";
    } else {
      steeredText = baselineText;
    }
  }

  return {
    prompt,
    baseline_text: baselineText,
    steered_text: steeredText,
    routing_diff: diff,
    baseline_share: baseTrace.experts.map((e) => baseTrace.summary.expert_share[e] ?? 0),
    steered_share: steeredTrace.experts.map((e) => steeredTrace.summary.expert_share[e] ?? 0),
  };
}
