import { rebuildTraceMetrics } from "./math";
import type { DemoPreset, TraceResponse } from "./types";

interface TokenSpec {
  token: string;
  /** Target affinity vector across experts (unnormalized weights) */
  affinity: number[];
  /** How sharply specialized this token becomes in middle-to-late layers */
  sharpness?: number;
}

/**
 * Generates an authentic, layer-resolved MoE routing tensor [L][T][E]:
 * - Early layers (0..3): softer syntactic/embedding mixing (higher entropy)
 * - Middle layers (4..18): strong domain specialization matching each token's role
 * - Late layers (19..23): slight convergence toward output/fluency synthesis
 */
function synthesizeLayerTrace(
  method: string,
  experts: string[],
  numLayers: number,
  specs: TokenSpec[],
  title: string,
  collapseExpertIdx?: number
): TraceResponse {
  const layerNames = Array.from({ length: numLayers }, (_, i) => `layer ${i} · mlp`);
  const tokens = specs.map((s) => s.token);
  const E = experts.length;

  const layers: number[][][] = [];

  for (let l = 0; l < numLayers; l++) {
    const progress = l / Math.max(1, numLayers - 1);
    // Depth specialization envelope: ramps up after layer 2, peaks around 0.45..0.78, tapers slightly at output
    const specStrength =
      progress < 0.16
        ? 0.42 + progress * 2.6
        : progress > 0.85
          ? 1.0 - (progress - 0.85) * 1.4
          : 0.92 + 0.18 * Math.sin((progress - 0.16) * Math.PI);

    const layerRows: number[][] = [];
    for (let t = 0; t < specs.length; t++) {
      const spec = specs[t];
      const sharp = (spec.sharpness ?? 1.0) * specStrength;
      const logits = new Array<number>(E);

      for (let e = 0; e < E; e++) {
        // Deterministic subtle layer-token wave so scrubbing layers feels alive and realistic
        const wave = 0.16 * Math.sin((l + 1) * 0.73 + (t + 1) * 1.37 + e * 2.11);
        const harmonic = 0.08 * Math.cos((l + 2) * 0.41 - t * 0.89 + e * 1.5);
        const baseAff = spec.affinity[e] ?? 0.2;

        // Early layers blend slightly toward Expert 0 (general/hub syntax)
        const earlySyntaxBoost = progress < 0.18 && e === 0 ? 0.35 * (1 - progress / 0.18) : 0;
        // Late layers gently blend for generation coherence
        const lateOutputBoost = progress > 0.88 && e === 0 ? 0.22 * ((progress - 0.88) / 0.12) : 0;

        let val = Math.log(Math.max(0.02, baseAff)) * (1.25 * sharp) + wave + harmonic + earlySyntaxBoost + lateOutputBoost;

        // Optional simulated routing collapse ("Before calibration" demo comparison!)
        if (collapseExpertIdx !== undefined) {
          if (e === collapseExpertIdx) {
            val -= 4.2; // Collapsed / dead expert receiving <1% load
          } else if (e === 0) {
            val += 1.35; // Over-dominant router bias before load-balancing calibration
          }
        }
        logits[e] = val;
      }

      const maxL = Math.max(...logits);
      const exps = logits.map((v) => Math.exp(v - maxL));
      const sum = exps.reduce((a, b) => a + b, 0);
      layerRows.push(exps.map((v) => Number((v / sum).toFixed(5))));
    }
    layers.push(layerRows);
  }

  return rebuildTraceMetrics(method, tokens, experts, layerNames, layers, title);
}

// ---------------------------------------------------------------------------
// Demo 1: Qwen3-3x1.7B (Chat · Code · Math)
// Prompt: "Write a Python sieve def primes(n): and prove its O(n log log n) time complexity"
// ---------------------------------------------------------------------------
const QWEN3_EXPERTS = ["Qwen3-Chat", "Qwen3-Code", "Qwen3-Math"];
const QWEN3_TOKENS: TokenSpec[] = [
  { token: "Write", affinity: [0.76, 0.16, 0.08], sharpness: 0.95 },
  { token: " a", affinity: [0.78, 0.14, 0.08], sharpness: 0.85 },
  { token: " Python", affinity: [0.16, 0.78, 0.06], sharpness: 1.2 },
  { token: " sieve", affinity: [0.1, 0.56, 0.34], sharpness: 1.05 },
  { token: " def", affinity: [0.04, 0.91, 0.05], sharpness: 1.35 },
  { token: " primes", affinity: [0.06, 0.72, 0.22], sharpness: 1.2 },
  { token: "(", affinity: [0.04, 0.88, 0.08], sharpness: 1.25 },
  { token: "n", affinity: [0.05, 0.62, 0.33], sharpness: 1.1 },
  { token: "):", affinity: [0.03, 0.93, 0.04], sharpness: 1.35 },
  { token: " and", affinity: [0.68, 0.18, 0.14], sharpness: 0.85 },
  { token: " prove", affinity: [0.12, 0.08, 0.8], sharpness: 1.25 },
  { token: " its", affinity: [0.58, 0.12, 0.3], sharpness: 0.85 },
  { token: " O", affinity: [0.04, 0.16, 0.8], sharpness: 1.3 },
  { token: "(", affinity: [0.05, 0.22, 0.73], sharpness: 1.2 },
  { token: "n", affinity: [0.04, 0.12, 0.84], sharpness: 1.3 },
  { token: " log", affinity: [0.03, 0.09, 0.88], sharpness: 1.35 },
  { token: " log", affinity: [0.03, 0.08, 0.89], sharpness: 1.35 },
  { token: " n", affinity: [0.04, 0.1, 0.86], sharpness: 1.3 },
  { token: ")", affinity: [0.06, 0.18, 0.76], sharpness: 1.2 },
  { token: " time", affinity: [0.24, 0.26, 0.5], sharpness: 1.0 },
  { token: " complexity", affinity: [0.14, 0.22, 0.64], sharpness: 1.15 },
];

const qwen3Trace = synthesizeLayerTrace(
  "btx",
  QWEN3_EXPERTS,
  24,
  QWEN3_TOKENS,
  "Qwen3-3x1.7B · Chat · Code · Math"
);

// Simulated pre-calibration trace where Qwen3-Math suffers routing collapse!
const qwen3BeforeTrace = synthesizeLayerTrace(
  "btx",
  QWEN3_EXPERTS,
  24,
  QWEN3_TOKENS,
  "Qwen3-3x1.7B (Uncalibrated Merge)",
  2
);

// ---------------------------------------------------------------------------
// Demo 2: Nile-Chat-3x4B (Arabizi · Arabic · English)
// Prompt: "el weather el naharda حلو جداً lets go to Zamalek بعد الشغل"
// ---------------------------------------------------------------------------
const NILE_EXPERTS = ["Arabizi-Expert", "Arabic-MSA", "English-Expert"];
const NILE_TOKENS: TokenSpec[] = [
  { token: "el", affinity: [0.85, 0.09, 0.06], sharpness: 1.3 },
  { token: " weather", affinity: [0.12, 0.05, 0.83], sharpness: 1.25 },
  { token: " el", affinity: [0.84, 0.1, 0.06], sharpness: 1.25 },
  { token: " naharda", affinity: [0.89, 0.07, 0.04], sharpness: 1.35 },
  { token: " ", affinity: [0.34, 0.48, 0.18], sharpness: 0.7 },
  { token: "حلو", affinity: [0.1, 0.86, 0.04], sharpness: 1.35 },
  { token: " ", affinity: [0.18, 0.68, 0.14], sharpness: 0.75 },
  { token: "جداً", affinity: [0.06, 0.9, 0.04], sharpness: 1.35 },
  { token: " lets", affinity: [0.14, 0.04, 0.82], sharpness: 1.2 },
  { token: " go", affinity: [0.1, 0.05, 0.85], sharpness: 1.25 },
  { token: " to", affinity: [0.12, 0.05, 0.83], sharpness: 1.2 },
  { token: " Zamalek", affinity: [0.74, 0.16, 0.1], sharpness: 1.2 },
  { token: " ", affinity: [0.28, 0.56, 0.16], sharpness: 0.75 },
  { token: "بعد", affinity: [0.08, 0.88, 0.04], sharpness: 1.35 },
  { token: " ", affinity: [0.14, 0.74, 0.12], sharpness: 0.75 },
  { token: "الشغل", affinity: [0.07, 0.89, 0.04], sharpness: 1.35 },
];

const nileTrace = synthesizeLayerTrace(
  "btx",
  NILE_EXPERTS,
  24,
  NILE_TOKENS,
  "Nile-Chat-3x4B · Arabizi · Arabic · English"
);

// Simulated pre-calibration trace where Arabizi-Expert is collapsed into English
const nileBeforeTrace = synthesizeLayerTrace(
  "btx",
  NILE_EXPERTS,
  24,
  NILE_TOKENS,
  "Nile-Chat-3x4B (Uncalibrated Merge)",
  0
);

// ---------------------------------------------------------------------------
// Demo 3: OLMoE-1B-7B (64 Experts · Native HF MoE · Top-8 of 64 · 16 Layers)
// Prompt: "Explain why def softmax(z): return np.exp(z) / np.sum(np.exp(z)) satisfies ∑ p_i = 1 and stabilizes overflow via z - max(z)."
// ---------------------------------------------------------------------------
type OLMoETokenRole = "python" | "math" | "prose" | "punct";

interface OLMoETokenSpec {
  token: string;
  role: OLMoETokenRole;
  primaryIdx: number;
}

const OLMOE_NUM_EXPERTS = 64;
const OLMOE_NUM_LAYERS = 16;
const OLMOE_EXPERTS = Array.from({ length: OLMOE_NUM_EXPERTS }, (_, i) => `Expert ${i}`);

const OLMOE_CLUSTERS: Record<OLMoETokenRole, number[]> = {
  python: [3, 11, 27, 42],
  math: [7, 19, 33, 51],
  prose: [2, 14, 29, 58],
  punct: [0, 8],
};

const OLMOE_DEAD_EXPERTS = new Set([60, 61, 62, 63]);
const OLMOE_SPECIALISTS = new Set([
  ...OLMOE_CLUSTERS.python,
  ...OLMOE_CLUSTERS.math,
  ...OLMOE_CLUSTERS.prose,
  ...OLMOE_CLUSTERS.punct,
]);
const OLMOE_BACKGROUND_EXPERTS = Array.from({ length: OLMOE_NUM_EXPERTS }, (_, i) => i).filter(
  (i) => !OLMOE_SPECIALISTS.has(i) && !OLMOE_DEAD_EXPERTS.has(i)
);

const OLMOE_TOKENS: OLMoETokenSpec[] = [
  { token: "Explain", role: "prose", primaryIdx: 2 },
  { token: " why", role: "prose", primaryIdx: 14 },
  { token: " def", role: "python", primaryIdx: 3 },
  { token: " softmax", role: "python", primaryIdx: 11 },
  { token: "(", role: "punct", primaryIdx: 0 },
  { token: "z", role: "math", primaryIdx: 7 },
  { token: "):", role: "punct", primaryIdx: 8 },
  { token: " return", role: "python", primaryIdx: 3 },
  { token: " np", role: "python", primaryIdx: 27 },
  { token: ".exp", role: "python", primaryIdx: 42 },
  { token: "(", role: "punct", primaryIdx: 0 },
  { token: "z", role: "math", primaryIdx: 19 },
  { token: ")", role: "punct", primaryIdx: 8 },
  { token: " /", role: "math", primaryIdx: 33 },
  { token: " np", role: "python", primaryIdx: 27 },
  { token: ".sum", role: "python", primaryIdx: 11 },
  { token: "(", role: "punct", primaryIdx: 0 },
  { token: "np", role: "python", primaryIdx: 27 },
  { token: ".exp", role: "python", primaryIdx: 42 },
  { token: "(", role: "punct", primaryIdx: 0 },
  { token: "z", role: "math", primaryIdx: 7 },
  { token: "))", role: "punct", primaryIdx: 8 },
  { token: " satisfies", role: "prose", primaryIdx: 29 },
  { token: " ∑", role: "math", primaryIdx: 51 },
  { token: " p_i", role: "math", primaryIdx: 19 },
  { token: " =", role: "math", primaryIdx: 33 },
  { token: " 1", role: "math", primaryIdx: 51 },
  { token: " and", role: "prose", primaryIdx: 2 },
  { token: " stabilizes", role: "prose", primaryIdx: 58 },
  { token: " overflow", role: "prose", primaryIdx: 29 },
  { token: " via", role: "prose", primaryIdx: 14 },
  { token: " z", role: "math", primaryIdx: 7 },
  { token: " -", role: "math", primaryIdx: 33 },
  { token: " max(z).", role: "math", primaryIdx: 51 },
];

/**
 * Deterministic Top-8 of 64 native HF MoE routing trace synthesizer:
 * - Early layers (0..2): favor syntax/token-identity hubs (#0, #8, #3, #2)
 * - Middle layers (3..12): peak on semantic clusters (Python, Math, Prose, Punct)
 * - Late layers (13..15): converge toward output/prose experts (#2, #14, #29, #58)
 * - Experts #60..#63 remain deliberately underutilized (<1% load) to exercise Dead Expert detection
 * - Optional `uncalibrated` mode simulates severe router collapse onto hub experts for Compare view
 */
function synthesizeOLMoE64Trace(title: string, uncalibrated = false): TraceResponse {
  const layerNames = Array.from({ length: OLMOE_NUM_LAYERS }, (_, i) => `layer ${i} · mlp`);
  const tokens = OLMOE_TOKENS.map((s) => s.token);
  const bgLen = OLMOE_BACKGROUND_EXPERTS.length;
  const layers: number[][][] = [];

  // Collapsed experts in the uncalibrated "Before" baseline (26 collapsed -> 22 recovered!)
  const uncalibratedCollapsed = new Set([
    19, 33, 42, 51,
    38, 39, 40, 41, 43, 44, 45, 46, 47, 48, 49, 50, 52, 53, 54, 55, 56, 57, 59,
    60, 61, 62, 63,
  ]);
  const hubCollapsePool = [0, 2, 3, 8];

  for (let l = 0; l < OLMOE_NUM_LAYERS; l++) {
    const progress = l / Math.max(1, OLMOE_NUM_LAYERS - 1);
    const isEarly = l <= 2;
    const isLate = l >= 13;
    const layerRows: number[][] = [];

    for (let t = 0; t < OLMOE_TOKENS.length; t++) {
      const spec = OLMOE_TOKENS[t];
      const cluster = OLMOE_CLUSTERS[spec.role];
      const weights = new Array<number>(OLMOE_NUM_EXPERTS).fill(0);
      const chosen = new Set<number>();

      const addWeight = (expertIdx: number, w: number) => {
        if (expertIdx < 0 || expertIdx >= OLMOE_NUM_EXPERTS || w <= 0) return;
        weights[expertIdx] += w;
        chosen.add(expertIdx);
      };

      // Deterministic subtle wave so layer-to-layer scrubbing feels organic
      const wave = 0.015 * Math.sin((l + 1) * 0.87 + (t + 1) * 1.43);

      if (uncalibrated) {
        // Uncalibrated router collapses heavily onto hub experts (#0, #2, #3, #8)
        const primaryHub = hubCollapsePool[(t + l) % hubCollapsePool.length];
        const secondaryHub = hubCollapsePool[(t + l + 1) % hubCollapsePool.length];
        const fallbackSpec = uncalibratedCollapsed.has(spec.primaryIdx)
          ? primaryHub
          : spec.primaryIdx;

        addWeight(primaryHub, 0.25 + wave);
        addWeight(secondaryHub, 0.17 - wave * 0.5);
        addWeight(fallbackSpec, 0.14);

        // 5 remaining Top-8 slots drawn only from non-collapsed pool
        const activePool = OLMOE_BACKGROUND_EXPERTS.filter((e) => !uncalibratedCollapsed.has(e));
        const baseStep = (l * 34 + t) * 5;
        const slotWeights = [0.105, 0.095, 0.088, 0.08, 0.072];
        for (let s = 0; s < 5; s++) {
          const cand = activePool[(baseStep + s) % activePool.length];
          addWeight(cand, slotWeights[s]);
        }
      } else {
        // Balanced Top-8 OLMoE routing with realistic depth progression
        const primaryPos = cluster.indexOf(spec.primaryIdx);
        const co1 = cluster[(primaryPos + 1) % cluster.length];
        const co2 =
          cluster.length >= 3
            ? cluster[(primaryPos + 2) % cluster.length]
            : spec.role === "punct"
              ? OLMOE_CLUSTERS.python[(l + t) % OLMOE_CLUSTERS.python.length]
              : OLMOE_CLUSTERS.prose[(l + t) % OLMOE_CLUSTERS.prose.length];

        if (isEarly) {
          // Early layers: syntax & token-identity hubs share prominence with primary specialist
          const earlyHub = spec.role === "math" || spec.role === "python" ? 3 : 0;
          const earlySyntax = (l + t) % 2 === 0 ? 8 : 2;
          addWeight(spec.primaryIdx, 0.17 + wave);
          addWeight(earlyHub, 0.138 - wave * 0.4);
          addWeight(earlySyntax, 0.128);
        } else if (isLate) {
          // Late layers: converge smoothly toward prose/output fluency experts
          const outputProse = OLMOE_CLUSTERS.prose[(l + t) % OLMOE_CLUSTERS.prose.length];
          addWeight(spec.primaryIdx, 0.18 + wave);
          addWeight(outputProse, 0.145 - wave * 0.3);
          addWeight(co1, 0.128);
        } else {
          // Middle layers: peak semantic cluster specialization (3 co-active specialists > 0.12)
          const midPeak = 0.02 * Math.sin(progress * Math.PI);
          addWeight(spec.primaryIdx, 0.195 + midPeak + wave);
          addWeight(co1, 0.142 - wave * 0.35);
          addWeight(co2, 0.126);
        }

        // Fill remaining Top-8 slots across the 46 non-dead background experts via deterministic rotation
        // so all 60 active experts stay >1.1% average load while #60..#63 stay <0.1% (dead).
        const remainingSlots = Math.max(5, 8 - chosen.size);
        const bgSlotWeights = [0.122, 0.114, 0.106, 0.1, 0.094];
        const seqIndex = l * OLMOE_TOKENS.length + t;
        let offset = (seqIndex * 5) % bgLen;
        let placed = 0;
        let guard = 0;
        while (placed < remainingSlots && guard < bgLen) {
          const cand = OLMOE_BACKGROUND_EXPERTS[offset % bgLen];
          offset += 1;
          guard += 1;
          if (chosen.has(cand)) continue;
          addWeight(cand, bgSlotWeights[placed % bgSlotWeights.length]);
          placed += 1;
        }

        // Negligible residual tail on dead experts (#60..#63) so their load stays < 0.001 (< 1%)
        const deadIdx = 60 + ((l + t) % 4);
        weights[deadIdx] = 0.0004;
      }

      // Normalize to exact probability distribution summing to 1.0
      const sum = weights.reduce((a, b) => a + b, 0);
      layerRows.push(weights.map((v) => (v > 0 ? Number((v / sum).toFixed(5)) : 0)));
    }

    layers.push(layerRows);
  }

  return rebuildTraceMetrics("olmoe", tokens, OLMOE_EXPERTS, layerNames, layers, title);
}

const olmoe64Trace = synthesizeOLMoE64Trace("OLMoE-1B-7B · Top-8 of 64 Experts · 16 Layers", false);
const olmoe64BeforeTrace = synthesizeOLMoE64Trace(
  "OLMoE-1B-7B (Uncalibrated Collapsed Router)",
  true
);

export const DEMO_PRESETS: DemoPreset[] = [
  {
    id: "qwen3-tri",
    name: "Qwen3-3x1.7B",
    subtitle: "Chat · Code · Math",
    modelId: "demo/Qwen3-3x1.7B-BTX",
    prompt:
      "Write a Python sieve def primes(n): and prove its O(n log log n) time complexity",
    description:
      "3-expert BTX merge combining Qwen3 Chat, Code, and Math specialists across 24 routed layers.",
    trace: qwen3Trace,
    compareBeforeLabel: "Uncalibrated Raw Merge",
    compareAfterLabel: "Calibrated BTX (MixtureKit)",
    compareBeforeTrace: qwen3BeforeTrace,
    corpusPromptsText: [
      "code: def quicksort(arr): return arr if len(arr) <= 1 else quicksort([x for x in arr[1:] if x < arr[0]])",
      "code: Write a Rust async TCP server using tokio::net::TcpListener with graceful shutdown.",
      "code: SELECT user_id, COUNT(*) FROM events WHERE created_at >= NOW() - INTERVAL '7 days' GROUP BY 1;",
      "math: Prove that there are infinitely many prime numbers using Euclid's construction.",
      "math: Compute the integral of x^2 * exp(-x) from 0 to infinity and show each integration by parts step.",
      "math: Find all eigenvalues and eigenvectors of the symmetric matrix [[4, 1], [1, 4]].",
      "chat: Explain the cultural history of coffeehouses in Vienna and Cairo in two friendly paragraphs.",
      "chat: Draft a warm thank-you note to a colleague who helped review our launch presentation.",
      "chat: What are three practical habits for maintaining focus during deep creative work?",
    ].join("\n"),
    discoverPreset: {
      label: "Math Reasoning vs. Casual Chat",
      positive: [
        "Prove that sqrt(2) is irrational by contradiction.",
        "Evaluate the Taylor series of sin(x) around x = 0 and bound the remainder term.",
        "Show that the sum of the first n odd integers equals n^2 by mathematical induction.",
      ],
      negative: [
        "Hey! What should I cook for dinner tonight if I have pasta and tomatoes?",
        "Recommend a relaxing weekend playlist for reading on a rainy afternoon.",
        "Write a cheerful birthday message for my friend who loves hiking.",
      ],
    },
  },
  {
    id: "nile-chat",
    name: "Nile-Chat-3x4B",
    subtitle: "Arabizi · Arabic · English",
    modelId: "demo/Nile-Chat-3x4B-BTX",
    prompt: "el weather el naharda حلو جداً lets go to Zamalek بعد الشغل",
    description:
      "Trilingual Egyptian code-switching MoE routing live across Arabizi, Modern Standard Arabic, and English.",
    trace: nileTrace,
    compareBeforeLabel: "Uncalibrated Raw Merge",
    compareAfterLabel: "Calibrated BTX (MixtureKit)",
    compareBeforeTrace: nileBeforeTrace,
    corpusPromptsText: [
      "arabizi: yalla bena nroo7 el Zamalek el naharda ba3d el shoghl w neshrab ahwa",
      "arabizi: ezayak ya habibi 3amel eh el youm, el gaw helw awi fe Masr",
      "arabizi: mesh 3aref leh el traffic wa2ef keda 3ala kobry October",
      "arabic: الطقس اليوم معتدل وجميل للغاية على ضفاف نهر النيل في القاهرة",
      "arabic: كيف يمكن تحسين كفاءة نماذج المزيج من الخبراء في المعالجة اللغوية العربية؟",
      "arabic: نلتقي بعد انتهاء العمل لمناقشة خطة إطلاق المشروع الجديد",
      "english: Let's grab coffee in Zamalek after work and review the deployment checklist.",
      "english: Mixture of Experts models route each token dynamically to specialized subnetworks.",
      "english: Can you summarize the key takeaways from today's architecture review meeting?",
    ].join("\n"),
    discoverPreset: {
      label: "Arabic Script vs. English Prose",
      positive: [
        "الطقس اليوم جميل جداً ونستطيع التنزه على كورنيش النيل بعد العمل.",
        "اشرح بإيجاز كيفية عمل التوجيه الديناميكي للخبراء في النماذج اللغوية الكبيرة.",
        "ما هي أفضل الكتب العربية المعاصرة في التاريخ والأدب؟",
      ],
      negative: [
        "The weather is great today and we can take a walk along the river after work.",
        "Briefly explain how dynamic expert routing operates in large language models.",
        "What are some classic English novels set in coastal towns?",
      ],
    },
  },
  {
    id: "olmoe-64-experts",
    name: "OLMoE-1B-7B (64 Experts)",
    subtitle: "Native HF MoE · Top-8 of 64 · 16 Layers",
    modelId: "allenai/OLMoE-1B-7B-0924",
    prompt:
      "Explain why def softmax(z): return np.exp(z) / np.sum(np.exp(z)) satisfies ∑ p_i = 1 and stabilizes overflow via z - max(z).",
    description:
      "64-expert sparse Top-8 native HuggingFace MoE across 16 layers with Python, math, prose, and punctuation specialist clusters plus 4 underutilized experts (#60–#63).",
    trace: olmoe64Trace,
    compareBeforeLabel: "Uncalibrated Collapsed Router",
    compareAfterLabel: "Load-Balanced OLMoE-1B-7B",
    compareBeforeTrace: olmoe64BeforeTrace,
    corpusPromptsText: [
      "code: def softmax(z): shifted = z - np.max(z); exps = np.exp(shifted); return exps / np.sum(exps)",
      "code: class SparseMoELayer(nn.Module): def forward(self, x): logits = self.gate(x); return topk_dispatch(x, logits, k=8)",
      "code: async function streamTokens(url: string) { const res = await fetch(url); return res.body?.getReader(); }",
      "math: Show that log(∑_i exp(z_i)) = m + log(∑_i exp(z_i - m)) where m = max_i z_i prevents float32 overflow.",
      "math: Derive the Jacobian ∂softmax(z)_i / ∂z_j = p_i (δ_ij - p_j) and verify its eigenvalues are non-negative.",
      "math: Prove by Jensen's inequality that the KL divergence D_KL(p || q) >= 0 with equality iff p = q almost everywhere.",
      "prose: Explain intuitively why temperature scaling controls the sharpness of next-token sampling in language models.",
      "prose: Summarize the trade-offs between fine-grained 64-expert Top-8 routing and coarse 8-expert Top-2 architectures.",
      "prose: Describe how auxiliary load-balancing loss prevents router collapse during distributed MoE pretraining.",
    ].join("\n"),
    discoverPreset: {
      label: "Python & Math Derivation vs. Conceptual Prose",
      positive: [
        "def logsumexp(x): m = np.max(x); return m + np.log(np.sum(np.exp(x - m)))",
        "Prove that ∑_{i=1}^n p_i = 1 and ∂L/∂z_i = p_i - y_i for cross-entropy loss.",
        "Implement top-k router gating with auxiliary load balance loss L_aux = α · N · ∑ f_i · P_i.",
      ],
      negative: [
        "Explain in plain English how mixture-of-experts models reduce inference compute.",
        "Write a clear high-level summary of why sparse architectures scale well on modern clusters.",
        "Discuss the practical deployment considerations for serving large sparse language models.",
      ],
    },
  },
];

export function getDemoPreset(id: string): DemoPreset {
  return DEMO_PRESETS.find((d) => d.id === id) ?? DEMO_PRESETS[0];
}
