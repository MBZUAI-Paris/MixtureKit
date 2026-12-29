export interface ExpertColor {
  name: string;
  hex: string;
  rgb: [number, number, number];
  lightText: string;
  darkText: string;
}

/**
 * High-contrast, color-blind friendly expert palette:
 * Emerald · Indigo · Amber · Rose · Cyan · Violet · Teal · Orange
 */
export const EXPERT_PALETTE: ExpertColor[] = [
  { name: "emerald", hex: "#10b981", rgb: [16, 185, 129], lightText: "#065f46", darkText: "#d1fae5" },
  { name: "indigo", hex: "#6366f1", rgb: [99, 102, 241], lightText: "#312e81", darkText: "#e0e7ff" },
  { name: "amber", hex: "#f59e0b", rgb: [245, 158, 11], lightText: "#78350f", darkText: "#fef3c7" },
  { name: "rose", hex: "#f43f5e", rgb: [244, 63, 94], lightText: "#881337", darkText: "#ffe4e6" },
  { name: "cyan", hex: "#06b6d4", rgb: [6, 182, 212], lightText: "#155e75", darkText: "#cffafe" },
  { name: "violet", hex: "#8b5cf6", rgb: [139, 92, 246], lightText: "#4c1d95", darkText: "#ede9fe" },
  { name: "teal", hex: "#14b8a6", rgb: [20, 184, 166], lightText: "#115e59", darkText: "#ccfbf1" },
  { name: "orange", hex: "#f97316", rgb: [249, 115, 22], lightText: "#7c2d12", darkText: "#ffedd5" },
];

const GENERATED_PALETTE_CACHE = new Map<number, ExpertColor>();

function hslToRgb(h: number, s: number, l: number): [number, number, number] {
  const hue = ((h % 360) + 360) % 360;
  const sat = Math.max(0, Math.min(100, s)) / 100;
  const light = Math.max(0, Math.min(100, l)) / 100;

  const c = (1 - Math.abs(2 * light - 1)) * sat;
  const x = c * (1 - Math.abs(((hue / 60) % 2) - 1));
  const m = light - c / 2;

  let rPrime = 0;
  let gPrime = 0;
  let bPrime = 0;

  if (hue < 60) {
    rPrime = c;
    gPrime = x;
  } else if (hue < 120) {
    rPrime = x;
    gPrime = c;
  } else if (hue < 180) {
    gPrime = c;
    bPrime = x;
  } else if (hue < 240) {
    gPrime = x;
    bPrime = c;
  } else if (hue < 300) {
    rPrime = x;
    bPrime = c;
  } else {
    rPrime = c;
    bPrime = x;
  }

  return [
    Math.round((rPrime + m) * 255),
    Math.round((gPrime + m) * 255),
    Math.round((bPrime + m) * 255),
  ];
}

function rgbToHex(r: number, g: number, b: number): string {
  const toHex = (v: number) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, "0");
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

/**
 * Returns a high-contrast color for arbitrary expert indices (supports 512+ experts).
 * Indices 0..7 use the curated EXPERT_PALETTE; indices >= 8 use deterministic
 * golden-angle hue rotation with cached O(1) lookups for 60fps rendering.
 */
export function getExpertColor(index: number): ExpertColor {
  const intIdx = Number.isFinite(index) ? Math.floor(index) : 0;
  if (intIdx < 0) {
    const wrapped = ((intIdx % EXPERT_PALETTE.length) + EXPERT_PALETTE.length) % EXPERT_PALETTE.length;
    return EXPERT_PALETTE[wrapped];
  }
  if (intIdx < EXPERT_PALETTE.length) {
    return EXPERT_PALETTE[intIdx];
  }

  const cached = GENERATED_PALETTE_CACHE.get(intIdx);
  if (cached) {
    return cached;
  }

  // Golden-angle hue rotation for maximal perceptual separation across arbitrary E
  const hue = (intIdx * 137.508 + 22) % 360;
  // Deterministic saturation (64–78%) and lightness (48–58%) variation
  const saturation = 64 + ((intIdx * 17) % 15);
  const lightness = 48 + ((intIdx * 11) % 11);

  const rgb = hslToRgb(hue, saturation, lightness);
  const hex = rgbToHex(rgb[0], rgb[1], rgb[2]);

  // Accessible high-contrast foreground text variants for light and dark surfaces
  const lightTextRgb = hslToRgb(hue, Math.min(82, saturation + 6), 24);
  const darkTextRgb = hslToRgb(hue, Math.min(88, saturation + 12), 88);

  const generated: ExpertColor = {
    name: `expert-${intIdx}`,
    hex,
    rgb,
    lightText: rgbToHex(lightTextRgb[0], lightTextRgb[1], lightTextRgb[2]),
    darkText: rgbToHex(darkTextRgb[0], darkTextRgb[1], darkTextRgb[2]),
  };

  GENERATED_PALETTE_CACHE.set(intIdx, generated);
  return generated;
}

/**
 * Returns the indices of the top `limit` active experts sorted by share descending.
 */
export function getTopActiveExperts(
  expertShare: Record<string, number>,
  experts: string[],
  limit: number
): number[] {
  if (limit <= 0 || experts.length === 0) {
    return [];
  }
  const scored = experts.map((name, idx) => ({
    idx,
    share: Number.isFinite(expertShare[name]) ? expertShare[name] : 0,
  }));
  scored.sort((a, b) => b.share - a.share || a.idx - b.idx);
  return scored.slice(0, Math.min(limit, experts.length)).map((item) => item.idx);
}

export function expertRgba(index: number, alpha: number): string {
  const [r, g, b] = getExpertColor(index).rgb;
  const clamped = Math.max(0, Math.min(1, alpha));
  return `rgba(${r}, ${g}, ${b}, ${clamped.toFixed(3)})`;
}

export function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace("#", "");
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${Math.max(0, Math.min(1, alpha)).toFixed(3)})`;
}

export function formatPercent(value: number, digits = 1): string {
  return `${(value * 100).toFixed(digits)}%`;
}

export function downloadBlob(content: string | Blob, filename: string, mimeType?: string): void {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType ?? "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
