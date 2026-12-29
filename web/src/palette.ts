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

export function getExpertColor(index: number): ExpertColor {
  const safeIdx = ((index % EXPERT_PALETTE.length) + EXPERT_PALETTE.length) % EXPERT_PALETTE.length;
  return EXPERT_PALETTE[safeIdx];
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
