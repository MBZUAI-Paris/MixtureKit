import React, { useState } from "react";
import { Check, Code2, FileJson, ImageDown } from "lucide-react";
import { argmax, buildTraceHtml } from "../math";
import { downloadBlob, expertRgba, formatPercent, getExpertColor } from "../palette";
import type { TraceResponse } from "../types";

interface ExportCardButtonProps {
  trace: TraceResponse;
  modelLabel: string;
  selectedLayer: number | null;
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

/**
 * Pure HTML5 <canvas> 2x Retina Social Card renderer.
 * Outputs a crisp 2400px-wide dark branded PNG ready for X/Twitter, GitHub, and papers.
 */
function exportSocialCardPng(
  trace: TraceResponse,
  modelLabel: string,
  selectedLayer: number | null
): void {
  const width = 1200;
  const scale = 2; // 2x Retina
  const padX = 56;
  const contentWidth = width - padX * 2;
  const layerIdx =
    selectedLayer !== null && selectedLayer >= 0 && selectedLayer < trace.layers.length
      ? selectedLayer
      : null;

  const weights = layerIdx !== null ? trace.layers[layerIdx] : trace.mean_weights;
  const layerText =
    layerIdx !== null
      ? (trace.layer_names[layerIdx] ?? `layer ${layerIdx}`)
      : `All ${trace.layer_names.length} Layers (Avg)`;

  // Measure token pill layout in advance to compute dynamic canvas height
  const measureCanvas = document.createElement("canvas");
  const mCtx = measureCanvas.getContext("2d");
  if (!mCtx) return;

  mCtx.font = '500 18px "JetBrains Mono", ui-monospace, monospace';
  const pillPadX = 10;
  const pillHeight = 34;
  const pillGapX = 7;
  const pillGapY = 10;
  const ribbonInnerWidth = contentWidth - 48;

  interface PillLayout {
    text: string;
    x: number;
    y: number;
    w: number;
    dom: number;
    conf: number;
  }

  const pills: PillLayout[] = [];
  let curX = 0;
  let curY = 0;

  trace.tokens.forEach((rawToken, i) => {
    const row = weights[i] ?? [];
    const dom = argmax(row);
    const conf = row[dom] ?? 0.5;
    const text = rawToken === " " ? "·" : rawToken.replace(/\n/g, "↵");
    const textW = mCtx.measureText(text).width;
    const pillW = Math.max(22, Math.min(ribbonInnerWidth, textW + pillPadX * 2));

    if (curX + pillW > ribbonInnerWidth && curX > 0) {
      curX = 0;
      curY += pillHeight + pillGapY;
    }
    pills.push({ text, x: curX, y: curY, w: pillW, dom, conf });
    curX += pillW + pillGapX;
  });

  const ribbonContentHeight = curY + pillHeight;
  const headerHeight = 140;
  const legendHeight = 52;
  const ribbonBoxHeight = ribbonContentHeight + 48;
  const footerHeight = 68;
  const totalHeight = Math.max(460, 44 + headerHeight + legendHeight + ribbonBoxHeight + footerHeight + 36);

  const canvas = document.createElement("canvas");
  canvas.width = width * scale;
  canvas.height = totalHeight * scale;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.scale(scale, scale);

  // 1. Dark slate background + subtle radial indigo glow
  ctx.fillStyle = "#090d16";
  ctx.fillRect(0, 0, width, totalHeight);

  const glow = ctx.createRadialGradient(width * 0.5, 0, 20, width * 0.5, 40, 560);
  glow.addColorStop(0, "rgba(99, 102, 241, 0.22)");
  glow.addColorStop(1, "rgba(9, 13, 22, 0)");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, width, totalHeight);

  // 2. Outer card frame
  const cardX = 28;
  const cardY = 24;
  const cardW = width - 56;
  const cardH = totalHeight - 48;
  drawRoundedRect(ctx, cardX, cardY, cardW, cardH, 22);
  ctx.fillStyle = "rgba(15, 23, 42, 0.92)";
  ctx.fill();
  ctx.strokeStyle = "rgba(148, 163, 184, 0.2)";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // 3. Brand mark + Title
  const topY = 58;
  // Stylized MoE routing icon
  drawRoundedRect(ctx, padX, topY, 42, 42, 11);
  const iconGrad = ctx.createLinearGradient(padX, topY, padX + 42, topY + 42);
  iconGrad.addColorStop(0, "#6366f1");
  iconGrad.addColorStop(1, "#10b981");
  ctx.fillStyle = iconGrad;
  ctx.fill();

  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(padX + 12, topY + 21);
  ctx.lineTo(padX + 30, topY + 12);
  ctx.moveTo(padX + 12, topY + 21);
  ctx.lineTo(padX + 30, topY + 21);
  ctx.moveTo(padX + 12, topY + 21);
  ctx.lineTo(padX + 30, topY + 30);
  ctx.stroke();

  ctx.fillStyle = "#f8fafc";
  ctx.font = '700 24px "Inter", system-ui, sans-serif';
  ctx.fillText("MixtureKit Studio", padX + 56, topY + 20);

  ctx.fillStyle = "#94a3b8";
  ctx.font = '500 14px "JetBrains Mono", ui-monospace, monospace';
  ctx.fillText(`${modelLabel}  ·  ${trace.method.toUpperCase()}  ·  ${layerText}`, padX + 56, topY + 42);

  // 4. Top-right KPI badges (Entropy & Load CV)
  const badges = [
    { label: "ENTROPY", value: trace.summary.mean_entropy.toFixed(3), color: "#10b981" },
    { label: "LOAD CV", value: trace.summary.load_imbalance_cv.toFixed(3), color: "#6366f1" },
    {
      label: "DEAD",
      value: String(trace.summary.dead_experts.length),
      color: trace.summary.dead_experts.length > 0 ? "#f43f5e" : "#06b6d4",
    },
  ];
  let badgeRight = width - padX;
  for (let i = badges.length - 1; i >= 0; i--) {
    const b = badges[i];
    const bw = 112;
    const bh = 46;
    const bx = badgeRight - bw;
    drawRoundedRect(ctx, bx, topY - 2, bw, bh, 11);
    ctx.fillStyle = "rgba(30, 41, 59, 0.85)";
    ctx.fill();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.2)";
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.font = '600 10px "Inter", system-ui, sans-serif';
    ctx.fillText(b.label, bx + 12, topY + 14);

    ctx.fillStyle = b.color;
    ctx.font = '700 16px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillText(b.value, bx + 12, topY + 34);

    badgeRight = bx - 10;
  }

  // 5. Expert Legend Row
  const legendY = topY + 74;
  let legX = padX;
  const activeDomCounts = new Array<number>(trace.experts.length).fill(0);
  pills.forEach((p) => {
    if (p.dom < activeDomCounts.length) activeDomCounts[p.dom]++;
  });

  trace.experts.forEach((name, idx) => {
    const share = pills.length > 0 ? activeDomCounts[idx] / pills.length : 0;
    const label = `${name}  ${formatPercent(share, 0)}`;
    ctx.font = '600 13px "Inter", system-ui, sans-serif';
    const textW = ctx.measureText(label).width;
    const itemW = textW + 34;

    drawRoundedRect(ctx, legX, legendY, itemW, 30, 8);
    ctx.fillStyle = expertRgba(idx, 0.16);
    ctx.fill();
    ctx.strokeStyle = expertRgba(idx, 0.42);
    ctx.lineWidth = 1;
    ctx.stroke();

    drawRoundedRect(ctx, legX + 10, legendY + 9, 12, 12, 3);
    ctx.fillStyle = getExpertColor(idx).hex;
    ctx.fill();

    ctx.fillStyle = "#f1f5f9";
    ctx.fillText(label, legX + 28, legendY + 20);
    legX += itemW + 12;
  });

  // 6. Token Ribbon Panel
  const ribbonY = legendY + 48;
  drawRoundedRect(ctx, padX, ribbonY, contentWidth, ribbonBoxHeight, 16);
  ctx.fillStyle = "#060a13";
  ctx.fill();
  ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.font = '500 18px "JetBrains Mono", ui-monospace, monospace';
  const startX = padX + 24;
  const startY = ribbonY + 24;

  pills.forEach((p) => {
    const px = startX + p.x;
    const py = startY + p.y;
    const bgAlpha = 0.2 + 0.56 * p.conf;
    const borderAlpha = 0.35 + 0.45 * p.conf;

    drawRoundedRect(ctx, px, py, p.w, pillHeight, 7);
    ctx.fillStyle = expertRgba(p.dom, bgAlpha);
    ctx.fill();
    ctx.strokeStyle = expertRgba(p.dom, borderAlpha);
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = "#f8fafc";
    ctx.fillText(p.text, px + pillPadX, py + 23);
  });

  // 7. Footer branding
  const footY = ribbonY + ribbonBoxHeight + 34;
  ctx.fillStyle = "#64748b";
  ctx.font = '500 13px "Inter", system-ui, sans-serif';
  ctx.fillText(
    "MixtureKit · Open-Source Mixture-of-Experts Merging, Routing Visualization & SteerMoE",
    padX,
    footY
  );

  ctx.fillStyle = "#818cf8";
  ctx.font = '600 13px "JetBrains Mono", ui-monospace, monospace';
  const tag = "github.com/MixtureKit";
  const tagW = ctx.measureText(tag).width;
  ctx.fillText(tag, width - padX - tagW, footY);

  // Trigger PNG download
  canvas.toBlob((blob) => {
    if (blob) {
      downloadBlob(blob, "mixturekit-routing-card.png", "image/png");
    }
  }, "image/png");
}

export const ExportCardButton: React.FC<ExportCardButtonProps> = ({
  trace,
  modelLabel,
  selectedLayer,
}) => {
  const [exported, setExported] = useState(false);

  const handlePng = () => {
    exportSocialCardPng(trace, modelLabel, selectedLayer);
    setExported(true);
    window.setTimeout(() => setExported(false), 1800);
  };

  const handleHtml = () => {
    const htmlContent = trace.html || buildTraceHtml(trace, `${modelLabel} · Routing Trace`);
    downloadBlob(htmlContent, "mixturekit-routing-trace.html", "text/html;charset=utf-8");
  };

  const handleJson = () => {
    const payload = {
      model: modelLabel,
      method: trace.method,
      experts: trace.experts,
      layer_names: trace.layer_names,
      tokens: trace.tokens,
      summary: trace.summary,
      mean_weights: trace.mean_weights,
      layer_load: trace.layer_load,
    };
    downloadBlob(
      JSON.stringify(payload, null, 2),
      "mixturekit-routing-trace.json",
      "application/json;charset=utf-8"
    );
  };

  return (
    <div className="inline-flex items-center gap-1.5">
      <button
        type="button"
        onClick={handlePng}
        className="inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold text-white bg-indigo-600 hover:bg-indigo-500 shadow-sm shadow-indigo-600/30 transition cursor-pointer"
        title="Export 2x Retina branded PNG social card"
      >
        {exported ? <Check className="w-3.5 h-3.5" /> : <ImageDown className="w-3.5 h-3.5" />}
        <span>{exported ? "Saved PNG!" : "PNG Card"}</span>
      </button>

      <button
        type="button"
        onClick={handleHtml}
        className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium studio-input text-studio-secondary hover:text-studio-primary transition cursor-pointer"
        title="Download standalone interactive HTML"
      >
        <Code2 className="w-3.5 h-3.5" />
        <span>HTML</span>
      </button>

      <button
        type="button"
        onClick={handleJson}
        className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium studio-input text-studio-secondary hover:text-studio-primary transition cursor-pointer"
        title="Download structured JSON trace"
      >
        <FileJson className="w-3.5 h-3.5" />
        <span>JSON</span>
      </button>
    </div>
  );
};
