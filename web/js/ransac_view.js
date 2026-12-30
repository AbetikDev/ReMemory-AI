/**
 * ReMemory AI — RANSAC Evidence Viewer (TZ Section 7, E01 & E02, T07)
 * Displays solid lines for geometric inliers, dashed lines for outliers,
 * supports toggling outliers and line count without altering summary metrics,
 * and allows clicking any pair to inspect exact coordinates and residual error (px).
 */

import { tr } from "./i18n.js";
import { errorLabel, loadImageCached } from "./state.js";

let currentEvidence = null;
let renderedLines = [];

export function initRansacViewer() {
  const showOutliers = document.getElementById("ransac-show-outliers");
  const limitSlider = document.getElementById("ransac-line-limit");
  const limitVal = document.getElementById("ransac-limit-val");
  const canvas = document.getElementById("ransac-canvas");

  showOutliers.addEventListener("change", () => drawEvidence());
  limitSlider.addEventListener("input", () => {
    limitVal.textContent = limitSlider.value;
    drawEvidence();
  });

  canvas.addEventListener("click", (e) => {
    if (!renderedLines.length) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    let best = null;
    let bestDist = 14;
    for (const item of renderedLines) {
      const d = pointToSegmentDist(mx, my, item.x1, item.y1, item.x2, item.y2);
      if (d < bestDist) {
        bestDist = d;
        best = item;
      }
    }
    const inspectEl = document.getElementById("ransac-point-inspect");
    if (best) {
      const p = best.point;
      const tag = p.inlier ? tr("ІНЛАЄР") : tr("ВИКИД");
      inspectEl.textContent = tr`${tag}: фрагм (${p.frag_x}, ${p.frag_y}) → еталон (${p.ref_x}, ${p.ref_y}) • похибка ${errorLabel(p.error_px)}`;
    }
  });
}

export async function openRansacEvidence(evidencePayload) {
  currentEvidence = evidencePayload;
  const dialog = document.getElementById("modal-ransac");
  document.getElementById("ransac-frag-code").textContent = evidencePayload.fragment_code || "";

  const ratioStr =
    evidencePayload.inlier_ratio_percent !== null && evidencePayload.inlier_ratio_percent !== undefined
      ? `${evidencePayload.inlier_ratio_percent}%`
      : "—";
  const errStr =
    errorLabel(evidencePayload.median_error_px);

  document.getElementById("ransac-summary-line").textContent =
    tr`Метод: ${evidencePayload.method} (${evidencePayload.config_id}) • ` +
    tr`Інлаєри: ${evidencePayload.inliers} із ${evidencePayload.pairs} (${ratioStr} узгоджених пар) • ` +
    tr`Медіанна похибка: ${errStr} • Час: ${evidencePayload.elapsed_ms} мс`;

  document.getElementById("ransac-point-inspect").textContent =
    tr("Клікніть пару ліній для перегляду координат і похибки");

  if (!dialog.open) dialog.showModal();
  await drawEvidence();
}

async function drawEvidence() {
  if (!currentEvidence) return;
  const canvas = document.getElementById("ransac-canvas");
  const ctx = canvas.getContext("2d");
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);

  const [fragImg, refImg] = await Promise.all([
    loadImageCached(currentEvidence.fragment_image_url),
    loadImageCached(currentEvidence.reference_image_url),
  ]);

  const gap = 24;
  const leftW = rect.width * 0.36;
  const rightW = rect.width - leftW - gap - 24;
  const pad = 12;
  const availH = rect.height - pad * 2;

  let fragBox = { x: pad, y: pad, w: leftW, h: availH, scale: 1 };
  let refBox = { x: pad + leftW + gap, y: pad, w: rightW, h: availH, scale: 1 };

  if (fragImg && currentEvidence.fragment_dimensions) {
    const fw = currentEvidence.fragment_dimensions.width;
    const fh = currentEvidence.fragment_dimensions.height;
    const s = Math.min(leftW / fw, availH / fh);
    fragBox = {
      x: pad + (leftW - fw * s) / 2,
      y: pad + (availH - fh * s) / 2,
      w: fw * s,
      h: fh * s,
      scale: s,
    };
    ctx.drawImage(fragImg, fragBox.x, fragBox.y, fragBox.w, fragBox.h);
  }

  if (refImg && currentEvidence.reference_dimensions) {
    const rw = currentEvidence.reference_dimensions.width;
    const rh = currentEvidence.reference_dimensions.height;
    const s = Math.min(rightW / rw, availH / rh);
    refBox = {
      x: pad + leftW + gap + (rightW - rw * s) / 2,
      y: pad + (availH - rh * s) / 2,
      w: rw * s,
      h: rh * s,
      scale: s,
    };
    ctx.drawImage(refImg, refBox.x, refBox.y, refBox.w, refBox.h);
  }

  const showOutliers = document.getElementById("ransac-show-outliers").checked;
  const limit = Number(document.getElementById("ransac-line-limit").value);
  const points = (currentEvidence.evidence?.points || []).filter(
    (p) => showOutliers || p.inlier
  );

  renderedLines = [];
  for (const pt of points.slice(0, limit)) {
    const x1 = fragBox.x + pt.frag_x * fragBox.scale;
    const y1 = fragBox.y + pt.frag_y * fragBox.scale;
    const x2 = refBox.x + pt.ref_x * refBox.scale;
    const y2 = refBox.y + pt.ref_y * refBox.scale;

    ctx.save();
    if (pt.inlier) {
      ctx.strokeStyle = "rgba(79, 227, 168, 0.85)";
      ctx.lineWidth = 1.4;
      ctx.setLineDash([]);
    } else {
      ctx.strokeStyle = "rgba(255, 107, 102, 0.6)";
      ctx.lineWidth = 1.0;
      ctx.setLineDash([5, 4]);
    }
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();

    ctx.fillStyle = pt.inlier ? "#4fe3a8" : "#ff6b66";
    ctx.beginPath();
    ctx.arc(x1, y1, 2.5, 0, Math.PI * 2);
    ctx.arc(x2, y2, 2.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    renderedLines.push({ x1, y1, x2, y2, point: pt });
  }
}

function pointToSegmentDist(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len2 = dx * dx + dy * dy;
  if (len2 === 0) return Math.hypot(px - x1, py - y1);
  let t = ((px - x1) * dx + (py - y1) * dy) / len2;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}
