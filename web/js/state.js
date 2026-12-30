/**
 * ReMemory AI — Reactive Studio State & 2D Homography Utilities
 */

import { decimal, locale, tr } from "./i18n.js";

export const state = {
  projects: [],
  project: null,
  selectedFragmentId: null,
  statusFilter: "all",
  viewMode: "canvas", // 'original' | 'canvas' | 'audit'
  auditFocus: "loss", // 'fact' | 'loss' | 'hyp'
  compare: false,
  compareSplit: 0.5,
  spaceHeld: false, // Space pans while the loss mask is being edited
  tool: "select", // 'select' | 'pan' | 'rotate' | 'measure'
  scaleEdit: false, // the measured line is being used to set the scale
  measure: null, // [{x, y}, {x, y}] in reference pixels
  wireframe: true,
  refOpacity: 1.0,
  reducedMotion: window.matchMedia("(prefers-reduced-motion: reduce)").matches,

  // Active try-on / preview state (does not mutate decision)
  previewFragmentId: null,
  pickedCandidate: null, // { matchId, rank }: an alternative position chosen for one match
  tryOnAnim: null, // { startMs, durationMs, fromScreen, fragId }

  // Manual adjustment temporary transform (TZ Section 8)
  manualMode: false,
  manualBaseH: null,
  manualH: null,
  manualDirty: false,

  // Building plane drawing tool (B01)
  drawingPlane: false,
  planeDraftPoints: [],

  // Image cache (asset URL -> HTMLImageElement)
  imageCache: new Map(),

  // Viewport transform (reference pixels -> screen pixels)
  zoom: 1.0,
  panX: 0,
  panY: 0,
};

export function getSelectedFragment() {
  if (!state.project || !state.selectedFragmentId) return null;
  return state.project.fragments.find((f) => f.id === state.selectedFragmentId) || null;
}

/** The alternative position in view, or null while the main proposal is shown. */
export function getPickedCandidate(frag) {
  const pick = state.pickedCandidate;
  const match = frag?.latest_match;
  if (!pick || !match || pick.matchId !== match.id || pick.rank === 1) return null;
  return match.evidence?.candidates?.find((c) => c.rank === pick.rank) || null;
}

export function getEffectiveH(frag) {
  if (!frag) return null;
  if (state.manualMode && state.selectedFragmentId === frag.id && state.manualH) {
    return state.manualH;
  }
  if (frag.state === "confirmed" && frag.confirmed_H) {
    return frag.confirmed_H;
  }
  const picked = getPickedCandidate(frag);
  if (picked?.H) return picked.H;
  if (frag.latest_match && frag.latest_match.H) {
    return frag.latest_match.H;
  }
  return null;
}

export function cloneH(H) {
  return H.map((row) => row.map((v) => Number(v)));
}

export function multiply3x3(A, B) {
  const out = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      out[r][c] = A[r][0] * B[0][c] + A[r][1] * B[1][c] + A[r][2] * B[2][c];
    }
  }
  return out;
}

export function projectPoint(H, x, y) {
  const w = H[2][0] * x + H[2][1] * y + H[2][2];
  if (Math.abs(w) < 1e-9) return null;
  return {
    x: (H[0][0] * x + H[0][1] * y + H[0][2]) / w,
    y: (H[1][0] * x + H[1][1] * y + H[1][2]) / w,
  };
}

export function extractRotationDeg(H) {
  if (!H) return null;
  const rad = Math.atan2(H[1][0], H[0][0]);
  return Math.round((rad * 180) / Math.PI);
}

/** Scale of H at the fragment centre (1 = same pixel scale as the reference). */
export function extractScale(H, meta) {
  if (!H || !meta) return null;
  const x = meta.width / 2;
  const y = meta.height / 2;
  const [c, r, d] = [projectPoint(H, x, y), projectPoint(H, x + 1, y), projectPoint(H, x, y + 1)];
  if (!c || !r || !d) return null;
  return Math.sqrt(Math.abs((r.x - c.x) * (d.y - c.y) - (r.y - c.y) * (d.x - c.x)));
}

/**
 * Apply translation (dx, dy in reference pixels), rotation (deg), or scale delta
 * around the projected center of the fragment mask (TZ Section 8).
 */
export function nudgeHomography(H, fragW, fragH, { dx = 0, dy = 0, rotDeg = 0, scaleDelta = 0 }) {
  const center = projectPoint(H, fragW / 2, fragH / 2) || { x: 0, y: 0 };
  const cx = center.x;
  const cy = center.y;

  const rad = (rotDeg * Math.PI) / 180;
  const s = 1 + scaleDelta;
  const cos = Math.cos(rad) * s;
  const sin = Math.sin(rad) * s;

  const T_to_origin = [
    [1, 0, -cx],
    [0, 1, -cy],
    [0, 0, 1],
  ];
  const R_S = [
    [cos, -sin, 0],
    [sin, cos, 0],
    [0, 0, 1],
  ];
  const T_back = [
    [1, 0, cx + dx],
    [0, 1, cy + dy],
    [0, 0, 1],
  ];
  const M = multiply3x3(T_back, multiply3x3(R_S, T_to_origin));
  return multiply3x3(M, H);
}

export function loadImageCached(url) {
  if (!url) return Promise.resolve(null);
  if (state.imageCache.has(url)) {
    const cached = state.imageCache.get(url);
    if (cached.complete && cached.naturalWidth > 0) return Promise.resolve(cached);
  }
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      state.imageCache.set(url, img);
      resolve(img);
    };
    img.onerror = () => resolve(null);
    img.src = url;
  });
}

export function formatStateLabel(st) {
  const map = {
    uploaded: tr("Завантажено"),
    processing: tr("Аналіз..."),
    proposed: tr("На перевірці"),
    quarantine: tr("Карантин"),
    unmatched: tr("Невизначено"),
    confirmed: tr("Підтверджено"),
    rejected: tr("× Відхилено"),
    error: tr("Помилка"),
  };
  return map[st] || st;
}

/** Metres or square metres with about three significant digits: 0,042 / 3,18 / 41,2 / 1 250. */
export function formatMetric(v) {
  const digits = v === 0 || v >= 100 ? 0 : Math.min(4, Math.max(0, 2 - Math.floor(Math.log10(v))));
  return v.toLocaleString(locale(), { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** Length in the unit people would use on site: mm below 10 cm, cm below 1 m, metres above. */
export function formatLength(m) {
  if (m < 0.1) return tr`${formatMetric(m * 1000)} мм`;
  if (m < 1) return tr`${formatMetric(m * 100)} см`;
  return tr`${formatMetric(m)} м`;
}

/**
 * Fit error in millimetres on the object, or null without a scale. Errors are measured on the
 * reduced working copy of the reference, while the scale refers to the original photo.
 */
export function errorMm(px) {
  const { scale, reference } = state.project || {};
  if (!scale || px === null || px === undefined) return null;
  const mm = (px / (reference.scale_x || 1)) * scale.m_per_px * 1000;
  if (mm < 0.1) return tr("< 0,1 мм");
  return tr`${decimal(mm.toFixed(mm < 10 ? 1 : 0))} мм`;
}

/** "0,38 px" or, once the scale is set, "0,38 px ≈ 5,5 мм". */
export function errorLabel(px, digits = 2) {
  if (px === null || px === undefined) return "—";
  const mm = errorMm(px);
  return `${decimal(Number(px).toFixed(digits))} px${mm ? (mm.startsWith("<") ? ` (${mm})` : ` ≈ ${mm}`) : ""}`;
}
