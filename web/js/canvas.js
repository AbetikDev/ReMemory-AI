/**
 * ReMemory AI: artwork surface. Draws the reference, fragments and audit layers,
 * the contour, beam and wireframe overlays, and handles pointer tools.
 */

import { api } from "./api.js";
import { dragArea, getArea, MIN_POINTS, pressArea, releaseArea } from "./area_editor.js";
import { decimal, tr } from "./i18n.js";
import { getDraft, strokeEnd, strokeMove, strokeStart } from "./loss_editor.js";
import { getAuditLayers, getOutline } from "./masks.js";
import { formatLength, getEffectiveH, getSelectedFragment, loadImageCached, projectPoint, state } from "./state.js";

const NS = "http://www.w3.org/2000/svg";
const CONTOUR_COLORS = {
  confirmed: "#4fe3a8",
  quarantine: "#ff9f3d",
  rejected: "#ff6b66",
  error: "#ff6b66",
};
const DEFAULT_LAYERS = {
  fact_enabled: true,
  fact_opacity: 1,
  loss_audit_enabled: true,
  loss_audit_opacity: 0.85,
  hypothesis_enabled: false,
  hypothesis_opacity: 0.45,
  hypothesis_method: "lines",
};

let viewport = null;
let canvasEl = null;
let ctx = null;
let svgEl = null;
let beamEl = null;
let tagsEl = null;
let minimapEl = null;
let hooks = {};
let autoFit = true;
let coverFit = true;

const loading = new Set();
const failed = new Set();

/** Cached image, or null while it loads (a redraw follows when it arrives). */
function image(url) {
  if (!url) return null;
  const hit = state.imageCache.get(url);
  if (hit) return hit;
  if (!loading.has(url) && !failed.has(url)) {
    loading.add(url);
    viewport.setAttribute("aria-busy", "true");
    loadImageCached(url).then((img) => {
      loading.delete(url);
      viewport.setAttribute("aria-busy", String(loading.size > 0));
      if (!img) failed.add(url);
      renderCanvas();
    });
  }
  return null;
}

export function currentStateUrl(snap) {
  if (!snap) return null;
  return snap.aligned_url && !failed.has(snap.aligned_url) ? snap.aligned_url : snap.image_url;
}

/** hooks: onPlaneDraft(), onSelect(id), onNudge(delta) */
export function initCanvas(callbacks) {
  hooks = callbacks;
  viewport = document.getElementById("canvas-viewport");
  canvasEl = document.getElementById("main-canvas");
  ctx = canvasEl.getContext("2d");
  svgEl = document.getElementById("overlay-svg");
  beamEl = document.getElementById("beam-svg");
  tagsEl = document.getElementById("canvas-tags");
  minimapEl = document.getElementById("minimap-canvas");

  new ResizeObserver(() => {
    if (autoFit) fitToViewport();
    else renderCanvas();
  }).observe(viewport);
  window.addEventListener("scroll", () => renderCanvas(), { passive: true });
  document.getElementById("fragment-list").addEventListener("scroll", () => renderCanvas(), { passive: true });

  viewport.addEventListener(
    "wheel",
    (e) => {
      if (!state.project?.reference) return;
      e.preventDefault();
      const p = local(e);
      zoomAt(p.x, p.y, Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0022)));
    },
    { passive: false }
  );
  bindPointerTools();
  bindCurtain();
}

function local(e) {
  const r = viewport.getBoundingClientRect();
  return { x: e.clientX - r.left, y: e.clientY - r.top };
}

/** An end of the measured line can be grabbed and moved. */
function nearScreen(point, p) {
  const s = refToScreen(point.x, point.y);
  return Math.hypot(s.x - p.x, s.y - p.y) < 12;
}

function clampToRef(p) {
  const { width, height } = state.project.reference;
  return { x: Math.max(0, Math.min(width, p.x)), y: Math.max(0, Math.min(height, p.y)) };
}

function bindPointerTools() {
  let drag = null;
  let grip = -1;

  viewport.addEventListener("pointerdown", (e) => {
    if (e.target.closest("#compare-curtain") || !state.project?.reference || e.button > 0) return;
    const p = local(e);
    const ref = screenToRef(p.x, p.y);

    if (state.drawingPlane) {
      const { width, height } = state.project.reference;
      state.planeDraftPoints.push([
        Math.max(0, Math.min(width, Math.round(ref.x))),
        Math.max(0, Math.min(height, Math.round(ref.y))),
      ]);
      hooks.onPlaneDraft();
      renderCanvas();
      return;
    }

    const frag = getSelectedFragment();
    const editing = state.manualMode && frag;
    let kind = "pan";
    if (canOutline()) {
      kind = "outline";
      pressArea(clampToRef(ref), 12 / state.zoom);
      renderCanvas();
    } else if (state.tool === "measure" && state.viewMode === "audit") {
      kind = "measure";
      grip = state.measure ? state.measure.findIndex((m) => nearScreen(m, p)) : -1;
      if (grip < 0) {
        state.measure = [clampToRef(ref), clampToRef(ref)];
        grip = 1;
      }
    } else if (canPaint() && !e.target.closest("button")) {
      kind = "paint";
      strokeStart(ref);
      renderCanvas();
    } else if (editing && state.tool === "rotate") kind = "rotate";
    else if (editing && state.tool === "select" && hitTest(frag, ref)) kind = "move";

    drag = { kind, start: p, last: p, panX: state.panX, panY: state.panY, moved: false };
    viewport.setPointerCapture(e.pointerId);
  });

  viewport.addEventListener("pointermove", (e) => {
    const p = local(e);
    const draft = getDraft();
    if (draft) draft.cursor = screenToRef(p.x, p.y);
    const outline = getArea();
    if (outline) outline.cursor = clampToRef(screenToRef(p.x, p.y));
    if (!drag) {
      updateCursor(p);
      if (draft || (outline && !outline.closed)) renderCanvas();
      return;
    }
    if (Math.hypot(p.x - drag.start.x, p.y - drag.start.y) > 4) drag.moved = true;
    if (drag.kind === "outline") {
      if (drag.moved) dragArea(outline.cursor);
      renderCanvas();
    } else if (drag.kind === "paint") {
      for (const c of e.getCoalescedEvents?.() || []) {
        const q = local(c);
        strokeMove(screenToRef(q.x, q.y));
      }
      const last = getDraft().stroke.points.at(-1);
      if (last.x !== getDraft().cursor.x || last.y !== getDraft().cursor.y) strokeMove(getDraft().cursor);
      renderCanvas();
    } else if (drag.kind === "measure") {
      state.measure[grip] = clampToRef(screenToRef(p.x, p.y));
      renderCanvas();
    } else if (drag.kind === "move") {
      hooks.onNudge({ dx: (p.x - drag.last.x) / state.zoom, dy: (p.y - drag.last.y) / state.zoom });
    } else if (drag.kind === "rotate") {
      const frag = getSelectedFragment();
      const c = projectPoint(state.manualH, frag.asset_meta.width / 2, frag.asset_meta.height / 2);
      const s = refToScreen(c.x, c.y);
      const turn = Math.atan2(p.y - s.y, p.x - s.x) - Math.atan2(drag.last.y - s.y, drag.last.x - s.x);
      hooks.onNudge({ rotDeg: (Math.atan2(Math.sin(turn), Math.cos(turn)) * 180) / Math.PI });
    } else if (drag.moved) {
      autoFit = false;
      state.panX = drag.panX + p.x - drag.start.x;
      state.panY = drag.panY + p.y - drag.start.y;
      viewport.dataset.cursor = "grabbing";
      renderCanvas();
    }
    drag.last = p;
  });

  const finish = (e) => {
    if (!drag) return;
    const { kind, moved, start } = drag;
    drag = null;
    if (kind === "paint" && getDraft()) {
      strokeEnd(e.type === "pointercancel");
      hooks.onPaint();
    }
    if (kind === "outline" && getArea()) {
      releaseArea();
      hooks.onOutline();
    }
    if (kind === "measure") {
      const [a, b] = state.measure;
      if (Math.hypot(b.x - a.x, b.y - a.y) < 1) state.measure = null;
      hooks.onMeasure();
    }
    if (e.type === "pointerup" && kind === "pan" && !moved && state.tool === "select" && state.viewMode === "canvas") {
      const ref = screenToRef(start.x, start.y);
      const hit = [...state.project.fragments].reverse().find((f) => isPlaced(f) && hitTest(f, ref));
      if (hit && hit.id !== state.selectedFragmentId) hooks.onSelect(hit.id);
    }
    updateCursor(local(e));
    renderCanvas();
  };
  viewport.addEventListener("pointerup", finish);
  viewport.addEventListener("pointercancel", finish);
  viewport.addEventListener("pointerleave", () => {
    const draft = getDraft();
    if (!draft || drag) return;
    draft.cursor = null;
    renderCanvas();
  });
}

/** Holding Space or picking the hand tool pans instead of painting. */
function canPaint() {
  const draft = getDraft();
  return Boolean(draft) && !draft.saving && !state.spaceHeld && state.tool === "select" && state.viewMode === "audit";
}

function canOutline() {
  const area = getArea();
  return Boolean(area) && !area.saving && !state.spaceHeld && state.tool === "select" && state.viewMode === "audit";
}

function updateCursor(p) {
  let cursor = "";
  if (canOutline()) cursor = "crosshair";
  else if (canPaint()) cursor = getDraft().shape === "brush" ? "none" : "crosshair";
  else if ((getDraft() || getArea()) && state.spaceHeld) cursor = "grab";
  else if (state.drawingPlane || (state.tool === "measure" && state.viewMode === "audit")) cursor = "crosshair";
  else if (state.tool === "pan" || (state.tool === "rotate" && state.manualMode)) cursor = "grab";
  else if (state.manualMode && hitTest(getSelectedFragment(), screenToRef(p.x, p.y))) cursor = "move";
  viewport.dataset.cursor = cursor;
}

function bindCurtain() {
  const curtain = document.getElementById("compare-curtain");
  const setSplit = (v) => {
    state.compareSplit = Math.max(0.03, Math.min(0.97, v));
    updateCurtainPosition();
    renderCanvas();
  };
  curtain.addEventListener("pointerdown", (e) => {
    e.stopPropagation();
    curtain.setPointerCapture(e.pointerId);
  });
  curtain.addEventListener("pointermove", (e) => {
    if (!curtain.hasPointerCapture(e.pointerId)) return;
    setSplit(local(e).x / viewport.clientWidth);
  });
  curtain.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") setSplit(state.compareSplit - 0.03);
    else if (e.key === "ArrowRight") setSplit(state.compareSplit + 0.03);
  });
}

export function updateCurtainPosition() {
  const curtain = document.getElementById("compare-curtain");
  const pct = state.compareSplit * 100;
  curtain.style.left = `${pct}%`;
  curtain.setAttribute("aria-valuenow", String(Math.round(pct)));
}

/* ---------- Viewport transform ---------- */

/** Free area between the floating panels, in viewport coordinates. */
function freeArea() {
  const vp = viewport.getBoundingClientRect();
  const area = { x0: 24, y0: 24, x1: vp.width - 24, y1: vp.height - 24 };
  if (window.innerWidth <= 960) return area;
  if (state.viewMode === "audit") return { x0: 46, y0: 64, x1: vp.width - 46, y1: vp.height - 100 };
  const box = (selector) => {
    const r = document.querySelector(selector).getBoundingClientRect();
    return r.width ? r : null;
  };
  const rail = box("#left-rail");
  const insp = box("#right-inspector");
  const strip = box(".fragment-strip");
  if (rail) area.x0 = rail.right + 16;
  if (insp) area.x1 = insp.left - 18;
  if (strip) area.y1 = strip.top - 18;
  area.y0 = box(".top-island").bottom + 16;
  return area;
}

/** Mosaics fit between the panels; facades fill the window behind them. */
export function fitToViewport({ toggle = false } = {}) {
  const ref = state.project?.reference;
  if (!ref || !viewport.clientWidth) return;
  if (toggle && autoFit) coverFit = !coverFit;
  autoFit = true;
  const cover = coverFit && state.project.domain === "building" && state.viewMode !== "audit";
  const area = cover
    ? { x0: 0, y0: 0, x1: viewport.clientWidth, y1: viewport.clientHeight }
    : freeArea();
  const w = Math.max(80, area.x1 - area.x0);
  const h = Math.max(80, area.y1 - area.y0);
  state.zoom = cover ? Math.max(w / ref.width, h / ref.height) : Math.min(w / ref.width, h / ref.height);
  state.panX = area.x0 + (w - ref.width * state.zoom) / 2;
  state.panY = area.y0 + (h - ref.height * state.zoom) / 2;
  renderCanvas();
}

export function resetFit() {
  autoFit = true;
  coverFit = true;
  fitToViewport();
}

export function zoomBy(factor) {
  zoomAt(viewport.clientWidth / 2, viewport.clientHeight / 2, factor);
}

function zoomAt(mx, my, factor) {
  autoFit = false;
  const next = Math.max(0.1, Math.min(10, state.zoom * factor));
  const ratio = next / state.zoom;
  state.panX = mx - (mx - state.panX) * ratio;
  state.panY = my - (my - state.panY) * ratio;
  state.zoom = next;
  renderCanvas();
}

export function refToScreen(x, y) {
  return { x: state.panX + x * state.zoom, y: state.panY + y * state.zoom };
}

export function screenToRef(x, y) {
  return { x: (x - state.panX) / state.zoom, y: (y - state.panY) / state.zoom };
}

/* ---------- Fragments ---------- */

function isPlaced(f) {
  if (!f?.asset_meta || !getEffectiveH(f)) return false;
  return f.state === "confirmed" || f.state === "proposed" || f.id === state.selectedFragmentId;
}

/** Fragment outline in reference pixels; the frame rectangle until the cutout has loaded. */
function outlineInRef(f) {
  const H = f && getEffectiveH(f);
  if (!H || !f.asset_meta) return [];
  const img = image(f.cutout_url);
  let pts = img ? getOutline(f.cutout_url, img) : [];
  if (pts.length < 3) pts = [[0, 0], [1, 0], [1, 1], [0, 1]];
  return pts.map(([u, v]) => projectPoint(H, u * f.asset_meta.width, v * f.asset_meta.height)).filter(Boolean);
}

function hitTest(f, p) {
  const pts = outlineInRef(f);
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const a = pts[i];
    const b = pts[j];
    if (a.y > p.y !== b.y > p.y && p.x < ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y) + a.x) inside = !inside;
  }
  return inside;
}

/**
 * Draw a cutout through H. The projected corners define an affine map, which is exact
 * for in-plane similarity and close for the mild perspective of a flat fragment.
 */
function drawFragment(context, f, H, toScreen, alpha, flight = null) {
  const img = image(f.cutout_url);
  if (!img || !H || !f.asset_meta) return;
  const { width, height } = f.asset_meta;
  const pts = [[0, 0], [width, 0], [0, height]].map(([x, y]) => projectPoint(H, x, y));
  if (pts.some((p) => !p)) return;
  let [s0, s1, s2] = pts.map((p) => toScreen(p.x, p.y));
  if (flight) {
    const left = Math.pow(1 - flight.t, 3);
    const cx = (s1.x + s2.x) / 2;
    const cy = (s1.y + s2.y) / 2;
    const grow = 1 - left * 0.6;
    [s0, s1, s2] = [s0, s1, s2].map((s) => ({
      x: cx + (s.x - cx) * grow + (flight.from.x - cx) * left,
      y: cy + (s.y - cy) * grow + (flight.from.y - cy) * left,
    }));
  }
  context.save();
  context.globalAlpha = alpha;
  context.transform(
    (s1.x - s0.x) / img.naturalWidth,
    (s1.y - s0.y) / img.naturalWidth,
    (s2.x - s0.x) / img.naturalHeight,
    (s2.y - s0.y) / img.naturalHeight,
    s0.x,
    s0.y
  );
  context.drawImage(img, 0, 0);
  context.restore();
}

let beamTimer = 0;

/** Links the chosen thumbnail with its place for a moment, then clears the photo. */
export function showBeam() {
  clearTimeout(beamTimer);
  beamEl.classList.remove("faded");
  renderCanvas();
  beamTimer = setTimeout(() => beamEl.classList.add("faded"), 1100);
}

export function triggerTryOnAnimation(fragId) {
  state.previewFragmentId = fragId;
  state.tryOnAnim = null;
  const thumb = document.querySelector(`.frag-thumb[data-frag-id="${fragId}"]`);
  if (state.reducedMotion || !thumb) {
    renderCanvas();
    return;
  }
  const t = thumb.getBoundingClientRect();
  const v = viewport.getBoundingClientRect();
  state.tryOnAnim = {
    fragId,
    startMs: performance.now(),
    durationMs: 680,
    from: { x: t.left + t.width / 2 - v.left, y: t.top + t.height / 2 - v.top },
  };
  const step = () => {
    if (!state.tryOnAnim) return;
    if (performance.now() - state.tryOnAnim.startMs >= state.tryOnAnim.durationMs) state.tryOnAnim = null;
    else requestAnimationFrame(step);
    renderCanvas();
  };
  requestAnimationFrame(step);
}

/* ---------- Rendering ---------- */

export function renderCanvas() {
  if (!ctx) return;
  const w = viewport.clientWidth;
  const h = viewport.clientHeight;
  const dpr = window.devicePixelRatio || 1;
  if (canvasEl.width !== Math.round(w * dpr) || canvasEl.height !== Math.round(h * dpr)) {
    canvasEl.width = Math.round(w * dpr);
    canvasEl.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  svgEl.replaceChildren();
  beamEl.replaceChildren();
  tagsEl.replaceChildren();
  document.getElementById("zoom-readout").textContent = `${Math.round(state.zoom * 100)}%`;

  const proj = state.project;
  const refImg = image(proj?.reference?.url);
  if (!refImg || !w) return;

  const frame = { ...refToScreen(0, 0), w: proj.reference.width * state.zoom, h: proj.reference.height * state.zoom };
  const active = getSelectedFragment();

  if (state.compare) {
    drawCompare(proj, refImg, frame, w, h);
  } else if (state.viewMode === "original") {
    drawImageIn(refImg, frame, 1);
  } else if (state.viewMode === "audit") {
    drawAudit(proj, refImg, frame);
  } else {
    // The current state shows the gaps being filled; without a snapshot the archive photo stands in
    drawImageIn(image(currentStateUrl(proj.snapshots?.at(-1))) || refImg, frame, state.refOpacity);
    drawConfirmed(proj, 1);
    drawPreview(active);
    drawPlanes(proj);
    drawActive(active);
  }
  renderMinimap(refImg, proj.reference, active);
}

function drawImageIn(img, f, alpha) {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.drawImage(img, f.x, f.y, f.w, f.h);
  ctx.restore();
}

function drawConfirmed(proj, alpha) {
  for (const f of proj.fragments) {
    if (f.state === "confirmed" && f.confirmed_H && !(state.manualMode && f.id === state.selectedFragmentId)) {
      drawFragment(ctx, f, f.confirmed_H, refToScreen, alpha);
    }
  }
}

function drawPreview(active) {
  if (!active || (active.state === "confirmed" && !state.manualMode)) return;
  if (!state.manualMode && active.state !== "proposed" && state.previewFragmentId !== active.id) return;
  const anim = state.tryOnAnim?.fragId === active.id ? state.tryOnAnim : null;
  const flight = anim && { from: anim.from, t: Math.min(1, (performance.now() - anim.startMs) / anim.durationMs) };
  drawFragment(ctx, active, getEffectiveH(active), refToScreen, 0.94, flight);
}

function drawCompare(proj, refImg, frame, w, h) {
  const split = w * state.compareSplit;
  const half = (x, width, paint) => {
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, 0, width, h);
    ctx.clip();
    paint();
    ctx.restore();
  };
  half(0, split, () => drawImageIn(refImg, frame, 1));
  half(split, w - split, () => {
    const now = state.viewMode === "audit" && image(currentStateUrl(proj.snapshots?.at(-1)));
    if (now) {
      drawImageIn(now, frame, 1);
    } else {
      const base = image(currentStateUrl(proj.snapshots?.at(-1)));
      drawImageIn(base || refImg, frame, base ? 1 : 0.24);
      drawConfirmed(proj, 1);
    }
  });
}

function drawAudit(proj, refImg, frame) {
  if (getDraft()) return drawLossDraft(proj, refImg, frame);
  if (getArea()) return drawAreaDraft(refImg, frame);
  const layers = { ...DEFAULT_LAYERS, ...proj.layers };
  const focus = state.auditFocus;
  const showFact = layers.fact_enabled || focus === "fact";
  const showLoss = layers.loss_audit_enabled && focus === "loss";
  const showHyp = focus === "hyp" || (layers.hypothesis_enabled && focus === "loss");
  const snap = proj.snapshots?.at(-1);

  if (!snap) {
    drawImageIn(refImg, frame, showFact ? layers.fact_opacity : 0.15);
    drawConfirmed(proj, layers.fact_opacity);
    drawMeasure();
    return;
  }
  const now = image(currentStateUrl(snap));
  const mask = image(snap.loss_mask_url);
  if (!now || !mask) return;
  const split = getAuditLayers(currentStateUrl(snap) + snap.loss_mask_url + (proj.work_area?.id || ""), now, mask, refImg, normalizedOutline(proj));
  if (showFact) {
    drawImageIn(split.fact, frame, layers.fact_opacity);
    drawConfirmed(proj, layers.fact_opacity);
  }
  if (showLoss) drawImageIn(split.ruin, frame, layers.loss_audit_opacity);
  const method = layers.hypothesis_method;
  if (showHyp && method === "lines") {
    drawImageIn(split.hyp, frame, layers.hypothesis_opacity);
  } else if (showHyp) {
    // The damage stays visible wherever nothing could be proposed
    if (!showLoss) drawImageIn(split.ruin, frame, 0.5);
    const layer = image(api.hypothesisUrl(proj, snap, method, "layer"));
    if (layer) drawImageIn(layer, frame, layers.hypothesis_opacity);
    drawImageIn(split.rim, frame, 1);
  }

  const part = outlineBox(proj);
  const zone = {
    x: frame.x + part.x * state.zoom,
    y: frame.y + part.y * state.zoom,
    w: part.width * state.zoom,
    h: part.height * state.zoom,
  };
  drawDimensions(part, zone);
  const loss = Number(snap.loss_ratio_percent);
  const pct = (v) => `${decimal(v.toFixed(1))}%`;
  if (showFact) tag(tr`Вціліле (${pct(100 - loss)})`, "#2fcb8b", zone.x + 66, zone.y - 10);
  if (split.box && (showLoss || showHyp)) {
    const cx = frame.x + frame.w * split.box.cx;
    if (showLoss) tag(tr`Зона руйнування (${pct(loss)})`, "#ff9f3d", cx, frame.y + frame.h * split.box.y0 - 8);
    if (showHyp) tag({ archive: tr("Гіпотеза за архівом"), symmetry: tr("Гіпотеза за симетрією"), ai: tr("Гіпотеза з участю ШІ") }[method] || tr("Лінії архіву в зоні втрат"), "#a874ff", cx, frame.y + frame.h * split.box.y1 - 12);
  }
  drawMeasure();
}

function normalizedOutline(proj) {
  const { width, height } = proj.reference;
  return proj.work_area ? proj.work_area.polygon_xy.map(([x, y]) => [x / width, y / height]) : null;
}

/** Bounds of the outline, or the whole photo, in reference pixels. */
function outlineBox(proj) {
  if (!proj.work_area) return { x: 0, y: 0, width: proj.reference.width, height: proj.reference.height };
  const xs = proj.work_area.polygon_xy.map((p) => p[0]);
  const ys = proj.work_area.polygon_xy.map((p) => p[1]);
  const x = Math.min(...xs);
  const y = Math.min(...ys);
  return { x, y, width: Math.max(...xs) - x, height: Math.max(...ys) - y };
}

/** Archive photo with everything outside the draft outline darkened. */
function drawAreaDraft(refImg, frame) {
  const area = getArea();
  drawImageIn(refImg, frame, 1);
  const pts = area.points.map((p) => refToScreen(p.x, p.y));
  if (area.closed) {
    const hole = `M${pts.map((p) => `${p.x} ${p.y}`).join("L")}Z`;
    svg(svgEl, "path", { class: "area-shade", d: `M${frame.x} ${frame.y}h${frame.w}v${frame.h}h${-frame.w}Z${hole}` });
    svg(svgEl, "polygon", { class: "area-line", points: toPoints(pts) });
  } else if (pts.length) {
    const next = area.cursor && canOutline() ? [refToScreen(area.cursor.x, area.cursor.y)] : [];
    svg(svgEl, "polyline", { class: "area-line", points: toPoints([...pts, ...next]) });
  }
  pts.forEach((p, i) => {
    const closes = i === 0 && !area.closed && pts.length >= MIN_POINTS;
    svg(svgEl, "circle", { class: `area-dot${i === area.active ? " active" : ""}`, cx: p.x, cy: p.y, r: closes ? 9 : 5.5 });
  });
}

/** Photo with the draft loss zone over it, plus the brush outline or the lasso path. */
function drawLossDraft(proj, refImg, frame) {
  const draft = getDraft();
  const now = image(currentStateUrl(proj.snapshots.at(-1)));
  const photo = draft.showArchive ? refImg : now;
  if (photo) drawImageIn(photo, frame, 1);
  drawImageIn(draft.canvas, frame, 0.5);
  if (proj.work_area) {
    const pts = proj.work_area.polygon_xy.map(([x, y]) => refToScreen(x, y));
    svg(svgEl, "polygon", { class: "area-line", points: toPoints(pts) });
  }
  const c = draft.action === "add" ? "#ffb15c" : "#7df0c0";
  const { stroke, cursor } = draft;
  if (stroke?.shape === "lasso") {
    svg(svgEl, "polygon", { class: "lasso-path", style: `--c:${c}`, points: toPoints(stroke.points.map((p) => refToScreen(p.x, p.y))) });
  } else if (cursor && draft.shape === "brush" && canPaint()) {
    const p = refToScreen(cursor.x, cursor.y);
    svg(svgEl, "circle", { class: "brush-ring", style: `--c:${c}`, cx: p.x, cy: p.y, r: Math.max(2, (draft.size * state.zoom) / 2) });
  }
  drawMeasure();
}

function drawDimensions(ref, f) {
  const yb = f.y + f.h + 14;
  const xl = f.x - 14;
  const line = (x1, y1, x2, y2) => svg(svgEl, "line", { class: "dim-line", x1, y1, x2, y2 });
  line(f.x, yb, f.x + f.w, yb);
  line(f.x, yb - 4, f.x, yb + 4);
  line(f.x + f.w, yb - 4, f.x + f.w, yb + 4);
  const label = { fill: "#a9ecd0", "font-size": 11, "text-anchor": "middle" };
  svg(svgEl, "text", { ...label, x: f.x + f.w / 2, y: yb + 16 }).textContent = lengthLabel(ref.width);
  if (xl < 24) return;
  line(xl, f.y, xl, f.y + f.h);
  line(xl - 4, f.y, xl + 4, f.y);
  line(xl - 4, f.y + f.h, xl + 4, f.y + f.h);
  const mid = f.y + f.h / 2;
  svg(svgEl, "text", { ...label, x: xl - 7, y: mid, transform: `rotate(-90 ${xl - 7} ${mid})` }).textContent = lengthLabel(ref.height);
}

/** Millimetres to metres once the scale is set, reference pixels until then. */
function lengthLabel(px) {
  const scale = state.scaleEdit ? null : state.project.scale;
  return scale ? formatLength(px * scale.m_per_px) : `${Math.round(px)} px`;
}

function drawMeasure() {
  if (!state.measure) return;
  const [a, b] = state.measure;
  const s = refToScreen(a.x, a.y);
  const t = refToScreen(b.x, b.y);
  svg(svgEl, "line", { class: "measure-line", x1: s.x, y1: s.y, x2: t.x, y2: t.y });
  for (const p of [s, t]) svg(svgEl, "circle", { class: "plane-dot", cx: p.x, cy: p.y, r: 4 });
  tag(lengthLabel(Math.hypot(b.x - a.x, b.y - a.y)), "#62dcff", (s.x + t.x) / 2, (s.y + t.y) / 2 - 8);
}

function tag(text, color, x, y) {
  const el = document.createElement("span");
  el.className = "canvas-tag";
  el.style.setProperty("--c", color);
  el.style.left = `${x}px`;
  el.style.top = `${y}px`;
  el.textContent = text;
  tagsEl.appendChild(el);
}

function svg(parent, name, attrs) {
  const el = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  parent.appendChild(el);
  return el;
}

const toPoints = (pts) => pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");

function drawPlanes(proj) {
  if (proj.domain === "building" && state.wireframe) {
    const area = freeArea();
    for (const plane of proj.planes || []) {
      const pts = plane.polygon_xy.map(([x, y]) => refToScreen(x, y));
      if (pts.length === 4) {
        const mix = (a, b, t) => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
        for (const t of [0.25, 0.5, 0.75]) {
          for (const [a, b] of [
            [mix(pts[0], pts[1], t), mix(pts[3], pts[2], t)],
            [mix(pts[0], pts[3], t), mix(pts[1], pts[2], t)],
          ]) {
            svg(svgEl, "line", { class: "plane-grid", x1: a.x, y1: a.y, x2: b.x, y2: b.y });
          }
        }
      }
      svg(svgEl, "polygon", { class: "plane-line", points: toPoints(pts) });
      for (const p of pts) svg(svgEl, "circle", { class: "plane-dot", cx: p.x, cy: p.y, r: 2.5 });
      const xs = pts.map((p) => p.x);
      const left = Math.max(area.x0 + 40, Math.min(...xs));
      const right = Math.min(area.x1 - 40, Math.max(...xs));
      if (right - left > 60) tag(plane.label, "#62dcff", (left + right) / 2, Math.max(area.y0 + 30, Math.min(...pts.map((p) => p.y)) - 8));
    }
  }
  if (state.drawingPlane && state.planeDraftPoints.length) {
    const pts = state.planeDraftPoints.map(([x, y]) => refToScreen(x, y));
    svg(svgEl, pts.length > 2 ? "polygon" : "polyline", { class: "plane-line plane-draft", points: toPoints(pts) });
    for (const p of pts) svg(svgEl, "circle", { class: "plane-dot", cx: p.x, cy: p.y, r: 5 });
  }
}

function drawActive(active) {
  const outline = outlineInRef(active);
  // A degenerate homography throws points far off the work; its outline would mean nothing
  const { width, height } = state.project.reference;
  const near = (v, size) => v > -size * 0.25 && v < size * 1.25;
  if (!outline.every((p) => near(p.x, width) && near(p.y, height))) return;
  const pts = outline.map((p) => refToScreen(p.x, p.y));
  if (pts.length < 3 || state.tryOnAnim) return;
  const color = state.manualMode ? "#ffffff" : CONTOUR_COLORS[active.state] || "#3fc4ff";
  svg(svgEl, "polygon", { class: "contour", points: toPoints(pts), style: `--c:${color}` });
  const handles = Math.min(6, pts.length);
  for (let i = 0; i < handles; i++) {
    const p = pts[Math.floor((i * pts.length) / handles)];
    svg(svgEl, "rect", { class: "contour-handle", x: p.x - 4.5, y: p.y - 4.5, width: 9, height: 9, style: `--c:${color}` });
  }
  if (active.state !== "confirmed") drawBeam(active, pts);
}

/** Beam from the strip card to its place on the artwork; it goes away once confirmed. */
function drawBeam(active, pts) {
  const list = document.getElementById("fragment-list").getBoundingClientRect();
  const thumb = document.querySelector(`.frag-thumb[data-frag-id="${active.id}"]`)?.getBoundingClientRect();
  if (!thumb) return;
  const a = { x: thumb.left + thumb.width / 2, y: thumb.top };
  if (a.x < list.left || a.x > list.right) return;
  const v = viewport.getBoundingClientRect();
  const low = pts.reduce((m, p) => (p.y > m.y ? p : m));
  const b = { x: low.x + v.left, y: low.y + v.top };
  if (b.y > a.y - 24) return;
  const bend = (a.y - b.y) * 0.62;
  svg(beamEl, "path", {
    class: "beam",
    d: `M${a.x} ${a.y} C${a.x} ${a.y - bend} ${b.x} ${b.y + bend} ${b.x} ${b.y}`,
  });
  svg(beamEl, "circle", { class: "beam-dot", cx: a.x, cy: a.y, r: 4.5 });
  svg(beamEl, "circle", { class: "beam-dot", cx: b.x, cy: b.y, r: 5 });
}

function renderMinimap(refImg, ref, active) {
  const frame = minimapEl.parentElement;
  const w = frame.clientWidth;
  const h = frame.clientHeight;
  if (!w) return;
  const dpr = window.devicePixelRatio || 1;
  minimapEl.width = Math.round(w * dpr);
  minimapEl.height = Math.round(h * dpr);
  const mc = minimapEl.getContext("2d");
  mc.scale(dpr, dpr);

  const pts = active ? outlineInRef(active) : [];
  const xs = pts.map((p) => p.x);
  const ys = pts.map((p) => p.y);
  const s = Math.max(w / ref.width, h / ref.height);
  const slack = h - ref.height * s;
  const focusY = pts.length ? (Math.min(...ys) + Math.max(...ys)) / 2 : ref.height / 2;
  const ox = (w - ref.width * s) / 2;
  const oy = Math.max(slack, Math.min(0, h / 2 - focusY * s));
  mc.drawImage(refImg, ox, oy, ref.width * s, ref.height * s);
  if (!pts.length) return;
  mc.strokeStyle = "#62dcff";
  mc.fillStyle = "rgba(98, 220, 255, 0.22)";
  mc.lineWidth = 2;
  mc.beginPath();
  mc.roundRect(
    ox + Math.min(...xs) * s,
    oy + Math.min(...ys) * s,
    (Math.max(...xs) - Math.min(...xs)) * s,
    (Math.max(...ys) - Math.min(...ys)) * s,
    4
  );
  mc.fill();
  mc.stroke();
}

/** Picture for the printed report: audit layers, or the confirmed assembly over a faded reference. */
export async function renderReportImage() {
  const proj = state.project;
  const snap = state.viewMode === "audit" ? proj.snapshots?.at(-1) : null;
  const refImg = await loadImageCached(proj.reference.url);
  const c = document.createElement("canvas");
  const k = Math.min(1, 1600 / proj.reference.width);
  c.width = Math.round(proj.reference.width * k);
  c.height = Math.round(proj.reference.height * k);
  const pc = c.getContext("2d");
  pc.fillStyle = "#fff";
  pc.fillRect(0, 0, c.width, c.height);
  if (snap) {
    const now = await loadImageCached(currentStateUrl(snap));
    const mask = await loadImageCached(snap.loss_mask_url);
    const split = getAuditLayers(currentStateUrl(snap) + snap.loss_mask_url + (proj.work_area?.id || ""), now, mask, refImg, normalizedOutline(proj));
    pc.drawImage(split.fact, 0, 0, c.width, c.height);
    pc.drawImage(split.ruin, 0, 0, c.width, c.height);
  } else {
    pc.globalAlpha = 0.3;
    pc.drawImage(refImg, 0, 0, c.width, c.height);
    pc.globalAlpha = 1;
    for (const f of proj.fragments.filter((x) => x.state === "confirmed" && x.confirmed_H)) {
      await loadImageCached(f.cutout_url);
      drawFragment(pc, f, f.confirmed_H, (x, y) => ({ x: x * k, y: y * k }), 1);
    }
  }
  return c.toDataURL("image/jpeg", 0.9);
}
