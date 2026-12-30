/**
 * ReMemory AI: draft of the loss mask while the operator corrects it by hand.
 * The draft canvas is opaque where matter is lost and transparent elsewhere, at full mask
 * resolution. Undo replays the list of operations, so no bitmaps are kept per step.
 */

import { tr } from "./i18n.js";
import { rasterize } from "./masks.js";

const TINT = [255, 146, 46];

let draft = null;

export const getDraft = () => draft;

function makeCanvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

/** Mask image (white = lost) as a tinted bitmap. */
function toLayer(img) {
  const c = makeCanvas(img.naturalWidth, img.naturalHeight);
  const ctx = c.getContext("2d");
  ctx.drawImage(img, 0, 0);
  const data = ctx.getImageData(0, 0, c.width, c.height);
  const d = data.data;
  for (let i = 0; i < d.length; i += 4) {
    const lost = d[i] > 127;
    [d[i], d[i + 1], d[i + 2]] = TINT;
    d[i + 3] = lost ? 255 : 0;
  }
  ctx.putImageData(data, 0, 0);
  return c;
}

export function beginDraft(snapshot, maskImg, refWidth, outline) {
  const base = toLayer(maskImg);
  const canvas = makeCanvas(base.width, base.height);
  draft = {
    snapshotId: snapshot.id,
    base,
    canvas,
    ctx: canvas.getContext("2d"),
    scale: base.width / refWidth,
    ops: [],
    redo: [],
    stroke: null,
    action: "add", // 'add' | 'erase'
    shape: "brush", // 'brush' | 'lasso'
    size: Math.round(refWidth / 40), // brush diameter in reference pixels
    showArchive: false,
    cursor: null, // brush position in reference pixels
    saving: false,
    percent: 0, // share of the outline, or of the whole photo without one
    inside: outline && rasterize(outline, base.width, base.height),
  };
  replay();
}

export function endDraft() {
  draft = null;
}

export const isDirty = () => Boolean(draft?.ops.length);

function replay() {
  const { ctx, canvas, base } = draft;
  ctx.globalCompositeOperation = "copy";
  ctx.drawImage(base, 0, 0);
  ctx.globalCompositeOperation = "source-over";
  draft.ops.forEach((op) => apply(op));
  draft.percent = countPercent(ctx, canvas);
}

function countPercent(ctx, { width, height }) {
  const d = ctx.getImageData(0, 0, width, height).data;
  const { inside } = draft;
  let n = 0;
  let total = 0;
  for (let i = 0; i < width * height; i++) {
    if (inside && !inside[i]) continue;
    total++;
    if (d[i * 4 + 3] > 127) n++;
  }
  return total ? (100 * n) / total : 0;
}

function apply(op, from = 0) {
  const { ctx, scale } = draft;
  if (op.layer) {
    ctx.globalCompositeOperation = "copy";
    ctx.drawImage(op.layer, 0, 0);
    ctx.globalCompositeOperation = "source-over";
    return;
  }
  ctx.globalCompositeOperation = op.action === "add" ? "source-over" : "destination-out";
  ctx.fillStyle = ctx.strokeStyle = `rgb(${TINT})`;
  ctx.beginPath();
  const pts = op.points.slice(from);
  pts.forEach((p, i) => ctx[i ? "lineTo" : "moveTo"](p.x * scale, p.y * scale));
  if (op.shape === "lasso") {
    ctx.closePath();
    ctx.fill();
  } else {
    // A zero-length line still paints a round dot
    if (pts.length === 1) ctx.lineTo(pts[0].x * scale, pts[0].y * scale);
    ctx.lineWidth = op.size * scale;
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.stroke();
  }
  ctx.globalCompositeOperation = "source-over";
}

export function strokeStart(p) {
  draft.stroke = { action: draft.action, shape: draft.shape, size: draft.size, points: [p] };
  if (draft.shape === "brush") apply(draft.stroke);
}

export function strokeMove(p) {
  const { stroke } = draft;
  stroke.points.push(p);
  if (stroke.shape === "brush") apply(stroke, stroke.points.length - 2);
}

/** Finish the stroke; `cancelled` drops it. */
export function strokeEnd(cancelled = false) {
  const { stroke } = draft;
  draft.stroke = null;
  if (!stroke) return;
  if (!cancelled && (stroke.shape === "brush" || stroke.points.length > 2)) push(stroke);
  else replay();
}

function push(op) {
  draft.ops.push(op);
  draft.redo = [];
  replay();
}

export function replaceWith(maskImg) {
  push({ layer: toLayer(maskImg) });
}

export function undoStroke() {
  if (!draft.ops.length || draft.stroke) return;
  draft.redo.push(draft.ops.pop());
  replay();
}

export function redoStroke() {
  if (!draft.redo.length || draft.stroke) return;
  draft.ops.push(draft.redo.pop());
  replay();
}

/** Black and white PNG, white = lost. */
export function exportMask() {
  const { canvas, ctx } = draft;
  const out = makeCanvas(canvas.width, canvas.height);
  const data = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const d = data.data;
  for (let i = 0; i < d.length; i += 4) {
    d[i] = d[i + 1] = d[i + 2] = d[i + 3] > 127 ? 255 : 0;
    d[i + 3] = 255;
  }
  out.getContext("2d").putImageData(data, 0, 0);
  return new Promise((resolve, reject) =>
    out.toBlob((b) => (b ? resolve(b) : reject(new Error(tr("Не вдалося підготувати маску")))), "image/png")
  );
}
