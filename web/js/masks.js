/**
 * ReMemory AI: pixel-derived geometry. Fragment outlines come from the cutout alpha,
 * audit layers from the server loss mask and the archive photo.
 */

const outlines = new Map();
const auditLayers = new Map();

function makeCanvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

/** Outline of the cutout as [u, v] points normalised to the image size. */
export function getOutline(url, img) {
  if (outlines.has(url)) return outlines.get(url);
  const k = Math.min(1, 220 / Math.max(img.naturalWidth, img.naturalHeight));
  const w = Math.max(2, Math.round(img.naturalWidth * k));
  const h = Math.max(2, Math.round(img.naturalHeight * k));
  const ctx = makeCanvas(w, h).getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, w, h);
  const data = ctx.getImageData(0, 0, w, h).data;
  const solid = (x, y) => x >= 0 && y >= 0 && x < w && y < h && data[(y * w + x) * 4 + 3] > 127;
  const points = simplify(traceBoundary(solid, w, h), 1.3).map(([x, y]) => [(x + 0.5) / w, (y + 0.5) / h]);
  outlines.set(url, points);
  return points;
}

const trimmed = new Map();

/** Cutout cropped to its visible pixels, for thumbnails and the inspector. */
export function getTrimmed(url, img) {
  if (trimmed.has(url)) return trimmed.get(url);
  const pts = getOutline(url, img);
  if (pts.length < 3) return url;
  const xs = pts.map((p) => p[0] * img.naturalWidth);
  const ys = pts.map((p) => p[1] * img.naturalHeight);
  const pad = Math.max(img.naturalWidth, img.naturalHeight) * 0.012;
  const x = Math.min(...xs) - pad;
  const y = Math.min(...ys) - pad;
  const w = Math.max(...xs) + pad - x;
  const h = Math.max(...ys) + pad - y;
  const k = Math.min(1, 560 / Math.max(w, h));
  const c = makeCanvas(Math.round(w * k), Math.round(h * k));
  c.getContext("2d").drawImage(img, x, y, w, h, 0, 0, c.width, c.height);
  trimmed.set(url, c.toDataURL());
  return trimmed.get(url);
}

/** Moore-neighbour tracing of the first solid region found. */
function traceBoundary(solid, w, h) {
  let start = null;
  for (let y = 0; y < h && !start; y++) {
    for (let x = 0; x < w; x++) {
      if (solid(x, y)) {
        start = [x, y];
        break;
      }
    }
  }
  if (!start) return [];
  const dirs = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
  const path = [start];
  let [x, y] = start;
  let dir = 0;
  for (let guard = 0; guard < w * h; guard++) {
    let moved = false;
    for (let i = 0; i < 8; i++) {
      const d = (dir + 6 + i) % 8;
      if (solid(x + dirs[d][0], y + dirs[d][1])) {
        x += dirs[d][0];
        y += dirs[d][1];
        dir = d;
        moved = true;
        break;
      }
    }
    if (!moved || (x === start[0] && y === start[1])) break;
    path.push([x, y]);
  }
  return path;
}

/** Ramer-Douglas-Peucker on a closed path, split at the point farthest from the start. */
function simplify(path, eps) {
  if (path.length < 8) return path;
  let far = 0;
  let best = 0;
  path.forEach(([x, y], i) => {
    const d = Math.hypot(x - path[0][0], y - path[0][1]);
    if (d > best) {
      best = d;
      far = i;
    }
  });
  const rdp = (pts) => {
    const [ax, ay] = pts[0];
    const [bx, by] = pts[pts.length - 1];
    const len = Math.hypot(bx - ax, by - ay) || 1;
    let idx = 0;
    let max = 0;
    for (let i = 1; i < pts.length - 1; i++) {
      const d = Math.abs((by - ay) * pts[i][0] - (bx - ax) * pts[i][1] + bx * ay - by * ax) / len;
      if (d > max) {
        max = d;
        idx = i;
      }
    }
    if (max <= eps) return [pts[0], pts[pts.length - 1]];
    return [...rdp(pts.slice(0, idx + 1)).slice(0, -1), ...rdp(pts.slice(idx))];
  };
  return [...rdp(path.slice(0, far + 1)).slice(0, -1), ...rdp([...path.slice(far), path[0]]).slice(0, -1)];
}

/**
 * Split the current-state photo by the loss mask:
 *   fact = surviving matter, ruin = damaged zone, hyp = line drawing of the
 *   archive photo inside the damaged zone, rim = border of that zone. `box` is the loss bounds, normalised.
 * `outline` ([u, v] points) limits the audit: the photo outside it stays, dimmed and unmarked.
 */
export function getAuditLayers(key, currentImg, maskImg, archiveImg, outline = null) {
  if (auditLayers.has(key)) return auditLayers.get(key);
  const k = Math.min(1, 1400 / Math.max(archiveImg.naturalWidth, archiveImg.naturalHeight));
  const w = Math.round(archiveImg.naturalWidth * k);
  const h = Math.round(archiveImg.naturalHeight * k);
  const read = (img) => {
    const ctx = makeCanvas(w, h).getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, w, h);
    return ctx.getImageData(0, 0, w, h);
  };
  const mask = read(maskImg).data;
  const fact = read(currentImg);
  const ruin = read(currentImg);
  const edges = sobel(read(archiveImg).data, w, h);
  const hyp = new ImageData(w, h);
  const rim = new ImageData(w, h);
  const inside = outline && rasterize(outline, w, h);
  const OUT = 2;
  // 0 = surviving, 1 = lost, 2 = outside the outline
  const zone = (x, y) => (inside && !inside[y * w + x] ? OUT : mask[(y * w + x) * 4] > 127 ? 1 : 0);
  const paint = (img, i, r, g, b, a) => {
    const t = a / 255;
    img.data[i] = img.data[i] * (1 - t) + r * t;
    img.data[i + 1] = img.data[i + 1] * (1 - t) + g * t;
    img.data[i + 2] = img.data[i + 2] * (1 - t) + b * t;
  };
  const box = { x0: w, y0: h, x1: 0, y1: 0 };
  let lostCount = 0;
  let lostX = 0;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const here = zone(x, y);
      const l = Math.max(0, x - 2);
      const r = Math.min(w - 1, x + 2);
      const t = Math.max(0, y - 2);
      const b = Math.min(h - 1, y + 2);
      const border = zone(l, y) !== here || zone(r, y) !== here || zone(x, t) !== here || zone(x, b) !== here;
      if (here === OUT) {
        ruin.data[i + 3] = 0;
        fact.data[i + 3] = 80;
      } else if (here) {
        lostCount++;
        lostX += x;
        box.x0 = Math.min(box.x0, x);
        box.x1 = Math.max(box.x1, x);
        box.y0 = Math.min(box.y0, y);
        box.y1 = Math.max(box.y1, y);
        fact.data[i + 3] = 0;
        paint(ruin, i, 255, 146, 46, border ? 255 : 70);
        const e = Math.min(1, Math.max(0, (edges[y * w + x] - 26) / 60));
        hyp.data[i] = 186;
        hyp.data[i + 1] = 140;
        hyp.data[i + 2] = 255;
        hyp.data[i + 3] = border ? 255 : 58 + e * 197;
        if (border) rim.data.set([186, 140, 255, 255], i);
      } else {
        ruin.data[i + 3] = 0;
        const frame = !inside && (x < 3 || y < 3 || x > w - 4 || y > h - 4);
        paint(fact, i, 47, 213, 146, border || frame ? 255 : 26);
      }
    }
  }
  const toCanvas = (img) => {
    const c = makeCanvas(w, h);
    c.getContext("2d").putImageData(img, 0, 0);
    return c;
  };
  const layers = {
    fact: toCanvas(fact),
    ruin: toCanvas(ruin),
    hyp: toCanvas(hyp),
    rim: toCanvas(rim),
    box: box.x1 > box.x0 ? { x0: box.x0 / w, y0: box.y0 / h, x1: box.x1 / w, y1: box.y1 / h, cx: lostX / lostCount / w } : null,
  };
  // Every saved mask correction makes a new entry; keep only the recent ones
  if (auditLayers.size >= 4) auditLayers.delete(auditLayers.keys().next().value);
  auditLayers.set(key, layers);
  return layers;
}

/** 1 for pixels inside the closed path of normalised points. */
export function rasterize(outline, w, h) {
  const ctx = makeCanvas(w, h).getContext("2d", { willReadFrequently: true });
  ctx.beginPath();
  outline.forEach(([u, v], i) => ctx[i ? "lineTo" : "moveTo"](u * w, v * h));
  ctx.fill();
  const d = ctx.getImageData(0, 0, w, h).data;
  return Uint8Array.from({ length: w * h }, (_, i) => (d[i * 4 + 3] > 127 ? 1 : 0));
}

/** Edge strength after a 5 px box blur, so photo grain does not read as drawing. */
function sobel(rgba, w, h) {
  let g = new Float32Array(w * h);
  for (let i = 0; i < g.length; i++) g[i] = rgba[i * 4] * 0.3 + rgba[i * 4 + 1] * 0.59 + rgba[i * 4 + 2] * 0.11;
  for (const [sx, sy] of [[1, 0], [0, 1]]) {
    const out = new Float32Array(g);
    for (let y = 2; y < h - 2; y++) {
      for (let x = 2; x < w - 2; x++) {
        let sum = 0;
        for (let d = -2; d <= 2; d++) sum += g[(y + d * sy) * w + x + d * sx];
        out[y * w + x] = sum / 5;
      }
    }
    g = out;
  }
  const out = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const gx = g[i - w + 1] + 2 * g[i + 1] + g[i + w + 1] - g[i - w - 1] - 2 * g[i - 1] - g[i + w - 1];
      const gy = g[i + w - 1] + 2 * g[i + w] + g[i + w + 1] - g[i - w - 1] - 2 * g[i - w] - g[i - w + 1];
      out[i] = Math.hypot(gx, gy);
    }
  }
  return out;
}
