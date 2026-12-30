/**
 * ReMemory AI: draft of the outline that limits the audit to the building or artwork.
 * Points are reference pixels. The outline is drawn click by click, closed on the first
 * point, and can then be reshaped by dragging points or clicking an edge.
 */

export const MIN_POINTS = 4;

let area = null;

export const getArea = () => area;

export function beginArea(polygon) {
  area = {
    points: (polygon || []).map(([x, y]) => ({ x, y })),
    closed: Boolean(polygon),
    history: [],
    active: -1,
    cursor: null,
    saving: false,
  };
}

export function endArea() {
  area = null;
}

export const isAreaDirty = () => Boolean(area?.history.length);

function remember() {
  area.history.push({ points: area.points.map((p) => ({ ...p })), closed: area.closed });
}

const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

function distToEdge(p, a, b) {
  const len2 = (b.x - a.x) ** 2 + (b.y - a.y) ** 2 || 1;
  const t = Math.max(0, Math.min(1, ((p.x - a.x) * (b.x - a.x) + (p.y - a.y) * (b.y - a.y)) / len2));
  return dist(p, { x: a.x + t * (b.x - a.x), y: a.y + t * (b.y - a.y) });
}

/** `reach` is the grab distance in reference pixels. */
export function pressArea(p, reach) {
  const { points } = area;
  const hit = points.findIndex((q) => dist(p, q) < reach);
  if (!area.closed && hit === 0 && points.length >= MIN_POINTS) {
    closeArea();
    return;
  }
  if (hit >= 0) {
    remember();
    area.active = hit;
    return;
  }
  let at = points.length;
  if (area.closed) {
    const edges = points.map((q, i) => distToEdge(p, q, points[(i + 1) % points.length]));
    const nearest = edges.indexOf(Math.min(...edges));
    if (edges[nearest] > reach) {
      area.active = -1;
      return;
    }
    at = nearest + 1;
  }
  remember();
  points.splice(at, 0, p);
  area.active = at;
}

export function dragArea(p) {
  if (area.active >= 0) area.points[area.active] = p;
}

/** A click that moved nothing is not a step to undo. */
export function releaseArea() {
  const last = area.history.at(-1);
  if (last && last.closed === area.closed && JSON.stringify(last.points) === JSON.stringify(area.points)) area.history.pop();
}

export function closeArea() {
  if (area.closed || area.points.length < MIN_POINTS) return;
  remember();
  area.closed = true;
  area.active = -1;
}

export function removeActivePoint() {
  if (area.active < 0 || (area.closed && area.points.length <= MIN_POINTS)) return;
  remember();
  area.points.splice(area.active, 1);
  area.active = -1;
}

export function undoArea() {
  const last = area.history.pop();
  if (last) Object.assign(area, last, { active: -1 });
}

export function polygonArea(points) {
  let sum = 0;
  points.forEach((a, i) => {
    const b = points[(i + 1) % points.length];
    sum += a.x * b.y - b.x * a.y;
  });
  return Math.abs(sum) / 2;
}

/** `open` ignores the closing edge, which the operator has not drawn yet. */
export function crossesItself(points, open = false) {
  const side = (a, b, c) => Math.sign((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
  const n = points.length;
  for (let i = 0; i < n; i++) {
    for (let j = i + 2; j < (open ? n - 1 : n); j++) {
      if (i === 0 && j === n - 1) continue;
      const [a, b, c, d] = [points[i], points[i + 1], points[j], points[(j + 1) % n]];
      if (side(a, b, c) !== side(a, b, d) && side(c, d, a) !== side(c, d, b)) return true;
    }
  }
  return false;
}
