/**
 * ReMemory AI: fragments that touch each other, found without an archive photo.
 * H of a pair moves fragment b into the photo of fragment a.
 */

import { api } from "./api.js";
import { decimal, tr } from "./i18n.js";
import { loadImageCached, state } from "./state.js";

const $ = (id) => document.getElementById(id);
const STRONG = 0.6;
let deps = {};
let pairs = [];

export function initNeighbours(callbacks) {
  deps = callbacks;
  $("neighbour-list").addEventListener("click", async (e) => {
    const button = e.target.closest("[data-action]");
    if (!button) return;
    const { fragment_a, fragment_b } = pairs[Number(button.closest("li").dataset.pair)];
    $("neighbour-list").querySelectorAll("button").forEach((b) => (b.disabled = true));
    try {
      await api.decideNeighbours(state.project.id, {
        fragment_a,
        fragment_b,
        action: button.dataset.action,
        revision: state.project.revision,
      });
      await deps.reloadCurrentProject(true);
    } catch (err) {
      deps.toast(err.message, "error");
    }
    await refresh();
  });
}

export async function openNeighbours() {
  pairs = [];
  $("neighbour-list").innerHTML = "";
  $("neighbour-groups").innerHTML = "";
  $("neighbour-status").textContent = tr("Порівняння країв…");
  $("modal-neighbours").showModal();
  await refresh();
}

async function refresh() {
  try {
    ({ pairs } = await api.getNeighbours(state.project.id));
  } catch (err) {
    $("neighbour-status").textContent = err.message;
    return;
  }
  $("neighbour-status").textContent = pairs.length
    ? tr`Знайдено пар: ${pairs.length}. Це підказки, рішення за вами.`
    : tr("Уламків, що впевнено стикуються, не знайдено. Перевірте маски та чи всі фото зняті з однакової відстані.");
  const list = $("neighbour-list");
  list.innerHTML = "";
  pairs.forEach((pair, k) => list.appendChild(renderPair(pair, k)));
  await renderGroups();
}

const fragment = (id) => state.project.fragments.find((f) => f.id === id);

function renderPair(pair, index) {
  const li = document.createElement("li");
  li.dataset.pair = index;
  const strong = pair.score >= STRONG;
  const badge = { confirm: ["confirmed", tr("Підтверджено")], reject: ["rejected", tr("Відхилено")] }[pair.decision] || [
    strong ? "proposed" : "unmatched",
    strong ? tr("Добрий збіг") : tr("Слабкий збіг"),
  ];
  const facts = tr`Спільний край ${decimal(pair.shared_percent.toFixed(0))}% контуру, зазор ${decimal(pair.gap_px.toFixed(1))} px`;
  li.innerHTML = `
    <canvas width="320" height="220"></canvas>
    <div class="neighbour-top"><strong>${fragment(pair.fragment_a).code} + ${fragment(pair.fragment_b).code}</strong><span class="state-badge" data-state="${badge[0]}">${badge[1]}</span></div>
    <div class="note">${facts}</div>
    <div class="btn-row">${
      pair.decision
        ? `<button type="button" class="btn btn-ghost btn-sm" data-action="clear">${tr("Скасувати рішення")}</button>`
        : `<button type="button" class="btn btn-ghost btn-sm" data-action="reject">${tr("Відхилити")}</button><button type="button" class="btn btn-confirm btn-sm" data-action="confirm">${tr("Підтвердити")}</button>`
    }</div>`;
  draw(li.querySelector("canvas"), [
    { id: pair.fragment_a, H: IDENTITY },
    { id: pair.fragment_b, H: pair.H },
  ]);
  return li;
}

const IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const multiply = (a, b) => a.map((row) => b[0].map((_, j) => row.reduce((sum, v, k) => sum + v * b[k][j], 0)));
/** Inverse of a rotation with a shift. */
const invert = ([[a, b, x], [c, d, y]]) => [[a, c, -a * x - c * y], [b, d, -b * x - d * y], [0, 0, 1]];

/** Confirmed pairs joined into whole pieces, each fragment placed once. */
function groups() {
  const links = pairs.filter((p) => p.decision === "confirm");
  const seen = new Set();
  const result = [];
  for (const { fragment_a: root } of links) {
    if (seen.has(root)) continue;
    seen.add(root);
    const placed = [{ id: root, H: IDENTITY }];
    for (const here of placed) {
      for (const { fragment_a: a, fragment_b: b, H } of links) {
        const next = here.id === a ? [b, H] : here.id === b ? [a, invert(H)] : null;
        if (!next || seen.has(next[0])) continue;
        seen.add(next[0]);
        placed.push({ id: next[0], H: multiply(here.H, next[1]) });
      }
    }
    result.push(placed);
  }
  return result;
}

async function renderGroups() {
  const box = $("neighbour-groups");
  box.innerHTML = "";
  for (const placed of groups()) {
    const figure = document.createElement("figure");
    figure.className = "neighbour-group";
    const codes = placed.map(({ id }) => fragment(id).code).join(", ");
    figure.innerHTML = `
      <canvas width="1040" height="420"></canvas>
      <figcaption><span>${tr`Зібрано без архіву: ${codes}`}</span><button type="button" class="btn btn-ghost btn-sm">${tr("Завантажити PNG")}</button></figcaption>`;
    const canvas = figure.querySelector("canvas");
    figure.querySelector("button").addEventListener("click", async () => {
      const full = document.createElement("canvas");
      await draw(full, placed, true);
      full.toBlob((blob) => {
        const link = document.createElement("a");
        link.href = URL.createObjectURL(blob);
        link.download = `assembly_rev${state.project.revision}.png`;
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 10000);
      });
    });
    box.appendChild(figure);
    await draw(canvas, placed);
  }
}

/** Draw placed fragments, fitted into the canvas or, for a download, at full size. */
async function draw(canvas, placed, fullSize = false) {
  const items = await Promise.all(
    placed.map(async ({ id, H }) => {
      const frag = fragment(id);
      return { H, img: await loadImageCached(frag.cutout_url), w: frag.asset_meta.width, h: frag.asset_meta.height };
    })
  );
  const ready = items.filter((i) => i.img).map((i) => ({ ...i, box: visibleBox(i) }));
  const corners = ready.flatMap(({ H, box: [x0, y0, x1, y1] }) =>
    [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(([x, y]) => [H[0][0] * x + H[0][1] * y + H[0][2], H[1][0] * x + H[1][1] * y + H[1][2]])
  );
  if (!corners.length) return;
  const xs = corners.map((c) => c[0]);
  const ys = corners.map((c) => c[1]);
  const [left, top] = [Math.min(...xs), Math.min(...ys)];
  const [width, height] = [Math.max(...xs) - left, Math.max(...ys) - top];
  if (fullSize) {
    const limit = Math.min(1, 6000 / Math.max(width, height));
    canvas.width = Math.ceil(width * limit);
    canvas.height = Math.ceil(height * limit);
  }
  const k = Math.min(canvas.width / width, canvas.height / height) * (fullSize ? 1 : 0.94);
  const dx = (canvas.width - width * k) / 2 - left * k;
  const dy = (canvas.height - height * k) / 2 - top * k;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  for (const { img, H, w, h } of ready) {
    ctx.setTransform(k * H[0][0], k * H[1][0], k * H[0][1], k * H[1][1], k * H[0][2] + dx, k * H[1][2] + dy);
    ctx.drawImage(img, 0, 0, w, h);
  }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
}

/** Bounds of the fragment itself, without the empty margin of its photo. */
function visibleBox({ img, w, h }) {
  const size = 96;
  const probe = document.createElement("canvas");
  probe.width = size;
  probe.height = size;
  const ctx = probe.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, size, size);
  const { data } = ctx.getImageData(0, 0, size, size);
  let [x0, y0, x1, y1] = [size, size, 0, 0];
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      if (data[(y * size + x) * 4 + 3] < 20) continue;
      x0 = Math.min(x0, x);
      x1 = Math.max(x1, x + 1);
      y0 = Math.min(y0, y);
      y1 = Math.max(y1, y + 1);
    }
  }
  return x1 > x0 ? [(x0 * w) / size, (y0 * h) / size, (x1 * w) / size, (y1 * h) / size] : [0, 0, w, h];
}
