/**
 * ReMemory AI — P1 Studio Tools:
 * 1. Top-K Alternative Candidate Switcher
 * 2. Interactive Fragment Mask Brush Editor (Add/Erase + Server Save)
 * 3. Decision Audit Log Modal
 * 4. Pre-Export Assembly Summary & Server-Side PDF / PNG / JSON Download
 */

import { api } from "./api.js";
import { renderCanvas } from "./canvas.js";
import { decimal, locale, tr, trServer } from "./i18n.js";
import { errorLabel, getPickedCandidate, getSelectedFragment, loadImageCached, state } from "./state.js";

let _deps = {
  ask: async () => null,
  toast: () => {},
  reloadCurrentProject: async () => {},
  renderInspector: () => {},
  printReport: () => {},
};

// Mask brush editor state, null while the editor is closed
let maskEditor = null;
const MASK_TINT = "rgba(136, 236, 208, 0.45)";

export function initP1Tools(deps) {
  _deps = { ..._deps, ...deps };

  // Top-menu actions
  document.getElementById("btn-open-audit-log")?.addEventListener("click", () => {
    document.getElementById("export-menu")?.removeAttribute("open");
    openAuditLogModal();
  });

  document.getElementById("btn-open-export-summary")?.addEventListener("click", () => {
    document.getElementById("export-menu")?.removeAttribute("open");
    openExportSummaryModal();
  });

  // Fragment Mask Editor trigger & controls
  document.getElementById("btn-edit-frag-mask")?.addEventListener("click", openMaskEditor);
  document.querySelectorAll("[data-mask-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setMaskMode(btn.dataset.maskMode));
  });
  const size = document.getElementById("frag-mask-brush-size");
  size.addEventListener("input", () => setMaskBrush(Number(size.value)));
  document.getElementById("btn-frag-mask-reset").addEventListener("click", () => {
    maskEditor.mask.getContext("2d").drawImage(maskEditor.original, 0, 0);
    maskEditor.dirty = false;
    rebuildMaskOverlay();
  });
  document.getElementById("btn-frag-mask-save").addEventListener("click", saveEditedFragmentMask);

  // Closing must not drop brush work silently, whether by the button or by Escape
  const dialog = document.getElementById("modal-mask-editor");
  dialog.querySelector("[data-mask-close]").addEventListener("click", closeMaskEditor);
  dialog.addEventListener("cancel", (e) => {
    e.preventDefault();
    closeMaskEditor();
  });

  const canvas = document.getElementById("frag-mask-canvas");
  let last = null;
  const point = (e) => {
    const r = canvas.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * canvas.width, y: ((e.clientY - r.top) / r.height) * canvas.height };
  };
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    last = point(e);
    paintMask(last, last);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!last) return;
    const next = point(e);
    paintMask(last, next);
    last = next;
  });
  for (const type of ["pointerup", "pointercancel"]) canvas.addEventListener(type, () => (last = null));

  // Export summary modal buttons
  document.getElementById("btn-sum-pdf")?.addEventListener("click", () => {
    downloadExport("pdf");
  });
  document.getElementById("btn-sum-png")?.addEventListener("click", () => {
    downloadExport("png");
  });
  document.getElementById("btn-sum-json")?.addEventListener("click", () => {
    downloadExport("json");
  });
  document.getElementById("btn-sum-print")?.addEventListener("click", () => {
    document.getElementById("modal-export-summary")?.close();
    _deps.printReport();
  });
}

/** Render Top-K candidate pills in the right inspector when > 1 candidate exists. */
export function renderCandidatesBar() {
  const wrap = document.getElementById("candidates-bar");
  const list = document.getElementById("candidates-list");
  if (!wrap || !list) return;

  const frag = getSelectedFragment();
  const cands = frag?.latest_match?.evidence?.candidates || [];
  if (!frag || frag.state === "confirmed" || cands.length <= 1) {
    wrap.classList.add("hidden");
    list.innerHTML = "";
    return;
  }

  const current = getPickedCandidate(frag)?.rank || 1;
  wrap.classList.remove("hidden");
  list.innerHTML = "";
  for (const c of cands) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "seg-btn";
    btn.classList.toggle("active", c.rank === current);
    btn.setAttribute("aria-pressed", String(c.rank === current));
    btn.textContent = `№${c.rank}`;
    btn.title = trServer(c.reason) || tr`${c.inliers} із ${c.pairs}, похибка ${errorLabel(c.median_error_px)}`;
    btn.addEventListener("click", () => {
      state.pickedCandidate = { matchId: frag.latest_match.id, rank: c.rank };
      state.previewFragmentId = frag.id;
      _deps.renderInspector();
      renderCanvas();
    });
    list.appendChild(btn);
  }
}

function setMaskMode(mode) {
  maskEditor.mode = mode;
  document.querySelectorAll("[data-mask-mode]").forEach((b) => {
    b.classList.toggle("active", b.dataset.maskMode === mode);
    b.setAttribute("aria-pressed", String(b.dataset.maskMode === mode));
  });
}

function setMaskBrush(px) {
  const input = document.getElementById("frag-mask-brush-size");
  maskEditor.brush = px;
  input.value = String(px);
  input.style.setProperty("--fill", `${((px - input.min) / (input.max - input.min)) * 100}%`);
  document.getElementById("frag-mask-brush-out").textContent = `${px} px`;
}

function newLayer(width, height) {
  const layer = document.createElement("canvas");
  layer.width = width;
  layer.height = height;
  return layer;
}

async function openMaskEditor() {
  const frag = getSelectedFragment();
  if (!frag) return;
  const [photo, saved] = await Promise.all([loadImageCached(frag.image_url), loadImageCached(frag.mask_url)]);
  if (!photo || !saved) {
    _deps.toast(tr("Не вдалося завантажити зображення маски"), "error");
    return;
  }
  const { naturalWidth: w, naturalHeight: h } = photo;
  const original = newLayer(w, h);
  original.getContext("2d").drawImage(saved, 0, 0, w, h);
  const mask = newLayer(w, h);
  mask.getContext("2d", { willReadFrequently: true }).drawImage(original, 0, 0);
  maskEditor = { frag, photo, original, mask, overlay: newLayer(w, h), mode: "add", brush: 0, dirty: false };

  const canvas = document.getElementById("frag-mask-canvas");
  canvas.width = w;
  canvas.height = h;
  setMaskMode("add");
  setMaskBrush(Math.min(80, Math.max(10, Math.round(Math.min(w, h) / 28))));
  document.getElementById("mask-editor-code").textContent = frag.code;
  document.getElementById("frag-mask-reason").value = "";
  rebuildMaskOverlay();
  document.getElementById("modal-mask-editor").showModal();
}

/** Tint of the whole mask; strokes then update it in place, so painting stays fast. */
function rebuildMaskOverlay() {
  const { mask, overlay } = maskEditor;
  const pixels = mask.getContext("2d").getImageData(0, 0, mask.width, mask.height);
  for (let i = 0; i < pixels.data.length; i += 4) pixels.data[i + 3] = pixels.data[i] >= 128 ? 255 : 0;
  const ctx = overlay.getContext("2d");
  ctx.globalCompositeOperation = "source-over";
  ctx.putImageData(pixels, 0, 0);
  ctx.globalCompositeOperation = "source-in";
  ctx.fillStyle = MASK_TINT;
  ctx.fillRect(0, 0, overlay.width, overlay.height);
  drawMaskEditor();
}

function drawMaskEditor() {
  const ctx = document.getElementById("frag-mask-canvas").getContext("2d");
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  ctx.drawImage(maskEditor.photo, 0, 0);
  ctx.drawImage(maskEditor.overlay, 0, 0);
}

function paintMask(a, b) {
  const { mask, overlay, mode, brush } = maskEditor;
  const stroke = (layer, color, operation) => {
    const ctx = layer.getContext("2d");
    ctx.globalCompositeOperation = operation;
    ctx.strokeStyle = color;
    ctx.lineWidth = brush * 2;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  };
  stroke(mask, mode === "add" ? "#fff" : "#000", "source-over");
  // Clear first: a tint laid over a tint would grow darker with every pass
  stroke(overlay, "#000", "destination-out");
  if (mode === "add") stroke(overlay, MASK_TINT, "source-over");
  maskEditor.dirty = true;
  drawMaskEditor();
}

async function closeMaskEditor() {
  if (maskEditor?.dirty) {
    const answer = await _deps.ask({
      title: tr("Зберегти маску?"),
      text: tr("Маску виправлено, але зміни ще не збережено."),
      actions: [
        { id: "stay", label: tr("Залишитися"), style: "btn-ghost" },
        { id: "drop", label: tr("Відкинути"), style: "btn-danger" },
        { id: "save", label: tr("Зберегти"), style: "btn-confirm" },
      ],
    });
    if (answer?.choice === "save") return saveEditedFragmentMask();
    if (answer?.choice !== "drop") return;
  }
  maskEditor = null;
  document.getElementById("modal-mask-editor").close();
}

async function saveEditedFragmentMask() {
  const { frag, mask } = maskEditor;
  const button = document.getElementById("btn-frag-mask-save");
  button.disabled = true;
  try {
    await api.updateFragmentMask(frag.id, {
      revision: state.project.revision,
      reason: document.getElementById("frag-mask-reason").value.trim(),
      blob: await new Promise((resolve) => mask.toBlob(resolve, "image/png")),
    });
    maskEditor = null;
    document.getElementById("modal-mask-editor").close();
    _deps.toast(tr`Маску ${frag.code} оновлено`, "success");
    await _deps.reloadCurrentProject(true);
  } catch (err) {
    _deps.toast(err.message, "error");
  } finally {
    button.disabled = false;
  }
}

/** Decision in the operator's words; a mask edit is stored as a review with a manual origin. */
function decisionLabel({ action, origin }) {
  if (action === "review") return origin === "manual_adjusted" ? tr("Маску змінено") : tr("Карантин знято");
  return { loss: tr("Карту втрат змінено"), pair: tr("Пару підтверджено"), unpair: tr("Пару відхилено"), confirm: tr("Підтверджено"), reject: tr("Відхилено"), reopen: tr("Повернено на перевірку"), undo: tr("Рішення скасовано") }[action];
}

function originLabel({ action, origin }) {
  if (action !== "confirm") return "";
  return { ai_confirmed: tr("збіг RANSAC"), manual_adjusted: tr("ручне уточнення"), manual_placed: tr("ручне розміщення") }[origin] || "";
}

function openAuditLogModal() {
  const proj = state.project;
  if (!proj) return;
  const dialog = document.getElementById("modal-audit-log");
  const list = document.getElementById("audit-log-list");
  const fragById = new Map((proj.fragments || []).map((f) => [f.id, f.code]));
  // Corrections of the loss mask belong to the same log (TZ 6.3)
  const lossEdits = (proj.snapshots || []).flatMap((s) =>
    s.loss_mask_edits.map((e) => ({ ...e, action: "loss", target: s.label, source_note: tr`Втрати: ${decimal(e.previous_ratio_percent.toFixed(1))}% → ${decimal(e.ratio_percent.toFixed(1))}%` }))
  );
  const pairs = (proj.neighbour_decisions || []).map((d) => ({
    ...d,
    action: { confirm: "pair", reject: "unpair", clear: "undo" }[d.action],
    target: `${fragById.get(d.fragment_a)} + ${fragById.get(d.fragment_b)}`,
    reason: tr("Сусідні уламки, без архіву"),
  }));
  const entries = [...(proj.decisions || []), ...lossEdits, ...pairs].sort((a, b) => b.revision - a.revision);

  list.innerHTML = "";
  if (!entries.length) list.innerHTML = `<li class="note">${tr("Журнал рішень порожній: рішення ще не приймалися.")}</li>`;
  for (const d of entries) {
    const badge = { confirm: "confirmed", pair: "confirmed", reject: "rejected", unpair: "rejected" }[d.action] || "proposed";
    const when = new Date(d.created_at).toLocaleString(locale(), { dateStyle: "short", timeStyle: "short" });
    const details = [originLabel(d), when, tr`ред. ${d.revision}`].filter(Boolean).join(" • ");
    const li = document.createElement("li");
    li.innerHTML = `
      <div class="audit-log-top"><strong>${escapeHtml(d.target || fragById.get(d.fragment_id) || d.fragment_id)}</strong><span class="state-badge" data-state="${badge}">${decisionLabel(d)}</span></div>
      <div>${escapeHtml(trServer(d.reason) || tr("Без коментаря"))}</div>
      ${d.source_note ? `<div>${escapeHtml(trServer(d.source_note))}</div>` : ""}
      <div class="note">${escapeHtml(details)}</div>`;
    list.appendChild(li);
  }
  if (!dialog.open) dialog.showModal();
}

export function openExportSummaryModal() {
  const proj = state.project;
  if (!proj || !proj.reference) {
    _deps.toast(tr("Спочатку відкрийте проєкт з еталоном"), "error");
    return;
  }
  const frags = proj.fragments || [];
  const confirmed = frags.filter((f) => f.state === "confirmed").length;
  const manual = frags.filter(
    (f) => f.state === "confirmed" && ["manual_adjusted", "manual_placed"].includes(f.confirmed_origin)
  ).length;
  const quarantine = frags.filter((f) => f.state === "quarantine").length;
  const pending = frags.filter((f) => ["uploaded", "proposed", "unmatched", "processing", "error"].includes(f.state)).length;
  const overlaps = proj.coverage?.overlap_warnings || [];
  const covPct = Number(proj.coverage?.confirmed_area_ratio_percent || 0);

  document.getElementById("export-summary-body").innerHTML = `
    <dl class="loss-delta">
      <dt>${escapeHtml(tr("Проєкт / ревізія"))}</dt><dd>${escapeHtml(proj.title)} (${tr`ред. ${proj.revision}`})</dd>
      <dt>${escapeHtml(tr("Підтверджене покриття"))}</dt><dd>${decimal(covPct.toFixed(1))}%</dd>
      <dt>${escapeHtml(tr("Підтверджено фрагментів"))}</dt><dd>${tr`${confirmed} із ${frags.length}`}${manual ? `, ${tr`вручну ${manual}`}` : ""}</dd>
      <dt>${escapeHtml(tr("Неперевірені / у черзі"))}</dt><dd>${pending}</dd>
      <dt>${escapeHtml(tr("У карантині"))}</dt><dd>${quarantine}</dd>
      <dt>${escapeHtml(tr("Попередження про накладання (> 5%)"))}</dt><dd>${overlaps.length}</dd>
    </dl>
    ${
      pending > 0 || quarantine > 0
        ? `<p class="reason-box">${escapeHtml(tr`Увага: збірка неповна (${pending} неперевірених, ${quarantine} у карантині). У PNG увійдуть лише підтверджені фрагменти.`)}</p>`
        : ""
    }
  `;
  const dialog = document.getElementById("modal-export-summary");
  if (!dialog.open) dialog.showModal();
}

export async function downloadExport(format) {
  if (!state.project?.reference) return _deps.toast(tr("Немає еталона для експорту"), "error");
  try {
    await api.downloadExport(state.project.id, format, state.project.revision);
  } catch (err) {
    _deps.toast(err.message, "error");
  }
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
