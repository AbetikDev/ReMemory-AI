/**
 * ReMemory AI — Main Studio Application Controller
 * Implements F01-F10, B01-B06, E01-E03, L01-L03, WCAG 2.2 keyboard navigation, and 409 handling.
 */

import { api } from "./api.js";
import {
  beginArea,
  closeArea,
  crossesItself,
  endArea,
  getArea,
  isAreaDirty,
  MIN_POINTS,
  polygonArea,
  removeActivePoint,
  undoArea,
} from "./area_editor.js";
import {
  currentStateUrl,
  fitToViewport,
  initCanvas,
  renderCanvas,
  renderReportImage,
  resetFit,
  showBeam,
  triggerTryOnAnimation,
  updateCurtainPosition,
  zoomBy,
} from "./canvas.js";
import {
  beginDraft,
  endDraft,
  exportMask,
  getDraft,
  isDirty,
  redoStroke,
  replaceWith,
  undoStroke,
} from "./loss_editor.js";
import { getTrimmed } from "./masks.js";
import { applyStatic, decimal, getLang, locale, setLang, tr, trServer } from "./i18n.js";
import { downloadExport, initP1Tools, openExportSummaryModal, renderCandidatesBar } from "./p1_tools.js";
import { initHypothesis, renderHypothesis } from "./hypothesis_panel.js";
import { initNeighbours, openNeighbours } from "./neighbours.js";
import { initRansacViewer, openRansacEvidence } from "./ransac_view.js";
import {
  cloneH,
  errorLabel,
  errorMm,
  extractRotationDeg,
  extractScale,
  formatLength,
  formatMetric,
  formatStateLabel,
  getEffectiveH,
  getPickedCandidate,
  getSelectedFragment,
  loadImageCached,
  nudgeHomography,
  state,
} from "./state.js";

const ACTIVE_POLLERS = new Map();
const evidenceCache = new Map();
let lastDecidedId = null;
/** Stores the audit layer settings; assigned when the controls are bound. */
let syncLayers = async () => {};
const LAST_PROJECT_KEY = "rememory:last";
const TODAY = new Date().toLocaleDateString("sv-SE");

const $ = (id) => document.getElementById(id);
const fmt = (n, digits = 1) => decimal(Number(n).toFixed(digits));
const fmtInt = (n) => Math.round(n).toLocaleString(locale());
const methodLabel = (m) => (/disk|lightglue/i.test(m || "") ? "DISK + LightGlue" : "SIFT + RANSAC");
const icon = (name) => `<svg class="icon" aria-hidden="true"><use href="#i-${name}" /></svg>`;

function announce(msg) {
  const el = document.getElementById("live-announcer");
  if (el) el.textContent = msg;
}

function toast(message, type = "info", action = null) {
  const node = document.createElement("div");
  node.className = `toast ${type}`;
  node.append(message);
  if (action) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "link-btn";
    btn.textContent = action.label;
    btn.addEventListener("click", () => {
      node.remove();
      action.run();
    });
    node.append(btn);
  }
  const stack = $("toast-stack");
  stack.appendChild(node);
  while (stack.children.length > 3) stack.firstElementChild.remove();
  announce(message);
  setTimeout(() => node.remove(), action ? 7000 : 4200);
}

/**
 * Ask for a choice, optionally with a text field. Resolves to { choice, text },
 * or null when the dialog is dismissed. `valid(text)` guards the actions marked `needsText`.
 */
function ask({ title, text, field, value = "", valid = () => true, actions }) {
  const dialog = $("modal-ask");
  const input = $("ask-input");
  $("ask-title").textContent = title;
  $("ask-text").textContent = text;
  $("ask-label").classList.toggle("hidden", !field);
  $("ask-field").textContent = field || "";
  input.value = value;
  $("ask-actions").innerHTML = actions
    .map((a) => `<button type="button" class="btn ${a.style}" data-choice="${a.id}">${escapeHtml(a.label)}</button>`)
    .join("");
  const buttons = [...$("ask-actions").children];
  const sync = () => buttons.forEach((b, k) => (b.disabled = Boolean(actions[k].needsText) && !valid(input.value.trim())));
  sync();
  return new Promise((resolve) => {
    let result = null;
    const pick = (id) => {
      result = { choice: id, text: input.value.trim() };
      dialog.close();
    };
    input.oninput = sync;
    buttons.forEach((b) => (b.onclick = () => pick(b.dataset.choice)));
    $("ask-form").onsubmit = (e) => {
      e.preventDefault();
      const main = buttons.at(-1);
      if (!main.disabled) pick(main.dataset.choice);
    };
    dialog.addEventListener("close", () => resolve(result), { once: true });
    dialog.showModal();
    (field ? input : buttons.at(-1)).focus();
  });
}

const cancelAction = () => ({ id: "cancel", label: tr("Скасувати"), style: "btn-ghost" });

/** Unsaved manual placement: save, drop, or stay (TZ 8). Resolves to false when the operator stays. */
async function settleManual() {
  if (getDraft() && !(await settleLossEdit())) return false;
  if (state.scaleEdit) leaveScaleEdit();
  if (getArea() && !(await settleArea())) return false;
  if (!state.manualMode) return true;
  if (!state.manualDirty) {
    cancelManualAdjustment();
    return true;
  }
  const answer = await ask({
    title: tr("Зберегти нову позицію?"),
    text: tr("Фрагмент зсунуто вручну, але позицію ще не збережено."),
    actions: [
      { id: "stay", label: tr("Залишитися"), style: "btn-ghost" },
      { id: "drop", label: tr("Відкинути"), style: "btn-danger" },
      { id: "save", label: tr("Зберегти"), style: "btn-confirm" },
    ],
  });
  if (answer?.choice === "save") await saveManualAdjustment();
  else if (answer?.choice === "drop") cancelManualAdjustment();
  return !state.manualMode;
}

/* ---------- Manual loss mask correction (L02) ---------- */

async function enterLossEdit() {
  const snap = state.project?.snapshots?.at(-1);
  if (!snap?.loss_mask_url || getDraft() || getArea()) return;
  const mask = await loadImageCached(snap.loss_mask_url);
  if (!mask) return toast(tr("Не вдалося завантажити карту втрат"), "error");
  state.compare = false;
  state.measure = null;
  state.tool = "select";
  const { reference: ref, work_area: area } = state.project;
  beginDraft(snap, mask, ref.width, area && area.polygon_xy.map(([x, y]) => [x / ref.width, y / ref.height]));
  $("loss-reason").value = "";
  renderAll();
  $("audit-right").querySelector(".panel-body").scrollTop = 0;
}

function leaveLossEdit() {
  endDraft();
  state.spaceHeld = false;
  renderAll();
}

/** Resolves to false when the operator stays in the editor. */
async function settleLossEdit() {
  if (getDraft().saving) return false;
  if (!isDirty()) {
    leaveLossEdit();
    return true;
  }
  const canSave = $("loss-reason").value.trim().length >= 3;
  const answer = await ask({
    title: tr("Зберегти карту втрат?"),
    text: canSave
      ? tr("Карту виправлено вручну, але зміни ще не збережено.")
      : tr("Карту виправлено вручну, але зміни ще не збережено. Щоб зберегти, поверніться і вкажіть причину."),
    actions: [
      { id: "stay", label: tr("Залишитися"), style: "btn-ghost" },
      { id: "drop", label: tr("Відкинути"), style: "btn-danger" },
      ...(canSave ? [{ id: "save", label: tr("Зберегти"), style: "btn-confirm" }] : []),
    ],
  });
  if (answer?.choice === "save") await saveLossEdit();
  else if (answer?.choice === "drop") leaveLossEdit();
  return !getDraft();
}

async function saveLossEdit() {
  const draft = getDraft();
  const reason = $("loss-reason").value.trim();
  if (!draft || draft.saving || !isDirty() || reason.length < 3) return;
  draft.saving = true;
  renderLossEditor();
  try {
    const res = await api.updateLossMask(state.project.id, draft.snapshotId, {
      reason,
      revision: state.project.revision,
      blob: await exportMask(),
    });
    endDraft();
    state.spaceHeld = false;
    toast(tr`Карту втрат збережено: ${fmt(res.loss_ratio_percent)}%`, "success");
    await reloadCurrentProject(true);
  } catch (err) {
    draft.saving = false;
    toast(err.message, "error");
    renderAll();
  }
}

function renderLossEditor() {
  const draft = getDraft();
  document.body.toggleAttribute("data-loss-edit", Boolean(draft));
  $("loss-editor").classList.toggle("hidden", !draft);
  document.querySelector('[data-tool="select"] span').textContent = draft ? tr("Малювання") : tr("Вибір");
  document.querySelector('[data-tool="select"]').title = draft ? tr("Малювати на карті втрат") : tr("Вибір фрагмента");
  $("btn-compare").disabled = $("audit-versus").disabled = Boolean(draft);
  if (!draft) return;
  const snap = state.project.snapshots.at(-1);
  const { width } = state.project.reference;
  document.querySelectorAll("[data-loss-action]").forEach((b) => setPressed(b, b.dataset.lossAction === draft.action));
  document.querySelectorAll("[data-loss-shape]").forEach((b) => setPressed(b, b.dataset.lossShape === draft.shape));
  document.querySelectorAll("[data-loss-photo]").forEach((b) => setPressed(b, (b.dataset.lossPhoto === "archive") === draft.showArchive));
  $("loss-hint").textContent =
    draft.shape === "brush"
      ? tr("Проведіть по фото. Пробіл рухає полотно, коліщатко змінює масштаб.")
      : tr("Обведіть зону, не відпускаючи кнопку. Пробіл рухає полотно.");
  const size = $("loss-size");
  size.min = 4;
  size.max = Math.round(width / 6);
  size.disabled = draft.shape !== "brush";
  size.value = draft.size;
  size.style.setProperty("--fill", `${((draft.size - size.min) / (size.max - size.min)) * 100}%`);
  $("out-loss-size").textContent = lengthOf(draft.size);
  $("btn-loss-undo").disabled = !draft.ops.length || draft.saving;
  $("btn-loss-redo").disabled = !draft.redo.length || draft.saving;
  $("btn-loss-auto").disabled = draft.saving;
  $("loss-before").textContent = `${fmt(snap.loss_ratio_percent, 2)}%`;
  $("loss-after").textContent = `${fmt(isDirty() ? draft.percent : snap.loss_ratio_percent, 2)}%`;
  $("btn-loss-cancel").disabled = draft.saving;
  $("btn-loss-save").disabled = draft.saving || !isDirty() || $("loss-reason").value.trim().length < 3;
}

function setLossOption(change) {
  Object.assign(getDraft(), change);
  state.tool = "select";
  updateToolButtons();
  renderLossEditor();
  renderCanvas();
}

function stepLoss(run) {
  if (getDraft().saving) return;
  run();
  renderLossEditor();
  renderCanvas();
}

function bindLossEditor() {
  $("btn-edit-loss").addEventListener("click", enterLossEdit);
  document.querySelectorAll("[data-loss-action]").forEach((b) => b.addEventListener("click", () => setLossOption({ action: b.dataset.lossAction })));
  document.querySelectorAll("[data-loss-shape]").forEach((b) => b.addEventListener("click", () => setLossOption({ shape: b.dataset.lossShape })));
  document.querySelectorAll("[data-loss-photo]").forEach((b) => b.addEventListener("click", () => setLossOption({ showArchive: b.dataset.lossPhoto === "archive" })));
  $("loss-size").addEventListener("input", (e) => setLossOption({ size: Number(e.target.value) }));
  $("loss-reason").addEventListener("input", renderLossEditor);
  $("btn-loss-undo").addEventListener("click", () => stepLoss(undoStroke));
  $("btn-loss-redo").addEventListener("click", () => stepLoss(redoStroke));
  $("btn-loss-auto").addEventListener("click", async () => {
    const mask = await loadImageCached(state.project.snapshots.at(-1).auto_loss_mask_url);
    if (!mask) return toast(tr("Не вдалося завантажити автоматичну карту"), "error");
    if (getDraft()) stepLoss(() => replaceWith(mask));
  });
  $("btn-loss-cancel").addEventListener("click", settleLossEdit);
  $("btn-loss-save").addEventListener("click", saveLossEdit);
  window.addEventListener("keyup", (e) => {
    if (e.code === "Space") state.spaceHeld = false;
  });
  window.addEventListener("blur", () => (state.spaceHeld = false));
  window.addEventListener("beforeunload", (e) => {
    if (isDirty() || isAreaDirty()) e.preventDefault();
  });
}

/* ---------- Scale in metres ---------- */

function enterScaleEdit() {
  if (!state.project?.reference || getDraft() || getArea()) return;
  const { scale } = state.project;
  state.scaleEdit = true;
  state.compare = false;
  state.tool = "measure";
  // Without a scale, a line already drawn with the ruler becomes the calibration line
  if (scale) state.measure = scale.points_xy.map(([x, y]) => ({ x, y }));
  const unit = !scale || (scale.length_m >= 0.1 && scale.length_m < 1) ? 0.01 : scale.length_m < 0.1 ? 0.001 : 1;
  $("scale-unit").value = String(unit);
  $("scale-length").value = scale ? decimal(Number((scale.length_m / unit).toPrecision(10))) : "";
  $("scale-note").value = scale?.source_note || "";
  renderAll();
  $("audit-right").querySelector(".panel-body").scrollTop = 0;
}

function leaveScaleEdit() {
  state.scaleEdit = false;
  state.measure = null;
  state.tool = "select";
  renderAll();
}

/** Length typed by the operator (comma or dot), converted to metres, or null. */
function typedLength() {
  const text = $("scale-length").value.trim().replace(",", ".");
  const value = /^\d*\.?\d+$/.test(text) ? Number(text) * Number($("scale-unit").value) : 0;
  return value > 0 && value <= 10000 ? value : null;
}

function measuredPx() {
  if (!state.measure) return 0;
  const [a, b] = state.measure;
  return Math.hypot(b.x - a.x, b.y - a.y);
}

let scaleHintShown = false;

/** Pixels say little on site, so the first unscaled measurement offers to set the scale. */
function afterMeasure() {
  renderScaleEditor();
  if (state.scaleEdit || state.project.scale || !state.measure || scaleHintShown) return;
  scaleHintShown = true;
  toast(tr("Щоб міряти в мм, см і м, задайте масштаб"), "info", { label: tr("Задати"), run: enterScaleEdit });
}

function renderScaleEditor() {
  document.body.toggleAttribute("data-scale-edit", state.scaleEdit);
  $("scale-editor").classList.toggle("hidden", !state.scaleEdit);
  if (!state.scaleEdit) return;
  $("btn-compare").disabled = $("audit-versus").disabled = true;
  const px = measuredPx();
  const metres = typedLength();
  const ready = px >= 20 && metres !== null;
  const { width, height } = state.project.reference;
  $("scale-line").textContent = !px ? tr("не проведено") : px < 20 ? tr("закоротка") : `${fmtInt(px)} px`;
  $("scale-preview").textContent = ready
    ? tr`${formatMetric((width * metres) / px)} × ${formatMetric((height * metres) / px)} м`
    : "—";
  $("btn-scale-save").disabled = !ready;
  $("btn-scale-remove").classList.toggle("hidden", !state.project.scale);
}

async function storeScale(request, message) {
  $("btn-scale-save").disabled = $("btn-scale-remove").disabled = true;
  try {
    await request();
    leaveScaleEdit();
    toast(message, "success");
    await reloadCurrentProject(true);
  } catch (err) {
    toast(err.message, "error");
    renderScaleEditor();
  } finally {
    $("btn-scale-remove").disabled = false;
  }
}

function bindScaleEditor() {
  $("btn-scale").addEventListener("click", enterScaleEdit);
  $("btn-scale-cancel").addEventListener("click", leaveScaleEdit);
  $("scale-editor").addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      e.stopPropagation();
      leaveScaleEdit();
    } else if (e.key === "Enter" && e.target.matches("input")) $("btn-scale-save").click();
  });
  $("scale-length").addEventListener("input", renderScaleEditor);
  $("scale-unit").addEventListener("change", renderScaleEditor);
  $("btn-scale-save").addEventListener("click", () => {
    const { id, revision } = state.project;
    const payload = {
      revision,
      points_xy: state.measure.map((p) => [p.x, p.y]),
      length_m: typedLength(),
      source_note: $("scale-note").value.trim(),
    };
    storeScale(() => api.setScale(id, payload), tr("Масштаб збережено, площі показано в м²"));
  });
  $("btn-scale-remove").addEventListener("click", () => {
    const { id, revision } = state.project;
    storeScale(() => api.removeScale(id, revision), tr("Масштаб прибрано, площі знову в px²"));
  });
}

/* ---------- Outline that limits the audit ---------- */

const objectWord = () => (state.project.domain === "building" ? tr("будівлі") : tr("твору"));

function enterAreaEdit() {
  if (!state.project?.reference || getDraft() || getArea()) return;
  if (state.scaleEdit) leaveScaleEdit();
  state.compare = false;
  state.measure = null;
  state.tool = "select";
  beginArea(state.project.work_area?.polygon_xy);
  renderAll();
  $("audit-right").querySelector(".panel-body").scrollTop = 0;
}

function leaveAreaEdit() {
  endArea();
  state.spaceHeld = false;
  renderAll();
}

const areaReady = () => getArea().points.length >= MIN_POINTS && !crossesItself(getArea().points);

/** Resolves to false when the operator stays in the editor. */
async function settleArea() {
  if (getArea().saving) return false;
  if (!isAreaDirty()) {
    leaveAreaEdit();
    return true;
  }
  const answer = await ask({
    title: tr("Зберегти контур?"),
    text: areaReady() ? tr("Контур змінено, але ще не збережено.") : tr("Контур ще не готовий, тому зберегти його не можна."),
    actions: [
      { id: "stay", label: tr("Залишитися"), style: "btn-ghost" },
      { id: "drop", label: tr("Відкинути"), style: "btn-danger" },
      ...(areaReady() ? [{ id: "save", label: tr("Зберегти"), style: "btn-confirm" }] : []),
    ],
  });
  if (answer?.choice === "save") await saveArea();
  else if (answer?.choice === "drop") leaveAreaEdit();
  return !getArea();
}

async function storeArea(request, message) {
  getArea().saving = true;
  renderAreaEditor();
  try {
    await request();
    endArea();
    state.spaceHeld = false;
    toast(message, "success");
    await reloadCurrentProject(true);
  } catch (err) {
    if (getArea()) getArea().saving = false;
    toast(err.message, "error");
    renderAll();
  }
}

async function saveArea() {
  if (!areaReady() || getArea().saving) return;
  const { id, revision } = state.project;
  const polygon = getArea().points.map((p) => [p.x, p.y]);
  await storeArea(() => api.setWorkArea(id, polygon, revision), tr`Відсотки й площі пораховано в контурі ${objectWord()}`);
}

function renderAreaEditor() {
  const area = getArea();
  document.body.toggleAttribute("data-area-edit", Boolean(area));
  $("area-editor").classList.toggle("hidden", !area);
  if (!area) return;
  $("btn-compare").disabled = $("audit-versus").disabled = true;
  const { points, closed } = area;
  const { width, height } = state.project.reference;
  const crossed = points.length >= MIN_POINTS && crossesItself(points);
  const px2 = points.length >= 3 && !crossed ? polygonArea(points) : 0;
  $("area-editor-title").textContent = tr`Контур ${objectWord()}`;
  $("area-hint").textContent = crossesItself(points, !closed)
    ? tr("Лінії контуру перетинаються. Перетягніть точку або натисніть «Назад».")
    : closed
      ? tr("Перетягніть точку, щоб уточнити контур. Клік по лінії додає точку. Пробіл рухає полотно.")
      : tr`Клікайте по кутах ${objectWord()}, без неба й землі. Щоб замкнути контур, клікніть по першій точці.`;
  $("area-points").textContent = String(points.length);
  $("area-share").textContent = px2 ? `${fmt((100 * px2) / (width * height))}%` : "—";
  $("area-size").textContent = px2 ? areaLabel(px2) : "—";
  $("btn-area-undo").disabled = !area.history.length || area.saving;
  $("btn-area-delete").disabled = area.saving || area.active < 0 || (closed && points.length <= MIN_POINTS);
  $("btn-area-remove").classList.toggle("hidden", !state.project.work_area);
  $("btn-area-remove").disabled = $("btn-area-cancel").disabled = area.saving;
  $("btn-area-save").disabled = area.saving || !isAreaDirty() || !areaReady();
}

function stepArea(run) {
  if (getArea().saving) return;
  run();
  renderAreaEditor();
  renderCanvas();
}

function bindAreaEditor() {
  $("btn-area").addEventListener("click", enterAreaEdit);
  $("audit-bars").addEventListener("click", (e) => {
    if (e.target.closest("[data-draw-area]")) enterAreaEdit();
  });
  $("btn-area-undo").addEventListener("click", () => stepArea(undoArea));
  $("btn-area-delete").addEventListener("click", () => stepArea(removeActivePoint));
  $("btn-area-cancel").addEventListener("click", settleArea);
  $("btn-area-save").addEventListener("click", saveArea);
  $("btn-area-remove").addEventListener("click", () => {
    const { id, revision } = state.project;
    storeArea(() => api.removeWorkArea(id, revision), tr("Відсотки знову рахуються від усього фото"));
  });
}

function handleAreaKey(e) {
  if ((e.ctrlKey || e.metaKey) && e.code === "KeyZ") {
    e.preventDefault();
    stepArea(undoArea);
  } else if (e.key === "Escape") {
    // The same key press would otherwise dismiss the dialog it opens
    e.preventDefault();
    settleArea();
  } else if (e.key === "Delete" || e.key === "Backspace") {
    e.preventDefault();
    stepArea(removeActivePoint);
  } else if (e.target.closest("button")) {
    return;
  } else if (e.key === "Enter") stepArea(closeArea);
  else if (e.code === "Space") {
    e.preventDefault();
    state.spaceHeld = true;
  }
}

/** Physical key codes, so the shortcuts also work with the Ukrainian layout. */
function handleLossKey(e) {
  const draft = getDraft();
  if ((e.ctrlKey || e.metaKey) && e.code === "KeyZ") {
    e.preventDefault();
    stepLoss(e.shiftKey ? redoStroke : undoStroke);
  } else if (e.ctrlKey || e.metaKey || e.altKey) {
    return;
  } else if (e.key === "Escape") {
    // The same key press would otherwise dismiss the dialog it opens
    e.preventDefault();
    settleLossEdit();
  } else if (e.code === "Space" && !e.target.closest("button, input")) {
    e.preventDefault();
    state.spaceHeld = true;
  } else if (e.code === "Digit1") setLossOption({ action: "add" });
  else if (e.code === "Digit2") setLossOption({ action: "erase" });
  else if (e.code === "KeyB") setLossOption({ shape: "brush" });
  else if (e.code === "KeyL") setLossOption({ shape: "lasso" });
  else if (e.code === "BracketLeft" || e.code === "BracketRight") {
    const next = draft.size * (e.code === "BracketLeft" ? 0.8 : 1.25);
    setLossOption({ size: Math.round(Math.max(4, Math.min(state.project.reference.width / 6, next))) });
  }
}

async function bootstrap() {
  initCanvas({
    onPlaneDraft: updatePlaneDraftUi,
    onSelect: selectFragment,
    onNudge: applyManualNudge,
    onPaint: renderLossEditor,
    onMeasure: afterMeasure,
    onOutline: renderAreaEditor,
  });
  initRansacViewer();
  initNeighbours({ toast, reloadCurrentProject });
  initHypothesis({ toast, renderAll, syncLayers: () => syncLayers() });
  initP1Tools({ ask, toast, reloadCurrentProject, renderInspector, printReport });
  bindUiEvents();
  bindLossEditor();
  bindScaleEditor();
  bindAreaEditor();
  bindKeyboardShortcuts();

  renderLanguage();
  if (state.reducedMotion) {
    document.body.classList.add("reduced-motion");
  }

  try {
    const res = await api.listProjects();
    state.projects = res.projects || [];
    if (state.projects.length > 0) {
      // The address keeps the project of this tab; the stored one serves a tab opened anew
      const wanted = [new URL(location.href).searchParams.get("project"), localStorage.getItem(LAST_PROJECT_KEY)];
      const id = wanted.find((w) => state.projects.some((p) => p.id === w)) || state.projects[0].id;
      await openProject(id);
    } else {
      renderAll();
    }
  } catch (err) {
    toast(tr`Не вдалося завантажити проєкти: ${err.message}`, "error");
  }
}

/** "fragment" is the server default for files added without a type. */
function typeLabel({ type }) {
  return !type || type === "fragment" ? tr("фрагмент") : type;
}

function rememberProject(id) {
  const url = new URL(location.href);
  if (id) {
    url.searchParams.set("project", id);
    localStorage.setItem(LAST_PROJECT_KEY, id);
  } else {
    url.searchParams.delete("project");
  }
  history.replaceState(null, "", url);
}

async function openProject(projectId) {
  if (!(await settleManual())) return;
  try {
    const proj = await api.getProject(projectId);
    state.project = proj;
    state.selectedFragmentId =
      (proj.fragments.find((f) => f.state === "proposed") || proj.fragments[0])?.id || null;
    lastDecidedId = null;
    state.previewFragmentId = null;
    state.statusFilter = "all";
    state.compare = false;
    state.measure = null;
    rememberProject(proj.id);
    state.manualMode = false;
    state.manualDirty = false;
    state.drawingPlane = false;
    state.planeDraftPoints = [];

    renderAll();
    resetFit();
  } catch (err) {
    toast(tr`Помилка відкриття проєкту: ${err.message}`, "error");
  }
}

async function reloadCurrentProject(preserveSelection = true) {
  if (!state.project) return;
  const prevId = preserveSelection ? state.selectedFragmentId : null;
  const proj = await api.getProject(state.project.id);
  state.project = proj;
  if (prevId && proj.fragments.some((f) => f.id === prevId)) {
    state.selectedFragmentId = prevId;
  } else {
    state.selectedFragmentId = proj.fragments[0]?.id || null;
  }
  renderAll();
}

function renderAll() {
  const proj = state.project;
  // The edited state can disappear with its project
  if (getDraft() && getDraft().snapshotId !== proj?.snapshots?.at(-1)?.id) endDraft();
  if (!proj) {
    state.scaleEdit = false;
    endArea();
  }
  const hasRef = Boolean(proj?.reference);
  const isBuilding = proj?.domain === "building";
  const isAudit = state.viewMode === "audit";

  document.body.dataset.domain = proj?.domain || "mosaic";
  document.body.dataset.view = state.viewMode;
  document.body.toggleAttribute("data-empty", !hasRef);
  document.body.toggleAttribute("data-loose", !hasRef && Boolean(proj?.fragments.length));

  $("header-project-title").textContent = proj ? proj.title : tr("Оберіть проєкт");
  $("btn-project-menu").title = proj ? tr`${proj.title}: відкрити або створити проєкт` : tr("Відкрити або створити проєкт");
  $("header-project-meta").textContent = proj
    ? tr`ред. ${proj.revision} • ${isBuilding ? tr("Архітектура") : tr("Мозаїка")}`
    : tr("або створіть новий");
  $("strip-label").textContent = isBuilding ? tr("Фрагменти / Блоки") : tr("Фрагменти");

  $("canvas-empty-state").classList.toggle("hidden", hasRef);
  $("canvas-viewport").classList.toggle("hidden", !hasRef);
  $("btn-empty-upload-ref").classList.toggle("hidden", !proj || hasRef);
  const loose = proj?.fragments.length || 0;
  $("btn-empty-new-project").classList.toggle("hidden", loose > 0);
  $("btn-empty-fragments").classList.toggle("hidden", !proj || loose > 0);
  $("btn-empty-neighbours").classList.toggle("hidden", loose < 2);
  $("btn-empty-upload-ref").classList.toggle("btn-primary", loose < 2);
  $("btn-empty-upload-ref").classList.toggle("btn-ghost", loose >= 2);
  $("empty-title").textContent = proj ? (proj.fragments.length ? tr("Уламки без архіву") : tr("Додайте архівний еталон")) : tr("Почніть із архівного фото");
  $("empty-desc").textContent = proj
    ? (proj.fragments.length ? tr`Без еталона додано уламків: ${proj.fragments.length}. Можна знайти серед них сусідні або додати архівне фото.` : tr("Одне фото твору або фасаду, JPEG чи PNG до 15 МБ. Якщо архіву немає, додайте лише уламки: система пошукає ті, що стикуються краями."))
    : tr("Створіть проєкт, додайте еталон, а потім фото уламків на матовому тлі.");

  $("nav-main").classList.toggle("hidden", !hasRef || isAudit);
  $("nav-audit").classList.toggle("hidden", !hasRef || !isAudit);
  document.querySelectorAll("#nav-main [data-view]").forEach((b) => setPressed(b, b.dataset.view === state.viewMode));
  document.querySelectorAll("#nav-audit [data-focus]").forEach((b) => setPressed(b, b.dataset.focus === state.auditFocus));

  setPressed($("btn-compare"), state.compare);
  $("compare-curtain").classList.toggle("hidden", !hasRef || !state.compare);
  $("curtain-right-label").textContent =
    isAudit && proj?.snapshots?.length ? proj.snapshots.at(-1).label : tr("Поточна збірка");
  const hypVisible =
    isAudit &&
    !state.compare &&
    !getDraft() &&
    !getArea() &&
    proj?.snapshots?.length > 0 &&
    (state.auditFocus === "hyp" || (state.auditFocus === "loss" && proj.layers?.hypothesis_enabled));
  $("hypothesis-banner").classList.toggle("hidden", !hypVisible);

  renderTelemetry();
  renderPlanes();
  renderAuditPanel();
  renderLossEditor();
  renderScaleEditor();
  renderAreaEditor();
  renderStatusCounts();
  renderFragmentStrip();
  renderInspector();
  updateToolButtons();
  updateCurtainPosition();
  renderCanvas();
}

function setPressed(btn, on) {
  btn.classList.toggle("active", on);
  btn.setAttribute("aria-pressed", String(on));
}

function updateToolButtons() {
  if (state.tool === "measure" && state.viewMode !== "audit") state.tool = "select";
  if (state.tool === "rotate" && !state.manualMode) state.tool = "select";
  document.querySelectorAll("[data-tool]").forEach((b) => setPressed(b, b.dataset.tool === state.tool));
  document.querySelector('[data-tool="rotate"]').disabled = !getSelectedFragment() || $("btn-adjust").disabled;
}

/** Inliers accumulated as the residual grows: a steep start means a tight geometric fit. */
function errorChart(match) {
  const evidence = match && evidenceCache.get(match.id);
  if (!evidence) return `<svg class="chart" aria-hidden="true"></svg><div class="chart-axis"><span>&nbsp;</span></div>`;
  const errors = (evidence.evidence?.points || [])
    .filter((p) => p.inlier && p.error_px !== null)
    .map((p) => p.error_px)
    .sort((a, b) => a - b);
  if (errors.length < 2) return "";
  const max = Math.max(errors[Math.floor((errors.length - 1) * 0.95)], 0.01);
  const w = 208;
  const h = 58;
  const steps = 24;
  const pts = Array.from({ length: steps + 1 }, (_, i) => {
    const limit = (max * i) / steps;
    const n = errors.filter((e) => e <= limit).length;
    return [(w * i) / steps, h - 4 - ((h - 10) * n) / errors.length];
  });
  const line = pts.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join(" L");
  const grid = [1, 2, 3, 4, 5, 6, 7]
    .map((i) => `<path d="M${(w * i) / 8} 0V${h}" />`)
    .concat([1, 2].map((i) => `<path d="M0 ${(h * i) / 3}H${w}" />`))
    .join("");
  const [ex, ey] = pts.at(-1);
  return `
    <svg class="chart" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" role="img" aria-label="${tr`Накопичення інлаєрів за похибкою до ${errorLabel(max)}`}">
      <defs><linearGradient id="chart-fill" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#38b6ff" stop-opacity=".5" /><stop offset="1" stop-color="#38b6ff" stop-opacity=".06" /></linearGradient></defs>
      <g stroke="rgba(214,228,255,.14)" fill="none">${grid}<rect width="${w}" height="${h}" /></g>
      <path d="M0 ${h} L${line} L${w} ${h}Z" fill="url(#chart-fill)" />
      <path d="M${line}" fill="none" stroke="#4cc3ff" stroke-width="2" stroke-linejoin="round" vector-effect="non-scaling-stroke" />
      <circle cx="${ex}" cy="${ey}" r="3.5" fill="#4cc3ff" />
    </svg>
    <div class="chart-axis"><span>0</span><span>${tr("інлаєри за похибкою")}</span><span>${errorMm(max) || `${fmt(max, 2)} px`}</span></div>`;
}

async function loadEvidence(matchId) {
  if (!evidenceCache.has(matchId)) evidenceCache.set(matchId, await api.getEvidence(matchId));
  return evidenceCache.get(matchId);
}

function renderTelemetry() {
  const proj = state.project;
  if (!proj) return;
  const match = getSelectedFragment()?.latest_match;
  const isBuilding = proj.domain === "building";

  if (match && !evidenceCache.has(match.id)) {
    loadEvidence(match.id).then(renderTelemetry, () => evidenceCache.set(match.id, { evidence: { points: [] } }));
  }

  const total = proj.fragments.length;
  const confirmed = proj.fragments.filter((f) => f.state === "confirmed").length;
  const coverage = fmt(proj.coverage?.confirmed_area_ratio_percent ?? 0);
  const overlaps = (proj.coverage?.overlap_warnings || [])
    .map((w) => tr`Накладання ${escapeHtml(w.fragment_a)} і ${escapeHtml(w.fragment_b)}: ${w.overlap_ratio_percent}%`)
    .join("<br>");
  const head = (title) =>
    `<button type="button" class="tele-open" data-open-evidence ${match ? "" : "disabled"} title="${tr("Відкрити докази RANSAC")}"><span>${title}</span>${icon("chevron")}</button>`;
  const foot = `
    <div class="tele-foot">
      <span class="note">${tr("Підтверджено:")}</span>
      <strong>${tr`${confirmed} із ${total} ${isBuilding ? tr("блоків") : tr("фрагментів")} (${coverage}% площі)`}</strong>
      ${overlaps ? `<div class="overlap" role="alert">${overlaps}</div>` : ""}
    </div>`;

  $("telemetry").innerHTML = `
    <section class="glass-panel">
      ${head(tr("Телеметрія RANSAC"))}
      <span class="note">${match ? tr`${methodLabel(match.method)} (${fmt(match.elapsed_ms / 1000)} с)` : tr("Аналіз ще не виконано")}</span>
      ${match?.pairs ? errorChart(match) : ""}
      ${foot}
    </section>`;
}

function renderPlanes() {
  const planes = state.project?.planes || [];
  const perPlane = state.project?.coverage?.per_plane || {};
  $("planes-list").innerHTML = planes.length
    ? planes
        .map((p) => `<li class="plane-item"><span>${escapeHtml(p.label)}</span><strong>${fmt(perPlane[p.id]?.confirmed_area_ratio_percent ?? 0)}%</strong></li>`)
        .join("")
    : `<li class="note">${tr("Окресліть стіну, щоб шукати блоки в її межах.")}</li>`;
}

function setSlider(input, value) {
  input.value = String(Math.round(value));
  input.style.setProperty("--fill", `${input.value}%`);
}

function renderAuditPanel() {
  const proj = state.project;
  if (!proj?.reference) return;
  const layers = proj.layers || {};
  const values = {
    fact: [layers.fact_enabled ?? true, layers.fact_opacity ?? 1],
    loss: [layers.loss_audit_enabled ?? true, layers.loss_audit_opacity ?? 0.85],
    hyp: [layers.hypothesis_enabled ?? false, layers.hypothesis_opacity ?? 0.45],
  };
  for (const [key, [enabled, opacity]] of Object.entries(values)) {
    $(`toggle-layer-${key}`).checked = Boolean(enabled);
    setSlider($(`opacity-layer-${key}`), opacity * 100);
    $(`out-${key}`).textContent = `${Math.round(opacity * 100)}%`;
  }

  const snaps = proj.snapshots || [];
  const last = snaps.at(-1);
  const area = countedArea();
  const loss = Number(last?.loss_ratio_percent ?? 0);
  const kept = 100 - loss;
  const px = (pct) => areaLabel((area * pct) / 100);
  const date = (iso) => new Date(iso).toLocaleDateString(locale(), { day: "2-digit", month: "2-digit", year: "numeric" });

  const steps = [{ title: tr("Архів"), sub: tr("еталон"), c: "var(--ok)" }].concat(
    snaps.slice(-2).map((s, i, arr) => ({
      title: s.label.replace(/\s*\(.*\)\s*$/, ""),
      sub: date(s.captured_at),
      c: arr.length === 2 && i === 1 ? "var(--hyp)" : "var(--loss)",
    }))
  );
  $("audit-timeline").innerHTML = steps
    .map((s, i) => `<li style="--c:${s.c};--prev:${steps[i - 1]?.c || s.c}">${escapeHtml(s.title)}<small>${escapeHtml(s.sub)}</small></li>`)
    .join("");

  $("audit-tiles").innerHTML = last
    ? `
      <div class="tile" title="${tr`Частка від порога RANSAC, ${errorLabel(4, 0)}`}">
        <div><span class="note">${tr("Похибка вирівнювання:")}</span><strong>${last.alignment_error_px !== null ? errorLabel(last.alignment_error_px) : tr("Не вирівняно")}</strong></div>
        <svg class="ring" viewBox="0 0 44 44" aria-hidden="true"><circle cx="22" cy="22" r="18" /><circle class="ring-value" cx="22" cy="22" r="18" pathLength="100" style="stroke-dasharray:${Math.min(100, ((last.alignment_error_px ?? 0) / 4) * 100)} 100" /></svg>
      </div>
      <div class="tile"><div><span class="note">${tr("RANSAC, стан і еталон:")}</span><strong>${tr`${fmtInt(last.inliers)} інлаєрів`}</strong></div></div>
      <div class="tile">
        <div><span class="note">${tr("Зона аналізу:")}</span><strong>${proj.work_area ? tr`Контур, ${fmt((100 * polygonArea(proj.work_area.polygon_xy.map(([x, y]) => ({ x, y })))) / (proj.reference.width * proj.reference.height))}% фото` : photoSize(proj)}</strong></div>
      </div>`
    : `<p class="note">${tr("Додайте фото поточного стану: система вирівняє його з еталоном і побудує карту втрат.")}</p>`;

  $("audit-versus").classList.toggle("hidden", !last);
  if (last) {
    setSrc($("versus-archive"), proj.reference.url);
    setSrc($("versus-current"), currentStateUrl(last));
    $("versus-current-label").textContent = last.label;
  }

  $("audit-object").textContent = proj.title;
  const badge = $("audit-badge");
  badge.textContent = last ? tr`Аудит зафіксовано • ред. ${last.revision}` : tr("Немає знімка стану");
  badge.dataset.state = last ? "confirmed" : "unmatched";

  const bar = (label, pct, note, color) =>
    `<div><div class="bar-head">${label}: ${fmt(pct)}%<span>${note}</span></div><div class="bar" style="--c:${color}"><i style="width:${pct}%"></i></div></div>`;
  const covered = proj.coverage?.confirmed_area_ratio_percent ?? 0;
  $("audit-bars").innerHTML =
    (last ? bar(tr("Вціліле"), kept, px(kept), "var(--ok)") + bar(tr("Втрачено"), loss, px(loss), "var(--loss)") : "") +
    bar(tr("Уламки"), covered, px(covered), "var(--active)") +
    (last ? bar(tr("Гіпотеза"), 0, tr("не входить у факт"), "var(--hyp)") : "") +
    (proj.work_area
      ? ""
      : `<p class="note area-note">${tr("Рахується від усього фото, разом із тлом.")} <button type="button" class="link-btn" data-draw-area>${proj.domain === "building" ? tr("Обвести будівлю") : tr("Обвести твір")}</button></p>`);

  $("audit-status").innerHTML = `
    <h3>${tr("Статус об’єкта")}</h3>
    <p>${tr("Еталон:")} ${escapeHtml(proj.source_note || tr("джерело не вказано"))}</p>
    ${last ? `<p>${tr("Стан:")} ${escapeHtml(last.source_note || last.label)}, ${date(last.captured_at)}</p>` : ""}
    ${last?.loss_mask_origin === "manual" ? `<p>${escapeHtml(manualMaskNote(last))}</p>` : ""}
    ${proj.scale ? `<p>${tr("Масштаб:")} ${escapeHtml(scaleNote(proj.scale))}</p>` : ""}
    <p>${tr("Метод: SIFT, гомографія, RANSAC")}</p>`;
  $("btn-edit-loss").disabled = !last?.loss_mask_url;
  renderHypothesis();
}

/** Pixels the percentages refer to: inside the outline, or the whole photo. */
function countedArea() {
  const { work_area, coverage, reference } = state.project;
  return work_area ? coverage.work_area_px : reference.width * reference.height;
}

/** Length on the original photo: mm, cm or m once the scale is set. */
function lengthOf(px) {
  const { scale } = state.project;
  return scale ? formatLength(px * scale.m_per_px) : `${fmtInt(px)} px`;
}

function photoSize({ scale, reference: { width, height } }) {
  return scale
    ? tr`${formatMetric(width * scale.m_per_px)} × ${formatMetric(height * scale.m_per_px)} м`
    : `${width} × ${height} px`;
}

/** Square metres once the scale is set, reference pixels until then. */
function areaLabel(px2) {
  const { scale } = state.project;
  return scale ? tr`${formatMetric(px2 * scale.m_per_px ** 2)} м²` : `${fmtInt(px2)} px²`;
}

function scaleNote({ length_m, points_xy: [a, b], source_note }) {
  const px = Math.hypot(b[0] - a[0], b[1] - a[1]);
  return tr`${formatLength(length_m)} на ${fmtInt(px)} px${source_note ? ` (${source_note})` : ""}, без виправлення перспективи`;
}

function manualMaskNote(snap) {
  const edit = snap.loss_mask_edits.at(-1);
  const day = new Date(edit.created_at).toLocaleDateString(locale());
  return tr`Карту втрат виправлено вручну ${day}: ${edit.reason}. Автоматично було ${fmt(snap.auto_loss_ratio_percent)}%.`;
}

function setSrc(img, url) {
  if (img.getAttribute("src") !== url) img.src = url;
}

function matchesFilter(f, filter) {
  if (filter === "all") return true;
  if (filter === "unmatched") return ["unmatched", "uploaded", "error"].includes(f.state);
  return f.state === filter;
}

function renderStatusCounts() {
  const frags = state.project?.fragments || [];
  document.querySelectorAll(".status-chip").forEach((chip) => {
    const n = frags.filter((f) => matchesFilter(f, chip.dataset.filter)).length;
    const name = chip.querySelector(".chip-caption").textContent;
    $(`cnt-${chip.dataset.filter}`).textContent = String(n);
    chip.setAttribute("aria-label", `${name}: ${n}`);
    chip.classList.toggle("hidden", !n && state.statusFilter !== chip.dataset.filter);
    chip.setAttribute("aria-pressed", String(state.statusFilter === chip.dataset.filter));
  });
}

const STATE_ICONS = { confirmed: "check", proposed: "search", quarantine: "warn", rejected: "x", error: "x" };

function renderFragmentStrip() {
  const all = state.project?.fragments || [];
  const shown = all.filter((f) => matchesFilter(f, state.statusFilter));
  for (const id of ["strip-count", "nodes-count"]) $(id).textContent = `(${all.length})`;
  $("btn-clear-filter").classList.toggle("hidden", state.statusFilter === "all");
  $("btn-analyze-all").classList.toggle("hidden", !state.project?.reference || !all.some(needsAnalysis));
  $("btn-neighbours").classList.toggle("hidden", all.length < 2);

  const list = $("fragment-list");
  const scroll = list.scrollLeft;
  list.innerHTML = shown.length
    ? shown
        .map((f) => {
          const on = f.id === state.selectedFragmentId;
          const label = escapeHtml(formatStateLabel(f.state));
          return `
            <button type="button" class="frag-thumb ${on ? "selected" : ""}" role="option" aria-selected="${on}" data-frag-id="${f.id}" aria-label="${escapeHtml(f.code)}, ${label}">
              <img data-cutout="${f.cutout_url}" alt="" draggable="false" />
              <span class="frag-foot"><span>${escapeHtml(f.code)}</span><span class="frag-state" data-state="${f.state}" title="${label}">${icon(STATE_ICONS[f.state] || "dots")}</span></span>
            </button>`;
        })
        .join("")
    : `<p class="note strip-empty">${all.length ? tr("У цьому стані фрагментів немає.") : tr("Додайте фото уламків на матовому тлі.")}</p>`;
  list.scrollLeft = scroll;
  markOverflow();

  $("nodes-grid").innerHTML = all
    .map(
      (f) =>
        `<button type="button" class="lib-thumb" data-frag-id="${f.id}" aria-current="${f.id === state.selectedFragmentId}" title="${escapeHtml(f.code)}, ${escapeHtml(typeLabel(f))}"><img data-cutout="${f.cutout_url}" alt="${escapeHtml(f.code)}" /></button>`
    )
    .join("");
  document.querySelectorAll("img[data-cutout]").forEach((img) => showCutout(img, img.dataset.cutout));
}

function markOverflow() {
  const list = $("fragment-list");
  list.toggleAttribute("data-more", list.scrollWidth - list.clientWidth - list.scrollLeft > 4);
  list.toggleAttribute("data-before", list.scrollLeft > 4);
}

async function showCutout(img, url) {
  img.dataset.cutout = url;
  const full = await loadImageCached(url);
  if (full && img.dataset.cutout === url) setSrc(img, getTrimmed(url, full));
}

function needsAnalysis(f) {
  return f.mask_valid && ["uploaded", "unmatched", "error"].includes(f.state);
}

function renderInspector() {
  const frag = getSelectedFragment();
  $("inspector-empty").classList.toggle("hidden", Boolean(frag));
  $("inspector-content").classList.toggle("hidden", !frag);
  if (!frag) return;

  const isBuilding = state.project.domain === "building";
  $("insp-code").textContent = `${isBuilding ? tr("Блок") : tr("Фрагмент")} ${frag.code}`;
  const type = typeLabel(frag);
  $("insp-type").textContent = type[0].toUpperCase() + type.slice(1);
  const badge = $("insp-state-badge");
  badge.textContent = formatStateLabel(frag.state);
  badge.dataset.state = frag.state;

  showCutout($("insp-cutout-img"), frag.cutout_url);
  $("insp-mask-warn").classList.toggle("hidden", frag.mask_valid);
  $("insp-mask-warn").textContent = frag.mask_valid ? "" : trServer(frag.mask_reason) || tr("Некоректна маска");

  // Figures always describe the position in view, including a chosen alternative
  const picked = getPickedCandidate(frag);
  const m = picked || frag.latest_match;
  const effH = getEffectiveH(frag);
  const ratio = m?.pairs ? (100 * m.inliers) / m.pairs : 0;
  $("insp-ring").style.strokeDasharray = `${ratio} 100`;
  $("insp-ratio").textContent = m?.pairs ? `${fmt(ratio)}%` : "—";
  $("insp-inliers").textContent = m ? tr`${m.inliers} із ${m.pairs}` : "—";
  $("insp-error").textContent = errorLabel(m?.median_error_px);
  $("insp-error").title = tr`Поріг RANSAC: ${errorLabel(4, 0)}`;
  const rot = extractRotationDeg(effH);
  $("insp-rotation").textContent = rot !== null ? `${rot}°` : "—";
  const scale = extractScale(effH, frag.asset_meta);
  $("insp-scale").textContent = scale ? `${Math.round(scale * 100)}%` : "—";

  if (isBuilding) {
    $("insp-plane-select").innerHTML = (state.project.planes || [])
      .map((p) => `<option value="${p.id}" ${p.id === frag.plane_id ? "selected" : ""}>${escapeHtml(p.label)}</option>`)
      .join("");
  }

  // The operator's own confirmation note is not a warning, so it stays in the journal only
  const reason =
    frag.state === "confirmed" ? "" : m?.reason || (frag.state === "rejected" && frag.latest_decision?.reason);
  $("insp-reason-box").classList.toggle("hidden", !reason);
  $("insp-reason-box").textContent = trServer(reason) || "";
  renderCandidatesBar();
  $("btn-edit-frag-mask").disabled = ["confirmed", "processing"].includes(frag.state);

  // Quarantine lock and lifecycle rules (TZ 7, 8)
  const inQuarantine = frag.state === "quarantine";
  const isConfirmed = frag.state === "confirmed";
  const isProcessing = frag.state === "processing";
  const canAnalyze = frag.mask_valid && !isProcessing && !isConfirmed && Boolean(state.project.reference);
  const show = (id, on) => $(id).classList.toggle("hidden", !on);

  $("btn-run-match").disabled = $("btn-rerun").disabled = !canAnalyze;
  $("btn-run-match").textContent = isProcessing ? tr("Аналіз...") : tr("Знайти місце");
  $("btn-try-on").disabled = !effH;
  $("btn-confirm").disabled = inQuarantine || !effH || isProcessing || picked?.passed === false;
  $("btn-adjust").disabled = inQuarantine || isProcessing || isConfirmed || !state.project.reference;
  $("btn-reject").disabled = isProcessing;
  $("btn-undo").disabled = !frag.latest_decision;

  show("analyze-bar", !state.manualMode && !isConfirmed && frag.state !== "proposed");
  show("btn-confirm", !isConfirmed);
  show("btn-adjust", !isConfirmed && !inQuarantine);
  show("btn-reject", !isConfirmed && frag.state !== "rejected");
  show("btn-reopen", isConfirmed);
  show("btn-quarantine-review", inQuarantine);
  show("manual-adjust-panel", state.manualMode);
  show("decision-actions", !state.manualMode);
}

async function selectFragment(fragId) {
  if (fragId === state.selectedFragmentId) return showBeam();
  if (!(await settleManual())) return;
  state.selectedFragmentId = fragId;
  state.manualMode = false;
  state.manualDirty = false;
  state.previewFragmentId = null;
  renderAll();
  document.querySelector(".frag-thumb.selected")?.scrollIntoView({ block: "nearest", inline: "nearest" });
  showBeam();
}

async function runMatchForFragment(frag) {
  const method = document.getElementById("method-select").value;
  try {
    const res = await api.startJob(frag.id, method, state.project.revision);
    toast(tr`Запущено аналіз ${frag.code} (${method})...`);
    await reloadCurrentProject(true);
    pollJob(res.job_id, frag.code);
  } catch (err) {
    toast(err.message, "error");
  }
}

function pollJob(jobId, code) {
  if (ACTIVE_POLLERS.has(jobId)) return;
  const timer = setInterval(async () => {
    try {
      const job = await api.getJob(jobId);
      if (job.state === "done" || job.state === "failed" || job.state === "interrupted") {
        clearInterval(timer);
        ACTIVE_POLLERS.delete(jobId);
        await reloadCurrentProject(true);
        if (job.state === "done" && job.match) {
          toast(
            tr`${code}: ${formatStateLabel(job.match.status)} (${job.match.inliers}/${job.match.pairs} інлаєрів)`,
            job.match.status === "proposed" ? "success" : "info"
          );
        } else {
          toast(`${code}: ${trServer(job.error_message) || tr("Обробку зупинено")}`, "error");
        }
      }
    } catch {
      clearInterval(timer);
      ACTIVE_POLLERS.delete(jobId);
    }
  }, 450);
  ACTIVE_POLLERS.set(jobId, timer);
}

function enterManualMode() {
  const frag = getSelectedFragment();
  if (!frag || $("btn-adjust").disabled) return;
  const baseH = getEffectiveH(frag) || [
    [1, 0, Math.round(state.project.reference.width * 0.35)],
    [0, 1, Math.round(state.project.reference.height * 0.35)],
    [0, 0, 1],
  ];
  state.manualMode = true;
  state.manualBaseH = cloneH(baseH);
  state.manualH = cloneH(baseH);
  state.manualDirty = false;
  renderInspector();
  updateToolButtons();
  renderCanvas();
}

function applyManualNudge(delta) {
  const frag = getSelectedFragment();
  if (!state.manualMode || !frag || !state.manualH || !frag.asset_meta) return;
  state.manualH = nudgeHomography(
    state.manualH,
    frag.asset_meta.width,
    frag.asset_meta.height,
    delta
  );
  state.manualDirty = true;
  renderInspector();
  renderCanvas();
}

/** Confirm a position; an overlap above 5% asks for an explanation first (TZ 10.3). Null when cancelled. */
async function submitConfirm(frag, payload) {
  const send = (overlap_note = "") =>
    api.submitDecision(frag.id, {
      action: "confirm",
      revision: state.project.revision,
      match_id: frag.latest_match?.id || null,
      ...payload,
      overlap_note,
    });
  try {
    return await send();
  } catch (err) {
    if (err.payload?.code !== "overlap_note_required") throw err;
    const others = err.payload.overlaps.map((o) => `${o.code} (${fmt(o.overlap_ratio_percent)}%)`).join(", ");
    const answer = await ask({
      title: tr`Підтвердити ${frag.code} з накладанням?`,
      text: tr`Фрагмент накладається на ${others}. Поясніть, чому позиція правильна. Пояснення потрапить до журналу рішень.`,
      field: tr("Пояснення, щонайменше 3 символи"),
      valid: (t) => t.length >= 3,
      actions: [cancelAction(), { id: "confirm", label: tr("Підтвердити"), style: "btn-confirm", needsText: true }],
    });
    return answer?.choice === "confirm" ? send(answer.text) : null;
  }
}

/** After the last decision the operator sees the result and the export (TZ 3). */
function showSummaryWhenDone() {
  const open = ["uploaded", "processing", "proposed"];
  if (!state.project.fragments.some((f) => open.includes(f.state))) openExportSummaryModal();
}

async function saveManualAdjustment() {
  const frag = getSelectedFragment();
  if (!frag || !state.manualH) return;
  const comment = document.getElementById("manual-comment-input").value.trim();
  const origin = frag.latest_match?.H ? "manual_adjusted" : "manual_placed";
  try {
    const saved = await submitConfirm(frag, {
      final_H: state.manualH,
      origin,
      reason: comment || "Ручне уточнення позиції оператором",
    });
    if (!saved) return;
    state.manualMode = false;
    state.manualDirty = false;
    document.getElementById("manual-comment-input").value = "";
    toast(tr`Збережено ручну позицію для ${frag.code}`, "success");
    await reloadCurrentProject(true);
    showSummaryWhenDone();
  } catch (err) {
    toast(err.message, "error");
  }
}

function cancelManualAdjustment() {
  state.manualMode = false;
  state.manualH = null;
  state.manualDirty = false;
  renderInspector();
  updateToolButtons();
  renderCanvas();
}

function updatePlaneDraftUi() {
  document.getElementById("plane-points-counter").textContent =
    tr`Позначте кути стіни на фото. Точок: ${state.planeDraftPoints.length}, потрібно щонайменше 4.`;
}

function renderSaveStatus() {
  const labels = { saving: tr("Збереження"), saved: tr("Збережено"), error: tr("Не збережено") };
  $("save-status-text").textContent = labels[$("save-pill").dataset.status || "saved"];
}

function renderMotionToggle() {
  $("btn-toggle-motion").textContent = state.reducedMotion ? tr("Рух: вимкнено") : tr("Рух: увімкнено");
  $("btn-toggle-motion").setAttribute("aria-pressed", String(state.reducedMotion));
}

/** Redraw every label in the chosen language; open edits and the selection stay as they are. */
function renderLanguage() {
  applyStatic();
  document.querySelectorAll("#btn-lang [data-lang]").forEach((s) => s.classList.toggle("active", s.dataset.lang === getLang()));
  renderSaveStatus();
  renderMotionToggle();
  updatePlaneDraftUi();
  renderAll();
}

function bindUiEvents() {
  // Dialog close buttons
  document.querySelectorAll("[data-close]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById(btn.dataset.close)?.close();
    });
  });

  window.addEventListener("rememory:save", (e) => {
    $("save-pill").dataset.status = e.detail;
    renderSaveStatus();
  });
  $("btn-lang").addEventListener("click", () => {
    setLang(getLang() === "en" ? "uk" : "en");
    renderLanguage();
  });

  // Views and audit layers
  document.querySelectorAll(".segmented [data-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.dataset.view === "ransac") openEvidence();
      else setView(btn.dataset.view);
    });
  });
  document.querySelectorAll("#nav-audit [data-focus]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!(await settleManual())) return;
      state.auditFocus = btn.dataset.focus;
      state.compare = false;
      renderAll();
    });
  });
  $("telemetry").addEventListener("click", (e) => {
    if (e.target.closest("[data-open-evidence]")) openEvidence();
  });

  // Motion toggle (TZ Section 4.3 & T11)
  $("btn-toggle-motion").addEventListener("click", (e) => {
    state.reducedMotion = !state.reducedMotion;
    document.body.classList.toggle("reduced-motion", state.reducedMotion);
    renderMotionToggle();
  });

  // Exports
  const exportAs = (format) => {
    $("export-menu").open = false;
    downloadExport(format);
  };
  $("btn-export-png").addEventListener("click", () => exportAs("png"));
  $("btn-export-json").addEventListener("click", () => exportAs("json"));
  $("btn-audit-protocol").addEventListener("click", () => exportAs("json"));
  $("btn-export-pdf").addEventListener("click", () => exportAs("pdf"));
  $("btn-print-browser").addEventListener("click", () => {
    $("export-menu").open = false;
    printReport();
  });
  $("btn-audit-print").addEventListener("click", printReport);
  document.addEventListener("click", (e) => {
    if (!e.target.closest("#export-menu")) $("export-menu").open = false;
  });

  // Projects Manager modal
  const openProjectsModal = async () => {
    const res = await api.listProjects();
    state.projects = res.projects || [];
    const ul = document.getElementById("projects-list");
    ul.innerHTML = "";
    // Mosaics and buildings are listed apart, so the kind is known before a project is opened
    const groups = [["mosaic", tr("Мозаїки")], ["building", tr("Будівлі")]];
    const sorted = groups.flatMap(([domain]) => state.projects.filter((p) => p.domain === domain));
    for (const [k, p] of sorted.entries()) {
      if (p.domain !== sorted[k - 1]?.domain) {
        const title = document.createElement("li");
        title.innerHTML = `<h3 class="project-group">${groups.find(([d]) => d === p.domain)[1]}</h3>`;
        ul.appendChild(title);
      }
      const li = document.createElement("li");
      li.className = "project-list-item";
      li.innerHTML = `
        <div>
          <strong>${escapeHtml(p.title)}</strong>
          <div class="note">${tr`ред. ${p.revision} • підтверджено ${p.confirmed_count} із ${p.fragment_count}`}</div>
        </div>
        <div class="project-actions">
          <button type="button" class="btn btn-ghost" data-open="${p.id}" ${p.id === state.project?.id ? "disabled" : ""}>${p.id === state.project?.id ? tr("Відкрито") : tr("Відкрити")}</button>
          <button type="button" class="btn btn-ghost" data-del="${p.id}" data-title="${escapeHtml(p.title)}" aria-label="${tr`Видалити проєкт ${escapeHtml(p.title)}`}" title="${tr("Видалити")}">${icon("trash")}</button>
        </div>
      `;
      ul.appendChild(li);
    }
    ul.querySelectorAll("[data-open]").forEach((b) => {
      b.addEventListener("click", async () => {
        document.getElementById("modal-projects").close();
        await openProject(b.dataset.open);
      });
    });
    ul.querySelectorAll("[data-del]").forEach((b) => {
      b.addEventListener("click", async () => {
        const expected = b.dataset.title;
        const answer = await ask({
          title: tr("Видалити проєкт?"),
          text: tr`«${expected}» зникне разом з еталоном, фрагментами й журналом. Уже завантажені файли експорту залишаться на диску.`,
          field: tr("Введіть назву проєкту, щоб підтвердити"),
          valid: (t) => t === expected.trim(),
          actions: [cancelAction(), { id: "delete", label: tr("Видалити"), style: "btn-danger", needsText: true }],
        });
        if (answer?.choice !== "delete") return;
        await api.deleteProject(b.dataset.del);
        toast(tr`Проєкт «${expected}» видалено`, "info");
        if (state.project?.id === b.dataset.del) {
          state.project = null;
          rememberProject(null);
        }
        await openProjectsModal();
        renderAll();
      });
    });
    if (!$("modal-projects").open) $("modal-projects").showModal();
  };

  document.getElementById("btn-project-menu").addEventListener("click", openProjectsModal);
  document.getElementById("btn-empty-new-project").addEventListener("click", openProjectsModal);

  document.getElementById("form-create-project").addEventListener("submit", async (e) => {
    e.preventDefault();
    const title = document.getElementById("new-proj-title").value.trim();
    const domain = document.getElementById("new-proj-domain").value;
    const source = document.getElementById("new-proj-source").value.trim();
    try {
      const created = await api.createProject(title, domain, source);
      document.getElementById("new-proj-title").value = "";
      document.getElementById("modal-projects").close();
      await openProject(created.id);
      toast(tr`Створено проєкт «${created.title}»`, "success");
    } catch (err) {
      toast(err.message, "error");
    }
  });

  // File Uploads (Reference & Fragments + Drag & Drop)
  const refInput = document.getElementById("input-ref-file");
  const fragInput = document.getElementById("input-frag-files");

  document.getElementById("btn-empty-upload-ref").addEventListener("click", () => refInput.click());
  $("btn-empty-fragments").addEventListener("click", () => fragInput.click());
  $("btn-empty-neighbours").addEventListener("click", openNeighbours);
  $("btn-neighbours").addEventListener("click", openNeighbours);
  document.getElementById("btn-upload-fragments").addEventListener("click", () => {
    if (!state.project) return openProjectsModal();
    if (!state.project.reference && !state.project.fragments.length) return refInput.click();
    fragInput.click();
  });

  refInput.addEventListener("change", async () => {
    if (!refInput.files.length || !state.project) return;
    try {
      await api.uploadAssets(state.project.id, "reference", [refInput.files[0]]);
      toast(tr("Еталон завантажено"), "success");
      await reloadCurrentProject(false);
      fitToViewport();
    } catch (err) {
      toast(err.message, "error");
    } finally {
      refInput.value = "";
    }
  });

  const handleFragmentFiles = async (fileList) => {
    if (!fileList.length || !state.project) return;
    const splitMulti = Boolean($("toggle-split-multi")?.checked);
    try {
      const res = await api.uploadAssets(state.project.id, "fragment", Array.from(fileList), {
        split_multi: splitMulti,
      });
      if (res.accepted?.length) {
        toast(tr`Додано фрагментів: ${res.accepted.length}`, "success");
      }
      if (res.rejected?.length) {
        for (const r of res.rejected) {
          toast(tr`Відхилено ${r.filename}: ${trServer(r.reason)}`, "error");
        }
      }
      await reloadCurrentProject(true);
      if (res.accepted?.length) {
        state.selectedFragmentId = res.accepted[0].id;
        renderAll();
      }
    } catch (err) {
      toast(err.message, "error");
    }
  };

  fragInput.addEventListener("change", async () => {
    await handleFragmentFiles(fragInput.files);
    fragInput.value = "";
  });

  // Drag & Drop onto canvas stage
  const stage = document.getElementById("studio-canvas");
  stage.addEventListener("dragover", (e) => e.preventDefault());
  stage.addEventListener("drop", async (e) => {
    e.preventDefault();
    if (!state.project || !e.dataTransfer?.files?.length) return;
    // One photo dropped into a new project is its reference, several are fragments
    const { reference, fragments } = state.project;
    if (!reference && !fragments.length && e.dataTransfer.files.length === 1) {
      try {
        await api.uploadAssets(state.project.id, "reference", [e.dataTransfer.files[0]]);
        toast(tr("Еталон завантажено"), "success");
        await reloadCurrentProject(false);
        fitToViewport();
      } catch (err) {
        toast(err.message, "error");
      }
    } else {
      await handleFragmentFiles(e.dataTransfer.files);
    }
  });

  // Fragment pickers and status filter
  $("fragment-list").addEventListener("scroll", markOverflow, { passive: true });
  // A plain mouse wheel moves the strip sideways
  $("fragment-list").addEventListener(
    "wheel",
    (e) => {
      const list = e.currentTarget;
      if (Math.abs(e.deltaY) <= Math.abs(e.deltaX) || list.scrollWidth <= list.clientWidth) return;
      e.preventDefault();
      list.scrollLeft += e.deltaY;
    },
    { passive: false }
  );
  window.addEventListener("resize", markOverflow);
  for (const id of ["fragment-list", "nodes-grid"]) {
    $(id).addEventListener("click", async (e) => {
      const item = e.target.closest("[data-frag-id]");
      if (!item) return;
      await selectFragment(item.dataset.fragId);
      if (id === "nodes-grid") setView("canvas");
    });
  }
  const setFilter = (filter) => {
    state.statusFilter = filter;
    renderStatusCounts();
    renderFragmentStrip();
    renderCanvas();
  };
  $("status-filter-bar").addEventListener("click", (e) => {
    const chip = e.target.closest(".status-chip");
    if (chip) setFilter(state.statusFilter === chip.dataset.filter ? "all" : chip.dataset.filter);
  });
  $("btn-clear-filter").addEventListener("click", () => setFilter("all"));

  // Canvas toolbar
  document.querySelectorAll("[data-tool]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.tool = btn.dataset.tool;
      if (state.tool === "rotate" && !state.manualMode) enterManualMode();
      if (state.tool !== "measure" && !state.scaleEdit) state.measure = null;
      updateToolButtons();
      renderCanvas();
    });
  });
  const toggleCompare = () => {
    state.compare = !state.compare;
    renderAll();
  };
  $("btn-compare").addEventListener("click", toggleCompare);
  $("audit-versus").addEventListener("click", toggleCompare);
  $("btn-wireframe").addEventListener("click", (e) => {
    state.wireframe = !state.wireframe;
    setPressed(e.currentTarget, state.wireframe);
    renderCanvas();
  });
  $("btn-zoom-in").addEventListener("click", () => zoomBy(1.2));
  $("btn-zoom-out").addEventListener("click", () => zoomBy(1 / 1.2));
  $("btn-zoom-fit").addEventListener("click", () => fitToViewport({ toggle: true }));
  $("ref-opacity-slider").addEventListener("input", (e) => {
    state.refOpacity = Number(e.target.value) / 100;
    e.target.style.setProperty("--fill", `${((e.target.value - 15) / 85) * 100}%`);
    renderCanvas();
  });
  $("btn-toggle-inspector").addEventListener("click", (e) => {
    setPressed(e.currentTarget, document.body.classList.toggle("panels-hidden"));
    fitToViewport();
  });

  // Inspector actions
  document.getElementById("btn-run-match").addEventListener("click", () => {
    const frag = getSelectedFragment();
    if (frag) runMatchForFragment(frag);
  });
  $("btn-rerun").addEventListener("click", () => {
    const frag = getSelectedFragment();
    if (frag) runMatchForFragment(frag);
  });
  document.getElementById("btn-analyze-all").addEventListener("click", async () => {
    if (!state.project) return;
    const candidates = state.project.fragments.filter(needsAnalysis);
    for (const f of candidates) {
      await runMatchForFragment(f);
    }
  });
  document.getElementById("btn-try-on").addEventListener("click", () => {
    const frag = getSelectedFragment();
    if (frag) triggerTryOnAnimation(frag.id);
  });
  document.getElementById("btn-confirm").addEventListener("click", async () => {
    const frag = getSelectedFragment();
    const effH = getEffectiveH(frag);
    const picked = getPickedCandidate(frag);
    if (!frag || !effH) return;
    try {
      const saved = await submitConfirm(frag, {
        final_H: effH,
        origin: "ai_confirmed",
        reason: picked ? `Підтверджено оператором, альтернативна позиція №${picked.rank}` : "Підтверджено оператором",
      });
      if (!saved) return;
      await reloadCurrentProject(true);
      toast(tr`${frag.code} підтверджено`, "success", { label: tr("Скасувати|undo"), run: () => undoDecision(frag.id) });
      lastDecidedId = frag.id;
      const next = state.project.fragments.find((f) => f.state === "proposed");
      if (next) await selectFragment(next.id);
      showSummaryWhenDone();
    } catch (err) {
      toast(err.message, "error");
    }
  });
  document.getElementById("btn-reject").addEventListener("click", async () => {
    const frag = getSelectedFragment();
    if (!frag) return;
    const answer = await ask({
      title: tr`Відхилити ${frag.code}?`,
      text: tr("Пропозицію буде знято з полотна. Фрагмент залишиться у стрічці, рішення можна скасувати."),
      field: tr("Причина, необов’язково"),
      actions: [cancelAction(), { id: "reject", label: tr("Відхилити"), style: "btn-danger" }],
    });
    if (answer?.choice !== "reject") return;
    const reason = answer.text;
    try {
      await api.submitDecision(frag.id, {
        action: "reject",
        revision: state.project.revision,
        match_id: frag.latest_match?.id || null,
        reason,
      });
      lastDecidedId = frag.id;
      toast(tr`${frag.code} відхилено`, "info", { label: tr("Скасувати|undo"), run: () => undoDecision(frag.id) });
      await reloadCurrentProject(true);
      showSummaryWhenDone();
    } catch (err) {
      toast(err.message, "error");
    }
  });
  document.getElementById("btn-reopen").addEventListener("click", async () => {
    const frag = getSelectedFragment();
    if (!frag) return;
    try {
      await api.submitDecision(frag.id, {
        action: "reopen",
        revision: state.project.revision,
        reason: "Повернено на повторну перевірку",
      });
      toast(tr`${frag.code} повернуто на перевірку`, "info");
      await reloadCurrentProject(true);
    } catch (err) {
      toast(err.message, "error");
    }
  });
  document.getElementById("btn-quarantine-review").addEventListener("click", async () => {
    const frag = getSelectedFragment();
    if (!frag) return;
    const answer = await ask({
      title: tr`Зняти ${frag.code} з карантину?`,
      text: tr("Після цього фрагмент можна розмістити вручну або проаналізувати знову. Підстава потрапить до журналу рішень."),
      field: tr("Підстава, щонайменше 3 символи"),
      valid: (t) => t.length >= 3,
      actions: [cancelAction(), { id: "review", label: tr("Зняти карантин"), style: "btn-warning", needsText: true }],
    });
    if (answer?.choice !== "review") return;
    const reason = answer.text;
    try {
      await api.reviewQuarantine(frag.id, state.project.revision, reason);
      toast(tr`${frag.code} переведено з карантину для ручної прив'язки або нового аналізу`, "success");
      await reloadCurrentProject(true);
    } catch (err) {
      toast(err.message, "error");
    }
  });
  document.getElementById("btn-undo").addEventListener("click", () => undoDecision(state.selectedFragmentId));
  document.getElementById("btn-adjust").addEventListener("click", enterManualMode);
  document.getElementById("btn-save-manual").addEventListener("click", saveManualAdjustment);
  document.getElementById("btn-cancel-manual").addEventListener("click", cancelManualAdjustment);

  document.querySelectorAll(".nudge-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const [key, rawVal] = btn.dataset.nudge.split(":");
      const val = Number(rawVal);
      if (key === "dx") applyManualNudge({ dx: val });
      else if (key === "dy") applyManualNudge({ dy: val });
      else if (key === "rot") applyManualNudge({ rotDeg: val });
      else if (key === "scale") applyManualNudge({ scaleDelta: val });
    });
  });

  // Building plane assignment & drawing
  document.getElementById("insp-plane-select").addEventListener("change", async (e) => {
    const frag = getSelectedFragment();
    if (!frag) return;
    try {
      await api.assignFragmentPlane(frag.id, e.target.value, state.project.revision);
      await reloadCurrentProject(true);
      toast(tr`Площину для ${frag.code} оновлено`, "success");
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("btn-draw-plane").addEventListener("click", () => {
    state.drawingPlane = true;
    state.planeDraftPoints = [];
    document.getElementById("plane-draw-controls").classList.remove("hidden");
    updatePlaneDraftUi();
    toast(tr("Клікайте вершини площини стіни на архівному фото (мін. 4)"));
  });
  document.getElementById("btn-cancel-plane").addEventListener("click", () => {
    state.drawingPlane = false;
    state.planeDraftPoints = [];
    document.getElementById("plane-draw-controls").classList.add("hidden");
    renderCanvas();
  });
  document.getElementById("btn-save-plane").addEventListener("click", async () => {
    const label = document.getElementById("plane-label-input").value.trim() || tr`Стіна ${(state.project.planes?.length || 0) + 1}`;
    try {
      await api.createPlane(state.project.id, label, state.planeDraftPoints, state.project.revision);
      state.drawingPlane = false;
      state.planeDraftPoints = [];
      document.getElementById("plane-label-input").value = "";
      document.getElementById("plane-draw-controls").classList.add("hidden");
      toast(tr`Площину «${label}» збережено`, "success");
      await reloadCurrentProject(true);
    } catch (err) {
      toast(err.message, "error");
    }
  });

  // Audit Layers & Chronological Snapshots
  syncLayers = async () => {
    if (!state.project) return;
    const payload = {
      revision: state.project.revision,
      fact_enabled: document.getElementById("toggle-layer-fact").checked,
      fact_opacity: Number(document.getElementById("opacity-layer-fact").value) / 100,
      loss_audit_enabled: document.getElementById("toggle-layer-loss").checked,
      loss_audit_opacity: Number(document.getElementById("opacity-layer-loss").value) / 100,
      hypothesis_enabled: document.getElementById("toggle-layer-hyp").checked,
      hypothesis_opacity: Number(document.getElementById("opacity-layer-hyp").value) / 100,
      hypothesis_method: state.project.layers?.hypothesis_method || "lines",
    };
    try {
      const res = await api.updateLayers(state.project.id, payload);
      state.project.layers = res.layers;
      state.project.revision = res.revision;
      renderAll();
    } catch (err) {
      toast(err.message, "error");
    }
  };
  for (const [key, field] of [["fact", "fact_opacity"], ["loss", "loss_audit_opacity"], ["hyp", "hypothesis_opacity"]]) {
    $(`toggle-layer-${key}`).addEventListener("change", syncLayers);
    $(`opacity-layer-${key}`).addEventListener("change", syncLayers);
    $(`opacity-layer-${key}`).addEventListener("input", (e) => {
      state.project.layers = { ...state.project.layers, [field]: Number(e.target.value) / 100 };
      setSlider(e.target, e.target.value);
      $(`out-${key}`).textContent = `${e.target.value}%`;
      renderCanvas();
    });
  }

  document.getElementById("btn-add-snapshot").addEventListener("click", () => {
    $("snap-date").value = TODAY;
    document.getElementById("modal-snapshot").showModal();
  });
  document.getElementById("form-snapshot").addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = document.getElementById("snap-file").files[0];
    if (!file || !state.project) return;
    try {
      await api.createSnapshot(state.project.id, {
        label: document.getElementById("snap-label").value.trim(),
        captured_at: document.getElementById("snap-date").value,
        source_note: document.getElementById("snap-source").value.trim(),
        revision: state.project.revision,
        file,
      });
      document.getElementById("modal-snapshot").close();
      toast(tr("Хронологічний стан і маску втрат збережено"), "success");
      await reloadCurrentProject(true);
    } catch (err) {
      toast(err.message, "error");
    }
  });
}

async function setView(view) {
  if (!(await settleManual())) return;
  state.viewMode = view;
  state.compare = false;
  state.measure = null;
  renderAll();
  resetFit();
  // The strip is hidden in the audit, so it could not follow a selection made there
  document.querySelector(".frag-thumb.selected")?.scrollIntoView({ block: "nearest", inline: "nearest" });
}

async function openEvidence() {
  const match = getSelectedFragment()?.latest_match;
  if (!match) return toast(tr("Спершу запустіть аналіз фрагмента"), "info");
  try {
    await openRansacEvidence(await loadEvidence(match.id));
  } catch (err) {
    toast(err.message, "error");
  }
}

/** Fill the print-only report and open the browser dialog (save as PDF). */
async function printReport() {
  const proj = state.project;
  if (!proj?.reference) return toast(tr("Немає еталона для звіту"), "error");
  const audit = state.viewMode === "audit";
  const snaps = proj.snapshots || [];
  const last = snaps.at(-1);
  const row = (cells, tag = "td") => `<tr>${cells.map((c) => `<${tag}>${escapeHtml(c)}</${tag}>`).join("")}</tr>`;
  const facts = [
    [tr("Еталон"), proj.source_note || tr("джерело не вказано")],
    [tr("Підтверджене покриття"), tr`${fmt(proj.coverage?.confirmed_area_ratio_percent ?? 0)}% площі ${proj.work_area ? objectWord() : tr("еталона")}`],
    [tr("Фрагментів підтверджено"), tr`${proj.fragments.filter((f) => f.state === "confirmed").length} із ${proj.fragments.length}`],
  ];
  if (last) {
    facts.push([tr("Останній стан"), `${last.label}, ${last.captured_at}`]);
    facts.push([tr("Втрачено за маскою"), `${tr`${fmt(last.loss_ratio_percent)}% площі ${proj.work_area ? objectWord() : tr("еталона")}`}${proj.scale ? `, ${areaLabel((countedArea() * last.loss_ratio_percent) / 100)}` : ""}`]);
    if (last.loss_mask_origin === "manual") facts.push([tr("Походження маски"), manualMaskNote(last)]);
  }
  if (proj.scale) facts.push([tr("Масштаб"), scaleNote(proj.scale)]);
  const report = $("print-report");
  report.innerHTML = `
    <h1>${escapeHtml(proj.title)}</h1>
    <p>${audit ? tr("Звіт про втрати") : tr("Звіт про реконструкцію")}, ${tr`редакція ${proj.revision}`}, ${new Date().toLocaleDateString(locale())}. ReMemory AI.</p>
    <img alt="" />
    <table>${facts.map((f) => row(f)).join("")}</table>
    <h2>${tr("Фрагменти")}</h2>
    <table>${row([tr("Код"), tr("Стан"), tr("Інлаєри / пари"), tr("Похибка"), tr("Рішення")], "th")}
      ${proj.fragments
        .map((f) => {
          const m = f.latest_match;
          return row([
            f.code,
            formatStateLabel(f.state),
            m ? `${m.inliers} / ${m.pairs}` : "—",
            errorLabel(m?.median_error_px),
            trServer(f.latest_decision?.reason) || "—",
          ]);
        })
        .join("")}
    </table>
    ${snaps.length ? `<h2>${tr("Хронологія станів")}</h2><table>${row([tr("Дата"), tr("Стан"), tr("Джерело"), tr("Втрати")], "th")}${snaps.map((s) => row([s.captured_at, s.label, s.source_note || "—", `${fmt(s.loss_ratio_percent)}%`])).join("")}</table>` : ""}
    <p class="print-note">${tr("Частка узгоджених пар описує геометрію зображення. Вона не є ймовірністю правильного розміщення і не характеризує стан конструкцій. Гіпотетичний шар до звіту не входить.")}</p>`;
  const img = report.querySelector("img");
  img.src = await renderReportImage();
  await img.decode();
  window.print();
}

async function undoDecision(fragId) {
  const frag = state.project?.fragments.find((f) => f.id === fragId);
  if (!frag || !(await settleManual())) return;
  try {
    await api.submitDecision(frag.id, {
      action: "undo",
      revision: state.project.revision,
      reason: "Скасування останнього рішення (Ctrl+Z)",
    });
    lastDecidedId = null;
    state.selectedFragmentId = frag.id;
    toast(tr`Скасовано останнє рішення для ${frag.code}`, "info");
    await reloadCurrentProject(true);
  } catch (err) {
    toast(err.message, "error");
  }
}

function bindKeyboardShortcuts() {
  window.addEventListener("keydown", (e) => {
    if (e.target.matches("input:not([type=range]), textarea, select") || document.querySelector("dialog[open]")) return;

    if (getDraft()) return handleLossKey(e);
    if (getArea()) return handleAreaKey(e);
    if (state.scaleEdit) {
      if (e.key === "Escape") leaveScaleEdit();
      return;
    }

    if (e.key === "Escape") {
      if (state.manualMode) {
        cancelManualAdjustment();
      } else if (state.compare) {
        state.compare = false;
        renderAll();
      } else if (state.previewFragmentId) {
        state.previewFragmentId = null;
        renderCanvas();
      }
      return;
    }

    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      undoDecision(lastDecidedId || state.selectedFragmentId);
      return;
    }

    if (state.manualMode) {
      const step = e.shiftKey ? 10 : 1;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        applyManualNudge({ dx: -step });
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        applyManualNudge({ dx: step });
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        applyManualNudge({ dy: -step });
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        applyManualNudge({ dy: step });
      }
    }
  });
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

bootstrap();
