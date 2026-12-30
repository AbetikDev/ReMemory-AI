/**
 * ReMemory AI: completion of the lost area in the audit view.
 * The result is always a hypothesis: it never counts as confirmed coverage.
 */

import { api } from "./api.js";
import { getLang, decimal, tr } from "./i18n.js";
import { state } from "./state.js";

const $ = (id) => document.getElementById(id);
const figures = new Map();
let deps = {};

export function initHypothesis(callbacks) {
  deps = callbacks;
  document.querySelectorAll("[data-hyp-method]").forEach((b) =>
    b.addEventListener("click", () => {
      const method = b.dataset.hypMethod;
      const layers = { ...state.project.layers, hypothesis_method: method };
      // A photo at half strength over the ruin reads as neither
      if (method !== "lines" && layers.hypothesis_opacity < 0.9) layers.hypothesis_opacity = 1;
      state.project.layers = layers;
      state.auditFocus = "hyp";
      state.compare = false;
      deps.renderAll();
      deps.syncLayers();
    })
  );
  $("btn-hyp-download").addEventListener("click", () => {
    const { project } = state;
    const link = document.createElement("a");
    link.href = `${api.hypothesisUrl(project, project.snapshots.at(-1), project.layers.hypothesis_method, "picture")}&lang=${getLang()}`;
    link.download = "";
    link.click();
  });
}

export function renderHypothesis() {
  const proj = state.project;
  const snap = proj?.snapshots?.at(-1);
  $("hyp-tools").classList.toggle("hidden", !snap?.loss_mask_asset_id);
  if (!snap?.loss_mask_asset_id) return;
  const method = proj.layers?.hypothesis_method || "lines";
  document.querySelectorAll("[data-hyp-method]").forEach((b) => {
    b.classList.toggle("active", b.dataset.hypMethod === method);
    b.setAttribute("aria-pressed", String(b.dataset.hypMethod === method));
  });
  const note = $("hyp-note");
  const button = $("btn-hyp-download");
  if (method === "lines") {
    note.textContent = tr("Контури архіву в зоні втрат. Оберіть спосіб, щоб побачити відновлене зображення.");
    button.classList.add("hidden");
    return;
  }
  const key = api.hypothesisUrl(proj, snap, method, "info");
  const info = figures.get(key);
  button.classList.toggle("hidden", !info?.filled_percent);
  if (!info) {
    note.textContent = method === "ai" ? tr("ШІ домальовує, зазвичай до 10 секунд…") : tr("Обчислення…");
    api
      .getHypothesis(proj, snap, method)
      .then((res) => {
        figures.set(key, res);
        renderHypothesis();
      })
      .catch((err) => {
        note.textContent = err.message;
      });
    return;
  }
  note.textContent = describe(info);
}

function describe({ method, filled_percent, similarity, sources }) {
  const painted = sources.find((s) => s.kind === "ai")?.share_percent;
  if (painted) {
    const ai = decimal(painted.toFixed(0));
    return painted >= 100
      ? tr("Симетрії немає, тому всі втрати домалював ШІ (рожевий контур). Він продовжує кольори й лінії навколо, але не знає, що там було.")
      : tr`За симетрією ${decimal((100 - painted).toFixed(0))}% втрат, ШІ домалював ${ai}% (рожевий контур). Він не знає, що там було: це припущення, а не факт.`;
  }
  if (method === "archive") return tr("Втрачене перенесено з архівного фото, тон підігнано до вцілілого. Це припущення, а не факт.");
  if (!filled_percent) return tr("Симетричної або повторюваної вцілілої частини не знайдено, тому зона лишається порожньою.");
  const share = decimal(filled_percent.toFixed(0));
  return tr`Відновлено ${share}% втрат за вцілілою частиною, схожість оточення ${decimal(similarity.toFixed(2))} із 1. Це припущення, а не факт.`;
}
