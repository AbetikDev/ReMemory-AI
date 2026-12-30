/**
 * ReMemory AI — Typed REST API Client (`/api/v1`)
 */

import { getLang, tr, trServer } from "./i18n.js";

const BASE = "/api/v1";

export class ApiError extends Error {
  constructor(status, message, payload = null) {
    super(message);
    this.status = status;
    this.payload = payload;
  }
}

let pendingWrites = 0;

function reportSave(status) {
  window.dispatchEvent(new CustomEvent("rememory:save", { detail: status }));
}

/** Every write reports its progress, so the header shows whether work has really been stored. */
async function requestJson(path, options = {}) {
  if (!options.method) return send(path, options);
  pendingWrites++;
  reportSave("saving");
  try {
    const data = await send(path, options);
    if (--pendingWrites === 0) reportSave("saved");
    return data;
  } catch (err) {
    pendingWrites--;
    // A question to the operator is not a failed save
    reportSave(err.payload?.code === "overlap_note_required" ? "saved" : "error");
    throw err;
  }
}

async function send(path, options) {
  const res = await fetch(`${BASE}${path}`, options);
  if (res.status === 204) return null;
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text || `HTTP ${res.status}` };
  }
  if (!res.ok) {
    throw new ApiError(res.status, trServer(data?.detail) || tr`Помилка ${res.status}`, data);
  }
  return data;
}

export const api = {
  health: () => requestJson("/health"),
  listProjects: () => requestJson("/projects"),
  createProject: (title, domain, source_note) =>
    requestJson("/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, domain, source_note }),
    }),
  getProject: (id) => requestJson(`/projects/${encodeURIComponent(id)}`),
  deleteProject: (id) =>
    requestJson(`/projects/${encodeURIComponent(id)}`, { method: "DELETE" }),

  uploadAssets: (projectId, role, files, extra = {}) => {
    const fd = new FormData();
    fd.append("role", role);
    if (extra.type) fd.append("type", extra.type);
    if (extra.plane_id) fd.append("plane_id", extra.plane_id);
    if (extra.split_multi) fd.append("split_multi", "true");
    for (const file of files) {
      fd.append("files", file);
    }
    return requestJson(`/projects/${encodeURIComponent(projectId)}/assets`, {
      method: "POST",
      body: fd,
    });
  },

  createPlane: (projectId, label, polygon_xy, revision) =>
    requestJson(`/projects/${encodeURIComponent(projectId)}/planes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label, polygon_xy, revision }),
    }),

  assignFragmentPlane: (fragmentId, plane_id, revision) =>
    requestJson(`/fragments/${encodeURIComponent(fragmentId)}/plane`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ plane_id, revision }),
    }),

  updateFragmentMask: (fragmentId, { revision, reason = "", blob }) => {
    const fd = new FormData();
    fd.append("revision", String(revision));
    fd.append("reason", reason);
    fd.append("file", blob, "mask.png");
    return requestJson(`/fragments/${encodeURIComponent(fragmentId)}/mask`, {
      method: "PUT",
      body: fd,
    });
  },

  startJob: (fragmentId, method, revision) =>
    requestJson(`/fragments/${encodeURIComponent(fragmentId)}/jobs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ method, revision }),
    }),

  getJob: (jobId) => requestJson(`/jobs/${encodeURIComponent(jobId)}`),

  getEvidence: (matchId) =>
    requestJson(`/matches/${encodeURIComponent(matchId)}/evidence`),

  submitDecision: (fragmentId, payload) =>
    requestJson(`/fragments/${encodeURIComponent(fragmentId)}/decisions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  reviewQuarantine: (fragmentId, revision, reason, source_note = "") =>
    requestJson(`/fragments/${encodeURIComponent(fragmentId)}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ revision, reason, source_note }),
    }),

  createSnapshot: (projectId, { label, captured_at, source_note, revision, file }) => {
    const fd = new FormData();
    fd.append("label", label);
    fd.append("captured_at", captured_at);
    fd.append("source_note", source_note || "");
    fd.append("revision", String(revision));
    fd.append("file", file);
    return requestJson(`/projects/${encodeURIComponent(projectId)}/snapshots`, {
      method: "POST",
      body: fd,
    });
  },

  updateLossMask: (projectId, snapshotId, { reason, revision, blob }) => {
    const fd = new FormData();
    fd.append("reason", reason);
    fd.append("revision", String(revision));
    fd.append("file", blob, "mask.png");
    return requestJson(
      `/projects/${encodeURIComponent(projectId)}/snapshots/${encodeURIComponent(snapshotId)}/loss-mask`,
      { method: "PUT", body: fd }
    );
  },

  setWorkArea: (projectId, polygon_xy, revision) =>
    requestJson(`/projects/${encodeURIComponent(projectId)}/work-area`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ polygon_xy, revision }),
    }),
  removeWorkArea: (projectId, revision) =>
    requestJson(`/projects/${encodeURIComponent(projectId)}/work-area?revision=${revision}`, { method: "DELETE" }),

  setScale: (projectId, payload) =>
    requestJson(`/projects/${encodeURIComponent(projectId)}/scale`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  removeScale: (projectId, revision) =>
    requestJson(`/projects/${encodeURIComponent(projectId)}/scale?revision=${revision}`, { method: "DELETE" }),

  updateLayers: (projectId, payload) =>
    requestJson(`/projects/${encodeURIComponent(projectId)}/layers`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  getNeighbours: (projectId) => requestJson(`/projects/${encodeURIComponent(projectId)}/neighbours`),
  decideNeighbours: (projectId, payload) =>
    requestJson(`/projects/${encodeURIComponent(projectId)}/neighbours`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  /** `snap` and `area` only make the address change with the data, so the browser may cache it. */
  hypothesisUrl: ({ id, work_area }, snap, method, view) =>
    `${BASE}/projects/${encodeURIComponent(id)}/snapshots/${encodeURIComponent(snap.id)}/hypothesis?method=${method}&view=${view}&v=${snap.loss_mask_asset_id}-${work_area?.id || ""}`,
  getHypothesis: (proj, snap, method) =>
    requestJson(api.hypothesisUrl(proj, snap, method, "info").slice(BASE.length)),

  /** Download an export; a refusal is thrown instead of replacing the page with its JSON. */
  downloadExport: async (projectId, format, revision) => {
    const res = await fetch(api.exportUrl(projectId, format, revision) + (format === "pdf" ? `&lang=${getLang()}` : ""));
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new ApiError(res.status, trServer(data?.detail) || tr`Помилка ${res.status}`, data);
    }
    const link = document.createElement("a");
    link.href = URL.createObjectURL(await res.blob());
    link.download = /filename="([^"]+)"/.exec(res.headers.get("Content-Disposition"))?.[1] || `export.${format}`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  },

  exportUrl: (projectId, format, revision) =>
    `${BASE}/projects/${encodeURIComponent(projectId)}/export?format=${format}&revision=${revision}`,
};
