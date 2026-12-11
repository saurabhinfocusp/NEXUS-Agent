"use strict";

/* ---------------------------------------------------------------------
 * Small persisted bits of client state: which runs this browser has
 * submitted (the API has no "list runs" endpoint, so this is the only
 * way to come back to a past run without knowing its UUID by heart),
 * each with its last-known status so a reload can show something
 * immediately instead of a blank list, and the reviewer's display name
 * (so they don't retype it per claim).
 * ------------------------------------------------------------------- */
const RECENT_RUNS_KEY = "nexus.recentRuns";
const REVIEWER_NAME_KEY = "nexus.reviewerName";
const MAX_RECENT_RUNS = 30;
const ACTIVE_STATUSES = ["pending", "running"];
const API_TOKEN_KEY = "nexus.apiToken";

/* Every API call goes through here so the bearer token (AUTH_MODE=token)
 * is attached in one place. A 401 prompts for a token once and retries. */
async function apiFetch(url, options = {}, { retried = false } = {}) {
  const token = localStorage.getItem(API_TOKEN_KEY);
  const headers = new Headers(options.headers || {});
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const response = await fetch(url, { ...options, headers });
  if (response.status === 401 && !retried) {
    const entered = window.prompt("This server requires an API token (ask an admin for one):");
    if (entered && entered.trim()) {
      localStorage.setItem(API_TOKEN_KEY, entered.trim());
      return apiFetch(url, options, { retried: true });
    }
  }
  return response;
}

function getRecentRuns() {
  try {
    return JSON.parse(localStorage.getItem(RECENT_RUNS_KEY)) || [];
  } catch (err) {
    return [];
  }
}

// `status` is the exact badge class to show: the raw "pending"/"running"/
// "failed" while in flight, or the verdict ("pass"/"veto"/"escalate")
// once done -- storing it pre-resolved this way means the cached copy
// renders with `updateRunEntryStatus` exactly like a fresh poll response.
function upsertRunRecord(runId, sampleId, status, inputs) {
  const all = getRecentRuns();
  const previous = all.find((r) => r.run_id === runId);
  const runs = all.filter((r) => r.run_id !== runId);
  runs.unshift({ run_id: runId, sample_id: sampleId, status, inputs: inputs ?? previous?.inputs });
  localStorage.setItem(RECENT_RUNS_KEY, JSON.stringify(runs.slice(0, MAX_RECENT_RUNS)));
}

function getReviewerName() {
  return localStorage.getItem(REVIEWER_NAME_KEY) || "";
}

function setReviewerName(name) {
  if (name) localStorage.setItem(REVIEWER_NAME_KEY, name);
}

/* ---------------------------------------------------------------------
 * Tabs -- WAI-ARIA tabs pattern: one tab has tabindex=0 (roving tabindex),
 * Left/Right/Home/End move focus between tabs and activate the target,
 * matching how a screen-reader or keyboard-only user expects a tablist
 * to behave (not just a row of buttons).
 * ------------------------------------------------------------------- */
function initTabs() {
  const buttons = Array.from(document.querySelectorAll(".tab-btn"));

  const activate = (btn) => {
    buttons.forEach((b) => {
      const selected = b === btn;
      b.setAttribute("aria-selected", String(selected));
      b.tabIndex = selected ? 0 : -1;
    });
    document.querySelectorAll(".view").forEach((v) => (v.hidden = true));
    document.getElementById(btn.dataset.view).hidden = false;
    if (btn.dataset.view === "queue-view") {
      loadEscalations();
      loadCorrections();
    }
  };

  buttons.forEach((btn, i) => {
    btn.addEventListener("click", () => activate(btn));
    btn.addEventListener("keydown", (event) => {
      const moves = { ArrowRight: 1, ArrowLeft: -1, Home: -Infinity, End: Infinity };
      if (!(event.key in moves)) return;
      event.preventDefault();
      const delta = moves[event.key];
      const nextIndex = Number.isFinite(delta)
        ? (i + delta + buttons.length) % buttons.length
        : delta > 0 ? buttons.length - 1 : 0;
      buttons[nextIndex].focus();
      activate(buttons[nextIndex]);
    });
  });
}

/* ---------------------------------------------------------------------
 * Upload pickers -- the chosen files live in `selectedFiles` (not in the
 * <input>, whose FileList can't be edited), so each file can be removed
 * on its own and a drop and a click-to-choose behave the same. Every
 * change re-runs `validateSelection`, which catches what the server would
 * reject (wrong extension, an incomplete mtx bundle, image + reference)
 * before anything is uploaded.
 * ------------------------------------------------------------------- */
const selectedFiles = { expression: [], image: [], reference: [] };

/* Each tracked run gets its own DOM card and its own polling interval
 * (keyed in `pollHandles`), so submitting a new job never disturbs
 * whatever else is running or already done. The form is never hidden:
 * nothing stops another submit. */
const pollHandles = new Map();

const PICKERS = {
  expression: {
    multiple: true,
    extensions: [".h5ad", ".loom", ".h5", ".zip", ".tar", ".tar.gz", ".tgz", ".mtx", ".tsv", ".csv", ".parquet"],
  },
  image: { multiple: false, extensions: [".png", ".jpg", ".jpeg", ".tif", ".tiff"] },
  reference: { multiple: false, extensions: [".h5ad", ".loom"] },
};
const LARGE_FILE_BYTES = 2 * 1024 ** 3;

// "x.h5ad.gz" -> ".h5ad": a plain .gz wraps another format (the server
// gunzips it first); .tar.gz is an archive in its own right.
function effectiveExtension(name) {
  let lower = name.toLowerCase();
  if (lower.endsWith(".tar.gz")) return ".tar.gz";
  if (lower.endsWith(".gz")) lower = lower.slice(0, -3);
  const dot = lower.lastIndexOf(".");
  return dot >= 0 ? lower.slice(dot) : "";
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes / 1024;
  let i = 0;
  while (value >= 1024 && i < units.length - 1) { value /= 1024; i += 1; }
  return `${value.toFixed(value < 10 ? 1 : 0)} ${units[i]}`;
}

// Problems with one picker's files, as messages; empty when fine.
function fileProblems(kind, files) {
  const problems = [];
  const { extensions } = PICKERS[kind];
  for (const f of files) {
    const ext = effectiveExtension(f.name);
    if (ext === ".rds") {
      problems.push(`${f.name}: R .rds files can't be read; convert to .h5ad first (SeuratDisk or sceasy).`);
    } else if (ext === ".cloupe") {
      problems.push(`${f.name}: Loupe .cloupe files can't be read; upload the feature-barcode .h5 or mtx bundle it was made from.`);
    } else if (!extensions.includes(ext)) {
      problems.push(`${f.name}: not a supported ${kind} format (${extensions.join(", ")}).`);
    }
  }
  if (kind === "expression" && problems.length === 0) {
    const names = files.map((f) => f.name.toLowerCase());
    const has = (re) => names.some((n) => re.test(n));
    const looseParts = names.some((n) => /\.(mtx|tsv)(\.gz)?$/.test(n));
    // An imaging platform's native export: counts plus a table of cell
    // positions, selected together (data/native_formats.py on the server).
    const NATIVE = [
      { name: "CosMx", detect: /_(exprmat|metadata|fov_positions)_file\.csv(\.gz)?$/,
        parts: [[/_exprmat_file\.csv(\.gz)?$/, "*_exprMat_file.csv"], [/_metadata_file\.csv(\.gz)?$/, "*_metadata_file.csv"]] },
      { name: "Xenium", detect: /(cell_feature_matrix\.h5|cells\.csv(\.gz)?|cells\.parquet)$/,
        parts: [[/cell_feature_matrix\.h5$/, "cell_feature_matrix.h5"], [/cells\.(csv(\.gz)?|parquet)$/, "cells.csv.gz"]] },
      { name: "MERSCOPE", detect: /(cell_by_gene|cell_metadata)[^/]*\.csv(\.gz)?$/,
        parts: [[/cell_by_gene[^/]*\.csv(\.gz)?$/, "cell_by_gene.csv"], [/cell_metadata[^/]*\.csv(\.gz)?$/, "cell_metadata.csv"]] },
    ];
    const native = NATIVE.find((kind) => names.some((n) => kind.detect.test(n)));
    if (native) {
      const missing = native.parts.filter(([re]) => !has(re)).map(([, label]) => label);
      const strays = files.filter((f) => !native.detect.test(f.name.toLowerCase()));
      if (missing.length) {
        problems.push(`A ${native.name} export needs its files selected together (missing ${missing.join(", ")}).`);
      }
      if (strays.length) {
        problems.push(`A ${native.name} export is read from ${native.parts.map(([, l]) => l).join(" + ")}; remove ${strays.map((f) => f.name).join(", ")}.`);
      }
    } else if (names.some((n) => /\.(csv(\.gz)?|parquet)$/.test(n))) {
      problems.push("A CSV or Parquet file is read only as part of a CosMx, Xenium or MERSCOPE export.");
    } else if (files.length > 1 || looseParts) {
      const missing = [];
      if (!has(/matrix\.mtx(\.gz)?$/)) missing.push("matrix.mtx");
      if (!has(/barcodes\.tsv(\.gz)?$/)) missing.push("barcodes.tsv");
      if (!has(/(features|genes)\.tsv(\.gz)?$/)) missing.push("features.tsv");
      if (missing.length) {
        problems.push(
          files.length > 1
            ? `Several files are read as one 10x mtx bundle, which is missing ${missing.join(", ")}.`
            : `A 10x mtx bundle needs matrix.mtx, barcodes.tsv and features.tsv selected together (missing ${missing.join(", ")}).`
        );
      }
    }
  }
  return problems;
}

function renderFileList(kind) {
  const list = document.getElementById(`${kind}-files`);
  const drop = document.getElementById(`${kind}-drop`);
  const files = selectedFiles[kind];
  list.innerHTML = "";
  files.forEach((file, index) => {
    const item = document.createElement("li");
    item.innerHTML = `
      <span class="file-name" title="${escapeHtml(file.name)}">${escapeHtml(file.name)}</span>
      <span class="file-size">${formatBytes(file.size)}</span>
      <button type="button" class="file-remove" aria-label="Remove ${escapeHtml(file.name)}">×</button>`;
    item.querySelector(".file-remove").addEventListener("click", () => {
      selectedFiles[kind].splice(index, 1);
      document.getElementById(kind).value = "";
      onSelectionChanged(kind);
    });
    list.appendChild(item);
  });
  const problems = fileProblems(kind, files);
  const large = files.filter((f) => f.size > LARGE_FILE_BYTES);
  for (const message of problems) {
    const note = document.createElement("li");
    note.className = "file-note err";
    note.textContent = message;
    list.appendChild(note);
  }
  if (large.length) {
    const note = document.createElement("li");
    note.className = "file-note warn";
    note.textContent = `Large upload (${formatBytes(large.reduce((t, f) => t + f.size, 0))}): it is sent and parsed in one request, so allow time.`;
    list.appendChild(note);
  }
  drop.classList.toggle("has-file", files.length > 0 && problems.length === 0);
  drop.classList.toggle("invalid", problems.length > 0);
}

function setFiles(kind, fileList) {
  const files = Array.from(fileList);
  if (files.length === 0) return;
  selectedFiles[kind] = PICKERS[kind].multiple ? files : [files[0]];
  onSelectionChanged(kind);
}

let sampleIdEdited = false;

function onSelectionChanged(kind) {
  renderFileList(kind);
  if (kind === "expression" && !sampleIdEdited && selectedFiles.expression.length) {
    const first = selectedFiles.expression[0].name;
    // A loose mtx bundle's file names say nothing about the sample; a
    // CosMx export's share a sample prefix.
    const cosmx = selectedFiles.expression
      .map((f) => f.name.match(/^(.+?)_(?:(?:exprMat|metadata|fov_positions)_file\.csv|cell_feature_matrix\.h5|cells\.csv|cells\.parquet)(\.gz)?$/i))
      .find(Boolean);
    if (cosmx) {
      document.getElementById("sample_id").value = cosmx[1];
    } else if (selectedFiles.expression.length === 1) {
      document.getElementById("sample_id").value = first
        .replace(/\.gz$/i, "").replace(/\.(h5ad|loom|h5|zip|tar|tgz)$/i, "").replace(/\.tar$/i, "")
        .replace(/_(filtered|raw)_feature_bc_matrix$/i, "") || "sample-1";
    }
  }
  updateFormState();
}

function initPicker(kind) {
  const drop = document.getElementById(`${kind}-drop`);
  const input = document.getElementById(kind);
  input.addEventListener("change", () => setFiles(kind, input.files));
  ["dragenter", "dragover"].forEach((evt) => drop.addEventListener(evt, (e) => {
    e.preventDefault();
    drop.classList.add("drag-over");
  }));
  ["dragleave", "drop"].forEach((evt) => drop.addEventListener(evt, (e) => {
    e.preventDefault();
    drop.classList.remove("drag-over");
  }));
  drop.addEventListener("drop", (e) => setFiles(kind, e.dataTransfer.files));
}

// Every reason the form can't be submitted yet, as messages.
function formProblems() {
  const problems = [];
  if (!document.getElementById("sample_id").value.trim()) problems.push("Give the sample an ID.");
  if (selectedFiles.expression.length === 0) problems.push("Choose the expression data.");
  for (const kind of Object.keys(PICKERS)) {
    if (fileProblems(kind, selectedFiles[kind]).length) problems.push(`Fix the ${kind} file(s) listed above.`);
  }
  if (selectedFiles.image.length && selectedFiles.reference.length) {
    problems.push("A reference is used only without an image: remove one of them.");
  }
  return problems;
}

// The one-line description of what this submission will run.
function runSummary() {
  const parts = [selectedFiles.image.length ? "image + expression" : "expression only"];
  if (selectedFiles.reference.length) parts.push("cell typing against the reference");
  else parts.push("marker-based cell typing");
  if (document.getElementById("run_spatial_analysis").checked) parts.push("niches");
  if (document.getElementById("run_enrichment_analysis").checked) parts.push("enrichment");
  return parts.join(" · ");
}

// After a refused submit the problem list stays up, but is recomputed on
// every change so a fixed problem disappears; before one, only the
// image + reference conflict is shown as it happens.
let submitAttempted = false;

function showProblems(problems) {
  const formError = document.getElementById("form-error");
  formError.innerHTML = problems.length
    ? `<ul>${problems.map((p) => `<li>${escapeHtml(p)}</li>`).join("")}</ul>` : "";
  formError.hidden = problems.length === 0;
}

function updateFormState() {
  const conflict = selectedFiles.image.length > 0 && selectedFiles.reference.length > 0;
  document.getElementById("reference-drop").closest(".upload-group").classList.toggle("disabled", conflict);
  document.getElementById("submit-summary").textContent = runSummary();
  if (submitAttempted) {
    showProblems(formProblems());
  } else {
    showProblems(conflict ? ["A reference is used only without an image: remove the image to type cells against the reference, or remove the reference."] : []);
  }
}

/* POST with upload progress -- fetch() can't report it. Same token
 * handling as `apiFetch`, including one retry after a 401 prompt. */
let activeUpload = null;

function uploadWithProgress(url, formData, onProgress, { retried = false } = {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    activeUpload = xhr;
    xhr.open("POST", url);
    const token = localStorage.getItem(API_TOKEN_KEY);
    if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    xhr.upload.addEventListener("progress", (e) => onProgress(e.lengthComputable ? e.loaded / e.total : null));
    xhr.upload.addEventListener("load", () => onProgress(1));
    xhr.addEventListener("load", () => {
      activeUpload = null;
      if (xhr.status === 401 && !retried) {
        const entered = window.prompt("This server requires an API token (ask an admin for one):");
        if (entered && entered.trim()) {
          localStorage.setItem(API_TOKEN_KEY, entered.trim());
          resolve(uploadWithProgress(url, formData, onProgress, { retried: true }));
          return;
        }
      }
      resolve({ status: xhr.status, ok: xhr.status >= 200 && xhr.status < 300, text: xhr.responseText });
    });
    xhr.addEventListener("error", () => { activeUpload = null; reject(new Error("network error")); });
    xhr.addEventListener("abort", () => { activeUpload = null; reject(new Error("cancelled")); });
    xhr.send(formData);
  });
}

/* ---------------------------------------------------------------------
 * Chunked uploads (server: webapp/chunked.py). Each file is hashed in
 * CHUNK_BYTES pieces; the server answers with the chunks it still needs
 * -- none when it already holds the same bytes (a reused reference, a
 * resubmitted sample), only the rest after an interrupted upload (also
 * after a reload: the upload's id is its content). Those are sent
 * PARALLEL_CHUNKS at a time as raw bodies, each checked against its hash
 * by the server and retried on failure. WebCrypto only exists in a secure
 * context (https, or http on localhost); elsewhere the form falls back to
 * one multipart request.
 * ------------------------------------------------------------------- */
const CHUNK_BYTES = 16 * 1024 * 1024;
const PARALLEL_CHUNKS = 4;
const CHUNK_RETRIES = 4;

const chunkedUploadsAvailable = () => Boolean(window.crypto && window.crypto.subtle);

class UploadCancelled extends Error {
  constructor() { super("cancelled"); }
}

// Everything in flight for the current submission, so Cancel stops it all.
const uploadControl = { cancelled: false, requests: new Set() };

function cancelUploads() {
  uploadControl.cancelled = true;
  for (const xhr of uploadControl.requests) xhr.abort();
  activeUpload?.abort();
}

function throwIfCancelled() {
  if (uploadControl.cancelled) throw new UploadCancelled();
}

async function sha256Hex(buffer) {
  const digest = await crypto.subtle.digest("SHA-256", buffer);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

async function hashFile(file, onBytes) {
  const hashes = [];
  for (let offset = 0; offset < file.size; offset += CHUNK_BYTES) {
    throwIfCancelled();
    const buffer = await file.slice(offset, offset + CHUNK_BYTES).arrayBuffer();
    hashes.push(await sha256Hex(buffer));
    onBytes(buffer.byteLength);
  }
  return hashes;
}

function putChunk(url, blob, onBytes) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    uploadControl.requests.add(xhr);
    let sent = 0;
    xhr.open("PUT", url);
    const token = localStorage.getItem(API_TOKEN_KEY);
    if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.upload.addEventListener("progress", (e) => { onBytes(e.loaded - sent); sent = e.loaded; });
    const done = (fn) => { uploadControl.requests.delete(xhr); fn(); };
    xhr.addEventListener("load", () => done(() => {
      if (xhr.status >= 200 && xhr.status < 300) {
        onBytes(blob.size - sent);
        resolve();
      } else {
        onBytes(-sent); // this attempt's bytes don't count
        const error = new Error(`${xhr.status}: ${errorDetail(xhr.responseText)}`);
        error.retryable = xhr.status >= 500 || xhr.status === 400; // 400: corrupted in transit
        reject(error);
      }
    }));
    xhr.addEventListener("error", () => done(() => {
      onBytes(-sent);
      const error = new Error("network error");
      error.retryable = true;
      reject(error);
    }));
    xhr.addEventListener("abort", () => done(() => { onBytes(-sent); reject(new UploadCancelled()); }));
    xhr.send(blob);
  });
}

async function putChunkWithRetries(url, blob, onBytes) {
  for (let attempt = 0; ; attempt += 1) {
    throwIfCancelled();
    try {
      return await putChunk(url, blob, onBytes);
    } catch (err) {
      if (err instanceof UploadCancelled || !err.retryable || attempt >= CHUNK_RETRIES) throw err;
      await new Promise((r) => setTimeout(r, 1000 * 2 ** attempt));
    }
  }
}

async function postJson(url, body) {
  const response = await apiFetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) throw new Error(`${response.status}: ${errorDetail(await response.text())}`);
  return response.json();
}

/* Upload every selected file in chunks. `report` is called with
 * {phase, done, total, skipped} as bytes are hashed and sent. Returns
 * {role: [{upload_id, filename}]} for POST /api/runs's `uploads`. */
async function uploadSelectedFiles(report) {
  const entries = Object.entries(selectedFiles).flatMap(([role, files]) => files.map((file) => ({ role, file })));
  const total = entries.reduce((t, e) => t + e.file.size, 0);

  let hashed = 0;
  for (const entry of entries) {
    entry.hashes = await hashFile(entry.file, (n) => { hashed += n; report({ phase: "hash", done: hashed, total }); });
  }

  let sent = 0;
  const skipped = [];
  const uploads = {};
  for (const entry of entries) {
    throwIfCancelled();
    const started = await postJson("/api/uploads", {
      filename: entry.file.name, size: entry.file.size, chunk_size: CHUNK_BYTES, chunk_hashes: entry.hashes,
    });
    const id = started.upload_id;
    const alreadyThere = entry.file.size - started.missing.reduce(
      (t, i) => t + Math.min(CHUNK_BYTES, entry.file.size - i * CHUNK_BYTES), 0);
    sent += alreadyThere;
    if (started.status === "complete") skipped.push(entry.file.name);
    report({ phase: "send", done: sent, total, skipped });

    const queue = started.missing.slice();
    const worker = async () => {
      while (queue.length) {
        const index = queue.shift();
        const blob = entry.file.slice(index * CHUNK_BYTES, (index + 1) * CHUNK_BYTES);
        await putChunkWithRetries(`/api/uploads/${id}/chunks/${index}`, blob, (n) => {
          sent += n;
          report({ phase: "send", done: sent, total, skipped });
        });
      }
    };
    await Promise.all(Array.from({ length: Math.min(PARALLEL_CHUNKS, queue.length) }, worker));
    if (started.status !== "complete") await postJson(`/api/uploads/${id}/complete`);
    (uploads[entry.role] ||= []).push({ upload_id: id, filename: entry.file.name });
  }
  return { uploads, total, skipped };
}

function formatDuration(seconds) {
  if (!Number.isFinite(seconds)) return "";
  if (seconds < 60) return `${Math.max(1, Math.round(seconds))} s`;
  return `${Math.floor(seconds / 60)} min ${Math.round(seconds % 60)} s`;
}

// FastAPI errors are {"detail": "..."} or, for validation, a list.
function errorDetail(text) {
  try {
    const body = JSON.parse(text);
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) return body.detail.map((d) => d.msg).join("; ");
  } catch (err) { /* not JSON */ }
  return text || "no response body";
}

function setProgress(fraction, text) {
  const wrap = document.getElementById("upload-progress");
  const bar = wrap.querySelector(".progress-bar");
  wrap.hidden = fraction === undefined;
  bar.classList.toggle("indeterminate", fraction === null);
  document.getElementById("upload-progress-fill").style.width = fraction ? `${Math.round(fraction * 100)}%` : "";
  document.getElementById("upload-progress-text").textContent = text || "";
}

function initUploadForm() {
  const form = document.getElementById("upload-form");
  const errorBanner = document.getElementById("submit-error");
  const submitBtn = document.getElementById("submit-btn");
  const cancelBtn = document.getElementById("cancel-upload-btn");

  Object.keys(PICKERS).forEach(initPicker);
  document.getElementById("sample_id").addEventListener("input", () => {
    sampleIdEdited = true;
    updateFormState();
  });
  ["run_spatial_analysis", "run_enrichment_analysis"].forEach((id) =>
    document.getElementById(id).addEventListener("change", updateFormState));
  cancelBtn.addEventListener("click", cancelUploads);
  updateFormState();

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    errorBanner.hidden = true;
    const problems = formProblems();
    if (problems.length) {
      submitAttempted = true;
      showProblems(problems);
      return;
    }
    submitAttempted = false;
    showProblems([]);

    const sampleId = document.getElementById("sample_id").value.trim();
    const formData = new FormData();
    formData.append("sample_id", sampleId);
    // Optional: picks candidate cell types and enables the plausibility check.
    const tissue = document.getElementById("tissue").value.trim();
    if (tissue) formData.append("tissue", tissue);
    if (selectedFiles.reference.length) {
      const labelKey = document.getElementById("reference_label_key").value.trim();
      if (labelKey) formData.append("reference_label_key", labelKey);
    }
    const resolution = document.getElementById("resolution").value;
    if (resolution) formData.append("resolution", resolution);
    formData.append("run_spatial_analysis", document.getElementById("run_spatial_analysis").checked);
    formData.append("run_enrichment_analysis", document.getElementById("run_enrichment_analysis").checked);
    const question = document.getElementById("question").value.trim();
    if (question) formData.append("question", question);

    const totalBytes = Object.values(selectedFiles).flat().reduce((t, f) => t + f.size, 0);
    submitBtn.disabled = true;
    submitBtn.textContent = "Uploading…";
    cancelBtn.hidden = false;
    uploadControl.cancelled = false;
    const checking = () => {
      cancelBtn.hidden = true;
      submitBtn.textContent = "Checking…";
      setProgress(null, "Uploaded. The server is reading and checking the files…");
    };

    try {
      let response;
      if (chunkedUploadsAvailable()) {
        setProgress(0, `Preparing ${formatBytes(totalBytes)}…`);
        const sendStart = { time: null, bytes: 0 };
        const { uploads, skipped } = await uploadSelectedFiles(({ phase, done, total, skipped: already }) => {
          if (phase === "hash") {
            setProgress(done / total, `Preparing (checksums)… ${Math.round((done / total) * 100)}%`);
            return;
          }
          if (sendStart.time === null) Object.assign(sendStart, { time: performance.now(), bytes: done });
          const seconds = (performance.now() - sendStart.time) / 1000;
          const rate = seconds > 0.5 ? (done - sendStart.bytes) / seconds : 0;
          const parts = [`Uploading… ${Math.round((done / total) * 100)}% of ${formatBytes(total)}`];
          if (rate > 0) parts.push(`${formatBytes(rate)}/s`, `about ${formatDuration((total - done) / rate)} left`);
          if (already.length) parts.push(`already on the server: ${already.join(", ")}`);
          setProgress(done / total, parts.join(" · "));
        });
        formData.append("uploads", JSON.stringify(uploads));
        checking();
        if (skipped.length) setProgress(null, `Skipped ${skipped.join(", ")} (already on the server). Checking the files…`);
        const raw = await apiFetch("/api/runs", { method: "POST", body: formData });
        response = { ok: raw.ok, status: raw.status, text: await raw.text() };
      } else {
        for (const file of selectedFiles.expression) formData.append("expression", file);
        if (selectedFiles.image.length) formData.append("image", selectedFiles.image[0]);
        if (selectedFiles.reference.length) formData.append("reference", selectedFiles.reference[0]);
        setProgress(0, `Uploading ${formatBytes(totalBytes)}…`);
        response = await uploadWithProgress("/api/runs", formData, (fraction) => {
          if (fraction === 1) {
            checking();
          } else {
            setProgress(fraction, fraction === null
              ? `Uploading ${formatBytes(totalBytes)}…`
              : `Uploading… ${Math.round(fraction * 100)}% of ${formatBytes(totalBytes)}`);
          }
        });
      }
      if (!response.ok) throw new Error(`${response.status}: ${errorDetail(response.text)}`);
      const { run_id, inputs } = JSON.parse(response.text);
      upsertRunRecord(run_id, sampleId, "pending", inputs);
      trackRun(run_id, sampleId, { prepend: true, autoExpand: true });

      // Clear the files so a second submit right away doesn't resend the
      // same data for a different sample; options are kept.
      for (const kind of Object.keys(PICKERS)) {
        selectedFiles[kind] = [];
        document.getElementById(kind).value = "";
        renderFileList(kind);
      }
      sampleIdEdited = false;
      updateFormState();
    } catch (err) {
      errorBanner.textContent = err.message === "cancelled"
        ? "Upload cancelled. Submitting the same files again resumes where it stopped."
        : `Submission failed — ${err.message}` +
          (chunkedUploadsAvailable() ? " Submitting again resumes the upload; chunks already sent are kept." : "");
      errorBanner.hidden = false;
    } finally {
      setProgress(undefined);
      cancelBtn.hidden = true;
      submitBtn.disabled = false;
      submitBtn.textContent = "Run pipeline";
    }
  });

  document.getElementById("load-run-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const input = document.getElementById("load-run-id");
    const runId = input.value.trim();
    if (runId) trackRun(runId, null, { prepend: true, autoExpand: true });
    input.value = "";
  });

  document.getElementById("refresh-runs-btn").addEventListener("click", () => {
    for (const run of getRecentRuns()) pollRunOnce(run.run_id);
  });
}

/* Render every run this browser knows about from its cached last-known
 * status (instant, no network) on page load. Still-active runs start
 * polling immediately, which corrects any stale cached status right
 * away; finished ones stay as-is until refreshed or expanded, so a
 * reload with a long history doesn't fire a burst of needless requests. */
function hydrateRunsList() {
  for (const run of getRecentRuns()) {
    const entry = ensureRunEntry(run.run_id, run.sample_id, { prepend: false });
    const status = run.status || "pending";
    updateRunEntryStatus(entry, status, statusMessage(status), ACTIVE_STATUSES.includes(status));
    if (ACTIVE_STATUSES.includes(status)) startPolling(run.run_id);
  }
}

function statusMessage(status) {
  if (ACTIVE_STATUSES.includes(status)) {
    return `Status: ${status}… (real CPU inference can take several minutes)`;
  }
  if (status === "failed") return "Run failed — expand for details.";
  if (status === "halted") return "Halted by the kill switch — expand for details.";
  if (status === "qc_fail") return "Rejected by QC — sample sent to human review; no analysis was run.";
  return `Done — verdict: ${status}`;
}

function trackRun(runId, sampleIdHint, { prepend = true, autoExpand = false } = {}) {
  const entry = ensureRunEntry(runId, sampleIdHint, { prepend });
  if (autoExpand) entry.querySelector(".run-entry-details").classList.add("open");
  startPolling(runId);
}

function startPolling(runId) {
  if (pollHandles.has(runId)) return;
  pollHandles.set(runId, null); // reserve immediately so a second call can't race in
  const tick = async () => {
    const run = await pollRunOnce(runId);
    if (!run || !ACTIVE_STATUSES.includes(run.status)) stopPolling(runId);
  };
  tick();
  pollHandles.set(runId, setInterval(tick, 4000));
}

function stopPolling(runId) {
  const handle = pollHandles.get(runId);
  if (handle) clearInterval(handle);
  pollHandles.delete(runId);
}

async function pollRunOnce(runId) {
  const entry = ensureRunEntry(runId);
  let response;
  try {
    response = await apiFetch(`/api/runs/${runId}`);
  } catch (err) {
    updateRunEntryStatus(entry, "failed", `Network error: ${err.message}`, false);
    return null;
  }
  if (!response.ok) {
    const message = response.status === 404 ? "Run not found" : `Could not fetch run status: ${response.status}`;
    updateRunEntryStatus(entry, "failed", message, false);
    return null;
  }
  const run = await response.json();
  entry.querySelector(".run-entry-sample").textContent = run.sample_id;

  if (ACTIVE_STATUSES.includes(run.status)) {
    upsertRunRecord(run.run_id, run.sample_id, run.status);
    updateRunEntryStatus(entry, run.status, statusMessage(run.status), true);
    return run;
  }

  const stopped = run.status === "failed" || run.status === "halted";
  const badgeClass = stopped ? run.status : run.verdict || "done";
  upsertRunRecord(run.run_id, run.sample_id, badgeClass);
  updateRunEntryStatus(
    entry,
    badgeClass,
    run.status === "failed"
      ? `Run failed: ${run.error}`
      : run.status === "halted"
        ? `Run halted: ${run.error}`
      : run.verdict === "qc_fail"
        ? "Rejected by QC — sample sent to human review; no analysis was run."
        : `Done — verdict: ${run.verdict}`,
    false
  );
  if (!stopped) {
    renderReport(entry, run);
    renderClaims(entry, run);
  }
  return run;
}

function ensureRunEntry(runId, sampleIdHint, { prepend = true } = {}) {
  const existing = document.querySelector(`.run-entry[data-run-id="${CSS.escape(runId)}"]`);
  if (existing) return existing;

  document.getElementById("runs-empty-hint")?.remove();

  const entry = document.createElement("div");
  entry.className = "run-entry";
  entry.dataset.runId = runId;
  entry.innerHTML = `
    <div class="run-entry-head">
      <div class="run-entry-title">
        <strong class="run-entry-sample">${escapeHtml(sampleIdHint || "(loading…)")}</strong>
        <span class="mono">${escapeHtml(runId.slice(0, 8))}</span>
      </div>
      <div class="run-entry-actions">
        <span class="badge" data-role="badge"></span>
        <span class="spinner" data-role="spinner" hidden aria-hidden="true"></span>
        <button type="button" class="ghost small toggle-details">Details</button>
      </div>
    </div>
    <div class="run-entry-details">
      <div class="stepper">
        <div class="step" data-step="pending">Submitted</div>
        <div class="step" data-step="running">Running</div>
        <div class="step" data-step="done">Complete</div>
      </div>
      <p class="run-inputs" data-role="inputs" hidden></p>
      <div class="status-line" aria-live="polite" aria-atomic="true">
        <span data-role="status-text"></span>
      </div>
      <div class="report-wrap" hidden><iframe class="report-frame"></iframe></div>
      <div class="claims-wrap" hidden>
        <h3>Claims — submit a correction</h3>
        <p class="subtitle">Corrections are captured as structured training pairs for the next fine-tune cycle.</p>
        <div class="claims-tools">
          <input type="search" class="claims-filter" placeholder="Filter by cell ID or type…" aria-label="Filter claims">
          <span class="claims-count" aria-live="polite"></span>
        </div>
        <div class="claims-grid"></div>
        <button type="button" class="ghost small claims-more" hidden>Show more</button>
      </div>
    </div>
  `;

  const details = entry.querySelector(".run-entry-details");
  entry.querySelector(".toggle-details").addEventListener("click", async () => {
    details.classList.toggle("open");
    if (details.classList.contains("open") && !entry.dataset.loaded) {
      entry.dataset.loaded = "true";
      await pollRunOnce(runId);
    }
  });

  renderInputs(entry, getRecentRuns().find((r) => r.run_id === runId)?.inputs);

  const list = document.getElementById("runs-list");
  if (prepend) list.prepend(entry); else list.appendChild(entry);
  return entry;
}

// What the server read from the upload (POST /api/runs's `inputs`), kept
// in this browser's run record: the API doesn't return it when polling.
function renderInputs(entry, inputs) {
  const el = entry.querySelector('[data-role="inputs"]');
  if (!inputs) { el.hidden = true; return; }
  const unit = inputs.resolution === "spot" ? "spots" : "cells";
  const parts = [
    `${inputs.n_obs.toLocaleString()} ${unit}${inputs.resolution_detected ? " (detected)" : ""} × ${inputs.n_vars.toLocaleString()} genes`,
    inputs.has_spatial ? "spatial coordinates" : "no spatial coordinates",
  ];
  if (inputs.image_shape) parts.push(`image ${inputs.image_shape.slice(0, 2).join(" × ")} px`);
  const ref = inputs.reference;
  if (ref) {
    parts.push(`reference: ${ref.n_cells.toLocaleString()} cells, ${ref.n_types} types from “${ref.label_key}”, ` +
      `${ref.shared_genes.toLocaleString()} shared genes` +
      (ref.dropped_types.length
        ? ` (${ref.dropped_types.length} ${ref.dropped_types.length === 1 ? "type" : "types"} with under 10 cells left out)`
        : ""));
  }
  el.textContent = parts.join(" · ");
  el.hidden = false;
}

function setStepperFor(entry, status) {
  const order = ["pending", "running", "done"];
  const failed = status === "failed" || status === "halted";
  const activeIndex = failed ? order.length : order.indexOf(ACTIVE_STATUSES.includes(status) ? status : "done");

  entry.querySelectorAll(".step").forEach((el, i) => {
    el.classList.remove("active", "complete", "failed");
    if (failed && i === order.length - 1) {
      el.classList.add("failed");
    } else if (i < activeIndex) {
      el.classList.add("complete");
    } else if (i === activeIndex) {
      el.classList.add("active");
    }
  });
}

function updateRunEntryStatus(entry, badgeClass, text, showSpinner) {
  const badge = entry.querySelector('[data-role="badge"]');
  badge.className = `badge ${badgeClass}`;
  badge.textContent = badgeClass;
  entry.querySelector('[data-role="status-text"]').textContent = text;
  entry.querySelector('[data-role="spinner"]').hidden = !showSpinner;
  setStepperFor(entry, badgeClass);
}

function renderReport(entry, run) {
  const wrap = entry.querySelector(".report-wrap");
  if (!run.report_html) {
    wrap.hidden = true;
    return;
  }
  wrap.hidden = false;
  wrap.querySelector("iframe").srcdoc = run.report_html;
}

function confidenceClass(confidence) {
  if (confidence >= 0.7) return "";
  if (confidence >= 0.4) return "mid";
  return "low";
}

// A run has one claim per cell or spot -- tens of thousands on a real
// sample -- so cards are drawn a page at a time, lowest confidence first
// (the ones a reviewer most needs to see), with a text filter.
const CLAIMS_PAGE = 60;

function renderClaims(entry, run) {
  const wrap = entry.querySelector(".claims-wrap");
  if (!run.claims || run.claims.length === 0) {
    wrap.hidden = true;
    return;
  }
  wrap.hidden = false;
  const grid = entry.querySelector(".claims-grid");
  const filter = entry.querySelector(".claims-filter");
  const more = entry.querySelector(".claims-more");
  const count = entry.querySelector(".claims-count");
  const sorted = run.claims.slice().sort((a, b) => (a.confidence ?? 0) - (b.confidence ?? 0));
  let shown = 0;
  let matching = sorted;

  const draw = (reset) => {
    if (reset) {
      const query = filter.value.trim().toLowerCase();
      matching = query
        ? sorted.filter((c) => `${c.cell_id} ${c.cell_type ?? ""}`.toLowerCase().includes(query))
        : sorted;
      grid.innerHTML = "";
      shown = 0;
    }
    const next = matching.slice(shown, shown + CLAIMS_PAGE);
    for (const claim of next) grid.appendChild(buildClaimCard(run, claim));
    shown += next.length;
    count.textContent = `${shown.toLocaleString()} of ${matching.length.toLocaleString()} claims, lowest confidence first`;
    more.hidden = shown >= matching.length;
    more.textContent = `Show ${Math.min(CLAIMS_PAGE, matching.length - shown)} more`;
  };
  // Re-rendering on each poll would re-bind these; bind once per card.
  if (!entry.dataset.claimsBound) {
    entry.dataset.claimsBound = "true";
    filter.addEventListener("input", () => entry._drawClaims(true));
    more.addEventListener("click", () => entry._drawClaims(false));
  }
  entry._drawClaims = draw;
  draw(true);
}

function buildClaimCard(run, claim) {
  const box = document.createElement("div");
  box.className = "claim-card";

  const pct = Math.round((claim.confidence ?? 0) * 100);
  const provisionalTag = claim.provisional ? '<span class="tag">provisional</span>' : "";

  box.innerHTML = `
    <div class="claim-head">
      <strong>${escapeHtml(claim.cell_id)}</strong>${provisionalTag}
    </div>
    <div class="claim-field"><b>${claim.composition ? "dominant type" : "cell type"}:</b> ${escapeHtml(claim.cell_type ?? "unclassified")}</div>
    ${claim.composition ? `<div class="claim-composition">${escapeHtml(formatComposition(claim.composition))}</div>` : ""}
    <div class="claim-field"><b>spatial domain:</b> ${escapeHtml(claim.spatial_domain ?? "—")}</div>
    <div class="claim-field"><b>confidence:</b> ${pct}%</div>
    <div class="confidence-bar ${confidenceClass(claim.confidence ?? 0)}"><span style="width:${pct}%"></span></div>
    <button type="button" class="correction-toggle">Suggest a correction</button>
    <div class="correction-form">
      <select class="field-select">
        <option value="cell_type">cell_type</option>
        <option value="spatial_domain">spatial_domain</option>
        <option value="interpretation">interpretation</option>
      </select>
      <input type="text" class="reviewer-input" placeholder="your name" value="${escapeHtml(getReviewerName())}">
      <input type="text" class="corrected-input" placeholder="corrected value" required>
      <textarea class="reason-input" placeholder="reason (optional)" rows="2"></textarea>
      <button type="button" class="ghost small submit-correction">Submit correction</button>
      <span class="correction-result" aria-live="polite"></span>
    </div>
  `;

  box.querySelector(".correction-toggle").addEventListener("click", () => {
    box.querySelector(".correction-form").classList.toggle("open");
  });
  box.querySelector(".submit-correction").addEventListener("click", () => submitCorrection(run, claim, box));
  return box;
}

async function submitCorrection(run, claim, box) {
  const resultEl = box.querySelector(".correction-result");
  const reviewer = box.querySelector(".reviewer-input").value.trim() || "anonymous";
  const correctedValue = box.querySelector(".corrected-input").value.trim();
  const field = box.querySelector(".field-select").value;
  const reason = box.querySelector(".reason-input").value.trim();

  if (!correctedValue) {
    resultEl.className = "correction-result err";
    resultEl.textContent = "corrected value is required";
    return;
  }
  setReviewerName(reviewer);

  const originalValue = field === "cell_type" ? claim.cell_type ?? null
    : field === "spatial_domain" ? claim.spatial_domain ?? null
    : null;

  const body = {
    run_id: run.run_id,
    task_id: run.task_id,
    claim_id: claim.cell_id,
    field,
    reviewer,
    original_value: originalValue,
    corrected_value: correctedValue,
    reason: reason || null,
  };

  resultEl.className = "correction-result";
  resultEl.textContent = "saving…";
  try {
    const response = await apiFetch("/review/corrections", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) throw new Error(`${response.status}`);
    resultEl.className = "correction-result ok";
    resultEl.textContent = "saved";
  } catch (err) {
    resultEl.className = "correction-result err";
    resultEl.textContent = `error: ${err.message}`;
  }
}

/* ---------------------------------------------------------------------
 * Reviewer Queue
 * ------------------------------------------------------------------- */
async function loadEscalations() {
  const list = document.getElementById("escalations-list");
  list.innerHTML = '<div class="loading-row">Loading…</div>';
  try {
    const response = await apiFetch("/review/escalations");
    if (!response.ok) throw new Error(`${response.status}`);
    const escalations = await response.json();
    renderEscalations(escalations);
  } catch (err) {
    list.innerHTML = `<div class="loading-row">Could not load escalations: ${escapeHtml(err.message)}</div>`;
  }
}

function renderEscalations(escalations) {
  const list = document.getElementById("escalations-list");
  list.innerHTML = "";
  if (escalations.length === 0) {
    list.innerHTML = '<span class="empty-hint">No pending escalations.</span>';
    return;
  }

  for (const esc of escalations) {
    const row = document.createElement("div");
    row.className = "escalation-row";
    const pct = Math.round((esc.confidence ?? 0) * 100);
    row.innerHTML = `
      <div class="row-head">
        <span><span class="badge escalate">escalate</span> <span class="mono">run ${esc.run_id.slice(0, 8)}</span> · claim ${escapeHtml(esc.claim_id ?? "—")} · confidence ${pct}%</span>
        <button type="button" class="ghost small resolve-btn">Resolve</button>
      </div>
      <div class="payload-preview">${escapeHtml(JSON.stringify(esc.payload, null, 2))}</div>
      <div class="mono">opened ${new Date(esc.created_at).toLocaleString()}</div>
    `;
    row.querySelector(".resolve-btn").addEventListener("click", async (event) => {
      event.target.disabled = true;
      event.target.textContent = "Resolving…";
      try {
        const response = await apiFetch(`/review/escalations/${esc.id}/resolve`, { method: "POST" });
        if (!response.ok) throw new Error(`${response.status}`);
        row.remove();
        if (document.getElementById("escalations-list").children.length === 0) {
          document.getElementById("escalations-list").innerHTML = '<span class="empty-hint">No pending escalations.</span>';
        }
      } catch (err) {
        event.target.disabled = false;
        event.target.textContent = `Error: ${err.message}`;
      }
    });
    list.appendChild(row);
  }
}

async function loadCorrections() {
  const body = document.getElementById("corrections-body");
  body.innerHTML = '<tr><td colspan="7" class="loading-row">Loading…</td></tr>';

  const runFilter = document.getElementById("corrections-run-filter").value.trim();
  const url = runFilter ? `/review/corrections?run_id=${encodeURIComponent(runFilter)}` : "/review/corrections";

  try {
    const response = await apiFetch(url);
    if (!response.ok) throw new Error(`${response.status}`);
    const corrections = await response.json();
    renderCorrections(corrections);
  } catch (err) {
    body.innerHTML = `<tr><td colspan="7" class="loading-row">Could not load corrections: ${escapeHtml(err.message)}</td></tr>`;
  }
}

function renderCorrections(corrections) {
  const body = document.getElementById("corrections-body");
  body.innerHTML = "";
  if (corrections.length === 0) {
    body.innerHTML = '<tr><td colspan="7" class="loading-row">No corrections recorded yet.</td></tr>';
    return;
  }
  // Most recent first.
  corrections.slice().reverse().forEach((c) => {
    const row = document.createElement("tr");
    row.innerHTML = `
      <td>${new Date(c.created_at).toLocaleString()}</td>
      <td class="mono">${c.run_id.slice(0, 8)}</td>
      <td class="mono">${escapeHtml(c.claim_id)}</td>
      <td>${escapeHtml(c.field)}</td>
      <td>${escapeHtml(formatValue(c.original_value))} → ${escapeHtml(formatValue(c.corrected_value))}</td>
      <td>${escapeHtml(c.reviewer)}</td>
      <td>${escapeHtml(c.reason ?? "—")}</td>
    `;
    body.appendChild(row);
  });
}

function formatComposition(composition) {
  return Object.entries(composition)
    .sort((a, b) => b[1] - a[1])
    .map(([type, share]) => `${type} ${Math.round(share * 100)}%`)
    .join(", ");
}

function formatValue(value) {
  if (value === null || value === undefined) return "—";
  return typeof value === "string" ? value : JSON.stringify(value);
}

/* ---------------------------------------------------------------------
 * Theme -- three states: "light", "dark", or unset (follow the OS/browser
 * preference, handled purely in CSS via prefers-color-scheme). The toggle
 * cycles unset -> light -> dark -> unset and persists the explicit choice;
 * "unset" is intentionally not written to localStorage so a viewer who
 * never touches the toggle keeps tracking their OS setting.
 * ------------------------------------------------------------------- */
const THEME_KEY = "nexus.theme";

function applyTheme(theme) {
  if (theme === "light" || theme === "dark") {
    document.documentElement.dataset.theme = theme;
  } else {
    delete document.documentElement.dataset.theme;
  }
  const icon = document.getElementById("theme-toggle-icon");
  const label = document.getElementById("theme-toggle-label");
  if (theme === "light") { icon.textContent = "☀️"; label.textContent = "Light"; }
  else if (theme === "dark") { icon.textContent = "🌙"; label.textContent = "Dark"; }
  else { icon.textContent = "🌓"; label.textContent = "Auto"; }
}

function initTheme() {
  applyTheme(localStorage.getItem(THEME_KEY));
  document.getElementById("theme-toggle").addEventListener("click", () => {
    const current = localStorage.getItem(THEME_KEY);
    const next = current === null ? "light" : current === "light" ? "dark" : null;
    if (next === null) {
      localStorage.removeItem(THEME_KEY);
    } else {
      localStorage.setItem(THEME_KEY, next);
    }
    applyTheme(next);
  });
}

/* ---------------------------------------------------------------------
 * Utilities
 * ------------------------------------------------------------------- */
function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

/* ---------------------------------------------------------------------
 * Init
 * ------------------------------------------------------------------- */
document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initTabs();
  initUploadForm();
  hydrateRunsList();

  document.getElementById("refresh-escalations").addEventListener("click", loadEscalations);
  document.getElementById("refresh-corrections").addEventListener("click", loadCorrections);
  document.getElementById("corrections-filter-form").addEventListener("submit", (event) => {
    event.preventDefault();
    loadCorrections();
  });
});
