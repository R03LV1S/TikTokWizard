// UI shell: view routing + Tauri bindings. Degrades gracefully in a plain browser (no __TAURI__).
const $ = (s, r = document) => r.querySelector(s);
const invoke = window.__TAURI__?.core?.invoke;
const listen = window.__TAURI__?.event?.listen;

const state = { audio: null, lyrics: null };
const AUDIO_EXT = /\.(mp3|wav|flac|m4a|ogg|aac|opus)$/i;
const LYRIC_EXT = /\.(txt|lrc|srt|ass)$/i;

function show(target) {
  document.querySelectorAll("[data-view]").forEach((v) => v.classList.toggle("active", v.dataset.view === target));
  document.querySelectorAll("#dock button").forEach((b) => b.classList.toggle("active", b.dataset.target === target));
}
$("#dock").addEventListener("click", (e) => { const b = e.target.closest("button[data-target]"); if (b) show(b.dataset.target); });
document.addEventListener("keydown", (e) => {
  const btns = [...document.querySelectorAll("#dock button")];
  const n = Number(e.key);
  if ((e.ctrlKey || e.metaKey) && n >= 1 && n <= btns.length) show(btns[n - 1].dataset.target);
});

async function handleFiles(paths) {
  for (const p of paths) {
    if (AUDIO_EXT.test(p)) state.audio = p;
    else if (LYRIC_EXT.test(p)) state.lyrics = p;
  }
  const info = $("#project-info");
  info.style.display = "block";
  let jobId = "(pending both files)";
  if (state.audio && state.lyrics && invoke) {
    try {
      jobId = await invoke("content_id", { dto: { audio_path: state.audio, lyrics_path: state.lyrics } });
    } catch (e) {
      jobId = `error: ${e}`;
    }
  }
  info.textContent = `audio:  ${state.audio || "(missing)"}\nlyrics: ${state.lyrics || "(missing)"}\njob_id: ${jobId}`;
}

const drop = $("#drop");
const fileInput = $("#file-input");
drop.addEventListener("click", () => fileInput.click());
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
fileInput.addEventListener("change", () => {
  const files = [...(fileInput.files || [])].map((f) => f.path || f.name);
  if (files.length) handleFiles(files);
});
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("hover"); }));
drop.addEventListener("dragleave", (e) => { e.preventDefault(); drop.classList.remove("hover"); });
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("hover");
  const files = [...(e.dataTransfer?.files || [])].map((f) => f.path || f.name);
  if (files.length) handleFiles(files);
});

if (listen) {
  listen("tauri://drag-enter", () => drop.classList.add("hover"));
  listen("tauri://drag-leave", () => drop.classList.remove("hover"));
  listen("tauri://drag-drop", (e) => {
    drop.classList.remove("hover");
    const paths = e.payload?.paths || [];
    if (paths.length) handleFiles(paths);
  });
}

async function boot() {
  const dot = $("#dot"), label = $("#backend");
  if (!invoke) { dot.className = "dot err"; label.textContent = "preview mode (no Tauri runtime)"; return; }
  try {
    const info = await invoke("app_info");
    $("#ver").textContent = `v${info.version}`;
    $("#sys").textContent = JSON.stringify(info, null, 2);
    dot.className = "dot ok"; label.textContent = `${info.os} · ${info.protocol}`;
  } catch (err) {
    dot.className = "dot err"; label.textContent = "core unavailable"; $("#sys").textContent = String(err);
  }
}
boot();
