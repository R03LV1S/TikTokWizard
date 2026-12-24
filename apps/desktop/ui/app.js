// UI shell: view routing + Tauri bindings. Degrades gracefully in a plain browser (no __TAURI__).
const $ = (s, r = document) => r.querySelector(s);
const invoke = window.__TAURI__?.core?.invoke;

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

const drop = $("#drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("hover"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("hover"); }));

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
