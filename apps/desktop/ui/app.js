// UI shell: view routing + Tauri bindings. Degrades gracefully in a plain browser (no __TAURI__).
const $ = (s, r = document) => r.querySelector(s);
const invoke = window.__TAURI__?.core?.invoke;
const convertFileSrc = window.__TAURI__?.core?.convertFileSrc;
const listen = window.__TAURI__?.event?.listen;

const state = { audio: null, lyrics: null, ass: null, jobId: null, projects: [] };
const AUDIO_EXT = /\.(mp3|wav|flac|m4a|ogg|aac|opus)$/i;
const LYRIC_EXT = /\.(txt|lrc|srt|ass)$/i;
const baseName = (p) => (p ? p.split(/[\\/]/).pop() : "");

function renderSavedProjects() {
  const wrap = $("#saved-projects-wrap"), grid = $("#saved-projects");
  if (!state.projects.length) { wrap.style.display = "none"; return; }
  wrap.style.display = "block";
  grid.innerHTML = "";
  for (const proj of state.projects) {
    const title = (baseName(proj.audio) || "Untitled").replace(/\.[^.]+$/, "");
    const card = document.createElement("div");
    card.className = "glass-inset";
    card.style.cssText = "position:relative;display:flex;flex-direction:column;align-items:center;text-align:center;padding:16px 14px;cursor:pointer;color:var(--text);border:1px solid var(--edge-dim);transition:transform .2s var(--ease),border-color .2s";
    card.innerHTML = `<button class="proj-del" title="Remove project" style="all:unset;position:absolute;top:6px;right:8px;width:20px;height:20px;border-radius:50%;display:grid;place-items:center;font-size:13px;opacity:.6;cursor:pointer">×</button>`
      + `<div style="font-size:32px;line-height:1;margin-bottom:8px">📁</div>`
      + `<div style="font-weight:600;font-size:.92em;max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${title}</div>`
      + `<div class="muted" style="font-size:.75em;margin-top:2px;max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${baseName(proj.lyrics)}</div>`;
    card.querySelector(".proj-del").addEventListener("click", (e) => {
      e.stopPropagation();
      state.projects = state.projects.filter((p) => p.job_id !== proj.job_id);
      if (invoke) invoke("delete_project", { jobId: proj.job_id }).catch(() => {});
      saveAllSettings();
      renderSavedProjects();
    });
    card.addEventListener("mouseenter", () => { card.style.transform = "translateY(-2px)"; card.style.borderColor = "var(--accent-2)"; });
    card.addEventListener("mouseleave", () => { card.style.transform = ""; card.style.borderColor = "var(--edge-dim)"; });
    card.addEventListener("click", async () => {
      state.ass = proj.ass || null;
      state.audioBackup = proj.audio_backup || null;
      state.lyricsBackup = proj.lyrics_backup || null;
      await handleFiles([proj.audio, proj.lyrics].filter(Boolean), true);
      if (invoke) {
        const m = await invoke("load_manifest", { jobId: proj.job_id, assPath: proj.ass || null, audioPath: proj.audio || null }).catch(() => null);
        if (m) {
          state.ass = m.ass_path || state.ass;
          state.lines = m.lines || [];
          state.words = m.words || [];
          renderSyncEditor();
          $("#btn-edit-align").style.display = "inline-block";
        } else {
          $("#btn-edit-align").style.display = "none";
        }
      }
    });
    card.addEventListener("dblclick", () => {
      if (invoke) invoke("open_folder", { path: proj.ass || proj.audio });
    });
    grid.appendChild(card);
  }
}

function show(target) {
  document.querySelectorAll("[data-view]").forEach((v) => v.classList.toggle("active", v.dataset.view === target));
  document.querySelectorAll("#dock button").forEach((b) => b.classList.toggle("active", b.dataset.target === target));
}
$("#dock").addEventListener("click", (e) => { const b = e.target.closest("button[data-target]"); if (b) show(b.dataset.target); });
$("#dock-toggle").addEventListener("click", () => {
  const hidden = document.body.classList.toggle("dock-hidden");
  $("#dock-toggle").textContent = hidden ? "⌃" : "⌄";
});
document.addEventListener("keydown", (e) => {
  const btns = [...document.querySelectorAll("#dock button")];
  const n = Number(e.key);
  if ((e.ctrlKey || e.metaKey) && n >= 1 && n <= btns.length) show(btns[n - 1].dataset.target);
});

async function handleFiles(paths, skipSave = false) {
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
      state.jobId = jobId;
      if (!skipSave) {
        const bak = await invoke("backup_project_files", { jobId, audio: state.audio, lyrics: state.lyrics }).catch(() => ({}));
        state.projects = [{
          job_id: jobId,
          audio: state.audio,
          lyrics: state.lyrics,
          audio_backup: bak.audio_backup || null,
          lyrics_backup: bak.lyrics_backup || null,
          ass: state.ass,
        }, ...state.projects.filter((p) => p.job_id !== jobId)].slice(0, 12);
        renderSavedProjects();
        saveAllSettings();
      }
    } catch (e) {
      jobId = `error: ${e}`;
    }
  }
  const row = (icon, lbl, val, mono = false) =>
    `<div style="display:flex;gap:10px;align-items:center;padding:4px 0">` +
    `<span style="opacity:.85">${icon}</span>` +
    `<span class="muted" style="min-width:56px;font-size:.82em">${lbl}</span>` +
    `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:.88em;${mono ? "font-family:ui-monospace,monospace;opacity:.8" : ""}">${val}</span></div>`;
  info.innerHTML = row("🎵", "Audio", baseName(state.audio) || "(missing)")
    + row("📝", "Lyrics", baseName(state.lyrics) || "(missing)")
    + row("🔑", "Job ID", jobId, true);
  $("#btn-align").style.display = state.audio && state.lyrics ? "inline-block" : "none";
  $("#btn-edit-align").style.display = "none";
}

$("#btn-edit-align").addEventListener("click", () => show("editor"));

let alignPct = 0, alignLabel = "Starting", alignStart = 0, alignTimer = null;
function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}
function setAlignProgress(pct, label) {
  alignPct = Math.max(alignPct, Math.min(100, pct));
  if (label) alignLabel = label.replace(/\.{3}|…/g, "").trim();
  $("#align-bar").style.width = `${alignPct}%`;
  $("#align-pct-num").textContent = `${Math.round(alignPct)}%`;
  $("#align-stage-txt").textContent = alignLabel;
  const elapsed = alignStart ? (Date.now() - alignStart) / 1000 : 0;
  const est = alignPct >= 10 && alignPct < 100 ? ` · ~${fmtTime(elapsed * (100 - alignPct) / alignPct)} left` : "";
  $("#align-time").textContent = `${fmtTime(elapsed)} elapsed${est}`;
  const steps = [...document.querySelectorAll("#align-steps span")];
  steps.forEach((el, i) => {
    const th = Number(el.dataset.step);
    const nextTh = i + 1 < steps.length ? Number(steps[i + 1].dataset.step) : 100;
    el.classList.toggle("done", alignPct >= nextTh);
    el.classList.toggle("active", alignPct >= th && alignPct < nextTh);
  });
}

$("#btn-cancel-align").addEventListener("click", async () => {
  if (!invoke) return;
  $("#btn-cancel-align").textContent = "Stopping";
  await invoke("cancel_worker").catch(() => {});
});

$("#btn-align").addEventListener("click", async () => {
  if (!invoke || !state.audio || !state.lyrics) return;
  show("align");
  alignPct = 0; alignStart = Date.now();
  clearInterval(alignTimer);
  alignTimer = setInterval(() => setAlignProgress(alignPct, alignLabel), 1000);
  $("#align-warn-wrap").style.display = "none";
  $("#align-summary").style.display = "none";
  $("#align-out").textContent = "Running alignment (stem separation + dual-CTC)";
  $("#btn-cancel-align").textContent = "⏹ Stop";
  $("#align-progress-wrap").style.display = "block";
  setAlignProgress(2, "Initializing");
  try {
    const res = await invoke("run_alignment", {
      payload: {
        job_id: state.jobId,
        audio_path: state.audio, lyrics_path: state.lyrics,
        audio_backup: state.audioBackup || null, lyrics_backup: state.lyricsBackup || null,
        compute: $("#opt-compute").value, stem: $("#opt-stem").value, bidir: $("#opt-bidir").checked,
      }
    });
    setAlignProgress(100, "Complete");
    $("#align-warn-wrap").style.display = "none";
    state.ass = res.ass_path;
    const existing = state.projects.find((p) => p.job_id === state.jobId);
    if (existing) existing.ass = res.ass_path;
    saveAllSettings();
    const s = $("#align-summary");
    const sRow = (icon, k, v) => `<div style="display:flex;gap:10px;align-items:center;padding:4px 0"><span>${icon}</span><span class="muted" style="min-width:72px;font-size:.82em">${k}</span><span style="font-size:.88em">${v}</span></div>`;
    s.innerHTML = `<div style="font-weight:700;margin-bottom:8px;color:#31d07c">✅ Alignment Complete</div>`
      + sRow("⚙️", "Engine", `${res.engine} (v${res.engine_version})`)
      + sRow("📝", "Synced", `${res.word_count} words · ${res.lines.length} lines`)
      + sRow("📄", "Subtitles", baseName(res.ass_path))
      + `<div style="display:flex;gap:10px;margin-top:12px">`
      + `<button id="btn-go-editor" class="glass" style="padding:8px 16px;cursor:pointer;color:var(--text)">Open Sync Editor</button>`
      + `<button id="btn-go-render" class="glass" style="padding:8px 16px;cursor:pointer;color:var(--text)">Go to Render</button></div>`;
    s.style.display = "block";
    $("#btn-go-editor").onclick = () => show("editor");
    $("#btn-go-render").onclick = () => show("render");
    state.lines = res.lines || [];
    state.words = res.words || [];
    renderSyncEditor();
  } catch (e) {
    $("#align-logs-wrap").open = true;
    $("#align-out").textContent = `Error: ${e}`;
  } finally {
    clearInterval(alignTimer);
    setTimeout(() => { $("#align-progress-wrap").style.display = "none"; }, 1200);
  }
});

let selectedTarget = null, previewEnd = null, previewRaf = null, wordChips = [];
function fmtClock(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const m = Math.floor(s / 60);
  return `${m}:${(s % 60).toFixed(2).padStart(5, "0")}`;
}
function loadSyncAudio() {
  const audioEl = $("#sync-audio");
  const srcPath = state.audio || state.audioBackup;
  if (!audioEl || !srcPath || !convertFileSrc) return;
  const url = convertFileSrc(srcPath);
  if (audioEl.src !== url) audioEl.src = url;
}
function stopPreview() {
  const audioEl = $("#sync-audio");
  if (audioEl) audioEl.pause();
  previewEnd = null;
  cancelAnimationFrame(previewRaf);
  wordChips.forEach((c) => c.el.classList.remove("playing"));
}
let lastScrolledRow = null;
function startPlaybackLoop(audioEl) {
  cancelAnimationFrame(previewRaf);
  const tick = () => {
    const t = audioEl.currentTime;
    $("#sync-clock").textContent = `${fmtClock(t)} / ${fmtClock(audioEl.duration || 0)}`;
    const vpSec = $("#vp-sec");
    if (vpSec) vpSec.textContent = `${t.toFixed(2)}s`;
    let activeLine = null;
    for (const c of wordChips) {
      const hit = t >= c.s && t <= c.e;
      c.el.classList.toggle("playing", hit);
      if (hit) {
        activeLine = c.line;
        const row = c.el.closest(".word-line");
        if (row && row !== lastScrolledRow) {
          lastScrolledRow = row;
          row.scrollIntoView({ behavior: "smooth", block: "center", inline: "nearest" });
        }
      }
    }
    const vp = $("#vp-line");
    if (vp && $("#video-preview").style.display !== "none") {
      if (!activeLine) activeLine = (state.lines || []).find((l) => t >= (l.start_sec ?? 0) && t <= (l.end_sec ?? 0));
      if (activeLine) {
        const ws = activeLine.words?.length ? activeLine.words : [{ text: activeLine.text || "", start_sec: activeLine.start_sec ?? 0, end_sec: activeLine.end_sec ?? 0 }];
        vp.innerHTML = ws.map((w) => {
          const s = w.start_sec ?? 0, e = w.end_sec ?? s + 0.1;
          const cls = t >= s && t <= e ? "vp-word active" : (t > e ? "vp-word sung" : "vp-word");
          return `<span class="${cls}">${w.text || w.word || ""}</span>`;
        }).join(" ");
      } else {
        vp.innerHTML = `<span class="muted" style="font-size:.85rem">♪</span>`;
      }
    }
    const ph = $("#tl-playhead");
    if (ph && tlLine && tlWinEnd > tlWinStart) {
      const pct = ((t - tlWinStart) / (tlWinEnd - tlWinStart)) * 100;
      ph.style.left = pct >= 0 && pct <= 100 ? `${pct}%` : "-4px";
    }
    if (previewEnd !== null && t >= previewEnd) { stopPreview(); return; }
    if (!audioEl.paused) previewRaf = requestAnimationFrame(tick);
  };
  previewRaf = requestAnimationFrame(tick);
}
function playLinePreview(line) {
  loadSyncAudio();
  const audioEl = $("#sync-audio");
  if (!audioEl || !audioEl.src) return;
  const start = Math.max(0, (line.start_sec ?? 0) - 0.5);
  previewEnd = (line.end_sec ?? start + 1) + 0.5;
  lastScrolledRow = null;
  audioEl.currentTime = start;
  audioEl.play().catch(() => {});
  startPlaybackLoop(audioEl);
}
function seekDelta(delta) {
  loadSyncAudio();
  const audioEl = $("#sync-audio");
  if (!audioEl || !audioEl.src) return;
  previewEnd = null;
  audioEl.currentTime = Math.max(0, Math.min(audioEl.duration || 1e9, (audioEl.currentTime || 0) + delta));
  $("#sync-clock").textContent = `${fmtClock(audioEl.currentTime)} / ${fmtClock(audioEl.duration || 0)}`;
}
$("#btn-rw5").addEventListener("click", () => seekDelta(-5));
$("#btn-ff5").addEventListener("click", () => seekDelta(5));
const setPlaybackSpeed = (rate) => {
  const audioEl = $("#sync-audio");
  if (audioEl) audioEl.playbackRate = rate;
  $("#btn-spd-half").classList.toggle("active", rate === 0.5);
  $("#btn-spd-1x").classList.toggle("active", rate === 1);
};
$("#btn-spd-half").addEventListener("click", () => setPlaybackSpeed(0.5));
$("#btn-spd-1x").addEventListener("click", () => setPlaybackSpeed(1));
$("#btn-play-full").addEventListener("click", () => {
  loadSyncAudio();
  const audioEl = $("#sync-audio");
  if (!audioEl || !audioEl.src) return;
  previewEnd = null;
  lastScrolledRow = null;
  if (audioEl.paused && audioEl.currentTime > 0 && audioEl.currentTime < (audioEl.duration || 1e9) - 0.5) {
    audioEl.play().catch(() => {});
  } else {
    audioEl.currentTime = 0;
    audioEl.play().catch(() => {});
  }
  startPlaybackLoop(audioEl);
});
function pausePreview() {
  const audioEl = $("#sync-audio");
  if (audioEl) audioEl.pause();
  cancelAnimationFrame(previewRaf);
}
function togglePlayPause() {
  loadSyncAudio();
  const audioEl = $("#sync-audio");
  if (!audioEl || !audioEl.src) return;
  if (!audioEl.paused) {
    pausePreview();
  } else {
    previewEnd = null;
    audioEl.play().catch(() => {});
    startPlaybackLoop(audioEl);
  }
}
$("#btn-pause-preview").addEventListener("click", pausePreview);
$("#video-preview").style.cursor = "pointer";
$("#video-preview").title = "Click to Play / Pause";
$("#video-preview").addEventListener("click", togglePlayPause);
$("#vp-vol-wrap").addEventListener("click", (e) => e.stopPropagation());
$("#vp-vol").addEventListener("input", (e) => {
  const audioEl = $("#sync-audio");
  const v = Number(e.target.value);
  if (audioEl) { audioEl.volume = v; audioEl.muted = v === 0; }
  $("#vp-mute").textContent = v === 0 ? "🔇" : (v < 0.5 ? "🔉" : "🔊");
});
$("#vp-mute").addEventListener("click", () => {
  const audioEl = $("#sync-audio");
  if (!audioEl) return;
  audioEl.muted = !audioEl.muted;
  $("#vp-mute").textContent = audioEl.muted ? "🔇" : (audioEl.volume < 0.5 ? "🔉" : "🔊");
});
$("#btn-stop-preview").addEventListener("click", () => {
  stopPreview();
  const audioEl = $("#sync-audio");
  if (audioEl) { audioEl.currentTime = 0; $("#sync-clock").textContent = `0:00.00 / ${fmtClock(audioEl.duration || 0)}`; }
});
let tlLine = null, tlWinStart = 0, tlWinEnd = 1, tlPad = 0.5;
function renderDragTimeline(line) {
  const track = $("#drag-timeline");
  if (!line || !line.words?.length) return;
  tlLine = line;
  const lStart = Math.min(...line.words.map((w) => w.start_sec ?? 0));
  const lEnd = Math.max(...line.words.map((w) => w.end_sec ?? lStart + 0.2));
  tlWinStart = Math.max(0, lStart - tlPad);
  tlWinEnd = Math.max(tlWinStart + 0.5, lEnd + tlPad);
  const span = tlWinEnd - tlWinStart;
  $("#tl-range").textContent = `${tlWinStart.toFixed(2)}s – ${tlWinEnd.toFixed(2)}s`;
  const ruler = $("#tl-ruler");
  if (ruler) {
    const ticks = 6;
    ruler.innerHTML = Array.from({ length: ticks + 1 }, (_, i) => {
      const pct = (i / ticks) * 100;
      const val = (tlWinStart + span * (i / ticks)).toFixed(2);
      const tx = i === 0 ? "0%" : (i === ticks ? "-100%" : "-50%");
      return `<span class="tl-tick" style="left:${pct}%;transform:translateX(${tx})">${val}</span>`;
    }).join("");
  }
  track.querySelectorAll(".tl-bubble").forEach((b) => b.remove());

  // Collect all words across all lines that overlap [tlWinStart, tlWinEnd]
  const visible = [];
  for (const ln of (state.lines || [line])) {
    for (const w of (ln.words || [])) {
      if ((w.end_sec ?? 0) >= tlWinStart && (w.start_sec ?? 0) <= tlWinEnd) {
        visible.push({ w, ln });
      }
    }
  }

  visible.forEach(({ w, ln }) => {
    const b = document.createElement("div");
    b.className = "tl-bubble" + (selectedTarget === w ? " selected" : "");
    if (ln !== line) b.style.opacity = "0.62";
    const leftPct = ((w.start_sec - tlWinStart) / span) * 100;
    const widthPct = Math.max(1.5, ((w.end_sec - w.start_sec) / span) * 100);
    b.style.left = `${leftPct}%`;
    b.style.width = `${widthPct}%`;
    b.innerHTML = `<span class="tl-handle left"></span>${w.text || w.word || ""}<span class="tl-handle right"></span>`;

    const startDrag = (mode) => (ev) => {
      ev.stopPropagation();
      const rect = track.getBoundingClientRect();
      const x0 = ev.clientX, s0 = w.start_sec, e0 = w.end_sec;
      const allSorted = visible.map((v) => v.w).sort((a, b) => (a.start_sec ?? 0) - (b.start_sec ?? 0));
      const wi = allSorted.indexOf(w);
      const minBound = wi > 0 ? (allSorted[wi - 1].end_sec ?? 0) + 0.01 : 0;
      const maxBound = wi >= 0 && wi < allSorted.length - 1 ? Math.max(minBound + 0.05, (allSorted[wi + 1].start_sec ?? 1e9) - 0.01) : 1e9;
      const onMove = (m) => {
        const dt = ((m.clientX - x0) / rect.width) * span;
        if (mode === "move") {
          const dur = Math.min(e0 - s0, maxBound - minBound);
          const ns = Math.max(minBound, Math.min(maxBound - dur, s0 + dt));
          w.start_sec = Number(ns.toFixed(2));
          w.end_sec = Number((ns + dur).toFixed(2));
        } else if (mode === "left") {
          w.start_sec = Number(Math.max(minBound, Math.min(e0 - 0.04, s0 + dt)).toFixed(2));
        } else if (mode === "right") {
          w.end_sec = Number(Math.min(maxBound, Math.max(s0 + 0.04, e0 + dt)).toFixed(2));
        }
        ln.start_sec = Math.min(...ln.words.map((x) => x.start_sec ?? 0));
        ln.end_sec = Math.max(...ln.words.map((x) => x.end_sec ?? 0));
        b.style.left = `${((w.start_sec - tlWinStart) / span) * 100}%`;
        b.style.width = `${Math.max(1.5, ((w.end_sec - w.start_sec) / span) * 100)}%`;
        if (selectedTarget === w) {
          $("#wi-start").value = w.start_sec.toFixed(2);
          $("#wi-end").value = w.end_sec.toFixed(2);
        }
      };
      const onUp = () => {
        window.removeEventListener("mousemove", onMove);
        window.removeEventListener("mouseup", onUp);
        renderSyncEditor();
        renderDragTimeline(line);
      };
      window.addEventListener("mousemove", onMove);
      window.addEventListener("mouseup", onUp);
    };
    b.addEventListener("mousedown", startDrag("move"));
    b.querySelector(".tl-handle.left").addEventListener("mousedown", startDrag("left"));
    b.querySelector(".tl-handle.right").addEventListener("mousedown", startDrag("right"));
    b.addEventListener("click", (e) => { e.stopPropagation(); selectWord(w, ln); });
    track.appendChild(b);
  });
}
$("#btn-tl-zout").addEventListener("click", () => {
  tlPad = Math.min(30, Number((tlPad * 2).toFixed(2)));
  if (tlLine) renderDragTimeline(tlLine);
});
$("#btn-tl-zin").addEventListener("click", () => {
  tlPad = Math.max(0.15, Number((tlPad / 2).toFixed(2)));
  if (tlLine) renderDragTimeline(tlLine);
});

$("#btn-mode-normal").addEventListener("click", () => {
  $("#btn-mode-normal").classList.add("active");
  $("#btn-mode-manual").classList.remove("active");
  $("#manual-bar").style.display = "none";
});
$("#btn-mode-manual").addEventListener("click", () => {
  $("#btn-mode-manual").classList.add("active");
  $("#btn-mode-normal").classList.remove("active");
  $("#manual-bar").style.display = "block";
});
$("#btn-toggle-vp").addEventListener("click", () => {
  const vp = $("#video-preview");
  vp.style.display = vp.style.display === "none" ? "flex" : "none";
});
const seekTimelineAt = (ev, playAfter = true) => {
  if (!tlLine || tlWinEnd <= tlWinStart) return;
  loadSyncAudio();
  const audioEl = $("#sync-audio");
  if (!audioEl || !audioEl.src) return;
  const rect = $("#drag-timeline").getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
  const t = tlWinStart + ratio * (tlWinEnd - tlWinStart);
  previewEnd = null;
  audioEl.currentTime = t;
  const ph = $("#tl-playhead");
  if (ph) ph.style.left = `${ratio * 100}%`;
  $("#sync-clock").textContent = `${fmtClock(t)} / ${fmtClock(audioEl.duration || 0)}`;
  if ($("#vp-sec")) $("#vp-sec").textContent = `${t.toFixed(2)}s`;
  if (playAfter) {
    audioEl.play().catch(() => {});
    startPlaybackLoop(audioEl);
  }
};
const startScrub = (ev) => {
  if (ev.target.closest(".tl-bubble")) return;
  seekTimelineAt(ev, false);
  const onMove = (m) => seekTimelineAt(m, false);
  const onUp = (u) => {
    window.removeEventListener("mousemove", onMove);
    window.removeEventListener("mouseup", onUp);
    seekTimelineAt(u, true);
  };
  window.addEventListener("mousemove", onMove);
  window.addEventListener("mouseup", onUp);
};
$("#drag-timeline").addEventListener("mousedown", startScrub);
$("#tl-ruler").style.cursor = "pointer";
$("#tl-ruler").addEventListener("mousedown", startScrub);

let draggedWord = null;
function reindexLines() {
  state.lines = (state.lines || []).filter((l) => l.words && l.words.length > 0);
  state.words = [];
  state.lines.forEach((l, li) => {
    l.words.sort((a, b) => (a.start_sec ?? 0) - (b.start_sec ?? 0));
    l.words.forEach((w) => { w.line_index = li; state.words.push(w); });
    l.text = l.words.map((x) => x.text || x.word || "").join(" ");
    l.start_sec = Math.min(...l.words.map((x) => x.start_sec ?? 0));
    l.end_sec = Math.max(...l.words.map((x) => x.end_sec ?? 0));
  });
}

function makeDropGap(insertIdx) {
  const gap = document.createElement("div");
  gap.className = "line-drop-gap";
  gap.addEventListener("dragover", (e) => {
    if (!draggedWord) return;
    e.preventDefault();
    gap.classList.add("ghost");
    gap.textContent = `+ New line: "${draggedWord.w.text || draggedWord.w.word || ""}"`;
  });
  gap.addEventListener("dragleave", () => { gap.classList.remove("ghost"); gap.textContent = ""; });
  gap.addEventListener("drop", (e) => {
    e.preventDefault();
    gap.classList.remove("ghost"); gap.textContent = "";
    if (!draggedWord) return;
    const { w, fromLine } = draggedWord;
    draggedWord = null;
    fromLine.words = (fromLine.words || []).filter((x) => x !== w);
    const newLine = { text: w.text || w.word || "", start_sec: w.start_sec ?? 0, end_sec: w.end_sec ?? 0, words: [w] };
    state.lines.splice(insertIdx, 0, newLine);
    reindexLines();
    renderSyncEditor();
    renderDragTimeline(newLine);
  });
  return gap;
}

function renderSyncEditor() {
  loadSyncAudio();
  const host = $("#editor-lines");
  const lines = state.lines || [];
  if (!lines.length) { host.textContent = "Run alignment first."; return; }
  const byLine = new Map();
  for (const w of (state.words || [])) {
    const li = w.line_index ?? 0;
    if (!byLine.has(li)) byLine.set(li, []);
    byLine.get(li).push(w);
  }
  host.innerHTML = "";
  wordChips = [];
  host.appendChild(makeDropGap(0));
  lines.forEach((line, idx) => {
    if (!Array.isArray(line.words) || !line.words.length) line.words = byLine.get(idx) || [];
    const row = document.createElement("div");
    row.className = "word-line";
    row.style.cursor = "pointer";
    row.addEventListener("click", () => selectLine(line));
    row.addEventListener("dragover", (e) => { if (draggedWord) { e.preventDefault(); row.classList.add("drag-over"); } });
    row.addEventListener("dragleave", () => row.classList.remove("drag-over"));
    row.addEventListener("drop", (e) => {
      e.preventDefault();
      row.classList.remove("drag-over");
      if (!draggedWord || draggedWord.fromLine === line) return;
      const { w, fromLine } = draggedWord;
      draggedWord = null;
      fromLine.words = (fromLine.words || []).filter((x) => x !== w);
      line.words.push(w);
      reindexLines();
      renderSyncEditor();
      renderDragTimeline(line);
    });
    const playBtn = document.createElement("button");
    playBtn.className = "play-line";
    playBtn.title = "Preview sentence (±0.5s buffer)";
    playBtn.textContent = "▶";
    playBtn.onclick = (e) => { e.stopPropagation(); renderDragTimeline(line); playLinePreview(line); };
    row.appendChild(playBtn);
    const ts = document.createElement("button");
    ts.className = "word-ts" + (selectedTarget === line ? " selected" : "");
    ts.title = "Click to edit entire line";
    ts.textContent = `${(line.start_sec ?? 0).toFixed(2)}–${(line.end_sec ?? 0).toFixed(2)}s`;
    ts.onclick = (e) => { e.stopPropagation(); selectLine(line); };
    row.appendChild(ts);
    const words = line.words.length ? line.words : [{ text: line.text || "", start_sec: line.start_sec ?? 0, end_sec: line.end_sec ?? 0 }];
    words.forEach((w) => {
      const chip = document.createElement("button");
      chip.className = "word-chip" + (selectedTarget === w ? " selected" : "");
      chip.draggable = true;
      chip.addEventListener("dragstart", () => { draggedWord = { w, fromLine: line }; });
      chip.addEventListener("dragend", () => { draggedWord = null; });
      chip.innerHTML = `${w.text || w.word || ""}<small>${(w.start_sec ?? 0).toFixed(2)}</small>`;
      chip.onclick = (e) => { e.stopPropagation(); selectWord(w, line); };
      wordChips.push({ el: chip, s: w.start_sec ?? 0, e: w.end_sec ?? (w.start_sec ?? 0) + 0.1, line });
      row.appendChild(chip);
    });
    host.appendChild(row);
    host.appendChild(makeDropGap(idx + 1));
  });
  if (!tlLine && lines.length) renderDragTimeline(lines[0]);
}

function bindManualBar(startVal, endVal, onApply) {
  $("#wi-start").value = startVal.toFixed(2);
  $("#wi-end").value = endVal.toFixed(2);
  $("#wi-start").onchange = onApply;
  $("#wi-end").onchange = onApply;
  const nudge = (id, delta, minVal) => () => { $(id).value = Math.max(minVal, (Number($(id).value) || 0) + delta).toFixed(2); onApply(); };
  $("#wi-s-m50").onclick = nudge("#wi-start", -0.05, 0);
  $("#wi-s-m10").onclick = nudge("#wi-start", -0.01, 0);
  $("#wi-s-p10").onclick = nudge("#wi-start", 0.01, 0);
  $("#wi-s-p50").onclick = nudge("#wi-start", 0.05, 0);
  $("#wi-e-m50").onclick = nudge("#wi-end", -0.05, 0.03);
  $("#wi-e-m10").onclick = nudge("#wi-end", -0.01, 0.03);
  $("#wi-e-p10").onclick = nudge("#wi-end", 0.01, 0.03);
  $("#wi-e-p50").onclick = nudge("#wi-end", 0.05, 0.03);
}

function selectLine(line) {
  selectedTarget = line;
  renderDragTimeline(line);
  $("#wi-text").value = line.text || "";
  $("#wi-text").onchange = () => { line.text = $("#wi-text").value; renderSyncEditor(); };
  const oldS = line.start_sec ?? 0, oldE = line.end_sec ?? oldS + 0.5;
  bindManualBar(oldS, oldE, () => {
    const newS = Math.max(0, Number($("#wi-start").value) || 0);
    const newE = Math.max(newS + 0.05, Number($("#wi-end").value) || newS + 0.05);
    const oldDur = Math.max(0.05, (line.end_sec ?? oldE) - (line.start_sec ?? oldS));
    const scale = (newE - newS) / oldDur;
    const prevS = line.start_sec ?? oldS;
    line.start_sec = newS;
    line.end_sec = newE;
    if (line.words?.length) {
      for (const w of line.words) {
        w.start_sec = Number((newS + ((w.start_sec ?? prevS) - prevS) * scale).toFixed(2));
        w.end_sec = Number(Math.max(w.start_sec + 0.03, newS + ((w.end_sec ?? prevS) - prevS) * scale).toFixed(2));
      }
    }
    renderSyncEditor();
    renderDragTimeline(line);
  });
  $("#wi-auto-snap").onclick = () => {
    if (!line.words?.length) return;
    const s = line.start_sec ?? 0, e = line.end_sec ?? s + 1, dur = Math.max(0.1, e - s);
    const weights = line.words.map((x) => Math.max(1, (x.text || x.word || "").length));
    const total = weights.reduce((a, b) => a + b, 0);
    let cur = s;
    line.words.forEach((x, i) => {
      const wDur = dur * (weights[i] / total);
      x.start_sec = Number(cur.toFixed(2));
      cur += wDur;
      x.end_sec = Number(cur.toFixed(2));
    });
    renderSyncEditor();
    renderDragTimeline(line);
  };
  renderSyncEditor();
}

function selectWord(w, line) {
  selectedTarget = w;
  renderDragTimeline(line);
  $("#wi-text").value = w.text || w.word || "";
  $("#wi-text").onchange = () => {
    w.text = $("#wi-text").value;
    if ("word" in w) w.word = w.text;
    if (line.words?.length) line.text = line.words.map((x) => x.text || x.word || "").join(" ");
    renderSyncEditor();
    renderDragTimeline(line);
  };
  bindManualBar(w.start_sec ?? 0, w.end_sec ?? 0, () => {
    w.start_sec = Math.max(0, Number($("#wi-start").value) || 0);
    w.end_sec = Math.max(w.start_sec + 0.03, Number($("#wi-end").value) || w.start_sec + 0.03);
    if (line.words?.length) {
      line.start_sec = Math.min(...line.words.map((x) => x.start_sec ?? 0));
      line.end_sec = Math.max(...line.words.map((x) => x.end_sec ?? 0));
    }
    renderSyncEditor();
    renderDragTimeline(line);
  });
  $("#wi-auto-snap").onclick = async () => {
    if (!invoke) return;
    const btn = $("#wi-auto-snap");
    btn.textContent = "Snapping";
    try {
      const res = await invoke("snap_word", {
        payload: {
          audio_path: state.audio || state.audioBackup,
          ass_path: state.ass || null,
          word: w.text || w.word || "",
          start_sec: w.start_sec ?? 0,
          end_sec: w.end_sec ?? 0,
          old_conf: w.confidence ?? 0,
        },
      });
      w.start_sec = res.start_sec;
      w.end_sec = res.end_sec;
      w.confidence = res.new_conf;
      if (line.words?.length) {
        line.start_sec = Math.min(...line.words.map((x) => x.start_sec ?? 0));
        line.end_sec = Math.max(...line.words.map((x) => x.end_sec ?? 0));
      }
      const sign = res.delta_conf >= 0 ? "+" : "";
      setEditorStatus(`✨ Snapped "${res.word}" → ${res.start_sec.toFixed(2)}–${res.end_sec.toFixed(2)}s (conf ${res.old_conf} → ${res.new_conf}, ${sign}${res.delta_conf})`);
      renderSyncEditor();
      renderDragTimeline(line);
    } catch (e) {
      setEditorStatus(`Snap error: ${e}`);
    } finally {
      btn.textContent = "✨ Auto-Snap";
    }
  };
  renderSyncEditor();
}

let editorStatusTimer = null;
function setEditorStatus(msg) {
  $("#editor-status").textContent = msg;
  clearTimeout(editorStatusTimer);
  if (msg) editorStatusTimer = setTimeout(() => { $("#editor-status").textContent = ""; }, 5000);
}

$("#btn-save-editor").addEventListener("click", async () => {
  if (!invoke || !state.ass || !state.lines?.length) { setEditorStatus("Run alignment first."); return; }
  try {
    const res = await invoke("save_editor", { payload: { ass_path: state.ass, lines: state.lines } });
    setEditorStatus(`✅ Saved ${res.line_count} lines to ${baseName(res.ass_path)}`);
  } catch (e) { setEditorStatus(`Error: ${e}`); }
});

// Live 60fps 9:16 Render Studio Preview (Vizzy-style aurora/particles + wave/spectrum + styled lyrics + handle)
const rParticles = Array.from({ length: 65 }, () => ({
  x: Math.random(), y: Math.random(), r: 1.2 + Math.random() * 3.2,
  vx: (Math.random() - 0.5) * 0.0015, vy: -0.0006 - Math.random() * 0.0022, a: 0.25 + Math.random() * 0.75,
}));
let rFrame = 0;
function drawRenderPreview() {
  const cv = $("#render-canvas");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  rFrame++;
  const t = rFrame * 0.03;
  const preset = $("#opt-preset")?.value || "neon_aurora";
  const viz = $("#opt-viz")?.value || "vizzy_wave";
  const accent = $("#opt-accent")?.value || "#39ff14";
  const font = $("#opt-font")?.value || "Segoe UI";
  const fsize = Number($("#opt-fsize")?.value || 28);
  const txtCol = $("#opt-color-txt")?.value || "#ffffff";
  const hiCol = $("#opt-color-hi")?.value || "#39ff14";
  const outline = Number($("#opt-outline")?.value || 3);
  const pos = $("#opt-pos")?.value || "center";
  const handle = ($("#opt-handle")?.value || "").trim();

  ctx.fillStyle = "#040508";
  ctx.fillRect(0, 0, W, H);

  // Aurora / pillar glow for Neon Aurora & Radial Burst
  if (preset === "neon_aurora" || preset === "radial_burst") {
    for (const side of [-1, 1]) {
      const cx = W * 0.5 + side * (W * 0.14 + Math.sin(t + side) * 14);
      const grad = ctx.createRadialGradient(cx, H * 0.45, 8, cx, H * 0.45, W * 0.42);
      grad.addColorStop(0, accent + "aa");
      grad.addColorStop(0.5, accent + "33");
      grad.addColorStop(1, "transparent");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H);
    }
  }

  // Animated particles
  if (preset !== "none") {
    for (const p of rParticles) {
      p.x = (p.x + p.vx + 1) % 1;
      p.y = preset === "cinematic_snow" ? (p.y - p.vy + 1) % 1 : (p.y + p.vy + 1) % 1;
      ctx.beginPath();
      ctx.arc(p.x * W, p.y * H, preset === "bokeh_dust" ? p.r * 2.1 : p.r, 0, Math.PI * 2);
      ctx.fillStyle = preset === "rising_embers" ? `rgba(255,110,40,${p.a})` : (preset === "cinematic_snow" ? `rgba(255,255,255,${p.a})` : accent);
      ctx.globalAlpha = p.a * 0.8;
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  // Vizzy-style bottom visualizer
  if (viz !== "none") {
    ctx.save();
    ctx.strokeStyle = accent;
    ctx.fillStyle = accent;
    ctx.shadowColor = accent;
    ctx.shadowBlur = 14;
    if (viz === "vizzy_wave") {
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let x = 0; x <= W; x += 4) {
        const amp = Math.pow(Math.abs(Math.sin(x * 0.035 + t * 2.2) * Math.cos(x * 0.017 - t * 1.4)), 2) * 58;
        const y = H - 28 - amp;
        if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    } else {
      const bars = 28, bw = W / bars;
      for (let i = 0; i < bars; i++) {
        const h = 10 + Math.abs(Math.sin(i * 0.45 + t * 2.8) * Math.cos(i * 0.2 - t)) * 68;
        ctx.fillRect(i * bw + 2, viz === "mirror" ? H - 56 - h / 2 : H - 20 - h, bw - 4, h);
      }
    }
    ctx.restore();
  }

  // Sample lyric from current project (or fallback)
  const sampleLine = state.lines?.[0]?.text || "Live Karaoke Preview";
  const words = sampleLine.split(/\s+/).filter(Boolean);
  const activeIdx = Math.floor(rFrame / 28) % Math.max(1, words.length);
  const ly = pos === "top" ? H * 0.22 : (pos === "bottom" ? H * 0.76 : H * 0.48);
  ctx.font = `800 ${fsize}px "${font}", sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const fullTxt = words.join(" ");
  if (outline > 0) { ctx.lineWidth = outline * 2; ctx.strokeStyle = "#000"; ctx.strokeText(fullTxt, W / 2, ly, W - 32); }
  ctx.fillStyle = txtCol;
  ctx.fillText(fullTxt, W / 2, ly, W - 32);
  if (words[activeIdx]) {
    ctx.fillStyle = hiCol;
    ctx.fillText(words[activeIdx], W / 2, ly + fsize * 1.25, W - 32);
  }

  // User handle watermark
  if (handle) {
    ctx.font = `600 13px "${font}", sans-serif`;
    ctx.fillStyle = "rgba(255,255,255,.72)";
    ctx.fillText(handle, W / 2, H - 10);
  }
  requestAnimationFrame(drawRenderPreview);
}
requestAnimationFrame(drawRenderPreview);

$("#btn-render").addEventListener("click", async () => {
  if (!invoke || !state.audio || !state.ass) { $("#render-out").textContent = "Run alignment first."; return; }
  $("#render-out").textContent = "Rendering video...";
  try {
    const res = await invoke("run_render", {
      payload: {
        audio_path: state.audio || state.audioBackup,
        ass_path: state.ass,
        preset: $("#opt-preset").value,
        visualizer: $("#opt-viz").value,
        accent_color: $("#opt-accent").value,
        font: $("#opt-font").value,
        font_size: Number($("#opt-fsize").value) * 2,
        primary_color: $("#opt-color-txt").value,
        highlight_color: $("#opt-color-hi").value,
        outline: Number($("#opt-outline").value),
        position: $("#opt-pos").value,
        handle: $("#opt-handle").value,
      },
    });
    $("#render-out").textContent = `✅ Done (${res.encoder}): ${baseName(res.output_path)}`;
  } catch (e) { $("#render-out").textContent = `Error: ${e}`; }
});

$("#btn-narrate").addEventListener("click", async () => {
  if (!invoke) return;
  $("#narrate-out").textContent = "Generating narration...";
  try {
    const res = await invoke("run_narration", { payload: { text: $("#narrate-text").value } });
    $("#narrate-out").textContent = `Done: ${res.output_path}`;
  } catch (e) { $("#narrate-out").textContent = `Error: ${e}`; }
});

const drop = $("#drop");
const fileInput = $("#file-input");
async function browseFiles() {
  if (invoke) {
    const paths = await invoke("pick_files");
    if (paths?.length) handleFiles(paths);
  } else {
    fileInput.click();
  }
}
drop.addEventListener("click", browseFiles);
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); browseFiles(); } });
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
  listen("worker://log", (e) => {
    const out = $("#align-out");
    const msg = String(e.payload || "");
    if (out && $("#align-progress-wrap").style.display === "block") {
      out.textContent += `\n${msg}`;
      out.scrollTop = out.scrollHeight;
      if (/UserWarning|FutureWarning|DeprecationWarning| - WARNING - /i.test(msg)) {
        const wrap = $("#align-warn-wrap"), w = $("#align-warn"), btn = $("#btn-warn-action");
        wrap.style.display = "flex";
        w.style.background = "rgba(245, 165, 36, .16)";
        w.style.color = "#f5a524";
        w.textContent = /MPEG_LAYER_III/i.test(msg)
          ? "⚠ Normal for MP3: compressed audio has no bit depth, outputting standard 16-bit WAV stems."
          : "⚠ Harmless library warning (safe to ignore)";
        btn.textContent = "Dismiss";
        btn.onclick = () => { wrap.style.display = "none"; };
      } else if (/Traceback|CRITICAL|Error:/i.test(msg)) {
        const wrap = $("#align-warn-wrap"), w = $("#align-warn"), btn = $("#btn-warn-action");
        wrap.style.display = "flex";
        w.style.background = "rgba(255, 77, 79, .18)";
        w.style.color = "#ff6b6b";
        w.textContent = `⛔ Critical: ${msg.trim().slice(0, 90)}`;
        btn.textContent = "Fix Issue";
        btn.onclick = async () => {
          if (!invoke) return;
          btn.textContent = "Fixing…";
          const [cleared, heal] = await Promise.all([
            invoke("clear_cache").catch((err) => String(err)),
            invoke("run_auto_heal").catch((err) => ({ error: String(err) })),
          ]);
          $("#align-out").textContent += `\n[auto-heal] ${cleared}\n${JSON.stringify(heal, null, 2)}`;
          btn.textContent = "Done — Retry";
          btn.onclick = () => $("#btn-align").click();
        };
      }
      if (/stem separation/i.test(msg)) setAlignProgress(10, "Separating vocal stems");
      else if (/whisper|transcrib/i.test(msg)) setAlignProgress(45, "Transcribing vocals");
      else if (/ctc|viterbi|align/i.test(msg)) setAlignProgress(70, "Running dual-CTC alignment");
      else if (/consensus|bidirectional/i.test(msg)) setAlignProgress(85, "Triangulating consensus");
      else if (/export|karaoke\.ass|manifest/i.test(msg)) setAlignProgress(95, "Writing subtitles & manifest");
      const m = msg.match(/\b(\d{1,3})%/);
      if (m) setAlignProgress(Math.max(alignPct, Math.min(95, Number(m[1]))), msg.trim().slice(0, 60));
    }
  });
  listen("tauri://drag-enter", () => drop.classList.add("hover"));
  listen("tauri://drag-leave", () => drop.classList.remove("hover"));
  listen("tauri://drag-drop", (e) => {
    drop.classList.remove("hover");
    const paths = e.payload?.paths || [];
    if (paths.length) handleFiles(paths);
  });
}

function saveAllSettings() {
  if (!invoke) return;
  return invoke("save_settings", {
    settings: {
      compute: $("#opt-compute").value,
      stem: $("#opt-stem").value,
      bidir: $("#opt-bidir").checked,
      projects: state.projects,
    },
  });
}

async function boot() {
  const dot = $("#dot"), label = $("#backend");
  if (!invoke) { dot.className = "dot err"; label.textContent = "preview mode (no Tauri runtime)"; return; }
  try {
    const [info, settings] = await Promise.all([invoke("app_info"), invoke("load_settings")]);
    $("#ver").textContent = `v${info.version}`;
    $("#opt-compute").value = settings.compute || "auto";
    $("#opt-stem").value = settings.stem || "bs_roformer";
    $("#opt-bidir").checked = settings.bidir !== false;
    state.projects = Array.isArray(settings.projects) ? settings.projects : [];
    if (!state.projects.length && settings.last_project?.audio && settings.last_project?.lyrics) {
      const lp = settings.last_project;
      const jid = await invoke("content_id", { dto: { audio_path: lp.audio, lyrics_path: lp.lyrics } });
      state.projects = [{ job_id: jid, audio: lp.audio, lyrics: lp.lyrics, ass: lp.ass || null }];
      saveAllSettings();
    }
    renderSavedProjects();

    ["#opt-compute", "#opt-stem", "#opt-bidir"].forEach((id) => $(id).addEventListener("change", saveAllSettings));
    $("#btn-clear-cache").addEventListener("click", async () => {
      $("#cache-status").textContent = await invoke("clear_cache").catch((e) => `Error: ${e}`);
    });
    $("#btn-factory-reset").addEventListener("click", async () => {
      if (!confirm("⚠ Factory Reset: This will permanently delete ALL saved projects, backed-up audio/lyrics, settings, caches, and logs, returning TikTok Wizard to stock defaults. Continue?")) return;
      $("#cache-status").textContent = await invoke("factory_reset").catch((e) => `Error: ${e}`);
      state.audio = state.lyrics = state.ass = state.jobId = null;
      state.projects = [];
      $("#project-info").style.display = "none";
      $("#btn-align").style.display = "none";
      renderSavedProjects();
    });

    dot.className = "dot ok"; label.textContent = `${info.os} · probing hardware…`;
    const caps = await invoke("probe_capabilities").catch((e) => ({ error: String(e) }));
    const diagRow = (icon, k, v) =>
      `<div style="display:flex;gap:10px;align-items:center;padding:4px 0">` +
      `<span style="opacity:.85">${icon}</span>` +
      `<span class="muted" style="min-width:80px;font-size:.82em">${k}</span>` +
      `<span style="font-size:.88em">${v}</span></div>`;
    $("#sys").innerHTML = diagRow("🖥", "OS", `${info.os} (${info.version})`)
      + diagRow("⚡", "Backends", (caps.backends || ["cpu"]).join(", "))
      + diagRow("🐍", "Python", caps.python || "—")
      + diagRow("🔥", "PyTorch", caps.torch || caps.torch_error || "—")
      + diagRow("🔌", "Protocol", info.protocol);
    const backs = caps.backends || ["cpu"];
    const gpu = backs.find((b) => b !== "cpu");
    const gpuNames = { cuda: "NVIDIA CUDA", xpu: "Intel Arc XPU", directml: "DirectML GPU", mps: "Apple Silicon", rocm: "AMD ROCm" };
    const updateStatusLabel = () => {
      const forceCpu = $("#opt-compute").value === "cpu";
      label.textContent = (!forceCpu && gpu) ? `${gpuNames[gpu] || gpu}: Active` : "CPU: Active";
    };
    updateStatusLabel();
    $("#opt-compute").addEventListener("change", updateStatusLabel);
    label.title = `${info.os} · available: ${backs.join(", ")}`;
  } catch (err) {
    dot.className = "dot err"; label.textContent = "core unavailable"; $("#sys").textContent = String(err);
  }
}
boot();
