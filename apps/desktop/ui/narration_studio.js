// TikTok Wizard V2 — Narration Studio (Liquid Glass ES Module)
// Streaming sentence-keyed playback, watermark prefetch (low=2, high=6),
// gen_id cancellation, pitch-locked speed, structural bookmarks, & toggleable Reader.

const fmtDur = (sec) => {
  const s = Math.max(0, Math.round(Number(sec) || 0));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}` : `${m}:${String(r).padStart(2, "0")}`;
};
const esc = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

export function initNarrationStudio({ invoke, convertFileSrc, listen, onSendToRender }) {
  const $ = (s, r = document) => r.querySelector(s);
  const root = document.querySelector('[data-view="narrate"]');
  if (!root) return null;

  const audioEl = $("#nar-audio");
  const state = {
    library: [],
    voices: [],
    languages: [],
    translations: new Map(), // para_sha256 -> { translated_text, sentences }
    showOriginal: true,
    doc: null,
    session: null,
    flat: [],
    flatIdx: 0,
    playing: false,
    genId: 0,
    chunkCache: new Map(), // "p:pa:s" -> event payload
    pauseTimer: null,
    saveTimer: null,
    lastEscAt: 0,
    speed: 1.0,
    sentencePauseMs: 180,
    paragraphPauseMs: 550,
    readerEnabled: true,
    readerScope: "paragraph",
    fontScale: 1.0,
    voiceId: "",
    targetLang: "en",
    translateOn: false,
    status: "Attach any PDF, EPUB, PPTX, DOCX, MD, JSON, LaTeX, or TXT file to begin.",
  };

  const coordKey = (p, pa, s) => `${p}:${pa}:${s}`;

  function setStatus(msg, isErr = false) {
    state.status = msg;
    const el = $("#nar-status");
    if (el) {
      el.textContent = msg;
      el.style.color = isErr ? "#ff6b6b" : "";
    }
  }

  function flattenDoc(doc) {
    const out = [];
    for (const pg of (doc?.pages || [])) {
      const pi = pg.page_index;
      for (const para of (pg.paragraphs || [])) {
        if (para.speak_default === false) continue;
        const pai = para.paragraph_index;
        const sents = para.sentences || [];
        for (let i = 0; i < sents.length; i++) {
          const s = sents[i];
          out.push({
            page_index: pi,
            page_label: pg.label || `Page ${pi + 1}`,
            section_title: pg.section_title || "",
            paragraph_index: pai,
            para_sha256: para.para_sha256 || "",
            sentence_index: s.sentence_index,
            raw_text: s.raw_text || "",
            spoken_text: s.spoken_text || "",
            is_paragraph_end: i === sents.length - 1,
          });
        }
      }
    }
    return out;
  }

  function findFlatIndex(page, para, sent) {
    const idx = state.flat.findIndex((it) => it.page_index === page && it.paragraph_index === para && it.sentence_index === sent);
    if (idx >= 0) return idx;
    const fallback = state.flat.findIndex((it) => (it.page_index > page) || (it.page_index === page && it.paragraph_index >= para));
    return fallback >= 0 ? fallback : 0;
  }

  function currentItem() {
    return state.flat[state.flatIdx] || null;
  }

  function renderLibrary() {
    const list = $("#nar-library");
    if (!list) return;
    if (!state.library.length) {
      list.innerHTML = `<div class="muted" style="font-size:.78em;padding:10px 4px">No saved documents yet.</div>`;
      return;
    }
    list.innerHTML = state.library.map((d) => {
      const active = state.doc?.doc_id === d.doc_id;
      const totP = d.stats?.page_count || 1;
      const curP = (d.page_index || 0) + 1;
      const pct = Math.min(100, Math.round(((d.page_index || 0) / Math.max(1, totP)) * 100));
      return `<div class="nar-book ${active ? "active" : ""}" data-doc-id="${esc(d.doc_id)}">
        <div class="nar-book-meta">
          <b>${esc(d.title || "Untitled")}</b>
          <small>${esc((d.format || "txt").toUpperCase())} · p.${curP}/${totP} (${pct}%)</small>
        </div>
        <button class="nar-book-del" data-del-doc="${esc(d.doc_id)}" title="Remove document">×</button>
      </div>`;
    }).join("");
    list.querySelectorAll(".nar-book").forEach((el) => {
      el.addEventListener("click", (e) => {
        if (e.target.closest("[data-del-doc]")) return;
        openDocument(el.dataset.docId);
      });
    });
    list.querySelectorAll("[data-del-doc]").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const id = btn.dataset.delDoc;
        if (!confirm("Remove this document and its saved bookmarks from your library?")) return;
        try {
          await invoke("narration_call", { method: "narration.delete_doc", payload: { doc_id: id } });
          if (state.doc?.doc_id === id) {
            stopPlayback();
            state.doc = null; state.flat = []; state.session = null;
            renderReader();
          }
          await refreshLibrary();
        } catch (err) {
          setStatus(`Delete error: ${err}`, true);
        }
      });
    });
  }

  function renderVoices() {
    const sel = $("#nar-voice");
    if (!sel) return;
    sel.innerHTML = state.voices.map((v) => {
      const tag = v.kind === "cloned_local" ? " [Clone]" : (v.kind === "neural_builtin" ? " [Neural]" : "");
      return `<option value="${esc(v.voice_id)}" ${v.voice_id === state.voiceId ? "selected" : ""}>${esc(v.display_name)}${tag}</option>`;
    }).join("");
    if (!state.voiceId && state.voices.length) state.voiceId = state.voices[0].voice_id;
  }

  function renderBookmarks() {
    const wrap = $("#nar-bookmarks");
    if (!wrap) return;
    const bms = state.session?.bookmarks || [];
    if (!bms.length) {
      wrap.innerHTML = `<span class="muted" style="font-size:.74em">No bookmarks yet — press B or ★ Bookmark</span>`;
      return;
    }
    wrap.innerHTML = bms.map((b) =>
      `<span class="nar-bm-pill" data-bm-jump="${b.page_index}:${b.paragraph_index}:${b.sentence_index}">
        ★ ${esc(b.label)} <small>p.${b.page_index + 1}</small>
        <button data-bm-del="${esc(b.id)}" title="Delete bookmark">×</button>
      </span>`
    ).join("");
    wrap.querySelectorAll("[data-bm-jump]").forEach((el) => {
      el.addEventListener("click", (e) => {
        if (e.target.closest("[data-bm-del]")) return;
        const [p, pa, s] = el.dataset.bmJump.split(":").map(Number);
        jumpToCoord(p, pa, s, state.playing);
      });
    });
    wrap.querySelectorAll("[data-bm-del]").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        await invoke("narration_call", { method: "narration.delete_bookmark", payload: { bookmark_id: btn.dataset.bmDel } });
        state.session.bookmarks = (state.session.bookmarks || []).filter((x) => x.id !== btn.dataset.bmDel);
        renderBookmarks();
      });
    });
  }

  function renderReader() {
    const box = $("#nar-reader");
    const head = $("#nar-doc-badge");
    const progBar = $("#nar-progress-fill");
    const progTxt = $("#nar-progress-text");
    const ocrBanner = $("#nar-ocr-banner");
    const readerWrap = $("#nar-reader-wrap");
    if (readerWrap) readerWrap.style.display = state.readerEnabled ? "flex" : "none";
    const toggleBtn = $("#nar-reader-toggle");
    if (toggleBtn) toggleBtn.classList.toggle("active", state.readerEnabled);

    if (!state.doc) {
      if (head) head.textContent = "No document loaded";
      if (progBar) progBar.style.width = "0%";
      if (progTxt) progTxt.textContent = "0%";
      if (ocrBanner) ocrBanner.style.display = "none";
      if (box) box.innerHTML = `<div class="muted" style="padding:36px 20px;text-align:center">Attach a <b>PDF, EPUB, PPTX, DOCX, MD, JSON, LaTeX, or TXT</b> file on the left to start listening.<br><small>All processing stays 100% local on your machine.</small></div>`;
      renderBookmarks();
      return;
    }

    const cur = currentItem();
    const totalS = Math.max(1, state.flat.length);
    const pct = Math.min(100, Math.round(((state.flatIdx + (cur ? 1 : 0)) / totalS) * 100));
    if (head) head.textContent = `${state.doc.title} · ${(cur?.page_index ?? 0) + 1}/${state.doc.stats?.page_count || 1} · ${pct}%`;
    if (progBar) progBar.style.width = `${pct}%`;
    if (progTxt) progTxt.textContent = `p.${(cur?.page_index ?? 0) + 1}/${state.doc.stats?.page_count || 1} · ${pct}% · ${fmtDur(state.doc.stats?.est_duration_sec || 0)}`;
    if (ocrBanner) ocrBanner.style.display = state.doc.status === "needs_ocr" ? "flex" : "none";

    if (!box) return;
    box.style.fontSize = `${Math.round(state.fontScale * 100)}%`;
    if (!cur) {
      box.innerHTML = `<div class="muted" style="padding:28px;text-align:center">No speakable text found in this document.</div>`;
      return;
    }

    const pg = state.doc.pages[cur.page_index];
    if (!pg) return;
    const paras = state.readerScope === "page"
      ? (pg.paragraphs || [])
      : (pg.paragraphs || []).filter((p) => p.paragraph_index === cur.paragraph_index);

    const showingTx = state.translateOn && state.targetLang !== (state.doc.detected_lang || "en");
    let html = pg.section_title ? `<div class="nar-section-hdr">${esc(pg.section_title)}</div>` : "";
    for (const para of paras) {
      const cls = para.kind === "heading" ? "nar-para nar-heading" : (para.kind === "code" ? "nar-para nar-code" : "nar-para");
      const txEnt = showingTx ? state.translations.get(para.para_sha256) : null;
      const dispSents = txEnt?.sentences?.length ? txEnt.sentences : (para.sentences || []);
      html += `<p class="${cls}">`;
      for (const s of dispSents) {
        const isActive = para.paragraph_index === cur.paragraph_index && s.sentence_index === cur.sentence_index;
        const isPast = (para.paragraph_index < cur.paragraph_index) || (para.paragraph_index === cur.paragraph_index && s.sentence_index < cur.sentence_index);
        html += `<span class="nar-sent ${isActive ? "active" : (isPast ? "past" : "")}" data-jump="${pg.page_index}:${para.paragraph_index}:${s.sentence_index}">${esc(s.raw_text)}</span> `;
      }
      if (txEnt && state.showOriginal) {
        html += `<br><small class="muted" style="display:block;margin-top:4px;font-size:.82em;opacity:.7">${esc(para.raw_text)}</small>`;
      }
      html += `</p>`;
    }
    box.innerHTML = html;
    box.querySelectorAll("[data-jump]").forEach((el) => {
      el.addEventListener("click", () => {
        const [p, pa, s] = el.dataset.jump.split(":").map(Number);
        jumpToCoord(p, pa, s, true);
      });
    });
    const activeEl = box.querySelector(".nar-sent.active");
    if (activeEl) activeEl.scrollIntoView({ block: "center", behavior: "smooth" });
    renderBookmarks();
  }

  function applySpeedUi() {
    if (audioEl) {
      audioEl.playbackRate = state.speed;
      audioEl.preservesPitch = true;
    }
    const lbl = $("#nar-speed-val");
    if (lbl) lbl.textContent = `${state.speed.toFixed(2)}x`;
    const sl = $("#nar-speed");
    if (sl) sl.value = String(state.speed);
    document.querySelectorAll("[data-nar-spd]").forEach((b) => {
      b.classList.toggle("active", Math.abs(Number(b.dataset.narSpd) - state.speed) < 0.01);
    });
  }

  async function saveSessionNow() {
    if (!invoke || !state.doc) return;
    const cur = currentItem();
    try {
      await invoke("narration_call", {
        method: "narration.save_session",
        payload: {
          doc_id: state.doc.doc_id,
          session: {
            page_index: cur?.page_index ?? 0,
            paragraph_index: cur?.paragraph_index ?? 0,
            sentence_index: cur?.sentence_index ?? 0,
            offset_sec: audioEl?.currentTime || 0,
            para_sha256: cur?.para_sha256 || "",
            speed: state.speed,
            pitch_lock: true,
            target_lang: state.targetLang,
            translate_on: state.translateOn,
            voice_id: state.voiceId || "os_sapi:default",
            reader_enabled: state.readerEnabled,
            reader_scope: state.readerScope,
            font_scale: state.fontScale,
            sentence_pause_ms: state.sentencePauseMs,
            paragraph_pause_ms: state.paragraphPauseMs,
          },
        },
      });
    } catch { /* non-fatal autosave */ }
  }

  async function refreshLibrary() {
    if (!invoke) return;
    const res = await invoke("narration_call", { method: "narration.list_library", payload: {} });
    state.library = res.documents || [];
    renderLibrary();
  }

  async function refreshVoices() {
    if (!invoke) return;
    const res = await invoke("narration_call", { method: "narration.list_voices", payload: {} });
    state.voices = res.voices || [];
    renderVoices();
    const bEl = $("#nar-backends");
    if (bEl && res.backends) {
      const parts = Object.entries(res.backends)
        .filter(([, v]) => v.available)
        .map(([k, v]) => `${k}:${String(v.device || "cpu").toUpperCase()}`);
      bEl.textContent = parts.length ? `Active engines: ${parts.join(" · ")}` : "OS fallback active";
    }
  }

  async function openDocument(docId) {
    if (!invoke) return;
    stopPlayback();
    setStatus("Loading document...");
    try {
      const res = await invoke("narration_call", { method: "narration.get_doc", payload: { doc_id: docId } });
      state.doc = res.doc;
      state.session = res.session || {};
      state.flat = flattenDoc(state.doc);
      state.speed = Number(state.session.speed || 1.0);
      state.voiceId = state.session.voice_id || state.voiceId || (state.voices[0]?.voice_id || "");
      state.targetLang = state.session.target_lang || state.doc.detected_lang || "en";
      state.translateOn = Boolean(state.session.translate_on);
      state.translations.clear();
      state.chunkCache.clear();
      state.readerEnabled = state.session.reader_enabled !== false;
      state.readerScope = state.session.reader_scope || "paragraph";
      state.fontScale = Number(state.session.font_scale || 1.0);
      state.sentencePauseMs = Number(state.session.sentence_pause_ms ?? 180);
      state.paragraphPauseMs = Number(state.session.paragraph_pause_ms ?? 550);
      state.flatIdx = findFlatIndex(state.session.page_index || 0, state.session.paragraph_index || 0, state.session.sentence_index || 0);
      if ($("#nar-pause-sent")) $("#nar-pause-sent").value = String(state.sentencePauseMs);
      if ($("#nar-pause-para")) $("#nar-pause-para").value = String(state.paragraphPauseMs);
      if ($("#nar-scope")) $("#nar-scope").value = state.readerScope;
      if ($("#nar-lang")) $("#nar-lang").value = state.targetLang;
      if ($("#nar-translate")) $("#nar-translate").checked = state.translateOn;
      renderVoices();
      applySpeedUi();
      renderLibrary();
      renderReader();
      setStatus(`Loaded "${state.doc.title}" (${state.flat.length} sentences) — resumed at p.${(currentItem()?.page_index ?? 0) + 1}`);
    } catch (err) {
      setStatus(`Open error: ${err}`, true);
    }
  }

  async function ingestFile(path) {
    if (!invoke || !path) return;
    stopPlayback();
    setStatus(`Parsing ${path.split(/[\\/]/).pop()}...`);
    try {
      const res = await invoke("narration_call", { method: "narration.ingest", payload: { path, options: {} } });
      await refreshLibrary();
      await openDocument(res.doc_id);
      if (res.status === "needs_ocr") {
        setStatus("Scanned PDF detected — OCR is needed before reading aloud (Phase 3).", true);
      } else if (res.warnings?.length) {
        setStatus(`Ready (${res.warnings[0]})`);
      }
    } catch (err) {
      setStatus(`Import error: ${err}`, true);
    }
  }

  async function refreshLanguages() {
    if (!invoke) return;
    try {
      const res = await invoke("narration_call", { method: "narration.list_languages", payload: {} });
      state.languages = res.languages || [];
      const sel = $("#nar-lang");
      if (sel) {
        sel.innerHTML = state.languages.map((l) => `<option value="${esc(l.code)}" ${l.code === state.targetLang ? "selected" : ""}>${esc(l.name)} (${l.code.toUpperCase()})</option>`).join("");
      }
    } catch { /* non-fatal */ }
  }

  async function translateCurrentPage() {
    if (!invoke || !state.doc) return;
    const cur = currentItem();
    const pgIdx = cur?.page_index ?? 0;
    setStatus(`Translating page ${pgIdx + 1} → ${state.targetLang.toUpperCase()} (local NLLB-200)...`);
    try {
      const res = await invoke("narration_call", {
        method: "narration.translate_window",
        payload: { doc_id: state.doc.doc_id, page_index: pgIdx, start_para: 0, count: 40, target_lang: state.targetLang },
      });
      for (const [sha, ent] of Object.entries(res.entries || {})) {
        state.translations.set(sha, ent);
      }
      renderReader();
      setStatus(`Translated ${res.cached_count} paragraph(s) → ${state.targetLang.toUpperCase()} (cached offline).`);
    } catch (err) {
      setStatus(`Translate error: ${err}`, true);
    }
  }

  function requestPrefetchWindow() {
    if (!invoke || !state.doc || !state.flat.length) return;
    const cur = currentItem();
    if (!cur) return;
    invoke("narration_call", {
      method: "narration.synthesize_window",
      payload: {
        gen_id: state.genId,
        doc_id: state.doc.doc_id,
        cursor: { page_index: cur.page_index, paragraph_index: cur.paragraph_index, sentence_index: cur.sentence_index },
        low_watermark: 2,
        high_watermark: 6,
        voice_id: state.voiceId,
        target_lang: state.targetLang,
        translate_on: state.translateOn,
        norm_rules_version: state.doc.norm_rules_version || "1.0",
      },
    }).catch((err) => setStatus(`Synthesis error: ${err}`, true));
  }

  async function playCurrentSentence() {
    if (!state.doc || !state.flat.length) return;
    const cur = currentItem();
    if (!cur) return;
    const key = coordKey(cur.page_index, cur.paragraph_index, cur.sentence_index);
    const cached = state.chunkCache.get(key);
    renderReader();
    updatePlayBtn();

    if (cached && convertFileSrc) {
      audioEl.src = convertFileSrc(cached.wav_path);
      audioEl.playbackRate = state.speed;
      audioEl.preservesPitch = true;
      try {
        await audioEl.play();
        const devTag = cached.device ? ` · ${String(cached.device).toUpperCase()}` : "";
        setStatus(`Playing p.${cur.page_index + 1} · ${cached.cache_hit ? "cache hit" : `${cached.backend}${devTag}`}`);
      } catch (err) {
        setStatus(`Playback error: ${err}`, true);
      }
      // Keep sliding lookahead warm when approaching low watermark
      let ahead = 0;
      for (let i = 1; i <= 3; i++) {
        const nx = state.flat[state.flatIdx + i];
        if (nx && state.chunkCache.has(coordKey(nx.page_index, nx.paragraph_index, nx.sentence_index))) ahead++;
      }
      if (ahead < 2) requestPrefetchWindow();
      return;
    }

    setStatus(`Synthesizing sentence ${state.flatIdx + 1}/${state.flat.length}...`);
    requestPrefetchWindow();
  }

  function updatePlayBtn() {
    const b = $("#nar-play");
    if (b) b.textContent = state.playing ? "⏸ Pause" : "▶ Play";
  }

  function togglePlayPause() {
    if (!state.doc || !state.flat.length) return;
    clearTimeout(state.pauseTimer);
    if (state.playing) {
      state.playing = false;
      audioEl.pause();
      saveSessionNow();
      setStatus("Paused — place saved.");
      updatePlayBtn();
      return;
    }
    state.playing = true;
    state.genId += 1;
    updatePlayBtn();
    if (audioEl.src && audioEl.paused && audioEl.currentTime > 0 && !audioEl.ended) {
      audioEl.playbackRate = state.speed;
      audioEl.preservesPitch = true;
      audioEl.play().catch(() => playCurrentSentence());
      return;
    }
    playCurrentSentence();
  }

  function stopPlayback() {
    clearTimeout(state.pauseTimer);
    state.playing = false;
    state.genId += 1;
    audioEl.pause();
    audioEl.removeAttribute("src");
    audioEl.load();
    invoke?.("narration_call", { method: "narration.cancel", payload: { gen_id: state.genId } }).catch(() => {});
    saveSessionNow();
    updatePlayBtn();
  }

  function jumpToIndex(idx, autoPlay) {
    if (!state.flat.length) return;
    clearTimeout(state.pauseTimer);
    const clamped = Math.max(0, Math.min(state.flat.length - 1, idx));
    state.flatIdx = clamped;
    state.genId += 1;
    audioEl.pause();
    audioEl.removeAttribute("src");
    invoke?.("narration_call", { method: "narration.cancel", payload: { gen_id: state.genId } }).catch(() => {});
    state.playing = Boolean(autoPlay);
    renderReader();
    updatePlayBtn();
    saveSessionNow();
    if (state.playing) playCurrentSentence();
  }

  function jumpToCoord(page, para, sent, autoPlay) {
    jumpToIndex(findFlatIndex(page, para, sent), autoPlay);
  }

  function stepSentence(delta) {
    if (!state.flat.length) return;
    if (delta < 0 && audioEl.currentTime > 1.5) {
      audioEl.currentTime = 0;
      return;
    }
    jumpToIndex(state.flatIdx + delta, state.playing);
  }

  function stepParagraph(delta) {
    if (!state.flat.length) return;
    const cur = currentItem();
    if (delta < 0) {
      if (cur.sentence_index > 0) {
        jumpToCoord(cur.page_index, cur.paragraph_index, 0, state.playing);
        return;
      }
      let i = state.flatIdx - 1;
      while (i >= 0 && state.flat[i].page_index === cur.page_index && state.flat[i].paragraph_index === cur.paragraph_index) i--;
      if (i >= 0) {
        const prevP = state.flat[i];
        jumpToCoord(prevP.page_index, prevP.paragraph_index, 0, state.playing);
      }
    } else {
      let i = state.flatIdx + 1;
      while (i < state.flat.length && state.flat[i].page_index === cur.page_index && state.flat[i].paragraph_index === cur.paragraph_index) i++;
      if (i < state.flat.length) jumpToIndex(i, state.playing);
    }
  }

  // Audio end -> dynamic silence gap (NOT baked into WAV cache!) -> advance
  audioEl?.addEventListener("ended", () => {
    if (!state.playing) return;
    const cur = currentItem();
    if (state.flatIdx + 1 >= state.flat.length) {
      state.playing = false;
      updatePlayBtn();
      saveSessionNow();
      setStatus("Finished document.");
      return;
    }
    const gap = cur?.is_paragraph_end ? state.paragraphPauseMs : state.sentencePauseMs;
    state.pauseTimer = setTimeout(() => {
      if (!state.playing) return;
      state.flatIdx += 1;
      playCurrentSentence();
    }, Math.max(0, gap));
  });

  // Listen for streaming chunk_ready / progress events from persistent worker
  if (listen) {
    listen("narration://event", (ev) => {
      const { method, payload } = ev.payload || {};
      if (method === "narration.chunk_ready" && payload) {
        if (payload.gen_id !== state.genId) return; // stale guard (INV-NAR-06)
        const key = coordKey(payload.page_index, payload.paragraph_index, payload.sentence_index);
        state.chunkCache.set(key, payload);
        const cur = currentItem();
        if (state.playing && cur && key === coordKey(cur.page_index, cur.paragraph_index, cur.sentence_index) && audioEl.paused) {
          playCurrentSentence();
        }
      } else if (method === "narration.translation_ready" && payload?.para_sha256) {
        state.translations.set(payload.para_sha256, { translated_text: payload.translated_text, sentences: payload.sentences });
        renderReader();
      } else if (method === "narration.chunk_error" && payload?.gen_id === state.genId) {
        setStatus(`Chunk error: ${payload.message}`, true);
      } else if (method === "narration.progress" && payload) {
        setStatus(`${payload.message} (${payload.pct}%)`);
      }
    });
  }

  // Autosave cursor every 3s while playing + on window close
  state.saveTimer = setInterval(() => { if (state.playing) saveSessionNow(); }, 3000);
  window.addEventListener("beforeunload", () => { saveSessionNow(); });

  // UI Event Bindings
  $("#nar-attach")?.addEventListener("click", async () => {
    const p = await invoke?.("pick_narration_doc");
    if (p) ingestFile(p);
  });
  $("#nar-play")?.addEventListener("click", togglePlayPause);
  $("#nar-stop")?.addEventListener("click", stopPlayback);
  $("#nar-prev-sent")?.addEventListener("click", () => stepSentence(-1));
  $("#nar-next-sent")?.addEventListener("click", () => stepSentence(1));
  $("#nar-prev-para")?.addEventListener("click", () => stepParagraph(-1));
  $("#nar-next-para")?.addEventListener("click", () => stepParagraph(1));

  $("#nar-speed")?.addEventListener("input", (e) => {
    state.speed = Number(e.target.value);
    applySpeedUi();
    saveSessionNow(); // ZERO re-synthesis (INV-NAR-12)!
  });
  document.querySelectorAll("[data-nar-spd]").forEach((b) => {
    b.addEventListener("click", () => {
      state.speed = Number(b.dataset.narSpd);
      applySpeedUi();
      saveSessionNow();
    });
  });
  $("#nar-vol")?.addEventListener("input", (e) => {
    const v = Number(e.target.value);
    audioEl.volume = v;
    audioEl.muted = v === 0;
    $("#nar-mute").textContent = v === 0 ? "🔇" : (v < 0.5 ? "🔉" : "🔊");
  });
  $("#nar-mute")?.addEventListener("click", () => {
    audioEl.muted = !audioEl.muted;
    $("#nar-mute").textContent = audioEl.muted ? "🔇" : "🔊";
  });
  $("#nar-pause-sent")?.addEventListener("change", (e) => { state.sentencePauseMs = Number(e.target.value); saveSessionNow(); });
  $("#nar-pause-para")?.addEventListener("change", (e) => { state.paragraphPauseMs = Number(e.target.value); saveSessionNow(); });

  $("#nar-voice")?.addEventListener("change", (e) => {
    state.voiceId = e.target.value;
    state.genId += 1;
    state.chunkCache.clear();
    saveSessionNow();
    if (state.playing) playCurrentSentence();
  });
  $("#nar-lang")?.addEventListener("change", (e) => {
    state.targetLang = e.target.value;
    state.translations.clear();
    state.chunkCache.clear();
    state.genId += 1;
    saveSessionNow();
    if (state.translateOn) translateCurrentPage();
    renderReader();
  });
  $("#nar-translate")?.addEventListener("change", (e) => {
    state.translateOn = e.target.checked;
    state.chunkCache.clear();
    state.genId += 1;
    saveSessionNow();
    if (state.translateOn) translateCurrentPage();
    renderReader();
  });
  $("#nar-show-orig")?.addEventListener("change", (e) => {
    state.showOriginal = e.target.checked;
    renderReader();
  });
  $("#nar-translate-page")?.addEventListener("click", () => {
    state.translateOn = true;
    if ($("#nar-translate")) $("#nar-translate").checked = true;
    saveSessionNow();
    translateCurrentPage();
  });
  $("#nar-run-ocr")?.addEventListener("click", async () => {
    if (!invoke || !state.doc) return;
    setStatus("Running offline local OCR...");
    try {
      const res = await invoke("narration_call", { method: "narration.run_ocr", payload: { doc_id: state.doc.doc_id } });
      state.doc = res.doc;
      state.flat = flattenDoc(state.doc);
      state.flatIdx = 0;
      renderReader();
      setStatus(`OCR finished (${state.flat.length} sentences extracted).`);
    } catch (err) {
      setStatus(`OCR unavailable: ${err}`, true);
    }
  });
  $("#nar-reader-toggle")?.addEventListener("click", () => {
    state.readerEnabled = !state.readerEnabled;
    renderReader();
    saveSessionNow();
  });
  $("#nar-scope")?.addEventListener("change", (e) => {
    state.readerScope = e.target.value;
    renderReader();
    saveSessionNow();
  });
  $("#nar-font-dec")?.addEventListener("click", () => { state.fontScale = Math.max(0.8, Number((state.fontScale - 0.1).toFixed(2))); renderReader(); saveSessionNow(); });
  $("#nar-font-inc")?.addEventListener("click", () => { state.fontScale = Math.min(2.0, Number((state.fontScale + 0.1).toFixed(2))); renderReader(); saveSessionNow(); });

  $("#nar-add-bm")?.addEventListener("click", async () => {
    const cur = currentItem();
    if (!invoke || !state.doc || !cur) return;
    const label = prompt("Bookmark name:", cur.raw_text.slice(0, 42));
    if (label === null) return;
    const res = await invoke("narration_call", {
      method: "narration.add_bookmark",
      payload: {
        doc_id: state.doc.doc_id,
        label: label.trim() || `Page ${cur.page_index + 1}`,
        page_index: cur.page_index,
        paragraph_index: cur.paragraph_index,
        sentence_index: cur.sentence_index,
        para_sha256: cur.para_sha256,
        raw_preview: cur.raw_text,
      },
    });
    state.session.bookmarks = [...(state.session.bookmarks || []), res.bookmark];
    renderBookmarks();
  });

  // Voice cloning modal
  $("#nar-open-clone")?.addEventListener("click", () => { $("#nar-clone-modal").style.display = "flex"; });
  $("#nar-clone-cancel")?.addEventListener("click", () => { $("#nar-clone-modal").style.display = "none"; });
  $("#nar-clone-pick")?.addEventListener("click", async () => {
    const p = await invoke?.("pick_voice_sample");
    if (p) $("#nar-clone-path").value = p;
  });
  $("#nar-clone-save")?.addEventListener("click", async () => {
    const consent = $("#nar-clone-consent").checked;
    if (!consent) { setStatus("You must attest voice sample consent before cloning.", true); return; }
    try {
      const res = await invoke("narration_call", {
        method: "narration.register_voice",
        payload: {
          display_name: $("#nar-clone-name").value.trim(),
          ref_audio_path: $("#nar-clone-path").value.trim(),
          ref_text: $("#nar-clone-reftext").value.trim(),
          languages: [$("#nar-clone-lang").value || "en"],
          consent_attested: true,
        },
      });
      $("#nar-clone-modal").style.display = "none";
      await refreshVoices();
      state.voiceId = res.voice.voice_id;
      renderVoices();
      setStatus(`Registered local voice "${res.voice.display_name}" (ready for F5-TTS in Phase 2).`);
    } catch (err) {
      setStatus(`Clone error: ${err}`, true);
    }
  });

  // One-click voice preview (does not move reading cursor/bookmark)
  $("#nar-preview-voice")?.addEventListener("click", async () => {
    if (!invoke || !convertFileSrc) return;
    setStatus("Generating voice preview...");
    try {
      const res = await invoke("narration_call", {
        method: "narration.preview_voice",
        payload: { voice_id: state.voiceId || null },
      });
      audioEl.src = convertFileSrc(res.wav_path);
      audioEl.playbackRate = state.speed;
      audioEl.preservesPitch = true;
      await audioEl.play();
      setStatus(`Previewing ${res.backend} (${String(res.device || "cpu").toUpperCase()})`);
    } catch (err) {
      setStatus(`Preview error: ${err}`, true);
    }
  });

  async function sendToRenderStudio(scope) {
    if (!invoke || !state.doc) return;
    const cur = currentItem();
    if (!cur) return;
    setStatus(`Building ${scope} clip for Render Studio...`);
    try {
      const res = await invoke("narration_call", {
        method: "narration.export_clip_project",
        payload: {
          doc_id: state.doc.doc_id,
          scope,
          page_index: cur.page_index,
          paragraph_index: cur.paragraph_index,
          voice_id: state.voiceId,
          target_lang: state.targetLang,
          translate_on: state.translateOn,
          sentence_pause_ms: state.sentencePauseMs,
          paragraph_pause_ms: state.paragraphPauseMs,
        },
      });
      setStatus(`Sent ${scope} (${fmtDur(res.duration_sec)}) to Render Studio.`);
      onSendToRender?.(res);
    } catch (err) {
      setStatus(`Send error: ${err}`, true);
    }
  }
  $("#nar-send-para")?.addEventListener("click", () => sendToRenderStudio("paragraph"));
  $("#nar-send-page")?.addEventListener("click", () => sendToRenderStudio("page"));

  // Export M4B (Chapters) / MP3 / WAV
  $("#nar-export")?.addEventListener("click", async () => {
    if (!invoke || !state.doc) return;
    const fmt = $("#nar-export-fmt")?.value || "m4b";
    setStatus(`Exporting audiobook ${fmt.toUpperCase()}...`);
    try {
      const res = await invoke("narration_call", {
        method: "narration.export_audio",
        payload: {
          doc_id: state.doc.doc_id,
          voice_id: state.voiceId,
          target_lang: state.targetLang,
          format: fmt,
          speed: state.speed,
          sentence_pause_ms: state.sentencePauseMs,
          paragraph_pause_ms: state.paragraphPauseMs,
        },
      });
      const chNote = fmt === "m4b" ? ` · ${res.chapters} chapter(s)` : "";
      setStatus(`Exported ${res.output_path} (${fmtDur(res.duration_sec)}${chNote}, filter=${res.speed_filter})`);
    } catch (err) {
      setStatus(`Export error: ${err}`, true);
    }
  });

  // Split reset scopes
  $("#nar-reset-cache")?.addEventListener("click", async () => {
    const res = await invoke?.("narration_call", { method: "narration.reset", payload: { scope: "purge_cache", confirmed: true } });
    state.chunkCache.clear();
    setStatus(`Purged ${res?.removed_count ?? 0} cached audio file(s). Voices & documents untouched.`);
  });
  $("#nar-reset-sessions")?.addEventListener("click", async () => {
    if (!confirm("Reset all bookmarks and reading positions? Your documents and voices stay safe.")) return;
    await invoke?.("narration_call", { method: "narration.reset", payload: { scope: "reset_sessions", confirmed: true } });
    if (state.doc) await openDocument(state.doc.doc_id);
    setStatus("Bookmarks and reading positions reset.");
  });

  // Quick one-off text read (preserves legacy quick narration UX)
  $("#btn-narrate")?.addEventListener("click", async () => {
    const txt = ($("#narrate-text")?.value || "").trim();
    if (!txt || !invoke) return;
    setStatus("Generating quick narration...");
    try {
      const res = await invoke("run_narration", { payload: { text: txt } });
      setStatus(`Saved quick clip: ${res.output_path}`);
    } catch (err) {
      setStatus(`Error: ${err}`, true);
    }
  });

  // Keyboard shortcuts (ignore focus in text inputs; Esc x2 always stops!)
  window.addEventListener("keydown", (e) => {
    if (!root.classList.contains("active")) return;
    if (e.key === "Escape") {
      const now = Date.now();
      if (now - state.lastEscAt < 450) { stopPlayback(); setStatus("Emergency stop (Esc×2)."); }
      state.lastEscAt = now;
      return;
    }
    const tag = (document.activeElement?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    if (e.code === "Space") { e.preventDefault(); togglePlayPause(); }
    else if (e.key === "ArrowLeft" && e.shiftKey) { e.preventDefault(); stepParagraph(-1); }
    else if (e.key === "ArrowRight" && e.shiftKey) { e.preventDefault(); stepParagraph(1); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); stepSentence(-1); }
    else if (e.key === "ArrowRight") { e.preventDefault(); stepSentence(1); }
    else if (e.key === "[") { state.speed = Math.max(0.5, Number((state.speed - 0.1).toFixed(2))); applySpeedUi(); saveSessionNow(); }
    else if (e.key === "]") { state.speed = Math.min(3.0, Number((state.speed + 0.1).toFixed(2))); applySpeedUi(); saveSessionNow(); }
    else if (e.key.toLowerCase() === "r") { state.readerEnabled = !state.readerEnabled; renderReader(); saveSessionNow(); }
    else if (e.key.toLowerCase() === "b") { $("#nar-add-bm")?.click(); }
  });

  // Initial load
  if (invoke) {
    Promise.all([refreshVoices(), refreshLanguages(), refreshLibrary()]).catch((err) => setStatus(`Init error: ${err}`, true));
  }
  renderReader();
  return { ingestFile, refreshLibrary };
}
