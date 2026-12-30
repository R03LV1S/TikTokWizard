// TikTok Wizard V2 — 2027 Render Studio
// Real-time Web Audio 64/128-band Log-FFT + Idle Demo Pulse + 1:1 WYSIWYG Retina Canvas Compositor

const DEFAULT_CFG = {
  schema_version: 1,
  preset: "emerald_plasma",
  background: {
    mode: "twin_aurora", path: null, fit_mode: "blur_pad",
    color1: "#39ff14", color2: "#00ffaa", bg_color: "#020603",
    blur: 18, brightness: 0.72, saturation: 1.15, intensity: 1.05, speed: 1.0,
    ken_burns: 1.08, beat_zoom: 0.025, beat_shake: 4,
  },
  particles: {
    type: "spores", color: "#66ff22", color2: "#d4ff7a",
    count: 150, size: 1.0, speed: 0.9, opacity: 0.9, beat_pulse: 0.75,
  },
  visualizer: {
    type: "glow_wave", color1: "#39ff14", color2: "#d4ff33", opacity: 0.96,
    bands: 64, freq_range: "full", amplitude: 190, thickness: 5, gap: 4,
    radius: 250, rotation: 0, x: 0.5, y: 0.85, glow: 22, glow_strength: 1.4,
    sensitivity: 1.2, smoothing: 0.72, floor_reflection: true, under_fill: true,
    mirror: true, inward: false,
  },
  lyrics: {
    style: "neon_glow", font: "Segoe UI", font_size: 76, bold: true, italic: false,
    casing: "as_is", letter_spacing: 0, word_spacing: 12,
    base_color: "#d8e4dc", highlight_color: "#7dff33", past_color: "#ffffff",
    pill_color: "#28c818", outline_color: "#000000", outline_width: 5,
    shadow_depth: 4, glow: 20, pop_scale: 1.22, max_width_pct: 88,
    x: 0.5, y: 0.52, show_next_line: true,
  },
  overlays: {
    cover_enabled: false, cover_path: null, cover_shape: "vinyl", cover_size: 340,
    cover_x: 0.5, cover_y: 0.27, cover_spin_rpm: 12, cover_beat_pulse: 0.05,
    cover_border: 4, cover_border_color: "#39ff14",
    title_text: "", artist_text: "", show_metadata: false,
    progress_enabled: true, progress_y: 0.905, progress_width: 0.72,
    progress_color: "#39ff14", show_timecodes: true,
    handle_text: "", handle_anchor: "bot_right", handle_x: 0.94, handle_y: 0.875,
    handle_size: 26, handle_color: "#e8f5ea", handle_opacity: 0.82,
    safety_pad_opacity: 0.65, safety_pad_height: 0.09,
    vignette: 0.54, beat_flash: 0.08, chromatic_aberration: 2,
    scanlines: 0, letterbox: 0, grain: 0.03,
    tint_color: "#39ff14", tint_strength: 0, fade_in: 0.6, fade_out: 1.0,
  },
  export: {
    resolution: "1080x1920", fps: 30, crf: 18, encoder: "auto",
    audio_speed: 1.0, bass_boost_db: 0, reverb_pct: 0, loudnorm: true,
    trim_start: 0, trim_duration: null, fade_in_audio: 0.25, fade_out_audio: 0.6,
  },
};

const TEMPLATES = [
  { id: "emerald_plasma", name: "Emerald Plasma", tag: "Aurora + Floor Wave", sw: ["#39ff14", "#00ffaa"], patch: {
    background: { mode: "twin_aurora", color1: "#39ff14", color2: "#00ffaa", bg_color: "#020603", intensity: 1.05 },
    particles: { type: "spores", color: "#66ff22", color2: "#d4ff7a", count: 150, beat_pulse: 0.75 },
    visualizer: { type: "glow_wave", color1: "#39ff14", color2: "#d4ff33", floor_reflection: true, under_fill: true, y: 0.85, glow: 24 },
    lyrics: { style: "neon_glow", highlight_color: "#7dff33", glow: 20, y: 0.52 },
    overlays: { cover_enabled: false, progress_color: "#39ff14", cover_border_color: "#39ff14", vignette: 0.54, chromatic_aberration: 2 },
  }},
  { id: "cyber_radial", name: "Cyber Radial", tag: "3D Grid + Circle", sw: ["#00f0ff", "#ff00e5"], patch: {
    background: { mode: "cyber_grid", color1: "#00f0ff", color2: "#ff00e5", bg_color: "#060412", intensity: 1.0 },
    particles: { type: "neon_stars", color: "#00f0ff", color2: "#ff2df7", count: 110, beat_pulse: 0.8 },
    visualizer: { type: "circle", color1: "#00f0ff", color2: "#ff00e5", x: 0.5, y: 0.34, radius: 220, amplitude: 150, glow: 20 },
    lyrics: { style: "word_pop", highlight_color: "#00f0ff", y: 0.66, glow: 18 },
    overlays: { cover_enabled: true, cover_shape: "circle", cover_size: 360, cover_y: 0.34, cover_border_color: "#00f0ff", progress_color: "#00f0ff" },
  }},
  { id: "phonk_drift", name: "Phonk Drift", tag: "Mirror + Shake + RGB", sw: ["#ff1e3c", "#ffffff"], patch: {
    background: { mode: "nebula", color1: "#ff1e3c", color2: "#6b0014", bg_color: "#090204", beat_zoom: 0.05, beat_shake: 12 },
    particles: { type: "radial_burst", color: "#ff2a4d", color2: "#ff9e2c", count: 160, beat_pulse: 1.4 },
    visualizer: { type: "mirror", color1: "#ff1e3c", color2: "#ffffff", y: 0.5, amplitude: 260, thickness: 10, glow: 24 },
    lyrics: { style: "word_bounce", casing: "upper", font: "Impact", font_size: 84, highlight_color: "#ff2a4d", y: 0.24, pop_scale: 1.32 },
    overlays: { cover_enabled: false, chromatic_aberration: 7, beat_flash: 0.22, letterbox: 0.07, grain: 0.08, progress_color: "#ff2a4d" },
  }},
  { id: "viral_pill_pop", name: "Viral Pill Pop", tag: "TikTok Pill Highlight", sw: ["#ff2d6f", "#25f4ee"], patch: {
    background: { mode: "nebula", color1: "#ff2d6f", color2: "#25f4ee", bg_color: "#07060f", intensity: 0.9 },
    particles: { type: "bokeh_dust", color: "#25f4ee", color2: "#ff2d6f", count: 55, size: 1.4, beat_pulse: 0.5 },
    visualizer: { type: "bars", color1: "#ff2d6f", color2: "#25f4ee", y: 0.86, amplitude: 170, thickness: 8, glow: 16 },
    lyrics: { style: "pill_box", pill_color: "#ff2d6f", highlight_color: "#ffffff", base_color: "#f0f4ff", y: 0.52, pop_scale: 1.15 },
    overlays: { cover_enabled: false, progress_color: "#25f4ee", vignette: 0.42 },
  }},
  { id: "lofi_vinyl", name: "Lo-Fi Vinyl", tag: "Spinning Disc + Warm", sw: ["#ffd28a", "#ff8f5c"], patch: {
    background: { mode: "gradient", color1: "#2d1f36", color2: "#0e0c14", bg_color: "#0b0910", beat_zoom: 0.01, beat_shake: 0 },
    particles: { type: "fireflies", color: "#ffd28a", color2: "#ff9955", count: 65, speed: 0.45, beat_pulse: 0.25 },
    visualizer: { type: "dual_wave", color1: "#ffd28a", color2: "#ff8f5c", y: 0.84, amplitude: 130, thickness: 4, glow: 18 },
    lyrics: { style: "word_highlight", highlight_color: "#ffd28a", base_color: "#e8ddd0", past_color: "#fff5e8", y: 0.62, glow: 10 },
    overlays: { cover_enabled: true, cover_shape: "vinyl", cover_size: 380, cover_y: 0.30, cover_spin_rpm: 16, cover_border_color: "#ffd28a", grain: 0.08, scanlines: 0.06, tint_color: "#ffae66", tint_strength: 0.08, progress_color: "#ffd28a" },
  }},
  { id: "hyperpop_nova", name: "Hyperpop Nova", tag: "Starburst + Sparks", sw: ["#ff2df7", "#00f6ff"], patch: {
    background: { mode: "twin_aurora", color1: "#ff2df7", color2: "#25f4ee", bg_color: "#080312", intensity: 1.2, speed: 1.6 },
    particles: { type: "radial_burst", color: "#ff40f0", color2: "#00fff2", count: 140, beat_pulse: 1.2 },
    visualizer: { type: "starburst", color1: "#ff2df7", color2: "#00f6ff", x: 0.5, y: 0.34, radius: 180, amplitude: 170, glow: 26 },
    lyrics: { style: "neon_glow", casing: "upper", highlight_color: "#ff5ef7", glow: 24, y: 0.64, pop_scale: 1.28 },
    overlays: { cover_enabled: false, chromatic_aberration: 5, beat_flash: 0.14, progress_color: "#ff2df7" },
  }},
  { id: "minimal_glass", name: "Minimal Glass", tag: "Ring + Clean Type", sw: ["#ffffff", "#9ecbff"], patch: {
    background: { mode: "gradient", color1: "#18202c", color2: "#07090d", bg_color: "#06080b", beat_zoom: 0.008, beat_shake: 0 },
    particles: { type: "none" },
    visualizer: { type: "ring", color1: "#ffffff", color2: "#9ecbff", x: 0.5, y: 0.33, radius: 210, amplitude: 65, thickness: 3, glow: 12 },
    lyrics: { style: "underline", highlight_color: "#ffffff", base_color: "#a8b3c2", outline_width: 0, shadow_depth: 6, y: 0.64 },
    overlays: { cover_enabled: true, cover_shape: "rounded", cover_size: 310, cover_y: 0.33, cover_border: 2, cover_border_color: "#ffffff", progress_color: "#9ecbff", vignette: 0.38 },
  }},
  { id: "inferno_ember", name: "Inferno Ember", tag: "LED EQ + Embers", sw: ["#ff3b00", "#ffd60a"], patch: {
    background: { mode: "twin_aurora", color1: "#ff5500", color2: "#ffb700", bg_color: "#0b0301", intensity: 1.15 },
    particles: { type: "rising_embers", color: "#ff5e00", color2: "#ffe066", count: 155, speed: 1.35, beat_pulse: 1.0 },
    visualizer: { type: "segmented_bars", color1: "#ff3b00", color2: "#ffd60a", y: 0.86, amplitude: 200, thickness: 10, glow: 18 },
    lyrics: { style: "word_pop", highlight_color: "#ffb703", past_color: "#ffffff", y: 0.50, glow: 18 },
    overlays: { cover_enabled: false, beat_flash: 0.12, progress_color: "#ff8800", vignette: 0.58 },
  }},
  { id: "arctic_ribbon", name: "Arctic Ribbon", tag: "Snow + Neon Ribbon", sw: ["#00e5ff", "#9b5de5"], patch: {
    background: { mode: "nebula", color1: "#00d4ff", color2: "#6c63ff", bg_color: "#030712", intensity: 0.95 },
    particles: { type: "cinematic_snow", color: "#e0f7ff", color2: "#80e5ff", count: 120, speed: 0.85, beat_pulse: 0.3 },
    visualizer: { type: "curved_ribbon", color1: "#00e5ff", color2: "#9b5de5", y: 0.82, amplitude: 180, thickness: 5, glow: 22 },
    lyrics: { style: "word_highlight", highlight_color: "#7ce8ff", base_color: "#cfdbe8", y: 0.50, glow: 14 },
    overlays: { cover_enabled: false, progress_color: "#00d4ff", vignette: 0.45 },
  }},
  { id: "golden_ballad", name: "Golden Ballad", tag: "Bokeh + Center Flower", sw: ["#ffd166", "#c77dff"], patch: {
    background: { mode: "nebula", color1: "#ffb800", color2: "#8a4fff", bg_color: "#08050d", intensity: 0.88 },
    particles: { type: "bokeh_dust", color: "#ffd166", color2: "#ffefc2", count: 70, size: 1.5, speed: 0.55, beat_pulse: 0.45 },
    visualizer: { type: "center_flower", color1: "#ffd166", color2: "#c77dff", x: 0.5, y: 0.34, radius: 170, amplitude: 140, glow: 20 },
    lyrics: { style: "neon_glow", highlight_color: "#ffd166", base_color: "#e6e0f0", y: 0.65, glow: 16 },
    overlays: { cover_enabled: false, progress_color: "#ffd166", vignette: 0.55 },
  }},
  // Speech / Narration Studio Profile Presets (calm, zero shake/flash, high caption legibility)
  { id: "clean_storytime", profile: "speech", name: "Clean Storytime", tag: "Speech · Pill Captions", sw: ["#25f4ee", "#0ea5e9"], patch: {
    background: { mode: "gradient", color1: "#111827", color2: "#05070d", bg_color: "#05070d", beat_zoom: 0, beat_shake: 0, ken_burns: 1.04 },
    particles: { type: "none" },
    visualizer: { type: "glow_wave", color1: "#25f4ee", color2: "#60a5fa", y: 0.90, amplitude: 75, thickness: 4, glow: 12, glow_strength: 0.8, floor_reflection: false, under_fill: true, sensitivity: 1.1 },
    lyrics: { style: "pill_box", font: "Segoe UI", font_size: 70, pill_color: "#0ea5e9", highlight_color: "#ffffff", base_color: "#e5e7eb", past_color: "#9ca3af", y: 0.50, pop_scale: 1.08, glow: 0 },
    overlays: { cover_enabled: false, progress_enabled: true, progress_color: "#25f4ee", vignette: 0.35, beat_flash: 0, chromatic_aberration: 0, grain: 0 },
  }},
  { id: "editorial_explainer", profile: "speech", name: "Editorial Explainer", tag: "Speech · Clean Underline", sw: ["#f8fafc", "#38bdf8"], patch: {
    background: { mode: "gradient", color1: "#1b2028", color2: "#0c0f14", bg_color: "#0c0f14", beat_zoom: 0, beat_shake: 0, ken_burns: 1.05 },
    particles: { type: "none" },
    visualizer: { type: "none" },
    lyrics: { style: "underline", font: "Segoe UI", font_size: 68, highlight_color: "#f8fafc", base_color: "#94a3b8", past_color: "#e2e8f0", outline_width: 0, shadow_depth: 4, y: 0.48, glow: 0 },
    overlays: { cover_enabled: false, progress_enabled: true, progress_color: "#38bdf8", vignette: 0.28, beat_flash: 0, chromatic_aberration: 0, grain: 0.01 },
  }},
  { id: "warm_audiobook", profile: "speech", name: "Warm Audiobook", tag: "Speech · Serif + Fireflies", sw: ["#ffd28a", "#c97a3d"], patch: {
    background: { mode: "gradient", color1: "#291c12", color2: "#0d0906", bg_color: "#0d0906", beat_zoom: 0, beat_shake: 0, ken_burns: 1.03 },
    particles: { type: "fireflies", color: "#ffd28a", color2: "#ffab5c", count: 42, speed: 0.35, beat_pulse: 0 },
    visualizer: { type: "dual_wave", color1: "#ffd28a", color2: "#c97a3d", y: 0.88, amplitude: 60, thickness: 3.5, glow: 10, glow_strength: 0.7, sensitivity: 1.0 },
    lyrics: { style: "word_highlight", font: "Georgia", font_size: 66, highlight_color: "#ffd28a", base_color: "#d6c8b8", past_color: "#f5ece0", outline_width: 0, shadow_depth: 5, y: 0.50, glow: 0 },
    overlays: { cover_enabled: false, progress_enabled: true, progress_color: "#ffd28a", vignette: 0.48, beat_flash: 0, chromatic_aberration: 0, grain: 0.04, tint_color: "#ffb366", tint_strength: 0.05 },
  }},
  { id: "bold_facts_hook", profile: "speech", name: "Bold Facts / Hook", tag: "Speech · High-Contrast Pop", sw: ["#facc15", "#fb923c"], patch: {
    background: { mode: "solid", bg_color: "#090d16", beat_zoom: 0, beat_shake: 0, ken_burns: 1.0 },
    particles: { type: "none" },
    visualizer: { type: "bars", color1: "#facc15", color2: "#fb923c", y: 0.94, amplitude: 70, thickness: 8, glow: 6, glow_strength: 0.6, sensitivity: 1.0 },
    lyrics: { style: "word_pop", casing: "upper", font: "Impact", font_size: 78, highlight_color: "#facc15", base_color: "#ffffff", past_color: "#cbd5e1", outline_width: 5, y: 0.46, pop_scale: 1.14, glow: 0 },
    overlays: { cover_enabled: false, progress_enabled: true, progress_color: "#facc15", vignette: 0.30, beat_flash: 0, chromatic_aberration: 0, grain: 0 },
  }},
];

const VIZ_STYLES = [
  ["glow_wave", "Glow Wave (Spline + Floor)"], ["dual_wave", "Dual Phase Wave"], ["curved_ribbon", "Curved Neon Ribbon"],
  ["bars", "Spectrum Bars"], ["mirror", "Stereo Mirror Bars"], ["segmented_bars", "LED Segmented EQ"],
  ["peak_dots", "Peak Hold Dots"], ["sound_pillows", "Floating Sound Pillows"], ["crosshair_bars", "Crosshair Center Bars"],
  ["circle", "Radial Circle Bars"], ["ring", "Smooth Radial Ring"], ["dots", "Orbital Radial Dots"],
  ["radial_rays", "High-Density Radial Rays"], ["polygon_mesh", "Polygon Mesh Lattice"],
  ["center_flower", "Center Flower Petals"], ["starburst", "Dynamic Starburst"], ["none", "None"],
];

const deepClone = (o) => JSON.parse(JSON.stringify(o));
const num = (v, d = 0) => (v === null || v === undefined || v === "" || Number.isNaN(Number(v))) ? d : Number(v);
const deepMerge = (base, over) => {
  const out = deepClone(base);
  if (!over || typeof over !== "object") return out;
  for (const [k, v] of Object.entries(over)) {
    if (v && typeof v === "object" && !Array.isArray(v) && out[k] && typeof out[k] === "object") {
      out[k] = deepMerge(out[k], v);
    } else if (v !== undefined) {
      out[k] = deepClone(v);
    }
  }
  return out;
};
const hexRgb = (hex) => {
  const s = String(hex || "#ffffff").replace("#", "");
  const f = s.length === 3 ? s.split("").map((c) => c + c).join("") : s.padEnd(6, "0");
  return [parseInt(f.slice(0, 2), 16) || 0, parseInt(f.slice(2, 4), 16) || 0, parseInt(f.slice(4, 6), 16) || 0];
};
const fmtClock = (sec) => {
  const s = Math.max(0, Number(sec) || 0);
  return `${Math.floor(s / 60)}:${(s % 60).toFixed(2).padStart(5, "0")}`;
};
const applyCasing = (txt, c) => c === "upper" ? txt.toUpperCase() : c === "lower" ? txt.toLowerCase() : c === "title" ? txt.replace(/\b\w/g, (m) => m.toUpperCase()) : txt;
const parseRes = (r) => {
  const m = String(r || "1080x1920").match(/(\d+)x(\d+)/);
  return m ? [Number(m[1]), Number(m[2])] : [1080, 1920];
};

export function initRenderStudio({ invoke, convertFileSrc, listen, state, saveAllSettings, baseName }) {
  const $ = (s, r = document) => r.querySelector(s);
  let cfg = deepMerge(DEFAULT_CFG, state.renderConfig || {});
  let userPresets = Array.isArray(state.renderPresets) ? state.renderPresets : [];
  let activeTab = "templates";
  let safeZone = false;
  let idlePulse = true;
  let rendering = false;
  let lastOutput = null;
  let renderStart = 0;

  // Media assets
  let audioBlobUrl = null;
  let loadedAudioPath = null;
  let audioGraph = null; // cached { ctx, src, analyser, data }
  let bgImg = null, bgImgPath = null;
  let bgVid = null, bgVidPath = null;
  let coverImg = null, coverImgPath = null;

  // Real-time FFT & physics state
  const MAX_BANDS = 128;
  const smoothLevels = new Float32Array(MAX_BANDS);
  const peakLevels = new Float32Array(MAX_BANDS);
  let bassLevel = 0, beatLevel = 0, prevBass = 0, avgBass = 0.25;
  let simTime = 0, lastTs = performance.now();
  let particles = [];
  let sparks = [];

  const audioEl = $("#rs-audio");
  const canvas = $("#render-canvas");
  const ctx = canvas.getContext("2d");

  const persist = () => {
    state.renderConfig = deepClone(cfg);
    state.renderPresets = deepClone(userPresets);
    saveAllSettings();
  };

  function seedParticles() {
    particles = Array.from({ length: 400 }, () => ({
      x: Math.random(), y: Math.random(),
      // 3D perspective coordinates for lightspeed / warp_snow
      wx: (Math.random() - 0.5) * 2.2,
      wy: (Math.random() - 0.5) * 2.2,
      wz: 0.1 + Math.random() * 1.9,
      vx: (Math.random() - 0.5) * 0.0022,
      vy: -0.0012 - Math.random() * 0.0032,
      depth: 0.25 + Math.random() * 0.75,
      phase: Math.random() * Math.PI * 2,
      mix: Math.random(),
    }));
  }
  seedParticles();

  function loadImageAsset(path, kind) {
    if (!path || !convertFileSrc) {
      if (kind === "bg") { bgImg = null; bgImgPath = null; if (bgVid) { bgVid.pause(); bgVid = null; bgVidPath = null; } }
      else { coverImg = null; coverImgPath = null; }
      return;
    }
    const url = convertFileSrc(path);
    if (kind === "bg") {
      if (/\.(mp4|mov|webm|mkv)$/i.test(path)) {
        if (bgVidPath === path) return;
        bgImg = null; bgImgPath = null;
        const v = document.createElement("video");
        v.src = url; v.loop = true; v.muted = true; v.playsInline = true;
        v.play().catch(() => {});
        bgVid = v; bgVidPath = path;
      } else {
        if (bgImgPath === path) return;
        if (bgVid) { bgVid.pause(); bgVid = null; bgVidPath = null; }
        const im = new Image(); im.src = url;
        im.onload = () => { bgImg = im; bgImgPath = path; };
      }
    } else {
      if (coverImgPath === path) return;
      const im = new Image(); im.src = url;
      im.onload = () => { coverImg = im; coverImgPath = path; };
    }
  }

  async function ensureAudioLoaded() {
    const srcPath = state.audio || state.audioBackup;
    if (!srcPath || !audioEl || !convertFileSrc) return;
    if (loadedAudioPath === srcPath) return;
    loadedAudioPath = srcPath;
    try {
      const assetUrl = convertFileSrc(srcPath);
      const resp = await fetch(assetUrl);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      if (audioBlobUrl) URL.revokeObjectURL(audioBlobUrl);
      audioBlobUrl = URL.createObjectURL(blob);
      audioEl.removeAttribute("crossOrigin");
      audioEl.src = audioBlobUrl;
    } catch {
      audioEl.crossOrigin = "anonymous";
      audioEl.src = convertFileSrc(srcPath);
    }
    if (!cfg.overlays.title_text) {
      cfg.overlays.title_text = baseName(srcPath).replace(/\.[^.]+$/, "");
    }
  }

  function ensureAudioGraph() {
    if (audioGraph || !audioEl) return audioGraph;
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      const ctxA = new AC();
      const src = ctxA.createMediaElementSource(audioEl);
      const analyser = ctxA.createAnalyser();
      analyser.fftSize = 2048;
      analyser.minDecibels = -85;
      analyser.maxDecibels = -15;
      analyser.smoothingTimeConstant = 0.2;
      src.connect(analyser);
      analyser.connect(ctxA.destination);
      audioGraph = { ctx: ctxA, src, analyser, data: new Uint8Array(analyser.frequencyBinCount) };
    } catch {
      audioGraph = null;
    }
    return audioGraph;
  }

  function updateAudioAnalysis(dt) {
    const nBands = Math.max(24, Math.min(128, Math.round(num(cfg.visualizer.bands, 64))));
    const sens = Math.max(0.3, Math.min(3.0, num(cfg.visualizer.sensitivity, 1.2)));
    const sm = Math.max(0, Math.min(0.95, num(cfg.visualizer.smoothing, 0.72)));
    const decay = Math.max(0.08, 1 - sm);
    const playing = audioEl && !audioEl.paused;

    if (playing && audioGraph?.analyser) {
      const { analyser, data, ctx: ctxA } = audioGraph;
      analyser.getByteFrequencyData(data);
      const sr = ctxA.sampleRate || 44100;
      const binHz = (sr / 2) / data.length;
      const [fLo, fHi] = { bass: [28, 260], mid: [220, 3200], high: [2400, 14500] }[cfg.visualizer.freq_range] || [30, 14000];
      const logLo = Math.log(fLo), logHi = Math.log(Math.min(fHi, sr * 0.48));
      let bSum = 0, bCnt = 0;
      for (let i = 0; i < data.length; i++) {
        const hz = i * binHz;
        if (hz >= 30 && hz <= 140) { bSum += data[i] / 255; bCnt++; }
      }
      const rawBass = bCnt ? (bSum / bCnt) : 0;
      // Adaptive rolling baseline so both quiet & loud mastered MP3s punch hard on kicks
      avgBass = avgBass * 0.94 + rawBass * 0.06;
      const relKick = Math.max(0, (rawBass - avgBass * 0.92) / Math.max(0.06, avgBass));
      bassLevel = Math.min(1, rawBass * 1.25 * sens);
      const kickSpike = Math.min(1, relKick * 1.85 * sens + Math.max(0, rawBass - prevBass) * 6.5 * sens);
      prevBass = rawBass;
      beatLevel = Math.max(kickSpike, beatLevel * 0.80);

      for (let b = 0; b < nBands; b++) {
        const h0 = Math.exp(logLo + (logHi - logLo) * (b / nBands));
        const h1 = Math.exp(logLo + (logHi - logLo) * ((b + 1) / nBands));
        const i0 = Math.max(0, Math.min(data.length - 1, Math.floor(h0 / binHz)));
        const i1 = Math.max(i0, Math.min(data.length - 1, Math.ceil(h1 / binHz)));
        let sum = 0;
        for (let k = i0; k <= i1; k++) sum += data[k];
        const tilt = 0.72 + (b / nBands) * 0.65;
        const val = Math.min(1, Math.pow(sum / ((i1 - i0 + 1) * 255), 0.92) * tilt * sens * 1.25);
        smoothLevels[b] = val > smoothLevels[b] ? smoothLevels[b] + (val - smoothLevels[b]) * 0.88 : smoothLevels[b] + (val - smoothLevels[b]) * decay;
        peakLevels[b] = Math.max(smoothLevels[b], peakLevels[b] - dt * 0.38);
      }
    } else if (idlePulse) {
      // Realistic 128 BPM kick + harmonic spectrum pulse while paused
      const bpm = 128 / 60;
      const kickPhase = (simTime * bpm) % 1;
      const kick = Math.pow(Math.max(0, 1 - kickPhase * 3.8), 2.2);
      bassLevel = Math.min(1, (0.18 + kick * 0.78) * Math.min(1.5, sens));
      for (let b = 0; b < nBands; b++) {
        const p = b / nBands;
        const bassW = Math.exp(-p * 5.5) * kick * 0.92;
        const wave = 0.14 + 0.34 * Math.abs(Math.sin(simTime * 2.8 + b * 0.24) * Math.cos(simTime * 1.4 - b * 0.11));
        const target = Math.min(1, (bassW + wave * (0.45 + 0.55 * sens)) * 0.92);
        smoothLevels[b] = smoothLevels[b] + (target - smoothLevels[b]) * 0.32;
        peakLevels[b] = Math.max(smoothLevels[b], peakLevels[b] - dt * 0.34);
      }
      const diff = Math.max(0, bassLevel - prevBass);
      prevBass = bassLevel;
      beatLevel = Math.max(Math.min(1, diff * 4.5), beatLevel * 0.82);
      if (kickPhase < 0.09) beatLevel = Math.max(beatLevel, 0.92);
    } else {
      bassLevel *= 0.88;
      beatLevel *= 0.84;
      for (let b = 0; b < nBands; b++) { smoothLevels[b] *= 0.88; peakLevels[b] *= 0.92; }
    }
    const led = $("#rs-kick-led");
    if (led) {
      led.style.transform = `scale(${1 + beatLevel * 0.65})`;
      led.style.opacity = `${0.35 + beatLevel * 0.65}`;
    }
    return nBands;
  }

  function resizeCanvas() {
    const [W, H] = parseRes(cfg.export.resolution);
    const wrap = $("#rs-canvas-wrap");
    if (!wrap) return [W, H];
    const maxW = Math.max(180, wrap.clientWidth - 20);
    const maxH = Math.max(220, wrap.clientHeight - 20);
    const aspect = W / H;
    let cssW = maxW, cssH = maxW / aspect;
    if (cssH > maxH) { cssH = maxH; cssW = maxH * aspect; }
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.style.width = `${Math.floor(cssW)}px`;
    canvas.style.height = `${Math.floor(cssH)}px`;
    const bw = Math.floor(cssW * dpr), bh = Math.floor(cssH * dpr);
    if (canvas.width !== bw || canvas.height !== bh) { canvas.width = bw; canvas.height = bh; }
    return [W, H];
  }

  function drawFrame(now) {
    requestAnimationFrame(drawFrame);
    const dt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
    lastTs = now;
    const renderView = document.querySelector('[data-view="render"]');
    if (!renderView?.classList.contains("active")) return;

    simTime += dt;
    const t = (audioEl && !audioEl.paused) ? audioEl.currentTime : simTime;
    const nBands = updateAudioAnalysis(dt);
    const [W, H] = resizeCanvas();
    const scaleX = canvas.width / W, scaleY = canvas.height / H;
    const k = Math.min(W, H) / 1080;

    ctx.save();
    ctx.setTransform(scaleX, 0, 0, scaleY, 0, 0);

    // Camera Slow Zoom + beat zoom + beat shake
    const bg = cfg.background, pt = cfg.particles, vz = cfg.visualizer, ly = cfg.lyrics, ov = cfg.overlays;
    const durForZoom = (audioEl && !audioEl.paused && audioEl.duration) ? audioEl.duration : 20;
    const zoomProg = (audioEl && !audioEl.paused && audioEl.duration)
      ? Math.min(1, t / durForZoom)
      : (0.5 - 0.5 * Math.cos((simTime / 14) * Math.PI * 2));
    const slowZoom = 1 + Math.max(0, num(bg.ken_burns, 1) - 1) * zoomProg;
    const zoom = slowZoom + (bassLevel * 0.45 + beatLevel * 0.85) * num(bg.beat_zoom, 0);
    const shake = beatLevel * num(bg.beat_shake, 0) * k;
    if (zoom > 1.001 || shake > 0.2) {
      ctx.translate(W / 2 + Math.sin(now * 0.04) * shake, H / 2 + Math.cos(now * 0.05) * shake);
      ctx.scale(zoom, zoom);
      ctx.translate(-W / 2, -H / 2);
    }

    // 1. Background
    ctx.fillStyle = bg.bg_color || "#020603";
    ctx.fillRect(0, 0, W, H);
    const c1 = hexRgb(bg.color1), c2 = hexRgb(bg.color2);
    const inten = Math.max(0, num(bg.intensity, 1)) * (0.85 + bassLevel * 0.35 + beatLevel * 0.2);
    const br = Math.max(0.05, num(bg.brightness, 0.72));
    const sat = Math.max(0, num(bg.saturation, 1));
    const blurPx = Math.max(0, num(bg.blur, 0)) * k;
    const bgSpd = Math.max(0, num(bg.speed, 1));

    if (bg.mode === "video" && bgVid && bgVid.readyState >= 2) {
      ctx.save();
      const bStr = blurPx > 0.1 ? `blur(${(blurPx * 0.6).toFixed(1)}px) ` : "";
      ctx.filter = `${bStr}brightness(${br}) saturate(${sat})`;
      const sc = Math.max(W / bgVid.videoWidth, H / bgVid.videoHeight);
      const dw = bgVid.videoWidth * sc, dh = bgVid.videoHeight * sc;
      ctx.drawImage(bgVid, (W - dw) / 2, (H - dh) / 2, dw, dh);
      ctx.restore();
    } else if (bg.mode === "image" && bgImg) {
      ctx.save();
      const bStr = blurPx > 0.1 ? `blur(${(blurPx * 0.6).toFixed(1)}px) ` : "";
      if (bg.fit_mode === "blur_pad" || bg.fit_mode === "mirror_pad") {
        ctx.filter = `${bStr}brightness(${br * 0.75}) saturate(${sat})`;
        const sbg = Math.max(W / bgImg.width, H / bgImg.height);
        ctx.drawImage(bgImg, (W - bgImg.width * sbg) / 2, (H - bgImg.height * sbg) / 2, bgImg.width * sbg, bgImg.height * sbg);
        ctx.filter = `brightness(${br}) saturate(${sat})`;
        const sfg = Math.min(W / bgImg.width, H / bgImg.height);
        ctx.drawImage(bgImg, (W - bgImg.width * sfg) / 2, (H - bgImg.height * sfg) / 2, bgImg.width * sfg, bgImg.height * sfg);
      } else if (bg.fit_mode === "contain") {
        ctx.filter = `${bStr}brightness(${br}) saturate(${sat})`;
        const sfg = Math.min(W / bgImg.width, H / bgImg.height);
        ctx.drawImage(bgImg, (W - bgImg.width * sfg) / 2, (H - bgImg.height * sfg) / 2, bgImg.width * sfg, bgImg.height * sfg);
      } else {
        ctx.filter = `${bStr}brightness(${br}) saturate(${sat})`;
        const sc = Math.max(W / bgImg.width, H / bgImg.height);
        ctx.drawImage(bgImg, (W - bgImg.width * sc) / 2, (H - bgImg.height * sc) / 2, bgImg.width * sc, bgImg.height * sc);
      }
      ctx.restore();
    } else if (bg.mode === "gradient") {
      ctx.save();
      if (blurPx > 0.1) ctx.filter = `blur(${(blurPx * 0.5).toFixed(1)}px)`;
      const g = ctx.createLinearGradient(0, 0, W * 0.25, H);
      g.addColorStop(0, bg.color1); g.addColorStop(1, bg.color2);
      ctx.globalAlpha = br; ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
      ctx.restore();
    } else if (bg.mode === "twin_aurora") {
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      if (blurPx > 0.1) ctx.filter = `blur(${(blurPx * 0.4).toFixed(1)}px)`;
      const ts = simTime * bgSpd * 1.15;
      const strips = 42;
      for (const side of [-1, 1]) {
        for (let i = 0; i < strips; i++) {
          const ny = i / (strips - 1);
          const cyP = ny * H;
          const wave = 0.14 + 0.055 * Math.sin(ny * 4.4 - ts * 1.3) + 0.025 * Math.cos(ny * 9 + ts * 1.9);
          const cxP = W * (0.5 + side * wave);
          const env = 0.35 + 0.65 * Math.sin(ny * Math.PI);
          const rad = W * (0.14 + 0.06 * bassLevel);
          const g = ctx.createRadialGradient(cxP, cyP, 2, cxP, cyP, rad);
          g.addColorStop(0, `rgba(215,255,215,${Math.min(0.6, 0.26 * env * inten * br)})`);
          g.addColorStop(0.28, `rgba(${c1[0]},${c1[1]},${c1[2]},${Math.min(0.55, 0.34 * env * inten * br)})`);
          g.addColorStop(0.65, `rgba(${c2[0]},${c2[1]},${c2[2]},${Math.min(0.3, 0.14 * env * inten * br)})`);
          g.addColorStop(1, "rgba(0,0,0,0)");
          ctx.fillStyle = g;
          ctx.fillRect(cxP - rad, cyP - rad * 0.6, rad * 2, rad * 1.2);
        }
      }
      const fg = ctx.createRadialGradient(W / 2, H * 0.9, 10, W / 2, H * 0.9, W * 0.6);
      fg.addColorStop(0, `rgba(${c1[0]},${c1[1]},${c1[2]},${0.32 * inten * br})`);
      fg.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = fg; ctx.fillRect(0, H * 0.65, W, H * 0.35);
      ctx.restore();
    } else if (bg.mode === "nebula") {
      ctx.save(); ctx.globalCompositeOperation = "lighter";
      if (blurPx > 0.1) ctx.filter = `blur(${(blurPx * 0.5).toFixed(1)}px)`;
      const ts = simTime * bgSpd * 0.7;
      for (const [ox, oy, col] of [[0.32 + 0.14 * Math.sin(ts), 0.34 + 0.12 * Math.cos(ts * 0.8), c1], [0.68 + 0.14 * Math.cos(ts * 0.9), 0.62 + 0.12 * Math.sin(ts * 0.7), c2]]) {
        const g = ctx.createRadialGradient(W * ox, H * oy, 10, W * ox, H * oy, Math.max(W, H) * 0.44);
        g.addColorStop(0, `rgba(${col[0]},${col[1]},${col[2]},${0.55 * inten * br})`);
        g.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
      }
      ctx.restore();
    } else if (bg.mode === "cyber_grid") {
      ctx.save();
      if (blurPx > 0.1) ctx.filter = `blur(${(blurPx * 0.35).toFixed(1)}px)`;
      const hy = H * 0.56;
      const hg = ctx.createLinearGradient(0, hy - H * 0.18, 0, hy + H * 0.08);
      hg.addColorStop(0, "transparent"); hg.addColorStop(0.7, bg.color2 + "aa"); hg.addColorStop(1, "transparent");
      ctx.fillStyle = hg; ctx.fillRect(0, hy - H * 0.18, W, H * 0.26);
      const sg = ctx.createLinearGradient(0, hy - W * 0.36, 0, hy);
      sg.addColorStop(0, bg.color1); sg.addColorStop(1, bg.color2);
      ctx.fillStyle = sg; ctx.beginPath(); ctx.arc(W / 2, hy - H * 0.11, W * 0.2, Math.PI, 0); ctx.fill();
      ctx.strokeStyle = bg.color1; ctx.globalAlpha = Math.min(1, (0.55 + beatLevel * 0.35) * inten); ctx.lineWidth = Math.max(1.5, 2 * k);
      for (let i = -10; i <= 10; i++) { ctx.beginPath(); ctx.moveTo(W / 2, hy); ctx.lineTo(W / 2 + i * W * 0.16, H); ctx.stroke(); }
      const scroll = (simTime * bgSpd * 1.1) % 1;
      for (let i = 0; i < 14; i++) {
        const p = Math.pow((i + scroll) / 14, 2.2);
        const lyP = hy + p * (H - hy);
        ctx.beginPath(); ctx.moveTo(0, lyP); ctx.lineTo(W, lyP); ctx.stroke();
      }
      ctx.restore();
    }

    // 2. Particles (10 distinct modes incl. 3D Z-depth Lightspeed & Driving in Snow)
    const ptCount = Math.round(num(pt.count, 140));
    const ptOp = Math.max(0, Math.min(1, num(pt.opacity, 0.9)));
    if (pt.type !== "none" && ptCount > 0 && ptOp > 0.01) {
      ctx.save(); ctx.globalCompositeOperation = "lighter";
      const ptSpd = Math.max(0.05, num(pt.speed, 0.9));
      const ptSize = Math.max(0.2, num(pt.size, 1.0));
      const ptBeat = Math.max(0, num(pt.beat_pulse, 0.65));
      const spd = ptSpd * dt * 28;
      const surge = 1 + beatLevel * ptBeat * 2.2;
      const pc1 = hexRgb(pt.color), pc2 = hexRgb(pt.color2);
      const cnt = Math.min(particles.length, ptCount);

      if (pt.type === "lightspeed" || pt.type === "warp_snow") {
        // True 3D Z-depth perspective rushing towards camera
        const cx3 = W * 0.5, cy3 = H * 0.5, fov = Math.min(W, H) * 0.62;
        const zStep = dt * ptSpd * (pt.type === "lightspeed" ? 1.45 : 0.65) * surge;
        for (let i = 0; i < cnt; i++) {
          const p = particles[i];
          const prevZ = p.wz;
          p.wz -= zStep * (0.5 + 0.7 * p.depth);
          if (pt.type === "warp_snow") {
            p.wy += dt * 0.14 * ptSpd;
            p.wx += Math.sin(p.phase + simTime * 1.4) * dt * 0.08;
          }
          if (p.wz <= 0.05) {
            p.wx = (Math.random() - 0.5) * 2.2;
            p.wy = (Math.random() - 0.5) * 2.2;
            p.wz = 1.6 + Math.random() * 0.6;
            continue;
          }
          const sx = cx3 + (p.wx / p.wz) * fov;
          const sy = cy3 + (p.wy / p.wz) * fov;
          if (sx < -60 || sx > W + 60 || sy < -60 || sy > H + 60) {
            p.wx = (Math.random() - 0.5) * 2.2;
            p.wy = (Math.random() - 0.5) * 2.2;
            p.wz = 1.6 + Math.random() * 0.6;
            continue;
          }
          const closeness = Math.max(0, Math.min(1, 1 - p.wz / 2.0));
          const a = Math.min(1, ptOp * Math.pow(closeness, 0.75));
          const col = p.mix > 0.6 ? pc2 : pc1;
          if (pt.type === "lightspeed") {
            const tailZ = Math.min(2.2, prevZ + zStep * 2.2);
            const tx = cx3 + (p.wx / tailZ) * fov;
            const ty = cy3 + (p.wy / tailZ) * fov;
            ctx.strokeStyle = `rgba(${col[0]},${col[1]},${col[2]},${a * 0.9})`;
            ctx.lineWidth = Math.max(1.2, (1.2 + closeness * 4.5) * ptSize * k);
            ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(sx, sy); ctx.stroke();
            ctx.fillStyle = `rgba(255,255,255,${a})`;
            ctx.beginPath(); ctx.arc(sx, sy, Math.max(1.2, (1.0 + closeness * 2.6) * ptSize * k), 0, Math.PI * 2); ctx.fill();
          } else {
            // Driving in Snow (3D): soft growing snowflakes rushing past camera
            const rr = Math.max(2, (2.5 + Math.pow(closeness, 1.8) * 24) * ptSize * k);
            const pg = ctx.createRadialGradient(sx, sy, 0, sx, sy, rr);
            pg.addColorStop(0, `rgba(255,255,255,${a})`);
            pg.addColorStop(0.42, `rgba(${col[0]},${col[1]},${col[2]},${a * 0.75})`);
            pg.addColorStop(1, "rgba(0,0,0,0)");
            ctx.fillStyle = pg; ctx.beginPath(); ctx.arc(sx, sy, rr, 0, Math.PI * 2); ctx.fill();
          }
        }
      } else if (pt.type === "radial_burst") {
        if (beatLevel > 0.42 && sparks.length < 220) {
          for (let i = 0; i < 14 + beatLevel * 18; i++) {
            const a = Math.random() * Math.PI * 2, sp = (0.005 + Math.random() * 0.016) * ptSpd;
            sparks.push({ x: 0.5, y: 0.45, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp * (W / H), a: 1, r: (2.5 + Math.random() * 4.5) * ptSize * k });
          }
        }
        sparks = sparks.filter((s) => {
          const px0 = s.x * W, py0 = s.y * H;
          s.x += s.vx; s.y += s.vy; s.vx *= 0.94; s.vy *= 0.94; s.a -= dt * 1.1;
          if (s.a <= 0.04) return false;
          ctx.strokeStyle = `rgba(${pc1[0]},${pc1[1]},${pc1[2]},${s.a * ptOp * 0.7})`;
          ctx.lineWidth = Math.max(1.5, s.r * 0.8);
          ctx.beginPath(); ctx.moveTo(px0, py0); ctx.lineTo(s.x * W, s.y * H); ctx.stroke();
          ctx.fillStyle = `rgba(${pc2[0]},${pc2[1]},${pc2[2]},${s.a * ptOp})`;
          ctx.beginPath(); ctx.arc(s.x * W, s.y * H, s.r, 0, Math.PI * 2); ctx.fill();
          return true;
        });
      } else {
        for (let i = 0; i < cnt; i++) {
          const p = particles[i];
          const dirY = pt.type === "cinematic_snow" || pt.type === "matrix_rain" ? 1 : -1;
          const multY = pt.type === "matrix_rain" ? 4.4 : (pt.type === "rising_embers" ? 2.6 : (pt.type === "fireflies" ? 0.35 : 1));
          const driftX = pt.type === "matrix_rain" ? 0
            : (pt.type === "fireflies" ? Math.sin(p.phase + simTime * 1.4) * 0.0028
            : (pt.type === "cinematic_snow" ? Math.sin(p.phase + simTime * 1.8) * 0.0018
            : p.vx + Math.sin(p.phase + simTime) * 0.0008));
          p.x = (p.x + driftX * spd * p.depth + 1) % 1;
          p.y = (p.y + Math.abs(p.vy) * dirY * multY * spd * surge * p.depth + 1) % 1;
          const px = p.x * W, py = p.y * H;
          const tw = pt.type === "fireflies"
            ? Math.pow(Math.max(0, Math.sin(p.phase + simTime * 2.2)), 3)
            : (0.4 + 0.6 * Math.abs(Math.sin(p.phase + simTime * 2.1)));
          const a = Math.min(1, ptOp * (0.28 + 0.72 * p.depth) * tw);
          const col = p.mix > 0.65 ? pc2 : pc1;

          if (pt.type === "matrix_rain") {
            const len = 34 * p.depth * ptSize * k;
            ctx.strokeStyle = `rgba(${pc1[0]},${pc1[1]},${pc1[2]},${a * 0.6})`; ctx.lineWidth = 2.5 * k;
            ctx.beginPath(); ctx.moveTo(px, py - len); ctx.lineTo(px, py); ctx.stroke();
            ctx.fillStyle = `rgba(${pc2[0]},${pc2[1]},${pc2[2]},${a})`; ctx.beginPath(); ctx.arc(px, py, 2.5 * k, 0, Math.PI * 2); ctx.fill();
          } else if (pt.type === "neon_stars") {
            const arm = (6 + 12 * p.depth) * ptSize * k * (0.8 + 0.3 * tw);
            ctx.strokeStyle = `rgba(${col[0]},${col[1]},${col[2]},${a})`; ctx.lineWidth = Math.max(1.2, 2 * k);
            ctx.beginPath(); ctx.moveTo(px - arm, py); ctx.lineTo(px + arm, py); ctx.moveTo(px, py - arm); ctx.lineTo(px, py + arm); ctx.stroke();
            ctx.fillStyle = `rgba(255,255,255,${a})`; ctx.beginPath(); ctx.arc(px, py, arm * 0.22, 0, Math.PI * 2); ctx.fill();
          } else if (pt.type === "bokeh_dust") {
            // Cinema lens bokeh rings with soft rim highlight
            const rr = (22 + 24 * p.depth) * ptSize * k * (1 + beatLevel * ptBeat * 0.15);
            ctx.fillStyle = `rgba(${col[0]},${col[1]},${col[2]},${a * 0.16})`;
            ctx.beginPath(); ctx.arc(px, py, rr, 0, Math.PI * 2); ctx.fill();
            ctx.strokeStyle = `rgba(${col[0]},${col[1]},${col[2]},${a * 0.45})`;
            ctx.lineWidth = Math.max(1.5, 2.2 * k);
            ctx.stroke();
          } else if (pt.type === "rising_embers") {
            // Stretched glowing fire sparks with velocity tails
            const tail = (10 + 18 * p.depth) * ptSize * k * surge;
            ctx.strokeStyle = `rgba(${pc1[0]},${pc1[1]},${pc1[2]},${a * 0.75})`;
            ctx.lineWidth = Math.max(1.5, (2.2 + 2.5 * p.depth) * ptSize * k);
            ctx.beginPath(); ctx.moveTo(px, py + tail); ctx.lineTo(px, py); ctx.stroke();
            ctx.fillStyle = `rgba(${pc2[0]},${pc2[1]},${pc2[2]},${a})`;
            ctx.beginPath(); ctx.arc(px, py, Math.max(1.5, 2.6 * p.depth * ptSize * k), 0, Math.PI * 2); ctx.fill();
          } else if (pt.type === "cinematic_snow") {
            const rr = (2.5 + 5.5 * p.depth) * ptSize * k;
            ctx.fillStyle = `rgba(${col[0]},${col[1]},${col[2]},${a * 0.85})`;
            ctx.beginPath(); ctx.arc(px, py, rr, 0, Math.PI * 2); ctx.fill();
          } else {
            // Bio spores & fireflies
            const baseR = pt.type === "spores" && p.depth > 0.78 ? 22 : 9;
            const rr = baseR * (0.5 + 0.8 * p.depth) * ptSize * k * (1 + beatLevel * ptBeat * 0.2);
            const pg = ctx.createRadialGradient(px, py, 0, px, py, rr);
            pg.addColorStop(0, `rgba(255,255,255,${a})`);
            pg.addColorStop(0.28, `rgba(${col[0]},${col[1]},${col[2]},${a * 0.85})`);
            pg.addColorStop(1, "rgba(0,0,0,0)");
            ctx.fillStyle = pg; ctx.beginPath(); ctx.arc(px, py, rr, 0, Math.PI * 2); ctx.fill();
          }
        }
      }
      ctx.restore();
    }

    // 3. Safety pad
    const padH = H * num(ov.safety_pad_height, 0);
    const padOp = num(ov.safety_pad_opacity, 0);
    if (padH > 1 && padOp > 0.005) {
      ctx.fillStyle = `rgba(0,0,0,${padOp})`;
      ctx.fillRect(0, H - padH, W, padH);
    }

    // 4. Cover Art / Spinning Vinyl
    if (ov.cover_enabled) {
      const sz = num(ov.cover_size, 340) * k * (1 + bassLevel * num(ov.cover_beat_pulse, 0));
      const cxC = W * num(ov.cover_x, 0.5), cyC = H * num(ov.cover_y, 0.27);
      const spinRpm = num(ov.cover_spin_rpm, 0);
      const covBorder = num(ov.cover_border, 0);
      ctx.save(); ctx.translate(cxC, cyC);
      if (spinRpm > 0) ctx.rotate(simTime * (spinRpm * Math.PI / 30));
      ctx.shadowColor = ov.cover_border_color || "#39ff14"; ctx.shadowBlur = covBorder > 0 ? 22 * k : 0;
      ctx.beginPath();
      if (ov.cover_shape === "circle" || ov.cover_shape === "vinyl") ctx.arc(0, 0, sz / 2, 0, Math.PI * 2);
      else if (ov.cover_shape === "rounded") ctx.roundRect(-sz / 2, -sz / 2, sz, sz, sz * 0.14);
      else ctx.rect(-sz / 2, -sz / 2, sz, sz);
      ctx.save(); ctx.clip();
      if (coverImg) {
        const s = Math.max(sz / coverImg.width, sz / coverImg.height);
        ctx.drawImage(coverImg, -coverImg.width * s / 2, -coverImg.height * s / 2, coverImg.width * s, coverImg.height * s);
      } else {
        const cg = ctx.createRadialGradient(0, 0, sz * 0.06, 0, 0, sz * 0.52);
        cg.addColorStop(0, "#1c222d"); cg.addColorStop(1, "#07090d");
        ctx.fillStyle = cg; ctx.fillRect(-sz / 2, -sz / 2, sz, sz);
      }
      if (ov.cover_shape === "vinyl") {
        ctx.strokeStyle = "rgba(255,255,255,.12)"; ctx.lineWidth = 1.5 * k;
        for (const f of [0.48, 0.42, 0.36, 0.30]) { ctx.beginPath(); ctx.arc(0, 0, sz * f, 0, Math.PI * 2); ctx.stroke(); }
        ctx.fillStyle = "#06070a"; ctx.beginPath(); ctx.arc(0, 0, sz * 0.065, 0, Math.PI * 2); ctx.fill();
      }
      ctx.restore();
      if (covBorder > 0) { ctx.strokeStyle = ov.cover_border_color || "#39ff14"; ctx.lineWidth = covBorder * k; ctx.stroke(); }
      ctx.restore();
    }

    // 5. 17-Style HDR Visualizer (exact 0 bloom disable + real multi-pass Bloom Strength)
    const vzOp = Math.max(0, Math.min(1, num(vz.opacity, 0.96)));
    if (vz.type !== "none" && vzOp > 0.005) {
      ctx.save();
      const amp = num(vz.amplitude, 190) * k;
      const thick = Math.max(1.5, num(vz.thickness, 5) * k);
      const gap = Math.max(0, num(vz.gap, 4)) * k;
      const rad = num(vz.radius, 250) * k + beatLevel * 8 * k;
      const rot = num(vz.rotation, 0) * Math.PI / 180;
      const vcx = W * num(vz.x, 0.5), vcy = H * num(vz.y, 0.85);
      const glowPx = Math.max(0, num(vz.glow, 0));
      const glowStr = Math.max(0, num(vz.glow_strength, 1.4));
      const hasBloom = glowPx > 0.1 && glowStr > 0.01;
      const grad = ctx.createLinearGradient(0, vcy - amp, W, vcy + amp * 0.3);
      grad.addColorStop(0, vz.color1 || "#39ff14"); grad.addColorStop(1, vz.color2 || "#d4ff33");
      ctx.lineCap = "round"; ctx.lineJoin = "round";

      const lv = smoothLevels.subarray(0, nBands);
      const drawVizGeometry = () => {
        if (vz.type === "glow_wave" || vz.type === "dual_wave" || vz.type === "curved_ribbon") {
          const vals = vz.mirror ? [...Array.from(lv).reverse(), ...lv] : Array.from(lv);
          const m = vals.length;
          const traceWave = (mult, offY) => {
            ctx.beginPath();
            for (let i = 0; i < m; i++) {
              const x = i * W / (m - 1);
              const y = vcy - vals[i] * amp * mult + offY;
              if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
            }
          };
          if (vz.type === "glow_wave" && vz.under_fill) {
            traceWave(1, 0); ctx.lineTo(W, vcy); ctx.lineTo(0, vcy); ctx.closePath();
            const ug = ctx.createLinearGradient(0, vcy - amp, 0, vcy);
            ug.addColorStop(0, (vz.color1 || "#39ff14") + "55"); ug.addColorStop(1, "transparent");
            ctx.fillStyle = ug; ctx.fill(); ctx.fillStyle = grad;
          }
          if (vz.type === "glow_wave" && vz.floor_reflection) {
            ctx.save(); ctx.globalAlpha *= 0.32; ctx.lineWidth = thick * 0.75; traceWave(-0.42, 0); ctx.stroke(); ctx.restore();
          }
          if (vz.type === "dual_wave") {
            ctx.lineWidth = thick; traceWave(1, 0); ctx.stroke();
            ctx.save(); ctx.globalAlpha *= 0.65; ctx.lineWidth = thick * 0.7; traceWave(-0.72, 0); ctx.stroke(); ctx.restore();
          } else if (vz.type === "curved_ribbon") {
            for (const [oy, a] of [[-10 * k, 0.4], [0, 1], [10 * k, 0.4]]) {
              ctx.save(); ctx.globalAlpha *= a; ctx.lineWidth = thick * 1.45; traceWave(1, oy); ctx.stroke(); ctx.restore();
            }
          } else {
            ctx.lineWidth = thick; traceWave(1, 0); ctx.stroke();
            ctx.strokeStyle = "rgba(255,255,255,.55)"; ctx.lineWidth = thick * 0.32; traceWave(1, 0); ctx.stroke();
            ctx.strokeStyle = grad;
          }
        } else if (["bars", "mirror", "segmented_bars", "peak_dots", "sound_pillows"].includes(vz.type)) {
          const pitch = W / nBands, bw = Math.max(2, pitch - gap);
          for (let i = 0; i < nBands; i++) {
            const x = i * pitch + gap / 2, bh = Math.max(bw, lv[i] * amp);
            if (vz.type === "bars") { ctx.beginPath(); ctx.roundRect(x, vcy - bh, bw, bh, bw * 0.45); ctx.fill(); }
            else if (vz.type === "mirror") { ctx.beginPath(); ctx.roundRect(x, vcy - bh / 2, bw, bh, bw * 0.45); ctx.fill(); }
            else if (vz.type === "segmented_bars") {
              const segs = 12, sh = Math.max(2, amp / segs - 3 * k), act = Math.round(lv[i] * segs);
              for (let s = 0; s < act; s++) { ctx.beginPath(); ctx.roundRect(x, vcy - (s + 1) * (sh + 3 * k), bw, sh, 2 * k); ctx.fill(); }
            } else if (vz.type === "peak_dots") {
              ctx.beginPath(); ctx.roundRect(x, vcy - bh, bw, bh, bw * 0.45); ctx.fill();
              const py = vcy - Math.max(bh, peakLevels[i] * amp) - bw * 0.8 - 4 * k;
              ctx.save(); ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(x + bw / 2, py, bw * 0.45, 0, Math.PI * 2); ctx.fill(); ctx.restore();
            } else {
              ctx.beginPath(); ctx.roundRect(x, vcy - bh, bw, bw * 1.9, bw * 0.5); ctx.fill();
            }
          }
        } else if (vz.type === "crosshair_bars") {
          const half = Math.floor(nBands / 2), step = (W * 0.48) / Math.max(1, half), bw = Math.max(2, step - gap);
          for (let i = 0; i < half; i++) {
            const bh = Math.max(3, lv[i] * amp);
            ctx.beginPath(); ctx.roundRect(vcx - (i + 1) * step, vcy - bh / 2, bw, bh, bw * 0.4); ctx.fill();
            ctx.beginPath(); ctx.roundRect(vcx + i * step, vcy - bh / 2, bw, bh, bw * 0.4); ctx.fill();
          }
        } else {
          const vals = vz.mirror ? [...Array.from(lv), ...Array.from(lv).reverse()] : Array.from(lv);
          const m = vals.length, sign = vz.inward ? -1 : 1;
          ctx.beginPath();
          for (let i = 0; i < m; i++) {
            const ang = rot - Math.PI / 2 + (i / m) * Math.PI * 2;
            const v = vals[i], ca = Math.cos(ang), sa = Math.sin(ang);
            const r1 = rad + sign * v * amp;
            if (vz.type === "circle" || vz.type === "radial_rays") {
              const r0 = vz.type === "radial_rays" ? rad * 0.86 : rad;
              ctx.lineWidth = vz.type === "radial_rays" ? Math.max(1.5, thick * 0.65) : thick;
              ctx.beginPath(); ctx.moveTo(vcx + ca * r0, vcy + sa * r0); ctx.lineTo(vcx + ca * r1, vcy + sa * r1); ctx.stroke();
            } else if (vz.type === "dots") {
              ctx.beginPath(); ctx.arc(vcx + ca * r1, vcy + sa * r1, Math.max(2, thick * (0.55 + 0.85 * v)), 0, Math.PI * 2); ctx.fill();
            } else if (vz.type === "center_flower") {
              ctx.lineWidth = thick * 0.8;
              ctx.beginPath(); ctx.moveTo(vcx + ca * rad, vcy + sa * rad); ctx.lineTo(vcx + ca * r1, vcy + sa * r1); ctx.stroke();
              ctx.beginPath(); ctx.arc(vcx + ca * r1, vcy + sa * r1, Math.max(3, thick * (0.7 + 1.1 * v)), 0, Math.PI * 2); ctx.fill();
            } else {
              const rs = vz.type === "starburst" ? (i % 2 === 0 ? rad * 0.72 : rad + v * amp * 1.35) : r1;
              const px = vcx + ca * rs, py = vcy + sa * rs;
              if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
            }
          }
          if (["ring", "polygon_mesh", "starburst"].includes(vz.type)) { ctx.closePath(); ctx.lineWidth = thick; ctx.stroke(); }
        }
      };

      ctx.strokeStyle = grad; ctx.fillStyle = grad;
      if (hasBloom) {
        // Additive multi-pass bloom scaled by glow_strength
        const passes = glowStr > 1.35 ? 2 : 1;
        ctx.save();
        ctx.globalCompositeOperation = "lighter";
        ctx.shadowColor = vz.color1 || "#39ff14";
        ctx.shadowBlur = glowPx * k * 1.15;
        ctx.globalAlpha = Math.min(1, vzOp * Math.min(1, glowStr * 0.55));
        for (let p = 0; p < passes; p++) drawVizGeometry();
        ctx.restore();
      }
      ctx.globalAlpha = vzOp;
      ctx.shadowColor = "transparent"; ctx.shadowBlur = 0;
      drawVizGeometry();
      ctx.restore();
    }

    // 6. Metadata, Progress Bar, @handle
    if (ov.show_metadata && (ov.title_text || ov.artist_text)) {
      ctx.save(); ctx.textAlign = "center"; ctx.textBaseline = "middle";
      if (ov.title_text) {
        ctx.font = `700 ${42 * k}px "${ly.font}", sans-serif`; ctx.fillStyle = "rgba(255,255,255,.94)";
        ctx.shadowColor = "rgba(0,0,0,.8)"; ctx.shadowBlur = 10 * k;
        ctx.fillText(ov.title_text, W / 2, H * 0.43);
      }
      if (ov.artist_text) {
        ctx.font = `600 ${26 * k}px "${ly.font}", sans-serif`; ctx.fillStyle = ov.progress_color || "#39ff14";
        ctx.fillText(ov.artist_text.toUpperCase(), W / 2, H * 0.43 + 40 * k);
      }
      ctx.restore();
    }
    if (ov.progress_enabled) {
      const pw = W * num(ov.progress_width, 0.72), px0 = (W - pw) / 2, py = H * num(ov.progress_y, 0.905);
      const dur = audioEl?.duration || 180;
      const frac = audioEl && audioEl.duration ? Math.min(1, t / audioEl.duration) : ((simTime % 30) / 30);
      ctx.fillStyle = "rgba(255,255,255,.22)"; ctx.beginPath(); ctx.roundRect(px0, py - 2.5 * k, pw, 5 * k, 5 * k); ctx.fill();
      ctx.fillStyle = ov.progress_color || "#39ff14"; ctx.beginPath(); ctx.roundRect(px0, py - 2.5 * k, pw * frac, 5 * k, 5 * k); ctx.fill();
      if (ov.show_timecodes) {
        ctx.font = `500 ${20 * k}px ui-monospace, monospace`; ctx.fillStyle = "rgba(255,255,255,.68)"; ctx.textBaseline = "top";
        ctx.textAlign = "left"; ctx.fillText(fmtClock(t).slice(0, 4), px0, py + 9 * k);
        ctx.textAlign = "right"; ctx.fillText(fmtClock(dur).slice(0, 4), px0 + pw, py + 9 * k);
      }
    }
    if (ov.handle_text?.trim()) {
      const anchors = {
        top_left: [W * 0.055, H * 0.045, "left"], top_center: [W / 2, H * 0.045, "center"], top_right: [W * 0.945, H * 0.045, "right"],
        mid_left: [W * 0.055, H / 2, "left"], mid_center: [W / 2, H / 2, "center"], mid_right: [W * 0.945, H / 2, "right"],
        bot_left: [W * 0.055, H * 0.875, "left"], bot_center: [W / 2, H * 0.875, "center"], bot_right: [W * 0.945, H * 0.875, "right"],
      };
      const [hx, hy, al] = anchors[ov.handle_anchor] || [W * num(ov.handle_x, 0.94), H * num(ov.handle_y, 0.875), "center"];
      ctx.save(); ctx.globalAlpha = num(ov.handle_opacity, 0.82);
      ctx.font = `700 ${num(ov.handle_size, 26) * k}px "${ly.font}", sans-serif`;
      ctx.textAlign = al; ctx.textBaseline = "middle"; ctx.lineWidth = 4 * k; ctx.strokeStyle = "rgba(0,0,0,.8)";
      ctx.strokeText(ov.handle_text, hx, hy); ctx.fillStyle = ov.handle_color || "#e8f5ea"; ctx.fillText(ov.handle_text, hx, hy);
      ctx.restore();
    }

    // 7. Synced Karaoke Typography (Two-Pass Z-Order + Word/Letter Spacing + First-Word Effects)
    let line = null, nextLine = null;
    if (state.lines?.length && audioEl && !audioEl.paused) {
      const idx = state.lines.findIndex((l) => t >= (l.start_sec ?? 0) - 0.12 && t <= (l.end_sec ?? 0) + 0.35);
      if (idx >= 0) { line = state.lines[idx]; nextLine = ly.show_next_line ? state.lines[idx + 1] : null; }
    } else if (state.lines?.length) {
      line = state.lines[Math.floor(simTime / 3.4) % state.lines.length];
      nextLine = ly.show_next_line ? state.lines[(Math.floor(simTime / 3.4) + 1) % state.lines.length] : null;
    } else {
      line = { text: "Studio Live Preview", start_sec: 0, end_sec: 3, words: ["Studio", "Live", "Preview"].map((tx, i) => ({ text: tx, start_sec: i, end_sec: i + 1 })) };
    }
    if (line) {
      const ws = line.words?.length ? line.words : line.text.split(/\s+/).map((tx, i, a) => ({ text: tx, start_sec: i / a.length, end_sec: (i + 1) / a.length }));
      const demo = !audioEl || audioEl.paused;
      const dIdx = Math.floor(simTime * 1.9) % ws.length;
      const fsz = num(ly.font_size, 76) * k;
      const lx = W * num(ly.x, 0.5), lyY = H * num(ly.y, 0.52);
      const letterSp = num(ly.letter_spacing, 0) * k;
      const wordSp = Math.max(0, num(ly.word_spacing, 12)) * k;
      const lyGlow = Math.max(0, num(ly.glow, 0));
      const lyOutline = Math.max(0, num(ly.outline_width, 0));
      const lyShadow = Math.max(0, num(ly.shadow_depth, 0));
      const popSc = Math.max(1, num(ly.pop_scale, 1.22));
      ctx.save();
      ctx.font = `${ly.italic ? "italic " : ""}${ly.bold ? "800" : "500"} ${fsz}px "${ly.font}", sans-serif`;
      if ("letterSpacing" in ctx) ctx.letterSpacing = `${letterSp.toFixed(1)}px`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      const spW = ctx.measureText(" ").width + wordSp;
      const maxW = W * (num(ly.max_width_pct, 88) / 100);
      const rows = [[]]; let cw = 0;
      ws.forEach((w, i) => {
        const txt = applyCasing(w.text || w.word || "", ly.casing);
        const ww = ctx.measureText(txt).width;
        if (rows[rows.length - 1].length && cw + spW + ww > maxW) { rows.push([{ w, txt, ww, i }]); cw = ww; }
        else { cw += (rows[rows.length - 1].length ? spW : 0) + ww; rows[rows.length - 1].push({ w, txt, ww, i }); }
      });
      const rowH = fsz * 1.38, y0 = lyY - (rows.length - 1) * rowH / 2;

      const drawWordItem = ({ w, txt, ww, i, x, ry, active, past, prog }) => {
        ctx.save(); ctx.translate(x + ww / 2, ry);
        if (active && ["word_pop", "word_bounce", "pill_box"].includes(ly.style)) {
          ctx.scale(popSc, popSc);
          if (ly.style === "word_bounce") ctx.translate(0, -Math.sin(prog * Math.PI) * 12 * k);
        }
        if (active && ly.style === "pill_box") {
          ctx.fillStyle = ly.pill_color || "#ff2d6f";
          ctx.beginPath(); ctx.roundRect(-ww / 2 - 14 * k, -fsz * 0.62, ww + 28 * k, fsz * 1.24, 16 * k); ctx.fill();
        }
        if (active && ["neon_glow", "word_pop", "pill_box", "word_bounce"].includes(ly.style) && lyGlow > 0.1) {
          ctx.shadowColor = ly.highlight_color; ctx.shadowBlur = lyGlow * k * 1.4;
        } else if (lyShadow > 0.1) {
          ctx.shadowColor = "rgba(0,0,0,.85)"; ctx.shadowBlur = lyShadow * k * 2;
          ctx.shadowOffsetX = lyShadow * k * 0.6; ctx.shadowOffsetY = lyShadow * k * 0.6;
        } else {
          ctx.shadowColor = "transparent"; ctx.shadowBlur = 0;
        }
        if (lyOutline > 0.1) {
          ctx.lineWidth = lyOutline * k * 2; ctx.strokeStyle = ly.outline_color || "#000"; ctx.strokeText(txt, 0, 0);
        }
        ctx.fillStyle = active ? ly.highlight_color : (past ? ly.past_color : ly.base_color);
        ctx.fillText(txt, 0, 0);
        if (active && ly.style === "underline") {
          ctx.fillRect(-ww / 2, fsz * 0.56, ww, Math.max(3, 5 * k));
        }
        ctx.restore();
      };

      // Precompute layout & split into inactive (Pass 1) and active (Pass 2 on top!)
      const passInactive = [], passActive = [];
      rows.forEach((r, ri) => {
        const tot = r.reduce((a, b) => a + b.ww, 0) + spW * Math.max(0, r.length - 1);
        let x = lx - tot / 2; const ry = y0 + ri * rowH;
        r.forEach(({ w, txt, ww, i }) => {
          const wStart = w.start_sec ?? 0, wEnd = w.end_sec ?? (wStart + 0.25);
          const active = demo ? i === dIdx : ((t >= wStart && t <= wEnd) || (i === 0 && t >= wStart - 0.12 && t <= wEnd));
          const past = demo ? i < dIdx : t > wEnd;
          const prog = active ? (demo ? (simTime * 1.9) % 1 : Math.max(0, Math.min(1, (t - wStart) / Math.max(0.02, wEnd - wStart)))) : 0;
          const item = { w, txt, ww, i, x, ry, active, past, prog };
          if (active) passActive.push(item); else passInactive.push(item);
          x += ww + spW;
        });
      });
      passInactive.forEach(drawWordItem);
      passActive.forEach(drawWordItem);

      if (nextLine) {
        if ("letterSpacing" in ctx) ctx.letterSpacing = "0px";
        ctx.font = `500 ${fsz * 0.6}px "${ly.font}", sans-serif`; ctx.fillStyle = (ly.base_color || "#fff") + "77";
        ctx.fillText(applyCasing(nextLine.text || "", ly.casing), lx, y0 + rows.length * rowH + fsz * 0.2);
      }
      ctx.restore();
    }

    // 8. Post-FX
    const tintStr = num(ov.tint_strength, 0);
    if (tintStr > 0.005) {
      ctx.fillStyle = ov.tint_color || "#39ff14"; ctx.globalAlpha = tintStr; ctx.fillRect(0, 0, W, H); ctx.globalAlpha = 1;
    }
    const vig = num(ov.vignette, 0);
    if (vig > 0.005) {
      const vg = ctx.createRadialGradient(W / 2, H / 2, Math.min(W, H) * 0.28, W / 2, H / 2, Math.max(W, H) * 0.72);
      vg.addColorStop(0, "transparent"); vg.addColorStop(1, `rgba(0,0,0,${vig})`);
      ctx.fillStyle = vg; ctx.fillRect(0, 0, W, H);
    }
    const bFlash = num(ov.beat_flash, 0);
    if (bFlash > 0.005 && beatLevel > 0.18) {
      ctx.fillStyle = `rgba(255,255,255,${Math.min(0.65, (beatLevel - 0.18) * bFlash * 1.15)})`; ctx.fillRect(0, 0, W, H);
    }
    if (ov.scanlines > 0.01) {
      ctx.fillStyle = `rgba(0,0,0,${ov.scanlines * 0.4})`;
      for (let y = 0; y < H; y += 4 * k) ctx.fillRect(0, y, W, 1.5 * k);
    }
    if (ov.letterbox > 0.005) {
      const lh = H * Number(ov.letterbox); ctx.fillStyle = "#000"; ctx.fillRect(0, 0, W, lh); ctx.fillRect(0, H - lh, W, lh);
    }

    // Safe Zone Guide (preview only — shows where TikTok UI buttons & captions sit)
    if (safeZone && W < H) {
      ctx.save(); ctx.strokeStyle = "rgba(37,244,238,.65)"; ctx.setLineDash([8 * k, 6 * k]); ctx.lineWidth = 2 * k;
      ctx.strokeRect(W * 0.04, H * 0.12, W * 0.80, H * 0.68);
      ctx.fillStyle = "rgba(255,45,111,.16)"; ctx.fillRect(W * 0.84, H * 0.38, W * 0.16, H * 0.46);
      ctx.fillRect(0, H * 0.84, W, H * 0.16);
      ctx.setLineDash([]); ctx.fillStyle = "rgba(37,244,238,.92)"; ctx.font = `700 ${20 * k}px sans-serif`;
      ctx.fillText("TIKTOK SAFE CONTENT ZONE", W * 0.06, H * 0.145);
      ctx.fillStyle = "rgba(255,120,160,.9)"; ctx.font = `600 ${16 * k}px sans-serif`;
      ctx.fillText("CAPTION / UI", W * 0.06, H * 0.875);
      ctx.restore();
    }
    ctx.restore();

    // Update transport UI clock
    if (audioEl && !audioEl.paused && audioEl.duration) {
      $("#rs-clock").textContent = `${fmtClock(audioEl.currentTime)} / ${fmtClock(audioEl.duration)}`;
      $("#rs-seek").value = String(Math.round((audioEl.currentTime / audioEl.duration) * 1000));
    }
  }

  // On-canvas direct drag positioning (Lyrics, Visualizer, Cover) with hover cursor
  let dragObj = null;
  function hitTestCanvas(nx, ny) {
    const targets = [
      ["lyrics", Math.abs(ny - num(cfg.lyrics.y, 0.52)) + Math.abs(nx - num(cfg.lyrics.x, 0.5)) * 0.4, 0.12],
      ["viz", Math.abs(ny - num(cfg.visualizer.y, 0.85)) + Math.abs(nx - num(cfg.visualizer.x, 0.5)) * 0.3, 0.12],
    ];
    if (cfg.overlays.cover_enabled) targets.push(["cover", Math.hypot(nx - num(cfg.overlays.cover_x, 0.5), ny - num(cfg.overlays.cover_y, 0.27)), 0.18]);
    return targets.filter((t) => t[1] < t[2]).sort((a, b) => a[1] - b[1])[0]?.[0] || null;
  }
  canvas.addEventListener("mousedown", (e) => {
    const r = canvas.getBoundingClientRect();
    dragObj = hitTestCanvas((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
    if (dragObj) canvas.style.cursor = "grabbing";
  });
  window.addEventListener("mousemove", (e) => {
    const r = canvas.getBoundingClientRect();
    if (!dragObj) {
      if (e.target === canvas) {
        const hit = hitTestCanvas((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
        canvas.style.cursor = hit ? "grab" : "default";
      }
      return;
    }
    const nx = Math.max(0.05, Math.min(0.95, (e.clientX - r.left) / r.width));
    const nyMax = dragObj === "viz" ? 1.0 : 0.95;
    const ny = Math.max(0.05, Math.min(nyMax, (e.clientY - r.top) / r.height));
    if (dragObj === "lyrics") { cfg.lyrics.x = Number(nx.toFixed(3)); cfg.lyrics.y = Number(ny.toFixed(3)); }
    else if (dragObj === "viz") { cfg.visualizer.x = Number(nx.toFixed(3)); cfg.visualizer.y = Number(ny.toFixed(3)); }
    else if (dragObj === "cover") { cfg.overlays.cover_x = Number(nx.toFixed(3)); cfg.overlays.cover_y = Number(ny.toFixed(3)); }
  });
  window.addEventListener("mouseup", () => { if (dragObj) { dragObj = null; canvas.style.cursor = "default"; persist(); renderInspector(); } });

  // Inspector UI builders + SSOT slider value formatters
  const getPath = (obj, path) => path.split(".").reduce((a, k) => a?.[k], obj);
  const setPath = (obj, path, val) => { const ps = path.split("."), last = ps.pop(); ps.reduce((a, k) => a[k], obj)[last] = val; };
  const FMT = {};

  function sliderRow(label, path, min, max, step = 1, fmt = (v) => String(v)) {
    FMT[path] = fmt;
    const val = num(getPath(cfg, path), min);
    return `<label class="rs-row"><span>${label}</span><span class="rs-ctrl"><input type="range" data-p="${path}" min="${min}" max="${max}" step="${step}" value="${val}" /><b class="rs-val">${fmt(val)}</b></span></label>`;
  }
  function colorRow(label, path) {
    const val = String(getPath(cfg, path) || "#ffffff");
    return `<label class="rs-row"><span>${label}</span><input type="color" data-p="${path}" value="${val}" /></label>`;
  }
  function selectRow(label, path, opts) {
    const val = String(getPath(cfg, path));
    return `<label class="rs-row"><span>${label}</span><select data-p="${path}">${opts.map(([v, t]) => `<option value="${v}" ${String(v) === val ? "selected" : ""}>${t}</option>`).join("")}</select></label>`;
  }
  function toggleRow(label, path) {
    const val = Boolean(getPath(cfg, path));
    return `<label class="rs-row"><span>${label}</span><input type="checkbox" data-p="${path}" ${val ? "checked" : ""} /></label>`;
  }
  function textRow(label, path, placeholder = "") {
    const val = String(getPath(cfg, path) || "").replace(/"/g, "&quot;");
    return `<label class="rs-row"><span>${label}</span><input type="text" data-p="${path}" value="${val}" placeholder="${placeholder}" class="rc-input" /></label>`;
  }

  function renderInspector() {
    const body = $("#rs-inspector");
    if (!body) return;
    document.querySelectorAll(".rs-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === activeTab));

    if (activeTab === "templates") {
      const activeProf = cfg.profile || "music";
      const filtered = TEMPLATES.filter((t) => (t.profile || "music") === activeProf);
      body.innerHTML = `<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px">` +
        `<span class="muted" style="font-size:.76em">Profile</span>` +
        `<div class="glass-inset" style="display:inline-flex;padding:2px;border-radius:999px;gap:2px">` +
        `<button class="mode-pill ${activeProf === "music" ? "active" : ""}" data-rs-prof="music">🎵 Music</button>` +
        `<button class="mode-pill ${activeProf === "speech" ? "active" : ""}" data-rs-prof="speech">🎙 Speech</button>` +
        `</div></div>` +
        `<div class="rs-preset-grid">${filtered.map((t) =>
        `<button class="rs-preset-card ${cfg.preset === t.id ? "active" : ""}" data-preset="${t.id}">` +
        `<i class="rs-swatch" style="background:linear-gradient(135deg,${t.sw[0]},${t.sw[1]})"></i>` +
        `<div><b>${t.name}</b><small>${t.tag}</small></div></button>`).join("")}</div>` +
        `<div class="rs-group"><h3>Custom Presets</h3>` +
        `<div style="display:flex;gap:6px"><input id="rs-preset-name" type="text" class="rc-input" style="flex:1;min-width:0" placeholder="Preset name" />` +
        `<button id="rs-save-preset" class="glass tb-btn" style="color:var(--accent-2)">Save</button></div>` +
        (userPresets.length ? `<div class="rs-user-presets">${userPresets.map((p, i) =>
          `<div class="rs-up-row"><button data-load-up="${i}" class="rs-up-load">${p.name}</button><button data-del-up="${i}" class="rs-up-del">×</button></div>`).join("")}</div>` : `<div class="muted" style="font-size:.78em;margin-top:6px">No saved custom presets yet.</div>`) +
        `</div>`;
      body.querySelectorAll("[data-rs-prof]").forEach((pb) => pb.addEventListener("click", () => {
        cfg.profile = pb.dataset.rsProf;
        persist(); renderInspector();
      }));
      body.querySelectorAll("[data-preset]").forEach((btn) => btn.addEventListener("click", () => {
        const tpl = TEMPLATES.find((x) => x.id === btn.dataset.preset);
        if (!tpl) return;
        const prof = tpl.profile || "music";
        cfg = deepMerge(DEFAULT_CFG, tpl.patch);
        cfg.preset = tpl.id;
        cfg.profile = prof;
        cfg.overlays.handle_text = cfg.overlays.handle_text || "";
        $("#rs-preset-badge").textContent = tpl.name;
        persist(); renderInspector();
      }));
      $("#rs-save-preset")?.addEventListener("click", () => {
        const name = ($("#rs-preset-name").value || "").trim();
        if (!name) return;
        userPresets.unshift({ name, config: deepClone(cfg) });
        userPresets = userPresets.slice(0, 16);
        persist(); renderInspector();
      });
      body.querySelectorAll("[data-load-up]").forEach((b) => b.addEventListener("click", () => {
        const up = userPresets[Number(b.dataset.loadUp)];
        if (up) { cfg = deepMerge(DEFAULT_CFG, up.config); $("#rs-preset-badge").textContent = up.name; persist(); renderInspector(); }
      }));
      body.querySelectorAll("[data-del-up]").forEach((b) => b.addEventListener("click", () => {
        userPresets.splice(Number(b.dataset.delUp), 1); persist(); renderInspector();
      }));
      return;
    }

    if (activeTab === "backdrop") {
      body.innerHTML = `<div class="rs-group"><h3>Backdrop &amp; Camera</h3>`
        + selectRow("Shader / Mode", "background.mode", [["twin_aurora", "Twin Plasma Aurora"], ["nebula", "Drifting Nebula"], ["cyber_grid", "3D Cyber Grid"], ["gradient", "Gradient"], ["solid", "Solid Color"], ["image", "Custom Image"], ["video", "Custom Looping Video"]])
        + `<div style="display:flex;gap:6px"><button id="rs-pick-bg" class="glass tb-btn" style="flex:1">Choose Background Media</button>${cfg.background.path ? `<button id="rs-clear-bg" class="glass tb-btn">Clear</button>` : ""}</div>`
        + (cfg.background.path ? `<div class="muted" style="font-size:.74em">${baseName(cfg.background.path)}</div>` : "")
        + selectRow("Fit Mode", "background.fit_mode", [["blur_pad", "Blur Pad (Viral)"], ["crop_fill", "Crop Fill"], ["mirror_pad", "Mirror Pad"], ["contain", "Contain"]])
        + colorRow("Primary Color", "background.color1")
        + colorRow("Secondary Color", "background.color2")
        + colorRow("Base Fill", "background.bg_color")
        + sliderRow("Intensity", "background.intensity", 0, 2, 0.05, (v) => v.toFixed(2))
        + sliderRow("Motion Speed", "background.speed", 0, 3, 0.05, (v) => `${v.toFixed(2)}x`)
        + sliderRow("Blur", "background.blur", 0, 50, 1, (v) => `${v}px`)
        + sliderRow("Brightness", "background.brightness", 0.2, 1.4, 0.02, (v) => `${Math.round(v * 100)}%`)
        + sliderRow("Saturation", "background.saturation", 0, 2, 0.05, (v) => `${Math.round(v * 100)}%`)
        + sliderRow("Slow Zoom", "background.ken_burns", 1, 1.4, 0.01, (v) => `${v.toFixed(2)}x`)
        + sliderRow("Beat Zoom Pulse", "background.beat_zoom", 0, 0.30, 0.005, (v) => `${(v * 100).toFixed(1)}%`)
        + sliderRow("Beat Camera Shake", "background.beat_shake", 0, 48, 1, (v) => `${v}px`)
        + `</div>`;
      $("#rs-pick-bg")?.addEventListener("click", async () => {
        const p = await invoke?.("pick_media", { kind: "background" });
        if (!p) return;
        cfg.background.path = p;
        cfg.background.mode = /\.(mp4|mov|webm|mkv)$/i.test(p) ? "video" : "image";
        loadImageAsset(p, "bg"); persist(); renderInspector();
      });
      $("#rs-clear-bg")?.addEventListener("click", () => {
        cfg.background.path = null; cfg.background.mode = "twin_aurora"; loadImageAsset(null, "bg"); persist(); renderInspector();
      });
    } else if (activeTab === "particles") {
      body.innerHTML = `<div class="rs-group"><h3>Atmospheric Particles</h3>`
        + selectRow("Effect Type", "particles.type", [
          ["spores", "Bio Spores + Bokeh"],
          ["lightspeed", "Lightspeed Warp (3D)"],
          ["warp_snow", "Driving in Snow (3D)"],
          ["bokeh_dust", "Cinema Bokeh Orbs"],
          ["rising_embers", "Rising Fire Embers"],
          ["neon_stars", "4-Point Neon Stars"],
          ["radial_burst", "Beat Spark Burst"],
          ["cinematic_snow", "Falling Snow"],
          ["matrix_rain", "Digital Rain"],
          ["fireflies", "Ambient Fireflies"],
          ["none", "Disabled"],
        ])
        + colorRow("Primary Color", "particles.color")
        + colorRow("Spark / Core Color", "particles.color2")
        + sliderRow("Particle Count", "particles.count", 0, 320, 5, (v) => v)
        + sliderRow("Size Scale", "particles.size", 0.3, 2.5, 0.05, (v) => `${v.toFixed(2)}x`)
        + sliderRow("Drift Speed", "particles.speed", 0.1, 3, 0.05, (v) => `${v.toFixed(2)}x`)
        + sliderRow("Opacity", "particles.opacity", 0, 1, 0.02, (v) => `${Math.round(v * 100)}%`)
        + sliderRow("Beat Reactivity", "particles.beat_pulse", 0, 2, 0.05, (v) => v.toFixed(2))
        + `</div>`;
    } else if (activeTab === "visualizer") {
      body.innerHTML = `<div class="rs-group"><h3>HDR Audio Visualizer</h3>`
        + selectRow("Style (17)", "visualizer.type", VIZ_STYLES)
        + colorRow("Gradient Start", "visualizer.color1")
        + colorRow("Gradient End", "visualizer.color2")
        + selectRow("Frequency Range", "visualizer.freq_range", [["full", "Full Spectrum"], ["bass", "Sub-Bass / Kick"], ["mid", "Vocals / Mid"], ["high", "Treble / Air"]])
        + sliderRow("Bands", "visualizer.bands", 24, 128, 4, (v) => v)
        + sliderRow("Amplitude", "visualizer.amplitude", 30, 380, 5, (v) => `${v}px`)
        + sliderRow("Stroke / Bar Width", "visualizer.thickness", 1, 20, 0.5, (v) => `${v}px`)
        + sliderRow("Bar Gap", "visualizer.gap", 0, 16, 0.5, (v) => `${v}px`)
        + sliderRow("Radial Radius", "visualizer.radius", 80, 440, 5, (v) => `${v}px`)
        + sliderRow("Rotation", "visualizer.rotation", -180, 180, 5, (v) => `${v}°`)
        + sliderRow("Center Y", "visualizer.y", 0.1, 1.0, 0.01, (v) => `${Math.round(v * 100)}%`)
        + sliderRow("Bloom Blur", "visualizer.glow", 0, 44, 1, (v) => `${v}px`)
        + sliderRow("Bloom Strength", "visualizer.glow_strength", 0, 2.5, 0.05, (v) => v.toFixed(2))
        + sliderRow("Sensitivity", "visualizer.sensitivity", 0.3, 4.0, 0.05, (v) => `${v.toFixed(2)}x`)
        + sliderRow("Smoothing", "visualizer.smoothing", 0, 0.92, 0.02, (v) => v.toFixed(2))
        + toggleRow("3D Floor Reflection", "visualizer.floor_reflection")
        + toggleRow("Wave Under-Fill", "visualizer.under_fill")
        + toggleRow("Mirror Symmetry", "visualizer.mirror")
        + toggleRow("Inward Rays", "visualizer.inward")
        + `</div>`;
    } else if (activeTab === "lyrics") {
      body.innerHTML = `<div class="rs-group"><h3>Karaoke Typography</h3>`
        + selectRow("Animation Style", "lyrics.style", [["word_pop", "Word Pop (+Scale)"], ["word_highlight", "Word Wipe Highlight"], ["neon_glow", "Neon Bloom Glow"], ["pill_box", "Viral Pill Box"], ["word_bounce", "Word Bounce"], ["underline", "Dynamic Underline"], ["clean_static", "Clean Static"]])
        + selectRow("Font Family", "lyrics.font", [["Segoe UI", "Segoe UI"], ["Montserrat", "Montserrat"], ["Impact", "Impact"], ["Arial", "Arial"], ["Georgia", "Georgia"], ["Trebuchet MS", "Trebuchet MS"], ["Verdana", "Verdana"], ["Consolas", "Consolas"], ["Chango", "Chango"], ["Anton", "Anton"]])
        + selectRow("Casing", "lyrics.casing", [["as_is", "As Typed"], ["upper", "ALL CAPS"], ["lower", "lowercase"], ["title", "Title Case"]])
        + sliderRow("Font Size", "lyrics.font_size", 28, 130, 2, (v) => `${v}px`)
        + sliderRow("Word Spacing", "lyrics.word_spacing", 0, 60, 1, (v) => `${v}px`)
        + sliderRow("Letter Spacing", "lyrics.letter_spacing", -4, 20, 0.5, (v) => `${v}px`)
        + sliderRow("Pop Scale", "lyrics.pop_scale", 1, 1.5, 0.02, (v) => `${v.toFixed(2)}x`)
        + colorRow("Active Word Color", "lyrics.highlight_color")
        + colorRow("Upcoming Color", "lyrics.base_color")
        + colorRow("Sung Color", "lyrics.past_color")
        + colorRow("Pill Box Color", "lyrics.pill_color")
        + colorRow("Outline Color", "lyrics.outline_color")
        + sliderRow("Outline Width", "lyrics.outline_width", 0, 12, 0.5, (v) => `${v}px`)
        + sliderRow("Drop Shadow", "lyrics.shadow_depth", 0, 16, 1, (v) => `${v}px`)
        + sliderRow("Active Glow", "lyrics.glow", 0, 36, 1, (v) => `${v}px`)
        + sliderRow("Max Line Width", "lyrics.max_width_pct", 45, 96, 1, (v) => `${v}%`)
        + sliderRow("Vertical Pos (Y)", "lyrics.y", 0.12, 0.88, 0.01, (v) => `${Math.round(v * 100)}%`)
        + toggleRow("Bold", "lyrics.bold")
        + toggleRow("Italic", "lyrics.italic")
        + toggleRow("Show Next Line", "lyrics.show_next_line")
        + `</div>`;
    } else if (activeTab === "overlays") {
      body.innerHTML = `<div class="rs-group"><h3>Cover Art / Vinyl Rig</h3>`
        + toggleRow("Enable Cover / Vinyl", "overlays.cover_enabled")
        + `<div style="display:flex;gap:6px"><button id="rs-pick-cov" class="glass tb-btn" style="flex:1">Choose Cover Art</button>${cfg.overlays.cover_path ? `<button id="rs-clear-cov" class="glass tb-btn">Clear</button>` : ""}</div>`
        + selectRow("Shape", "overlays.cover_shape", [["vinyl", "Spinning Vinyl"], ["circle", "Circle"], ["rounded", "Rounded Square"], ["square", "Square"]])
        + sliderRow("Size", "overlays.cover_size", 120, 620, 10, (v) => `${v}px`)
        + sliderRow("Spin RPM", "overlays.cover_spin_rpm", 0, 45, 1, (v) => `${v} rpm`)
        + sliderRow("Border Width", "overlays.cover_border", 0, 14, 1, (v) => `${v}px`)
        + colorRow("Border / Glow", "overlays.cover_border_color")
        + sliderRow("Beat Pulse", "overlays.cover_beat_pulse", 0, 0.25, 0.01, (v) => `${(v * 100).toFixed(0)}%`)
        + `</div><div class="rs-group"><h3>Metadata, Progress &amp; Handle</h3>`
        + toggleRow("Show Title & Artist", "overlays.show_metadata")
        + textRow("Song Title", "overlays.title_text", "Song title")
        + textRow("Artist", "overlays.artist_text", "Artist name")
        + toggleRow("Progress Bar", "overlays.progress_enabled")
        + colorRow("Progress Color", "overlays.progress_color")
        + toggleRow("Timecodes", "overlays.show_timecodes")
        + textRow("User Handle", "overlays.handle_text", "@yourhandle")
        + selectRow("Handle Anchor", "overlays.handle_anchor", [["bot_right", "Bottom Right"], ["bot_left", "Bottom Left"], ["bot_center", "Bottom Center"], ["top_right", "Top Right"], ["top_left", "Top Left"], ["top_center", "Top Center"]])
        + sliderRow("Handle Size", "overlays.handle_size", 16, 56, 1, (v) => `${v}px`)
        + colorRow("Handle Color", "overlays.handle_color")
        + sliderRow("Safety Pad Opacity", "overlays.safety_pad_opacity", 0, 1, 0.05, (v) => `${Math.round(v * 100)}%`)
        + `</div><div class="rs-group"><h3>Post-FX &amp; Grading</h3>`
        + sliderRow("Vignette", "overlays.vignette", 0, 1, 0.02, (v) => `${Math.round(v * 100)}%`)
        + sliderRow("Beat Flash", "overlays.beat_flash", 0, 0.5, 0.02, (v) => `${Math.round(v * 100)}%`)
        + sliderRow("Chromatic RGB Shift", "overlays.chromatic_aberration", 0, 18, 1, (v) => `${v}px`)
        + sliderRow("CRT Scanlines", "overlays.scanlines", 0, 0.6, 0.02, (v) => `${Math.round(v * 100)}%`)
        + sliderRow("Cinema Letterbox", "overlays.letterbox", 0, 0.16, 0.01, (v) => `${Math.round(v * 100)}%`)
        + sliderRow("Film Grain", "overlays.grain", 0, 0.3, 0.01, (v) => `${Math.round(v * 100)}%`)
        + colorRow("Tint Color", "overlays.tint_color")
        + sliderRow("Tint Strength", "overlays.tint_strength", 0, 0.45, 0.02, (v) => `${Math.round(v * 100)}%`)
        + `</div>`;
      $("#rs-pick-cov")?.addEventListener("click", async () => {
        const p = await invoke?.("pick_media", { kind: "cover" });
        if (!p) return;
        cfg.overlays.cover_path = p; cfg.overlays.cover_enabled = true;
        loadImageAsset(p, "cover"); persist(); renderInspector();
      });
      $("#rs-clear-cov")?.addEventListener("click", () => {
        cfg.overlays.cover_path = null; loadImageAsset(null, "cover"); persist(); renderInspector();
      });
    } else if (activeTab === "export") {
      body.innerHTML = `<div class="rs-group"><h3>Video Export</h3>`
        + selectRow("Resolution & Aspect", "export.resolution", [["1080x1920", "9:16 TikTok 1080p"], ["2160x3840", "9:16 4K UHD"], ["1920x1080", "16:9 YouTube 1080p"], ["1080x1350", "4:5 Reels Feed"], ["1080x1080", "1:1 Square"]])
        + selectRow("Frame Rate", "export.fps", [[24, "24 FPS (Cinema)"], [30, "30 FPS (Standard)"], [60, "60 FPS (Silky)"]])
        + selectRow("Hardware Encoder", "export.encoder", [["auto", "Auto (Best GPU)"], ["h264_qsv", "Intel QuickSync"], ["h264_nvenc", "NVIDIA NVENC"], ["h264_amf", "AMD AMF"], ["h264_videotoolbox", "Apple VideoToolbox"], ["libx264", "CPU x264"]])
        + sliderRow("Quality (CRF)", "export.crf", 12, 28, 1, (v) => v <= 16 ? `${v} (Master)` : v <= 20 ? `${v} (HQ)` : `${v}`)
        + `</div><div class="rs-group"><h3>Audio Mastering DSP</h3>`
        + sliderRow("Speed (Slowed / Sped)", "export.audio_speed", 0.75, 1.35, 0.01, (v) => `${v.toFixed(2)}x`)
        + sliderRow("Bass Boost", "export.bass_boost_db", 0, 10, 0.5, (v) => `+${v} dB`)
        + sliderRow("Reverb Tail", "export.reverb_pct", 0, 80, 2, (v) => `${v}%`)
        + toggleRow("Loudnorm (-14 LUFS)", "export.loudnorm")
        + sliderRow("Trim Start (sec)", "export.trim_start", 0, 600, 1, (v) => `${v}s`)
        + `</div>`;
    }

    body.querySelectorAll("[data-p]").forEach((el) => {
      const path = el.dataset.p;
      const ev = el.type === "range" || el.type === "color" || el.type === "text" ? "input" : "change";
      el.addEventListener(ev, () => {
        const val = el.type === "checkbox" ? el.checked : (el.type === "range" || el.dataset.p === "export.fps" ? Number(el.value) : el.value);
        setPath(cfg, path, val);
        const badge = el.parentElement?.querySelector(".rs-val");
        if (badge) {
          badge.textContent = FMT[path] ? FMT[path](val) : String(val);
        }
        persist();
      });
    });
  }

  // Tab bindings
  document.querySelectorAll(".rs-tab").forEach((b) => b.addEventListener("click", () => { activeTab = b.dataset.tab; renderInspector(); }));
  $("#rs-safe-zone")?.addEventListener("click", (e) => { safeZone = !safeZone; e.currentTarget.classList.toggle("active", safeZone); });
  $("#rs-idle-pulse")?.addEventListener("click", (e) => { idlePulse = !idlePulse; e.currentTarget.classList.toggle("active", idlePulse); });
  $("#rs-reset-pos")?.addEventListener("click", () => {
    cfg.lyrics.x = 0.5; cfg.lyrics.y = 0.52;
    cfg.visualizer.x = 0.5; cfg.visualizer.y = 0.85;
    cfg.overlays.cover_x = 0.5; cfg.overlays.cover_y = 0.27;
    persist(); renderInspector();
  });
  $("#rs-full-reset")?.addEventListener("click", () => {
    cfg = deepClone(DEFAULT_CFG);
    loadImageAsset(null, "bg");
    loadImageAsset(null, "cover");
    if ($("#rs-preset-badge")) $("#rs-preset-badge").textContent = "Emerald Plasma";
    persist(); renderInspector();
  });

  // Preview audio transport
  $("#rs-play")?.addEventListener("click", async () => {
    await ensureAudioLoaded();
    if (!audioEl?.src) return;
    const g = ensureAudioGraph();
    if (g?.ctx?.state === "suspended") await g.ctx.resume().catch(() => {});
    if (audioEl.paused) {
      audioEl.play().catch(() => {});
      $("#rs-play").textContent = "⏸";
    } else {
      audioEl.pause();
      $("#rs-play").textContent = "▶";
    }
  });
  audioEl?.addEventListener("ended", () => { $("#rs-play").textContent = "▶"; });
  $("#rs-seek")?.addEventListener("input", (e) => {
    if (audioEl?.duration) audioEl.currentTime = (Number(e.target.value) / 1000) * audioEl.duration;
  });
  $("#rs-vol")?.addEventListener("input", (e) => {
    const v = Number(e.target.value);
    if (audioEl) { audioEl.volume = v; audioEl.muted = v === 0; }
    $("#rs-mute").textContent = v === 0 ? "🔇" : (v < 0.5 ? "🔉" : "🔊");
  });
  $("#rs-mute")?.addEventListener("click", () => {
    if (!audioEl) return;
    audioEl.muted = !audioEl.muted;
    $("#rs-mute").textContent = audioEl.muted ? "🔇" : "🔊";
  });

  // Render execution
  async function startRender(previewDur = null) {
    if (!invoke) return;
    if (!(state.audio || state.audioBackup)) {
      $("#rs-status").textContent = "Select a project first";
      return;
    }
    rendering = true;
    renderStart = Date.now();
    $("#rs-post-actions").style.display = "none";
    $("#rs-hud").style.display = "flex";
    $("#rs-bar").style.width = "2%";
    $("#rs-pct").textContent = "2%";
    $("#rs-stage").textContent = previewDur ? "Starting 10s test clip" : "Starting studio render";
    $("#btn-render").disabled = true;
    $("#btn-render-test").disabled = true;
    try {
      const res = await invoke("run_render", {
        payload: {
          audio_path: state.audio || state.audioBackup,
          audio_backup: state.audioBackup || null,
          ass_path: state.ass || null,
          lines: state.lines || [],
          preset: cfg.preset,
          config: cfg,
          preview_duration: previewDur,
        },
      });
      lastOutput = res.output_path;
      $("#rs-bar").style.width = "100%";
      $("#rs-pct").textContent = "100%";
      $("#rs-stage").textContent = `Done (${res.encoder} · ${res.resolution})`;
      $("#rs-status").textContent = baseName(res.output_path);
      $("#rs-post-actions").style.display = "flex";
    } catch (e) {
      $("#rs-stage").textContent = `Error: ${String(e).slice(0, 80)}`;
      $("#rs-status").textContent = String(e);
    } finally {
      rendering = false;
      $("#btn-render").disabled = false;
      $("#btn-render-test").disabled = false;
    }
  }

  $("#btn-render")?.addEventListener("click", () => startRender(null));
  $("#btn-render-test")?.addEventListener("click", () => startRender(10));
  $("#rs-stop")?.addEventListener("click", async () => { await invoke?.("cancel_worker").catch(() => {}); });
  $("#rs-play-out")?.addEventListener("click", () => { if (lastOutput) invoke?.("open_path", { path: lastOutput }); });
  $("#rs-open-out")?.addEventListener("click", () => { if (lastOutput) invoke?.("open_folder", { path: lastOutput }); });

  renderInspector();
  if (cfg.background.path) loadImageAsset(cfg.background.path, "bg");
  if (cfg.overlays.cover_path) loadImageAsset(cfg.overlays.cover_path, "cover");
  requestAnimationFrame(drawFrame);

  return {
    onProjectChange() {
      loadedAudioPath = null;
      ensureAudioLoaded();
    },
    activateProfile(profileName = "speech") {
      cfg.profile = profileName;
      const curTpl = TEMPLATES.find((t) => t.id === cfg.preset);
      if (!curTpl || (curTpl.profile || "music") !== profileName) {
        const fallback = TEMPLATES.find((t) => (t.profile || "music") === profileName);
        if (fallback) {
          cfg = deepMerge(DEFAULT_CFG, fallback.patch);
          cfg.preset = fallback.id;
          cfg.profile = profileName;
          if ($("#rs-preset-badge")) $("#rs-preset-badge").textContent = fallback.name;
        }
      }
      loadedAudioPath = null;
      ensureAudioLoaded();
      persist();
      renderInspector();
    },
    onLogLine(msg) {
      if (!rendering) return;
      const m = msg.match(/\[render-progress\]\s+pct=(\d+)\s+stage="([^"]+)"(?:\s+frame=(\S+))?(?:\s+fps=([\d.]+))?/);
      if (!m) return;
      const pct = Number(m[1]), stage = m[2], fps = m[4];
      $("#rs-bar").style.width = `${pct}%`;
      $("#rs-pct").textContent = `${pct}%`;
      const el = (Date.now() - renderStart) / 1000;
      const eta = pct >= 10 && pct < 100 ? ` · ~${fmtClock(el * (100 - pct) / pct).slice(0, 4)} left` : "";
      $("#rs-stage").textContent = `${stage}${fps ? ` · ${fps} fps` : ""}${eta}`;
    },
    getConfig: () => deepClone(cfg),
    getPresets: () => deepClone(userPresets),
    applySettings(savedCfg, savedPresets) {
      if (savedCfg) cfg = deepMerge(DEFAULT_CFG, savedCfg);
      if (Array.isArray(savedPresets)) userPresets = deepClone(savedPresets);
      const tpl = TEMPLATES.find((x) => x.id === cfg.preset);
      if (tpl && $("#rs-preset-badge")) $("#rs-preset-badge").textContent = tpl.name;
      if (cfg.background.path) loadImageAsset(cfg.background.path, "bg");
      if (cfg.overlays.cover_path) loadImageAsset(cfg.overlays.cover_path, "cover");
      renderInspector();
    },
  };
}
