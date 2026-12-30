"""TikTok Wizard V2 — 1:1 WYSIWYG Studio Render Engine.

Streams composited RGB24 frames directly into FFmpeg with hardware encoding
(QSV / NVENC / AMF / VideoToolbox, automatic libx264 fallback on failure).
Zero modification to V1 golden ASS writer or particle cache contracts.
"""

from __future__ import annotations

import copy
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

SAMPLE_RATE = 44100


# ---------------------------------------------------------------------------
# SSOT Default Studio Configuration & 10 Curated Templates
# ---------------------------------------------------------------------------
DEFAULT_STUDIO_CONFIG: dict[str, Any] = {
    "schema_version": 1,
    "preset": "emerald_plasma",
    "background": {
        "mode": "twin_aurora",
        "path": None,
        "fit_mode": "blur_pad",
        "color1": "#39ff14",
        "color2": "#00ffaa",
        "bg_color": "#030604",
        "blur": 18.0,
        "brightness": 0.72,
        "saturation": 1.15,
        "intensity": 1.0,
        "speed": 1.0,
        "ken_burns": 1.08,
        "beat_zoom": 0.025,
        "beat_shake": 4.0,
    },
    "particles": {
        "type": "spores",
        "color": "#55ff22",
        "color2": "#b8ff8a",
        "count": 140,
        "size": 1.0,
        "speed": 0.9,
        "opacity": 0.9,
        "beat_pulse": 0.65,
    },
    "visualizer": {
        "type": "glow_wave",
        "color1": "#39ff14",
        "color2": "#d4ff33",
        "opacity": 0.96,
        "bands": 64,
        "freq_range": "full",
        "amplitude": 190.0,
        "thickness": 5.0,
        "gap": 4.0,
        "radius": 250.0,
        "rotation": 0.0,
        "x": 0.5,
        "y": 0.85,
        "glow": 22.0,
        "glow_strength": 1.4,
        "sensitivity": 1.2,
        "smoothing": 0.72,
        "floor_reflection": True,
        "under_fill": True,
        "mirror": True,
        "inward": False,
    },
    "lyrics": {
        "style": "word_pop",
        "font": "Segoe UI",
        "font_size": 76,
        "bold": True,
        "italic": False,
        "casing": "as_is",
        "letter_spacing": 0.0,
        "word_spacing": 12.0,
        "base_color": "#d8e4dc",
        "highlight_color": "#7dff33",
        "past_color": "#ffffff",
        "pill_color": "#28c818",
        "outline_color": "#000000",
        "outline_width": 5.0,
        "shadow_depth": 4.0,
        "glow": 16.0,
        "pop_scale": 1.22,
        "max_width_pct": 88.0,
        "x": 0.5,
        "y": 0.52,
        "show_next_line": True,
    },
    "overlays": {
        "cover_enabled": False,
        "cover_path": None,
        "cover_shape": "vinyl",
        "cover_size": 340.0,
        "cover_x": 0.5,
        "cover_y": 0.27,
        "cover_spin_rpm": 12.0,
        "cover_beat_pulse": 0.05,
        "cover_border": 4.0,
        "cover_border_color": "#39ff14",
        "title_text": "",
        "artist_text": "",
        "show_metadata": False,
        "progress_enabled": True,
        "progress_y": 0.905,
        "progress_width": 0.72,
        "progress_color": "#39ff14",
        "show_timecodes": True,
        "handle_text": "",
        "handle_anchor": "bot_right",
        "handle_x": 0.94,
        "handle_y": 0.875,
        "handle_size": 26,
        "handle_color": "#e8f5ea",
        "handle_opacity": 0.82,
        "safety_pad_opacity": 0.65,
        "safety_pad_height": 0.09,
        "vignette": 0.52,
        "beat_flash": 0.08,
        "chromatic_aberration": 2.0,
        "scanlines": 0.0,
        "letterbox": 0.0,
        "grain": 0.03,
        "tint_color": "#39ff14",
        "tint_strength": 0.0,
        "fade_in": 0.6,
        "fade_out": 1.0,
    },
    "export": {
        "resolution": "1080x1920",
        "fps": 30,
        "crf": 18,
        "encoder": "auto",
        "audio_speed": 1.0,
        "bass_boost_db": 0.0,
        "reverb_pct": 0.0,
        "loudnorm": True,
        "trim_start": 0.0,
        "trim_duration": None,
        "fade_in_audio": 0.25,
        "fade_out_audio": 0.6,
    },
}


STUDIO_PRESETS: dict[str, dict[str, Any]] = {
    "emerald_plasma": {
        "background": {"mode": "twin_aurora", "color1": "#39ff14", "color2": "#00ffaa", "bg_color": "#020603", "intensity": 1.05},
        "particles": {"type": "spores", "color": "#66ff22", "color2": "#d4ff7a", "count": 150, "beat_pulse": 0.75},
        "visualizer": {"type": "glow_wave", "color1": "#39ff14", "color2": "#d4ff33", "floor_reflection": True, "under_fill": True, "y": 0.85, "glow": 24.0},
        "lyrics": {"style": "neon_glow", "highlight_color": "#7dff33", "glow": 20.0},
        "overlays": {"progress_color": "#39ff14", "cover_border_color": "#39ff14", "vignette": 0.54},
    },
    "cyber_radial": {
        "background": {"mode": "cyber_grid", "color1": "#00f0ff", "color2": "#ff00e5", "bg_color": "#060412", "intensity": 1.0},
        "particles": {"type": "neon_stars", "color": "#00f0ff", "color2": "#ff2df7", "count": 110, "beat_pulse": 0.8},
        "visualizer": {"type": "circle", "color1": "#00f0ff", "color2": "#ff00e5", "x": 0.5, "y": 0.34, "radius": 220.0, "amplitude": 150.0, "glow": 20.0},
        "lyrics": {"style": "word_pop", "highlight_color": "#00f0ff", "y": 0.66, "glow": 18.0},
        "overlays": {"cover_enabled": True, "cover_shape": "circle", "cover_size": 360.0, "cover_y": 0.34, "cover_border_color": "#00f0ff", "progress_color": "#00f0ff"},
    },
    "phonk_drift": {
        "background": {"mode": "nebula", "color1": "#ff1e3c", "color2": "#6b0014", "bg_color": "#090204", "beat_zoom": 0.05, "beat_shake": 12.0},
        "particles": {"type": "radial_burst", "color": "#ff2a4d", "color2": "#ff9e2c", "count": 160, "beat_pulse": 1.4},
        "visualizer": {"type": "mirror", "color1": "#ff1e3c", "color2": "#ffffff", "y": 0.5, "amplitude": 260.0, "thickness": 10.0, "glow": 24.0},
        "lyrics": {"style": "word_bounce", "casing": "upper", "font": "Impact", "font_size": 84, "highlight_color": "#ff2a4d", "y": 0.24, "pop_scale": 1.32},
        "overlays": {"chromatic_aberration": 7.0, "beat_flash": 0.22, "letterbox": 0.07, "grain": 0.08, "progress_color": "#ff2a4d"},
    },
    "viral_pill_pop": {
        "background": {"mode": "nebula", "color1": "#ff2d6f", "color2": "#25f4ee", "bg_color": "#07060f", "intensity": 0.9},
        "particles": {"type": "bokeh_dust", "color": "#25f4ee", "color2": "#ff2d6f", "count": 55, "size": 1.4, "beat_pulse": 0.5},
        "visualizer": {"type": "bars", "color1": "#ff2d6f", "color2": "#25f4ee", "y": 0.86, "amplitude": 170.0, "thickness": 8.0, "glow": 16.0},
        "lyrics": {"style": "pill_box", "pill_color": "#ff2d6f", "highlight_color": "#ffffff", "base_color": "#f0f4ff", "y": 0.52, "pop_scale": 1.15},
        "overlays": {"progress_color": "#25f4ee", "vignette": 0.42},
    },
    "lofi_vinyl": {
        "background": {"mode": "gradient", "color1": "#2d1f36", "color2": "#0e0c14", "bg_color": "#0b0910", "beat_zoom": 0.01, "beat_shake": 0.0},
        "particles": {"type": "fireflies", "color": "#ffd28a", "color2": "#ff9955", "count": 65, "speed": 0.45, "beat_pulse": 0.25},
        "visualizer": {"type": "dual_wave", "color1": "#ffd28a", "color2": "#ff8f5c", "y": 0.84, "amplitude": 130.0, "thickness": 4.0, "glow": 18.0},
        "lyrics": {"style": "word_highlight", "highlight_color": "#ffd28a", "base_color": "#e8ddd0", "past_color": "#fff5e8", "y": 0.62, "glow": 10.0},
        "overlays": {"cover_enabled": True, "cover_shape": "vinyl", "cover_size": 380.0, "cover_y": 0.30, "cover_spin_rpm": 16.0, "cover_border_color": "#ffd28a", "grain": 0.08, "scanlines": 0.06, "tint_color": "#ffae66", "tint_strength": 0.08, "progress_color": "#ffd28a"},
    },
    "hyperpop_nova": {
        "background": {"mode": "twin_aurora", "color1": "#ff2df7", "color2": "#25f4ee", "bg_color": "#080312", "intensity": 1.2, "speed": 1.6},
        "particles": {"type": "radial_burst", "color": "#ff40f0", "color2": "#00fff2", "count": 140, "beat_pulse": 1.2},
        "visualizer": {"type": "starburst", "color1": "#ff2df7", "color2": "#00f6ff", "x": 0.5, "y": 0.34, "radius": 180.0, "amplitude": 170.0, "glow": 26.0},
        "lyrics": {"style": "neon_glow", "casing": "upper", "highlight_color": "#ff5ef7", "glow": 24.0, "y": 0.64, "pop_scale": 1.28},
        "overlays": {"chromatic_aberration": 5.0, "beat_flash": 0.14, "progress_color": "#ff2df7"},
    },
    "minimal_glass": {
        "background": {"mode": "gradient", "color1": "#18202c", "color2": "#07090d", "bg_color": "#06080b", "beat_zoom": 0.008, "beat_shake": 0.0},
        "particles": {"type": "none"},
        "visualizer": {"type": "ring", "color1": "#ffffff", "color2": "#9ecbff", "x": 0.5, "y": 0.33, "radius": 210.0, "amplitude": 65.0, "thickness": 3.0, "glow": 12.0},
        "lyrics": {"style": "underline", "highlight_color": "#ffffff", "base_color": "#a8b3c2", "outline_width": 0.0, "shadow_depth": 6.0, "y": 0.64},
        "overlays": {"cover_enabled": True, "cover_shape": "rounded", "cover_size": 310.0, "cover_y": 0.33, "cover_border": 2.0, "cover_border_color": "#ffffff", "progress_color": "#9ecbff", "vignette": 0.38},
    },
    "inferno_ember": {
        "background": {"mode": "twin_aurora", "color1": "#ff5500", "color2": "#ffb700", "bg_color": "#0b0301", "intensity": 1.15},
        "particles": {"type": "rising_embers", "color": "#ff5e00", "color2": "#ffe066", "count": 155, "speed": 1.35, "beat_pulse": 1.0},
        "visualizer": {"type": "segmented_bars", "color1": "#ff3b00", "color2": "#ffd60a", "y": 0.86, "amplitude": 200.0, "thickness": 10.0, "glow": 18.0},
        "lyrics": {"style": "word_pop", "highlight_color": "#ffb703", "past_color": "#ffffff", "y": 0.50, "glow": 18.0},
        "overlays": {"beat_flash": 0.12, "progress_color": "#ff8800", "vignette": 0.58},
    },
    "arctic_ribbon": {
        "background": {"mode": "nebula", "color1": "#00d4ff", "color2": "#6c63ff", "bg_color": "#030712", "intensity": 0.95},
        "particles": {"type": "cinematic_snow", "color": "#e0f7ff", "color2": "#80e5ff", "count": 120, "speed": 0.85, "beat_pulse": 0.3},
        "visualizer": {"type": "curved_ribbon", "color1": "#00e5ff", "color2": "#9b5de5", "y": 0.82, "amplitude": 180.0, "thickness": 5.0, "glow": 22.0},
        "lyrics": {"style": "word_highlight", "highlight_color": "#7ce8ff", "base_color": "#cfdbe8", "y": 0.50, "glow": 14.0},
        "overlays": {"progress_color": "#00d4ff", "vignette": 0.45},
    },
    "golden_ballad": {
        "background": {"mode": "nebula", "color1": "#ffb800", "color2": "#8a4fff", "bg_color": "#08050d", "intensity": 0.88},
        "particles": {"type": "bokeh_dust", "color": "#ffd166", "color2": "#ffefc2", "count": 70, "size": 1.5, "speed": 0.55, "beat_pulse": 0.45},
        "visualizer": {"type": "center_flower", "color1": "#ffd166", "color2": "#c77dff", "x": 0.5, "y": 0.34, "radius": 170.0, "amplitude": 140.0, "glow": 20.0},
        "lyrics": {"style": "neon_glow", "highlight_color": "#ffd166", "base_color": "#e6e0f0", "y": 0.65, "glow": 16.0},
        "overlays": {"progress_color": "#ffd166", "vignette": 0.55},
    },
    # Speech / Narration Studio Presets (calm, zero shake/flash, high caption legibility)
    "clean_storytime": {
        "background": {"mode": "gradient", "color1": "#111827", "color2": "#05070d", "bg_color": "#05070d", "beat_zoom": 0.0, "beat_shake": 0.0, "ken_burns": 1.04},
        "particles": {"type": "none"},
        "visualizer": {"type": "glow_wave", "color1": "#25f4ee", "color2": "#60a5fa", "y": 0.90, "amplitude": 75.0, "thickness": 4.0, "glow": 12.0, "glow_strength": 0.8, "floor_reflection": False, "under_fill": True, "sensitivity": 1.1},
        "lyrics": {"style": "pill_box", "font": "Segoe UI", "font_size": 70, "pill_color": "#0ea5e9", "highlight_color": "#ffffff", "base_color": "#e5e7eb", "past_color": "#9ca3af", "y": 0.50, "pop_scale": 1.08, "glow": 0.0},
        "overlays": {"progress_enabled": True, "progress_color": "#25f4ee", "vignette": 0.35, "beat_flash": 0.0, "chromatic_aberration": 0.0, "grain": 0.0},
    },
    "editorial_explainer": {
        "background": {"mode": "gradient", "color1": "#1b2028", "color2": "#0c0f14", "bg_color": "#0c0f14", "beat_zoom": 0.0, "beat_shake": 0.0, "ken_burns": 1.05},
        "particles": {"type": "none"},
        "visualizer": {"type": "none"},
        "lyrics": {"style": "underline", "font": "Segoe UI", "font_size": 68, "highlight_color": "#f8fafc", "base_color": "#94a3b8", "past_color": "#e2e8f0", "outline_width": 0.0, "shadow_depth": 4.0, "y": 0.48, "glow": 0.0},
        "overlays": {"progress_enabled": True, "progress_color": "#38bdf8", "vignette": 0.28, "beat_flash": 0.0, "chromatic_aberration": 0.0, "grain": 0.01},
    },
    "warm_audiobook": {
        "background": {"mode": "gradient", "color1": "#291c12", "color2": "#0d0906", "bg_color": "#0d0906", "beat_zoom": 0.0, "beat_shake": 0.0, "ken_burns": 1.03},
        "particles": {"type": "fireflies", "color": "#ffd28a", "color2": "#ffab5c", "count": 42, "speed": 0.35, "beat_pulse": 0.0},
        "visualizer": {"type": "dual_wave", "color1": "#ffd28a", "color2": "#c97a3d", "y": 0.88, "amplitude": 60.0, "thickness": 3.5, "glow": 10.0, "glow_strength": 0.7, "sensitivity": 1.0},
        "lyrics": {"style": "word_highlight", "font": "Georgia", "font_size": 66, "highlight_color": "#ffd28a", "base_color": "#d6c8b8", "past_color": "#f5ece0", "outline_width": 0.0, "shadow_depth": 5.0, "y": 0.50, "glow": 0.0},
        "overlays": {"progress_enabled": True, "progress_color": "#ffd28a", "vignette": 0.48, "beat_flash": 0.0, "chromatic_aberration": 0.0, "grain": 0.04, "tint_color": "#ffb366", "tint_strength": 0.05},
    },
    "bold_facts_hook": {
        "background": {"mode": "solid", "bg_color": "#090d16", "beat_zoom": 0.0, "beat_shake": 0.0, "ken_burns": 1.0},
        "particles": {"type": "none"},
        "visualizer": {"type": "bars", "color1": "#facc15", "color2": "#fb923c", "y": 0.94, "amplitude": 70.0, "thickness": 8.0, "glow": 6.0, "glow_strength": 0.6, "sensitivity": 1.0},
        "lyrics": {"style": "word_pop", "casing": "upper", "font": "Impact", "font_size": 78, "highlight_color": "#facc15", "base_color": "#ffffff", "past_color": "#cbd5e1", "outline_width": 5.0, "y": 0.46, "pop_scale": 1.14, "glow": 0.0},
        "overlays": {"progress_enabled": True, "progress_color": "#facc15", "vignette": 0.30, "beat_flash": 0.0, "chromatic_aberration": 0.0, "grain": 0.0},
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        elif v is not None:
            out[k] = copy.deepcopy(v)
    return out


def _hex_rgb(c: str | None, fallback: tuple[int, int, int] = (255, 255, 255)) -> tuple[int, int, int]:
    if not c or not isinstance(c, str):
        return fallback
    s = c.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) >= 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            return fallback
    return fallback


def _lerp_rgb(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
    )


def _emit_progress(pct: float, stage: str, frame: int | None = None, total: int | None = None, fps: float | None = None) -> None:
    parts = [f"[render-progress] pct={int(max(0, min(100, round(pct))))} stage={json.dumps(stage)}"]
    if frame is not None and total is not None:
        parts.append(f"frame={frame}/{total}")
    if fps is not None:
        parts.append(f"fps={fps:.1f}")
    sys.stderr.write(" ".join(parts) + "\n")
    sys.stderr.flush()


def _parse_resolution(res: str) -> tuple[int, int]:
    m = re.match(r"^\s*(\d+)\s*x\s*(\d+)\s*$", str(res or "1080x1920"))
    if not m:
        return (1080, 1920)
    w, h = max(128, int(m.group(1))), max(128, int(m.group(2)))
    return (w - (w % 2), h - (h % 2))


def _resolve_font(family: str, size_px: int, bold: bool = True, italic: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size_px = max(10, int(round(size_px)))
    fam = (family or "Segoe UI").lower().strip()
    candidates: list[str] = []
    if os.name == "nt":
        fdir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        win_map = {
            "segoe ui": ["segoeuib.ttf" if bold else "segoeui.ttf", "arialbd.ttf"],
            "montserrat": ["Montserrat-Bold.ttf", "arialbd.ttf", "segoeuib.ttf"],
            "impact": ["impact.ttf", "arialbd.ttf"],
            "arial": ["arialbi.ttf" if (bold and italic) else ("arialbd.ttf" if bold else "arial.ttf")],
            "georgia": ["georgiab.ttf" if bold else "georgia.ttf"],
            "bebas neue": ["BebasNeue-Regular.ttf", "impact.ttf", "arialbd.ttf"],
            "trebuchet ms": ["trebucbd.ttf" if bold else "trebuc.ttf"],
            "verdana": ["verdanab.ttf" if bold else "verdana.ttf"],
            "consolas": ["consolab.ttf" if bold else "consola.ttf"],
            "chango": ["Chango-Regular.ttf", "impact.ttf", "arialbd.ttf"],
            "anton": ["Anton-Regular.ttf", "impact.ttf"],
        }
        for name in win_map.get(fam, [f"{fam}.ttf", "arialbd.ttf", "segoeuib.ttf"]):
            candidates.append(str(fdir / name))
    elif platform.system() == "Darwin":
        for d in (Path("/System/Library/Fonts/Supplemental"), Path("/Library/Fonts")):
            candidates.extend([str(d / f"{family}.ttf"), str(d / "Arial Bold.ttf"), str(d / "Helvetica.ttc")])
    else:
        for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
            candidates.append(p)

    # Check bundled fonts next to engine if present
    eng_fonts = Path(__file__).resolve().parents[1] / "engine" / "fonts"
    if eng_fonts.is_dir():
        for fp in eng_fonts.rglob("*.ttf"):
            if fam.replace(" ", "") in fp.stem.lower().replace("-", "").replace("_", ""):
                candidates.insert(0, str(fp))

    for c in candidates:
        if Path(c).is_file():
            try:
                return ImageFont.truetype(c, size=size_px)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size_px)
    except TypeError:
        return ImageFont.load_default()


def _apply_casing(text: str, casing: str) -> str:
    c = (casing or "as_is").lower()
    if c == "upper":
        return text.upper()
    if c == "lower":
        return text.lower()
    if c == "title":
        return text.title()
    return text


def _fmt_timecode(sec: float) -> str:
    s = max(0, int(sec))
    return f"{s // 60}:{s % 60:02d}"


def _parse_ass_time(ts: str) -> float:
    m = re.match(r"(\d+):(\d+):(\d+(?:\.\d+)?)", ts.strip())
    if not m:
        return 0.0
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def _load_lyrics(payload: dict[str, Any], ass_path: Path | None) -> list[dict[str, Any]]:
    """Resolve synced lines with embedded words from payload, manifest, or ASS fallback."""
    lines: list[dict[str, Any]] = []
    if isinstance(payload.get("lines"), list) and payload["lines"]:
        lines = copy.deepcopy(payload["lines"])
    elif ass_path and ass_path.with_name("alignment_manifest.json").is_file():
        try:
            m = json.loads(ass_path.with_name("alignment_manifest.json").read_text(encoding="utf-8"))
            raw_lines = m.get("lines") or []
            raw_words = m.get("words") or []
            by_li: dict[int, list[dict[str, Any]]] = {}
            for w in raw_words:
                by_li.setdefault(int(w.get("line_index", 0)), []).append(w)
            for idx, ln in enumerate(raw_lines):
                lc = dict(ln)
                if not lc.get("words"):
                    lc["words"] = by_li.get(idx, [])
                lines.append(lc)
        except Exception:
            pass
    elif ass_path and ass_path.is_file():
        for raw in ass_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if raw.startswith("Dialogue:"):
                parts = raw.split(",", 9)
                if len(parts) == 10:
                    st = _parse_ass_time(parts[1])
                    en = _parse_ass_time(parts[2])
                    clean = re.sub(r"\{[^}]*\}", "", parts[9]).strip()
                    if clean:
                        toks = clean.split()
                        dw = max(0.05, (en - st) / max(1, len(toks)))
                        ws = [{"text": tok, "start_sec": st + i * dw, "end_sec": st + (i + 1) * dw} for i, tok in enumerate(toks)]
                        lines.append({"text": clean, "start_sec": st, "end_sec": en, "words": ws})

    # Normalize every line to have valid words[]
    norm: list[dict[str, Any]] = []
    for ln in lines:
        s = float(ln.get("start_sec", ln.get("start", 0.0)))
        e = float(ln.get("end_sec", ln.get("end", s + 1.0)))
        words = ln.get("words") or []
        if not words and ln.get("text"):
            toks = str(ln["text"]).split()
            dw = max(0.05, (e - s) / max(1, len(toks)))
            words = [{"text": tok, "start_sec": s + i * dw, "end_sec": s + (i + 1) * dw} for i, tok in enumerate(toks)]
        nw = []
        for w in words:
            ws = float(w.get("start_sec", w.get("start", s)))
            we = float(w.get("end_sec", w.get("end", ws + 0.1)))
            txt = str(w.get("text") or w.get("word") or "").strip()
            if txt:
                nw.append({"text": txt, "start_sec": ws, "end_sec": max(ws + 0.02, we)})
        if nw:
            norm.append({"text": " ".join(x["text"] for x in nw), "start_sec": nw[0]["start_sec"], "end_sec": nw[-1]["end_sec"], "words": nw})
    return norm


# ---------------------------------------------------------------------------
# Stage 1: Audio Trim & DSP Mastering
# ---------------------------------------------------------------------------
def _master_audio(audio_src: Path, out_wav: Path, exp: dict[str, Any], preview_dur: float | None, ffmpeg_bin: str) -> float:
    speed = max(0.5, min(2.0, float(exp.get("audio_speed", 1.0))))
    bass_db = float(exp.get("bass_boost_db", 0.0))
    reverb = max(0.0, min(100.0, float(exp.get("reverb_pct", 0.0))))
    loudnorm = bool(exp.get("loudnorm", True))
    trim_start = max(0.0, float(exp.get("trim_start", 0.0)))
    trim_dur = preview_dur if preview_dur is not None else exp.get("trim_duration")
    fade_in = max(0.0, float(exp.get("fade_in_audio", 0.25)))
    fade_out = max(0.0, float(exp.get("fade_out_audio", 0.6)))

    info = sf.info(str(audio_src))
    src_dur = max(0.2, float(info.frames) / float(info.samplerate))
    avail = max(0.2, src_dur - trim_start)
    seg_dur = min(avail, float(trim_dur)) if trim_dur else avail
    out_dur = max(0.2, seg_dur / speed)

    af: list[str] = []
    if bass_db > 0.05:
        af.append(f"bass=g={bass_db:.2f}:f=95:w=0.6")
    if reverb > 1.0:
        decay = min(0.65, reverb / 100.0 * 0.6)
        af.append(f"aecho=0.8:0.88:420:{decay:.2f}")
    if abs(speed - 1.0) > 0.005:
        af.append(f"atempo={speed:.4f}")
    if loudnorm and out_dur >= 1.0:
        af.append("loudnorm=I=-14:TP=-1.0:LRA=11")
    if fade_in > 0.02 and fade_in < out_dur * 0.5:
        af.append(f"afade=t=in:st=0:d={fade_in:.2f}")
    if fade_out > 0.02 and fade_out < out_dur * 0.5:
        af.append(f"afade=t=out:st={max(0.0, out_dur - fade_out):.2f}:d={fade_out:.2f}")

    cmd = [ffmpeg_bin, "-y"]
    if trim_start > 0:
        cmd += ["-ss", f"{trim_start:.3f}"]
    cmd += ["-t", f"{seg_dur:.3f}", "-i", str(audio_src)]
    if af:
        cmd += ["-af", ",".join(af)]
    cmd += ["-ar", str(SAMPLE_RATE), "-ac", "2", "-c:a", "pcm_s16le", str(out_wav)]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    m_info = sf.info(str(out_wav))
    return max(0.2, float(m_info.frames) / float(m_info.samplerate))


# ---------------------------------------------------------------------------
# Stage 2: Log-FFT Spectrum & Transient Beat Analysis
# ---------------------------------------------------------------------------
def _analyze_audio(wav_path: Path, fps: int, viz_cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    n_frames = max(1, int(round(len(mono) / sr * fps)))
    n_bands = max(24, min(128, int(viz_cfg.get("bands", 64))))
    freq_range = str(viz_cfg.get("freq_range", "full"))
    sensitivity = max(0.3, min(3.0, float(viz_cfg.get("sensitivity", 1.2))))
    smooth = max(0.0, min(0.95, float(viz_cfg.get("smoothing", 0.72))))

    f_lo, f_hi = {"bass": (28.0, 260.0), "mid": (220.0, 3200.0), "high": (2400.0, 14500.0)}.get(freq_range, (30.0, 14000.0))
    n_fft = 2048
    hop = sr / float(fps)
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    edges = np.geomspace(f_lo, min(f_hi, sr * 0.48), n_bands + 1)
    bin_idx = [np.where((freqs >= edges[i]) & (freqs <= edges[i + 1]))[0] for i in range(n_bands)]
    # Ensure every band maps to at least one FFT bin
    for i, idxs in enumerate(bin_idx):
        if len(idxs) == 0:
            nearest = int(np.argmin(np.abs(freqs - math.sqrt(edges[i] * edges[i + 1]))))
            bin_idx[i] = np.array([nearest])
    bass_bins = np.where((freqs >= 30.0) & (freqs <= 125.0))[0]
    tilt = np.linspace(0.65, 1.35, n_bands, dtype=np.float32)

    bands = np.zeros((n_frames, n_bands), dtype=np.float32)
    bass_raw = np.zeros(n_frames, dtype=np.float32)
    padded = np.pad(mono, (n_fft // 2, n_fft // 2))
    for i in range(n_frames):
        pos = int(round(i * hop))
        seg = padded[pos : pos + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        mag = np.abs(np.fft.rfft(seg * win)) / (n_fft * 0.5)
        db = 20.0 * np.log10(np.maximum(mag, 1e-6))
        for b, idxs in enumerate(bin_idx):
            bands[i, b] = float(np.mean(db[idxs]))
        bass_raw[i] = float(np.mean(mag[bass_bins])) if len(bass_bins) else 0.0

    # Adaptive per-band dynamic range expansion
    p12 = np.percentile(bands, 12.0, axis=0)
    p98 = np.percentile(bands, 98.0, axis=0)
    span = np.maximum(p98 - p12, 8.0)
    norm = np.clip((bands - p12) / span, 0.0, 1.0) * tilt[None, :] * sensitivity
    norm = np.clip(norm, 0.0, 1.25)

    # Exponential attack/decay smoothing
    attack = 0.85
    decay = 1.0 - smooth
    out_bands = np.zeros_like(norm)
    cur = np.zeros(n_bands, dtype=np.float32)
    for i in range(n_frames):
        rising = norm[i] > cur
        cur = np.where(rising, cur + (norm[i] - cur) * attack, cur + (norm[i] - cur) * max(0.08, decay))
        out_bands[i] = np.clip(cur, 0.0, 1.0)

    # Sub-bass & kick transient envelope
    b_max = max(float(np.percentile(bass_raw, 98.0)), 1e-5)
    bass_env = np.clip(bass_raw / b_max, 0.0, 1.0)
    diff = np.maximum(0.0, np.diff(bass_env, prepend=bass_env[0]))
    d_max = max(float(np.percentile(diff, 98.0)), 1e-5)
    beat_raw = np.clip((diff / d_max) ** 1.15, 0.0, 1.0)
    beat_env = np.zeros_like(beat_raw)
    bv = 0.0
    for i in range(n_frames):
        bv = max(float(beat_raw[i]), bv * 0.78)
        beat_env[i] = bv

    return out_bands, bass_env, beat_env


# ---------------------------------------------------------------------------
# Stage 3: Layer Renderers
# ---------------------------------------------------------------------------
class _ParticleSystem:
    def __init__(self, cfg: dict[str, Any], W: int, H: int, seed: int = 42) -> None:
        self.type = str(cfg.get("type", "spores")).lower()
        self.count = max(0, min(400, int(cfg.get("count", 140))))
        self.size = max(0.3, min(3.0, float(cfg.get("size", 1.0))))
        self.speed = max(0.1, min(3.0, float(cfg.get("speed", 0.9))))
        self.opacity = max(0.0, min(1.0, float(cfg.get("opacity", 0.9))))
        self.beat_pulse = max(0.0, min(2.0, float(cfg.get("beat_pulse", 0.65))))
        self.c1 = _hex_rgb(cfg.get("color"), (102, 255, 34))
        self.c2 = _hex_rgb(cfg.get("color2"), (212, 255, 122))
        self.W, self.H = W, H
        self.scale = min(W, H) / 1080.0
        rng = np.random.default_rng(seed)

        self.x = rng.uniform(0, W, self.count).astype(np.float32)
        self.y = rng.uniform(0, H, self.count).astype(np.float32)
        self.wx = rng.uniform(-1.1, 1.1, self.count).astype(np.float32)
        self.wy = rng.uniform(-1.1, 1.1, self.count).astype(np.float32)
        self.wz = rng.uniform(0.1, 2.0, self.count).astype(np.float32)
        self.vx = rng.uniform(-0.8, 0.8, self.count).astype(np.float32)
        self.vy = rng.uniform(-1.8, -0.35, self.count).astype(np.float32)
        self.depth = rng.uniform(0.25, 1.0, self.count).astype(np.float32)
        self.phase = rng.uniform(0, math.pi * 2, self.count).astype(np.float32)
        self.color_mix = rng.uniform(0, 1, self.count).astype(np.float32)

        if self.type == "cinematic_snow":
            self.vy = rng.uniform(1.4, 3.8, self.count).astype(np.float32)
        elif self.type == "rising_embers":
            self.vy = rng.uniform(-5.5, -2.0, self.count).astype(np.float32)
        elif self.type == "matrix_rain":
            self.vx[:] = 0.0
            self.vy = rng.uniform(6.0, 15.0, self.count).astype(np.float32)
        elif self.type == "bokeh_dust":
            self.vy = rng.uniform(-0.9, -0.2, self.count).astype(np.float32)

        self.sparks: list[list[float]] = []
        self.rng = rng
        self._sprite_soft = self._make_glow_sprite(self.c1, 24, 1.6)
        self._sprite_hot = self._make_glow_sprite(self.c2, 16, 2.2)

    @staticmethod
    def _make_glow_sprite(rgb: tuple[int, int, int], r: int, power: float) -> np.ndarray:
        y, x = np.ogrid[-r : r + 1, -r : r + 1]
        d = np.sqrt(x * x + y * y) / float(r)
        a = np.clip(1.0 - d, 0.0, 1.0) ** power
        core = np.clip(1.0 - d * 2.8, 0.0, 1.0)
        sp = np.zeros((2 * r + 1, 2 * r + 1, 4), dtype=np.float32)
        sp[..., 0] = np.clip(rgb[0] + core * (255 - rgb[0]), 0, 255)
        sp[..., 1] = np.clip(rgb[1] + core * (255 - rgb[1]), 0, 255)
        sp[..., 2] = np.clip(rgb[2] + core * (255 - rgb[2]), 0, 255)
        sp[..., 3] = np.clip(a + core * 0.6, 0.0, 1.0)
        return sp

    def _blit_add(self, canvas: np.ndarray, sp: np.ndarray, cx: int, cy: int, scale: float, alpha: float) -> None:
        if alpha <= 0.02 or scale <= 0.05:
            return
        sh, sw = sp.shape[:2]
        tw = max(2, int(round(sw * scale)))
        th = max(2, int(round(sh * scale)))
        yi = np.linspace(0, sh - 1, th).astype(int)
        xi = np.linspace(0, sw - 1, tw).astype(int)
        sub = sp[yi[:, None], xi]
        x0, y0 = cx - tw // 2, cy - th // 2
        x1, y1 = x0 + tw, y0 + th
        ch, cw = canvas.shape[:2]
        if x1 <= 0 or y1 <= 0 or x0 >= cw or y0 >= ch:
            return
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(cw, x1), min(ch, y1)
        s = sub[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
        a = s[..., 3:4] * alpha
        canvas[cy0:cy1, cx0:cx1] = np.clip(canvas[cy0:cy1, cx0:cx1] + s[..., :3] * a, 0.0, 255.0)

    def step_and_composite(self, rgb_float: np.ndarray, t: float, beat: float, fps: int) -> None:
        if self.type == "none" or self.count <= 0 or self.opacity <= 0.01:
            return
        dt = (30.0 / float(max(1, fps))) * self.speed * self.scale
        surge = 1.0 + beat * self.beat_pulse * 0.9

        if self.type in ("lightspeed", "warp_snow"):
            cx3, cy3, fov = self.W * 0.5, self.H * 0.5, min(self.W, self.H) * 0.62
            z_step = (1.0 / float(max(1, fps))) * self.speed * (1.45 if self.type == "lightspeed" else 0.65) * surge
            img = Image.fromarray(np.clip(rgb_float, 0, 255).astype(np.uint8), "RGB")
            draw = ImageDraw.Draw(img, "RGBA")
            for i in range(self.count):
                prev_z = float(self.wz[i])
                self.wz[i] -= z_step * (0.5 + 0.7 * float(self.depth[i]))
                if self.type == "warp_snow":
                    self.wy[i] += (1.0 / float(max(1, fps))) * 0.14 * self.speed
                if self.wz[i] <= 0.05:
                    self.wx[i] = float(self.rng.uniform(-1.1, 1.1))
                    self.wy[i] = float(self.rng.uniform(-1.1, 1.1))
                    self.wz[i] = float(self.rng.uniform(1.6, 2.2))
                    continue
                sx = cx3 + (float(self.wx[i]) / float(self.wz[i])) * fov
                sy = cy3 + (float(self.wy[i]) / float(self.wz[i])) * fov
                if sx < -40 or sx > self.W + 40 or sy < -40 or sy > self.H + 40:
                    self.wx[i] = float(self.rng.uniform(-1.1, 1.1))
                    self.wy[i] = float(self.rng.uniform(-1.1, 1.1))
                    self.wz[i] = float(self.rng.uniform(1.6, 2.2))
                    continue
                close = max(0.0, min(1.0, 1.0 - float(self.wz[i]) / 2.0))
                a = int(255 * min(1.0, self.opacity * (close ** 0.75)))
                rgb = self.c2 if self.color_mix[i] > 0.6 else self.c1
                if self.type == "lightspeed":
                    tail_z = min(2.2, prev_z + z_step * 2.2)
                    tx = cx3 + (float(self.wx[i]) / tail_z) * fov
                    ty = cy3 + (float(self.wy[i]) / tail_z) * fov
                    lw = max(1, int(round((1.2 + close * 4.5) * self.size * self.scale)))
                    draw.line([(tx, ty), (sx, sy)], fill=(*rgb, a), width=lw)
                    rr = max(1.0, (1.0 + close * 2.4) * self.size * self.scale)
                    draw.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], fill=(255, 255, 255, a))
                else:
                    rr = max(2.0, (2.5 + (close ** 1.8) * 20.0) * self.size * self.scale)
                    draw.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], fill=(*rgb, int(a * 0.85)))
            rgb_float[...] = np.asarray(img, dtype=np.float32)
            return

        if self.type == "radial_burst":
            cx, cy = self.W * 0.5, self.H * 0.45
            if beat > 0.42 and len(self.sparks) < 220:
                for _ in range(int(12 + beat * 24)):
                    ang = float(self.rng.uniform(0, math.tau))
                    spd = float(self.rng.uniform(6.0, 22.0)) * dt
                    self.sparks.append([cx, cy, math.cos(ang) * spd, math.sin(ang) * spd, float(self.rng.uniform(0.25, 0.65)), 1.0])
            alive = []
            for sp in self.sparks:
                sp[0] += sp[2]
                sp[1] += sp[3]
                sp[2] *= 0.94
                sp[3] *= 0.94
                sp[5] -= 0.035 * (30.0 / max(1, fps))
                if sp[5] > 0.05 and 0 <= sp[0] <= self.W and 0 <= sp[1] <= self.H:
                    alive.append(sp)
                    self._blit_add(rgb_float, self._sprite_hot, int(sp[0]), int(sp[1]), sp[4] * self.size * self.scale, sp[5] * self.opacity)
            self.sparks = alive
            return

        if self.type == "matrix_rain":
            self.y = (self.y + self.vy * dt * surge) % (self.H + 80)
            img = Image.fromarray(np.clip(rgb_float, 0, 255).astype(np.uint8), "RGB")
            draw = ImageDraw.Draw(img, "RGBA")
            w_line = max(1, int(round(2.5 * self.size * self.scale)))
            for i in range(self.count):
                ln = int(28 * self.depth[i] * self.size * self.scale)
                a = int(255 * self.opacity * (0.35 + 0.65 * self.depth[i]))
                draw.line([(self.x[i], self.y[i] - ln), (self.x[i], self.y[i])], fill=(*self.c1, a // 2), width=w_line)
                draw.ellipse([self.x[i] - w_line, self.y[i] - w_line, self.x[i] + w_line, self.y[i] + w_line], fill=(*self.c2, a))
            rgb_float[...] = np.asarray(img, dtype=np.float32)
            return

        # Vectorized drift for spores / bokeh / embers / snow / stars / fireflies
        sway = np.sin(self.phase + t * (1.8 if self.type == "rising_embers" else 0.9)) * 1.4
        self.x = (self.x + (self.vx + sway) * dt * self.depth) % self.W
        self.y = (self.y + self.vy * dt * surge * self.depth) % self.H

        if self.type == "neon_stars":
            img = Image.fromarray(np.clip(rgb_float, 0, 255).astype(np.uint8), "RGB")
            draw = ImageDraw.Draw(img, "RGBA")
            for i in range(self.count):
                tw = 0.25 + 0.75 * abs(math.sin(self.phase[i] + t * 2.6))
                a = int(255 * min(1.0, self.opacity * tw * (0.85 + beat * self.beat_pulse * 0.4)))
                arm = max(2.0, (5.0 + 9.0 * self.depth[i]) * self.size * self.scale * (0.8 + 0.35 * tw))
                rgb = self.c1 if self.color_mix[i] < 0.6 else self.c2
                cx, cy = float(self.x[i]), float(self.y[i])
                draw.line([(cx - arm, cy), (cx + arm, cy)], fill=(*rgb, a), width=max(1, int(2 * self.scale)))
                draw.line([(cx, cy - arm), (cx, cy + arm)], fill=(*rgb, a), width=max(1, int(2 * self.scale)))
                r_c = max(1.0, arm * 0.24)
                draw.ellipse([cx - r_c, cy - r_c, cx + r_c, cy + r_c], fill=(255, 255, 255, a))
            rgb_float[...] = np.asarray(img, dtype=np.float32)
            return

        base_sc = {"bokeh_dust": 1.65, "spores": 0.48, "fireflies": 0.55, "rising_embers": 0.46, "cinematic_snow": 0.34}.get(self.type, 0.5)
        for i in range(self.count):
            tw = 0.5 + 0.5 * math.sin(self.phase[i] + t * (3.2 if self.type == "rising_embers" else 1.7))
            a = min(1.0, self.opacity * (0.28 + 0.72 * self.depth[i]) * (0.65 + 0.35 * tw) * (1.0 + beat * self.beat_pulse * 0.45))
            if self.type == "spores" and self.depth[i] > 0.78:
                sc = base_sc * 2.1 * self.size * self.scale * (1.0 + beat * self.beat_pulse * 0.25)
                sp = self._sprite_soft
                a *= 0.65
            else:
                sc = base_sc * (0.55 + 0.9 * self.depth[i]) * self.size * self.scale * (1.0 + beat * self.beat_pulse * 0.22)
                sp = self._sprite_hot if self.color_mix[i] > 0.65 else self._sprite_soft
            self._blit_add(rgb_float, sp, int(self.x[i]), int(self.y[i]), sc, a)


def _render_procedural_bg(bg_cfg: dict[str, Any], W: int, H: int, t: float, bass: float, beat: float) -> np.ndarray:
    """Render volumetric procedural backgrounds on a 1/4-scale grid and upscale smoothly."""
    qw, qh = max(48, W // 4), max(48, H // 4)
    yy, xx = np.mgrid[0:qh, 0:qw].astype(np.float32)
    nx = xx / float(max(1, qw - 1))
    ny = yy / float(max(1, qh - 1))

    mode = str(bg_cfg.get("mode", "twin_aurora"))
    c1 = np.array(_hex_rgb(bg_cfg.get("color1"), (57, 255, 20)), dtype=np.float32)
    c2 = np.array(_hex_rgb(bg_cfg.get("color2"), (0, 255, 170)), dtype=np.float32)
    bgc = np.array(_hex_rgb(bg_cfg.get("bg_color"), (2, 6, 3)), dtype=np.float32)
    inten = max(0.0, min(2.0, float(bg_cfg.get("intensity", 1.0)))) * (0.88 + 0.34 * bass + 0.18 * beat)
    spd = max(0.0, float(bg_cfg.get("speed", 1.0)))
    br = max(0.1, float(bg_cfg.get("brightness", 0.72)))

    out = np.broadcast_to(bgc, (qh, qw, 3)).copy()

    if mode == "solid":
        pass
    elif mode == "gradient":
        mix = np.clip(ny * 0.85 + nx * 0.15, 0.0, 1.0)[..., None]
        out = c1 * (1.0 - mix) + c2 * mix
    elif mode == "twin_aurora":
        # Volumetric dual vertical plasma curtains mirrored around center X
        ts = t * spd * 1.15
        dx = np.abs(nx - 0.5)
        wave1 = 0.14 + 0.055 * np.sin(ny * 4.4 - ts * 1.3) + 0.025 * np.cos(ny * 9.0 + ts * 1.9)
        wave2 = 0.20 + 0.065 * np.cos(ny * 3.6 + ts * 0.95) - 0.02 * np.sin(ny * 7.2 - ts * 1.5)
        curtain1 = np.exp(-((dx - wave1) ** 2) / (0.0042 + 0.0022 * bass))
        curtain2 = np.exp(-((dx - wave2) ** 2) / (0.0110 + 0.004 * bass)) * 0.55
        core = np.exp(-((dx - wave1) ** 2) / 0.0009) * 0.95
        env_y = (0.35 + 0.65 * np.sin(np.clip(ny, 0, 1) * math.pi))
        out += c1 * (curtain1 * env_y * inten * 1.15)[..., None]
        out += c2 * (curtain2 * env_y * inten)[..., None]
        out += np.array([210, 255, 210], dtype=np.float32) * (core * env_y * inten * 0.55)[..., None]
        # Warm floor bounce glow
        floor = np.exp(-((ny - 0.90) ** 2) / 0.028) * np.exp(-((dx) ** 2) / 0.16) * 0.55 * inten
        out += c1 * floor[..., None]
    elif mode == "nebula":
        ts = t * spd * 0.7
        cx1, cy1 = 0.32 + 0.14 * math.sin(ts), 0.35 + 0.12 * math.cos(ts * 0.8)
        cx2, cy2 = 0.68 + 0.14 * math.cos(ts * 0.9), 0.62 + 0.12 * math.sin(ts * 0.7)
        g1 = np.exp(-((nx - cx1) ** 2 + (ny - cy1) ** 2) / 0.13)
        g2 = np.exp(-((nx - cx2) ** 2 + (ny - cy2) ** 2) / 0.15)
        out += c1 * (g1 * inten * 0.95)[..., None] + c2 * (g2 * inten * 0.9)[..., None]
    elif mode == "cyber_grid":
        # Horizon glow + synthwave sun + perspective floor grid
        horizon = 0.56
        h_glow = np.exp(-((ny - horizon) ** 2) / 0.012) * inten * 0.85
        out += c2 * h_glow[..., None]
        sun_d = np.sqrt(((nx - 0.5) * 1.0) ** 2 + ((ny - (horizon - 0.12)) * (H / float(W))) ** 2)
        sun = np.clip((0.18 - sun_d) * 35.0, 0.0, 1.0) * (ny < horizon)
        out = out * (1.0 - sun[..., None] * 0.85) + (c1 * (1.0 - ny[..., None]) + c2 * ny[..., None]) * sun[..., None]

    out *= br
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB").resize((W, H), Image.Resampling.BILINEAR)

    if mode == "cyber_grid":
        draw = ImageDraw.Draw(img, "RGBA")
        hy = int(H * 0.56)
        cx = W * 0.5
        a_grid = int(min(230, 140 + 70 * beat))
        # Vertical perspective rays
        for k in range(-10, 11):
            bx = cx + k * (W * 0.16)
            draw.line([(cx, hy), (bx, H)], fill=(*tuple(c1.astype(int)), a_grid), width=max(1, W // 540))
        # Scrolling horizontal lines
        scroll = (t * spd * 1.2) % 1.0
        for i in range(14):
            p = ((i + scroll) / 14.0) ** 2.2
            ly = hy + p * (H - hy)
            draw.line([(0, ly), (W, ly)], fill=(*tuple(c1.astype(int)), int(a_grid * (0.25 + 0.75 * p))), width=max(1, W // 540))

    return np.asarray(img, dtype=np.float32)


def _prepare_static_image_bg(path: Path, W: int, H: int, bg_cfg: dict[str, Any]) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        src = Image.open(path).convert("RGB")
    except Exception:
        return None
    fit = str(bg_cfg.get("fit_mode", "blur_pad"))
    blur_r = float(bg_cfg.get("blur", 18.0))
    if fit in ("blur_pad", "mirror_pad"):
        scale_bg = max(W / src.width, H / src.height)
        bw, bh = int(round(src.width * scale_bg)), int(round(src.height * scale_bg))
        bg = src.resize((bw, bh), Image.Resampling.BILINEAR)
        bg = bg.crop(((bw - W) // 2, (bh - H) // 2, (bw - W) // 2 + W, (bh - H) // 2 + H))
        if blur_r > 0:
            bg = bg.filter(ImageFilter.GaussianBlur(radius=blur_r * (min(W, H) / 1080.0)))
        scale_fg = min(W / src.width, H / src.height)
        fw, fh = int(round(src.width * scale_fg)), int(round(src.height * scale_fg))
        fg = src.resize((fw, fh), Image.Resampling.LANCZOS)
        bg.paste(fg, ((W - fw) // 2, (H - fh) // 2))
        out = bg
    elif fit == "contain":
        out = Image.new("RGB", (W, H), _hex_rgb(bg_cfg.get("bg_color"), (6, 6, 11)))
        sc = min(W / src.width, H / src.height)
        fw, fh = int(round(src.width * sc)), int(round(src.height * sc))
        out.paste(src.resize((fw, fh), Image.Resampling.LANCZOS), ((W - fw) // 2, (H - fh) // 2))
    else:
        sc = max(W / src.width, H / src.height)
        bw, bh = int(round(src.width * sc)), int(round(src.height * sc))
        out = src.resize((bw, bh), Image.Resampling.LANCZOS).crop(((bw - W) // 2, (bh - H) // 2, (bw - W) // 2 + W, (bh - H) // 2 + H))

    br = float(bg_cfg.get("brightness", 0.72))
    sat = float(bg_cfg.get("saturation", 1.15))
    out = ImageEnhance.Brightness(out).enhance(br)
    out = ImageEnhance.Color(out).enhance(sat)
    return np.asarray(out, dtype=np.float32)


def _draw_visualizer(
    W: int, H: int, viz_cfg: dict[str, Any], levels: np.ndarray, peaks: np.ndarray, t: float, beat: float
) -> Image.Image | None:
    vtype = str(viz_cfg.get("type", "glow_wave")).lower()
    if vtype == "none":
        return None
    k = min(W, H) / 1080.0
    c1 = _hex_rgb(viz_cfg.get("color1"), (57, 255, 20))
    c2 = _hex_rgb(viz_cfg.get("color2"), (212, 255, 51))
    opacity = max(0.0, min(1.0, float(viz_cfg.get("opacity", 0.96))))
    amp = float(viz_cfg.get("amplitude", 190.0)) * k
    thick = max(1.5, float(viz_cfg.get("thickness", 5.0)) * k)
    gap = float(viz_cfg.get("gap", 4.0)) * k
    radius = float(viz_cfg.get("radius", 250.0)) * k
    rot = math.radians(float(viz_cfg.get("rotation", 0.0)))
    cx = float(viz_cfg.get("x", 0.5)) * W
    cy = float(viz_cfg.get("y", 0.85)) * H
    glow = float(viz_cfg.get("glow", 22.0)) * k
    glow_str = float(viz_cfg.get("glow_strength", 1.4))
    mirror = bool(viz_cfg.get("mirror", True))
    inward = bool(viz_cfg.get("inward", False))
    under_fill = bool(viz_cfg.get("under_fill", True))
    floor_ref = bool(viz_cfg.get("floor_reflection", True))

    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer, "RGBA")
    n = len(levels)

    def col_at(i: int, total: int, a: float = 1.0) -> tuple[int, int, int, int]:
        rgb = _lerp_rgb(c1, c2, i / max(1, total - 1))
        return (*rgb, int(max(0, min(255, 255 * opacity * a))))

    if vtype == "glow_wave":
        vals = np.concatenate([levels[::-1], levels]) if mirror else levels
        m = len(vals)
        pts = [(i * W / max(1, m - 1), cy - float(vals[i]) * amp) for i in range(m)]
        if under_fill:
            poly = [(0, cy)] + pts + [(W, cy)]
            d.polygon(poly, fill=(*c1, int(62 * opacity)))
        if floor_ref:
            rpts = [(px, cy + (cy - py) * 0.42) for px, py in pts]
            for i in range(len(rpts) - 1):
                d.line([rpts[i], rpts[i + 1]], fill=col_at(i, m, 0.30), width=max(1, int(thick * 0.7)))
        for i in range(len(pts) - 1):
            d.line([pts[i], pts[i + 1]], fill=col_at(i, m, 1.0), width=max(2, int(thick)))
            d.line([pts[i], pts[i + 1]], fill=(255, 255, 255, int(130 * opacity)), width=max(1, int(thick * 0.32)))

    elif vtype == "dual_wave":
        vals = np.concatenate([levels[::-1], levels]) if mirror else levels
        m = len(vals)
        for mult, a in ((1.0, 0.95), (-0.72, 0.65)):
            pts = [(i * W / max(1, m - 1), cy - (float(vals[i]) - 0.15) * amp * mult) for i in range(m)]
            for i in range(len(pts) - 1):
                d.line([pts[i], pts[i + 1]], fill=col_at(i, m, a), width=max(2, int(thick * (1.0 if mult > 0 else 0.7))))

    elif vtype == "curved_ribbon":
        vals = np.concatenate([levels[::-1], levels]) if mirror else levels
        m = len(vals)
        for oy, a in ((-10 * k, 0.45), (0.0, 1.0), (10 * k, 0.45)):
            pts = [(i * W / max(1, m - 1), cy - (float(vals[i]) - 0.3) * amp + oy) for i in range(m)]
            for i in range(len(pts) - 1):
                d.line([pts[i], pts[i + 1]], fill=col_at(i, m, a), width=max(2, int(thick * 1.45)))

    elif vtype in ("bars", "mirror", "segmented_bars", "peak_dots", "sound_pillows"):
        pitch = W / float(n)
        bw = max(2.0, pitch - gap)
        for i in range(n):
            v = float(levels[i])
            x0 = i * pitch + gap * 0.5
            x1 = x0 + bw
            bh = max(bw, v * amp)
            col = col_at(i, n, 1.0)
            if vtype == "bars":
                d.rounded_rectangle([x0, cy - bh, x1, cy], radius=bw * 0.45, fill=col)
            elif vtype == "mirror":
                d.rounded_rectangle([x0, cy - bh * 0.5, x1, cy + bh * 0.5], radius=bw * 0.45, fill=col)
            elif vtype == "segmented_bars":
                segs = 12
                sh = max(2.0, (amp / segs) - 3.0 * k)
                act = int(round(v * segs))
                for si in range(act):
                    yb = cy - si * (sh + 3.0 * k)
                    d.rounded_rectangle([x0, yb - sh, x1, yb], radius=2 * k, fill=col)
            elif vtype == "peak_dots":
                d.rounded_rectangle([x0, cy - bh, x1, cy], radius=bw * 0.45, fill=col)
                py = cy - max(bh, float(peaks[i]) * amp) - bw * 0.8 - 4 * k
                d.ellipse([x0, py - bw * 0.5, x1, py + bw * 0.5], fill=(255, 255, 255, int(235 * opacity)))
            elif vtype == "sound_pillows":
                py = cy - bh
                d.rounded_rectangle([x0, py, x1, py + bw * 1.9], radius=bw * 0.5, fill=col)

    elif vtype == "crosshair_bars":
        half = n // 2
        step = (W * 0.48) / max(1, half)
        bw = max(2.0, step - gap)
        for i in range(half):
            bh = max(3.0, float(levels[i]) * amp)
            col = col_at(i, half, 1.0)
            xl = cx - (i + 1) * step
            xr = cx + i * step
            d.rounded_rectangle([xl, cy - bh * 0.5, xl + bw, cy + bh * 0.5], radius=bw * 0.4, fill=col)
            d.rounded_rectangle([xr, cy - bh * 0.5, xr + bw, cy + bh * 0.5], radius=bw * 0.4, fill=col)

    else:
        # Radial family: circle, ring, dots, radial_rays, polygon_mesh, center_flower, starburst
        vals = np.concatenate([levels, levels[::-1]]) if mirror else levels
        m = len(vals)
        sign = -1.0 if inward else 1.0
        pts_outer = []
        for i in range(m):
            ang = rot - math.pi / 2 + (i / float(m)) * math.tau
            v = float(vals[i])
            r0 = radius + beat * 8 * k
            r1 = r0 + sign * v * amp
            ca, sa = math.cos(ang), math.sin(ang)
            col = col_at(i % n, n, 1.0)
            if vtype == "circle":
                d.line([(cx + ca * r0, cy + sa * r0), (cx + ca * r1, cy + sa * r1)], fill=col, width=max(2, int(thick)))
            elif vtype == "radial_rays":
                d.line([(cx + ca * r0 * 0.86, cy + sa * r0 * 0.86), (cx + ca * (r0 + sign * v * amp * 1.25), cy + sa * (r0 + sign * v * amp * 1.25))], fill=col, width=max(1, int(thick * 0.65)))
            elif vtype == "dots":
                rr = max(2.0, thick * (0.55 + 0.85 * v))
                px, py = cx + ca * r1, cy + sa * r1
                d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=col)
            elif vtype == "center_flower":
                rr = max(3.0, thick * (0.7 + 1.1 * v))
                px, py = cx + ca * r1, cy + sa * r1
                d.line([(cx + ca * r0, cy + sa * r0), (px, py)], fill=col, width=max(2, int(thick * 0.8)))
                d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=col)
            elif vtype == "starburst":
                rs = (r0 * 0.72) if (i % 2 == 0) else (r0 + v * amp * 1.35)
                pts_outer.append((cx + ca * rs, cy + sa * rs))
            else:
                pts_outer.append((cx + ca * r1, cy + sa * r1))

        if pts_outer:
            pts_outer.append(pts_outer[0])
            for i in range(len(pts_outer) - 1):
                col = col_at(i % n, n, 1.0)
                d.line([pts_outer[i], pts_outer[i + 1]], fill=col, width=max(2, int(thick)))
                if vtype == "polygon_mesh" and i % 3 == 0:
                    d.line([(cx, cy), pts_outer[i]], fill=col_at(i % n, n, 0.28), width=max(1, int(1.5 * k)))

    # Fast half-res Gaussian bloom
    if glow > 1.0 and glow_str > 0.05:
        hw, hh = max(16, W // 2), max(16, H // 2)
        bloom = layer.resize((hw, hh), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=glow * 0.5))
        if glow_str != 1.0:
            ba = np.asarray(bloom, dtype=np.float32)
            ba[..., 3] = np.clip(ba[..., 3] * glow_str, 0, 255)
            bloom = Image.fromarray(ba.astype(np.uint8), "RGBA")
        bloom = bloom.resize((W, H), Image.Resampling.BILINEAR)
        out = Image.alpha_composite(bloom, layer)
        return out
    return layer


def _prepare_cover_disc(cover_path: str | None, ov: dict[str, Any], k: float) -> Image.Image | None:
    if not ov.get("cover_enabled"):
        return None
    sz = max(48, int(round(float(ov.get("cover_size", 340.0)) * k)))
    shape = str(ov.get("cover_shape", "vinyl"))
    border = max(0, int(round(float(ov.get("cover_border", 4.0)) * k)))
    bcol = _hex_rgb(ov.get("cover_border_color"), (57, 255, 20))

    if cover_path and Path(cover_path).is_file():
        src = Image.open(cover_path).convert("RGB")
        side = min(src.width, src.height)
        src = src.crop(((src.width - side) // 2, (src.height - side) // 2, (src.width - side) // 2 + side, (src.height - side) // 2 + side))
        art = src.resize((sz, sz), Image.Resampling.LANCZOS).convert("RGBA")
    else:
        art = Image.new("RGBA", (sz, sz), (18, 22, 28, 255))
        gd = ImageDraw.Draw(art, "RGBA")
        gd.ellipse([sz * 0.2, sz * 0.2, sz * 0.8, sz * 0.8], outline=(*bcol, 160), width=max(2, sz // 40))

    mask = Image.new("L", (sz, sz), 0)
    md = ImageDraw.Draw(mask)
    if shape in ("circle", "vinyl"):
        md.ellipse([0, 0, sz - 1, sz - 1], fill=255)
    elif shape == "rounded":
        md.rounded_rectangle([0, 0, sz - 1, sz - 1], radius=int(sz * 0.14), fill=255)
    else:
        md.rectangle([0, 0, sz - 1, sz - 1], fill=255)

    out = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    out.paste(art, (0, 0), mask)
    od = ImageDraw.Draw(out, "RGBA")
    if shape == "vinyl":
        # Subtle concentric grooves + center spindle hole
        for r_frac in (0.48, 0.42, 0.36, 0.30):
            rr = int(sz * r_frac)
            od.ellipse([sz // 2 - rr, sz // 2 - rr, sz // 2 + rr, sz // 2 + rr], outline=(255, 255, 255, 28), width=1)
        hole = max(4, int(sz * 0.06))
        od.ellipse([sz // 2 - hole, sz // 2 - hole, sz // 2 + hole, sz // 2 + hole], fill=(8, 8, 12, 255), outline=(*bcol, 180), width=max(1, border // 2))
    if border > 0:
        if shape in ("circle", "vinyl"):
            od.ellipse([border // 2, border // 2, sz - border // 2, sz - border // 2], outline=(*bcol, 235), width=border)
        elif shape == "rounded":
            od.rounded_rectangle([border // 2, border // 2, sz - border // 2, sz - border // 2], radius=int(sz * 0.14), outline=(*bcol, 235), width=border)
        else:
            od.rectangle([border // 2, border // 2, sz - border // 2, sz - border // 2], outline=(*bcol, 235), width=border)
    return out


def _draw_karaoke_lyrics(
    canvas: Image.Image, lines: list[dict[str, Any]], lyr_cfg: dict[str, Any], t: float, W: int, H: int
) -> None:
    if not lines:
        return
    # Find active line (or slight lead-in 0.15s)
    idx = -1
    for i, ln in enumerate(lines):
        if ln["start_sec"] - 0.12 <= t <= ln["end_sec"] + 0.35:
            idx = i
            break
    if idx < 0:
        return
    line = lines[idx]
    next_line = lines[idx + 1] if (lyr_cfg.get("show_next_line") and idx + 1 < len(lines)) else None

    k = min(W, H) / 1080.0
    style = str(lyr_cfg.get("style", "word_pop"))
    fsize = max(14, int(round(float(lyr_cfg.get("font_size", 76)) * k)))
    font_name = str(lyr_cfg.get("font", "Segoe UI"))
    bold = bool(lyr_cfg.get("bold", True))
    italic = bool(lyr_cfg.get("italic", False))
    casing = str(lyr_cfg.get("casing", "as_is"))
    pop_scale = max(1.0, min(1.6, float(lyr_cfg.get("pop_scale", 1.22))))
    outline_w = max(0, int(round(float(lyr_cfg.get("outline_width", 5.0)) * k)))
    shadow_d = max(0, int(round(float(lyr_cfg.get("shadow_depth", 4.0)) * k)))
    glow_r = max(0.0, float(lyr_cfg.get("glow", 16.0)) * k)
    cx = float(lyr_cfg.get("x", 0.5)) * W
    cy = float(lyr_cfg.get("y", 0.52)) * H
    max_w = W * (max(40.0, min(98.0, float(lyr_cfg.get("max_width_pct", 88.0)))) / 100.0)

    c_base = _hex_rgb(lyr_cfg.get("base_color"), (216, 228, 220))
    c_hi = _hex_rgb(lyr_cfg.get("highlight_color"), (125, 255, 51))
    c_past = _hex_rgb(lyr_cfg.get("past_color"), (255, 255, 255))
    c_pill = _hex_rgb(lyr_cfg.get("pill_color"), (40, 200, 24))
    c_out = _hex_rgb(lyr_cfg.get("outline_color"), (0, 0, 0))

    font = _resolve_font(font_name, fsize, bold, italic)
    font_pop = _resolve_font(font_name, int(round(fsize * pop_scale)), bold, italic) if style in ("word_pop", "word_bounce", "pill_box") else font
    draw = ImageDraw.Draw(canvas, "RGBA")

    # Word wrap into visual rows (with explicit word_spacing)
    words = line["words"]
    word_sp = max(0.0, float(lyr_cfg.get("word_spacing", 12.0))) * k
    space_w = draw.textlength(" ", font=font) + word_sp
    rows: list[list[tuple[int, dict[str, Any]]]] = [[]]
    cur_w = 0.0
    for wi, w in enumerate(words):
        wt = _apply_casing(w["text"], casing)
        ww = draw.textlength(wt, font=font)
        if rows[-1] and cur_w + space_w + ww > max_w:
            rows.append([(wi, w)])
            cur_w = ww
        else:
            cur_w += (space_w if rows[-1] else 0.0) + ww
            rows[-1].append((wi, w))

    row_h = fsize * 1.38
    y0 = cy - (len(rows) - 1) * row_h * 0.5
    glow_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0)) if (style in ("neon_glow", "word_pop", "pill_box", "word_bounce") and glow_r > 0.5) else None
    gd = ImageDraw.Draw(glow_layer, "RGBA") if glow_layer else None

    def _draw_word(item: tuple[int, dict[str, Any], float, float, float, bool, bool, float]) -> None:
        _wi, w, ww, x, ry, active, past, prog = item
        wt = _apply_casing(w["text"], casing)
        wx_c = x + ww * 0.5
        if style == "pill_box" and active:
            pad_x, pad_y = 14 * k, 8 * k
            draw.rounded_rectangle([x - pad_x, ry - fsize * 0.62 - pad_y, x + ww + pad_x, ry + fsize * 0.58 + pad_y], radius=16 * k, fill=(*c_pill, 235))
        use_font = font_pop if (active and style in ("word_pop", "word_bounce", "pill_box")) else font
        bounce_y = -math.sin(prog * math.pi) * 12.0 * k if (active and style == "word_bounce") else 0.0
        col = c_hi if active else (c_past if past else c_base)
        if shadow_d > 0:
            draw.text((wx_c + shadow_d, ry + bounce_y + shadow_d), wt, font=use_font, fill=(0, 0, 0, 175), anchor="mm")
        if active and gd is not None:
            gd.text((wx_c, ry + bounce_y), wt, font=use_font, fill=(*c_hi, 235), anchor="mm")
        if style == "word_highlight" and active and 0.0 < prog < 1.0:
            draw.text((wx_c, ry), wt, font=font, fill=(*c_base, 255), anchor="mm", stroke_width=outline_w, stroke_fill=(*c_out, 255))
            bbox = draw.textbbox((wx_c, ry), wt, font=font, anchor="mm", stroke_width=outline_w)
            cw = max(1, int(round((bbox[2] - bbox[0]) * prog)))
            patch = Image.new("RGBA", (max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])), (0, 0, 0, 0))
            ImageDraw.Draw(patch).text(((bbox[2] - bbox[0]) * 0.5, (bbox[3] - bbox[1]) * 0.5), wt, font=font, fill=(*c_hi, 255), anchor="mm", stroke_width=outline_w, stroke_fill=(*c_out, 255))
            canvas.alpha_composite(patch.crop((0, 0, cw, patch.height)), (max(0, bbox[0]), max(0, bbox[1])))
        else:
            draw.text((wx_c, ry + bounce_y), wt, font=use_font, fill=(*col, 255), anchor="mm", stroke_width=outline_w, stroke_fill=(*c_out, 255))
        if style == "underline" and active:
            uy = ry + fsize * 0.62
            draw.line([(x, uy), (x + ww, uy)], fill=(*c_hi, 255), width=max(3, int(5 * k)))

    # Two-pass Z-order: draw inactive words first, then active word(s) on top
    pass_inactive: list[tuple[int, dict[str, Any], float, float, float, bool, bool, float]] = []
    pass_active: list[tuple[int, dict[str, Any], float, float, float, bool, bool, float]] = []
    for ri, r_words in enumerate(rows):
        row_ws = [draw.textlength(_apply_casing(w["text"], casing), font=font) for _, w in r_words]
        total_rw = sum(row_ws) + space_w * max(0, len(r_words) - 1)
        x = cx - total_rw * 0.5
        ry = y0 + ri * row_h
        for (wi, w), ww in zip(r_words, row_ws, strict=True):
            active = (w["start_sec"] <= t <= w["end_sec"]) or (wi == 0 and w["start_sec"] - 0.12 <= t <= w["end_sec"])
            past = t > w["end_sec"]
            prog = max(0.0, min(1.0, (t - w["start_sec"]) / max(0.02, w["end_sec"] - w["start_sec"]))) if active else (1.0 if past else 0.0)
            item = (wi, w, ww, x, ry, active, past, prog)
            (pass_active if active else pass_inactive).append(item)
            x += ww + space_w

    for it in pass_inactive:
        _draw_word(it)
    for it in pass_active:
        _draw_word(it)

    if glow_layer is not None:
        hw, hh = max(16, W // 2), max(16, H // 2)
        bloom = glow_layer.resize((hw, hh), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=glow_r * 0.55)).resize((W, H), Image.Resampling.BILINEAR)
        canvas.alpha_composite(bloom)
        canvas.alpha_composite(glow_layer)

    if next_line is not None:
        nf = _resolve_font(font_name, int(round(fsize * 0.62)), False, italic)
        ny = y0 + len(rows) * row_h + fsize * 0.25
        ntxt = _apply_casing(next_line["text"], casing)
        draw.text((cx, ny), ntxt, font=nf, fill=(*c_base, 118), anchor="mm", stroke_width=max(0, outline_w // 2), stroke_fill=(0, 0, 0, 120))


def _resolve_handle_xy(ov: dict[str, Any], W: int, H: int) -> tuple[float, float, str]:
    anchor = str(ov.get("handle_anchor", "bot_right"))
    pad_x, pad_y = W * 0.055, H * 0.045
    presets = {
        "top_left": (pad_x, pad_y, "lm"),
        "top_center": (W * 0.5, pad_y, "mm"),
        "top_right": (W - pad_x, pad_y, "rm"),
        "mid_left": (pad_x, H * 0.5, "lm"),
        "mid_center": (W * 0.5, H * 0.5, "mm"),
        "mid_right": (W - pad_x, H * 0.5, "rm"),
        "bot_left": (pad_x, H * 0.875, "lm"),
        "bot_center": (W * 0.5, H * 0.875, "mm"),
        "bot_right": (W - pad_x, H * 0.875, "rm"),
    }
    if anchor in presets:
        return presets[anchor]
    return (float(ov.get("handle_x", 0.94)) * W, float(ov.get("handle_y", 0.875)) * H, "mm")


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------
def render_studio_video(payload: dict[str, Any]) -> dict[str, Any]:
    ffmpeg_bin = shutil.which("ffmpeg") or "ffmpeg"
    preset_id = str(payload.get("preset") or "emerald_plasma")
    cfg = copy.deepcopy(DEFAULT_STUDIO_CONFIG)
    if preset_id in STUDIO_PRESETS:
        cfg = _deep_merge(cfg, STUDIO_PRESETS[preset_id])
        cfg["preset"] = preset_id

    if isinstance(payload.get("config"), dict):
        cfg = _deep_merge(cfg, payload["config"])
    else:
        # Backward compatibility for flat legacy payloads
        if payload.get("preset"):
            cfg["particles"]["type"] = str(payload["preset"]) if payload["preset"] != "neon_aurora" else "spores"
        if payload.get("visualizer"):
            cfg["visualizer"]["type"] = str(payload["visualizer"])
        if payload.get("accent_color"):
            cfg["visualizer"]["color1"] = str(payload["accent_color"])
            cfg["particles"]["color"] = str(payload["accent_color"])
        if payload.get("font"):
            cfg["lyrics"]["font"] = str(payload["font"])
        if payload.get("font_size"):
            cfg["lyrics"]["font_size"] = int(payload["font_size"])
        if payload.get("primary_color"):
            cfg["lyrics"]["base_color"] = str(payload["primary_color"])
        if payload.get("highlight_color"):
            cfg["lyrics"]["highlight_color"] = str(payload["highlight_color"])
        if payload.get("outline") is not None:
            cfg["lyrics"]["outline_width"] = float(payload["outline"])
        if payload.get("position"):
            cfg["lyrics"]["y"] = {"top": 0.24, "bottom": 0.72}.get(str(payload["position"]), 0.52)
        if payload.get("handle"):
            cfg["overlays"]["handle_text"] = str(payload["handle"])

    audio_src = Path(payload["audio_path"])
    if not audio_src.is_file() and payload.get("audio_backup"):
        audio_src = Path(payload["audio_backup"])
    if not audio_src.is_file():
        raise FileNotFoundError(f"audio not found: {audio_src}")

    ass_path = Path(payload["ass_path"]) if payload.get("ass_path") else None
    out_path = Path(payload.get("output_path") or (ass_path.with_name(f"{audio_src.stem}.mp4") if ass_path else audio_src.with_suffix(".mp4")))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    exp = cfg["export"]
    W, H = _parse_resolution(exp.get("resolution", "1080x1920"))
    fps = int(exp.get("fps", 30))
    crf = int(exp.get("crf", 18))
    k = min(W, H) / 1080.0
    preview_dur = float(payload["preview_duration"]) if payload.get("preview_duration") else None

    # Stage 1: Master audio DSP
    _emit_progress(3, "Mastering audio DSP")
    tmpdir = Path(tempfile.mkdtemp(prefix="tw_studio_"))
    try:
        master_wav = tmpdir / "master.wav"
        out_dur = _master_audio(audio_src, master_wav, exp, preview_dur, ffmpeg_bin)
        n_frames = max(1, int(round(out_dur * fps)))

        # Scale lyric timestamps if audio speed or trim changed
        speed = max(0.5, min(2.0, float(exp.get("audio_speed", 1.0))))
        trim_start = max(0.0, float(exp.get("trim_start", 0.0)))
        lines = _load_lyrics(payload, ass_path)
        for ln in lines:
            for w in ln["words"]:
                w["start_sec"] = (w["start_sec"] - trim_start) / speed
                w["end_sec"] = (w["end_sec"] - trim_start) / speed
            ln["start_sec"] = ln["words"][0]["start_sec"]
            ln["end_sec"] = ln["words"][-1]["end_sec"]

        # Stage 2: Audio FFT & transient analysis
        _emit_progress(12, "Analyzing audio spectrum & transients")
        bands, bass_env, beat_env = _analyze_audio(master_wav, fps, cfg["visualizer"])
        if len(bands) < n_frames:
            pad_n = n_frames - len(bands)
            bands = np.pad(bands, ((0, pad_n), (0, 0)), mode="edge")
            bass_env = np.pad(bass_env, (0, pad_n), mode="edge")
            beat_env = np.pad(beat_env, (0, pad_n), mode="edge")

        # Prepare layers & caches
        bg_cfg = cfg["background"]
        ov = cfg["overlays"]
        static_bg = _prepare_static_image_bg(Path(bg_cfg["path"]), W, H, bg_cfg) if (bg_cfg.get("mode") == "image" and bg_cfg.get("path")) else None
        video_bg_proc = None
        if bg_cfg.get("mode") == "video" and bg_cfg.get("path") and Path(bg_cfg["path"]).is_file():
            vf = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
            if float(bg_cfg.get("blur", 0)) > 0.5:
                vf += f",gblur=sigma={float(bg_cfg['blur']) * 0.45:.1f}"
            video_bg_proc = subprocess.Popen(
                [ffmpeg_bin, "-stream_loop", "-1", "-i", str(bg_cfg["path"]), "-vf", vf, "-r", str(fps), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )

        psys = _ParticleSystem(cfg["particles"], W, H)
        cover_disc = _prepare_cover_disc(ov.get("cover_path"), ov, k)

        # Precompute vignette mask
        vig_strength = max(0.0, min(1.0, float(ov.get("vignette", 0.52))))
        yy, xx = np.mgrid[0:H // 4, 0:W // 4].astype(np.float32)
        d_vig = np.sqrt(((xx / max(1, W // 4 - 1)) - 0.5) ** 2 + ((yy / max(1, H // 4 - 1)) - 0.5) ** 2) * 1.414
        vig_q = np.clip(1.0 - vig_strength * (d_vig ** 2.2), 0.12, 1.0)
        vig_mask = np.asarray(Image.fromarray((vig_q * 255).astype(np.uint8), "L").resize((W, H), Image.Resampling.BILINEAR), dtype=np.float32)[..., None] / 255.0

        # Encoder selection
        req_enc = str(exp.get("encoder", "auto"))
        if req_enc == "auto":
            vcodec = "libx264"
            try:
                from src.core.hardware import resolve_active_profile  # noqa: PLC0415

                prof = resolve_active_profile()
                if prof and getattr(prof, "ffmpeg_encoder", None):
                    vcodec = str(prof.ffmpeg_encoder)
            except Exception:
                pass
        else:
            vcodec = req_enc

        def _enc_args(vc: str) -> list[str]:
            if "_qsv" in vc:
                return ["-c:v", vc, "-global_quality", str(crf), "-preset", "medium"]
            if "_nvenc" in vc:
                return ["-c:v", vc, "-rc", "vbr", "-cq", str(crf), "-b:v", "0", "-preset", "p5"]
            if "_amf" in vc:
                return ["-c:v", vc, "-rc", "cqp", "-qp_i", str(crf), "-qp_p", str(crf)]
            if "_videotoolbox" in vc:
                return ["-c:v", vc, "-q:v", str(max(30, min(85, 100 - crf * 2))), "-allow_sw", "1"]
            return ["-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast"]

        def _encode_pass(vc: str) -> int:
            err_log_path = tmpdir / f"ffmpeg_{vc}.log"
            err_fh = open(err_log_path, "wb")
            cmd = [
                ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "warning",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                "-i", str(master_wav),
                *_enc_args(vc),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-c:a", "aac", "-b:a", "320k", "-shortest",
                str(out_path),
            ]
            enc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_fh)
            peaks = np.zeros(bands.shape[1], dtype=np.float32)
            t0 = time.perf_counter()
            last_emit = 0.0
            pad_h = int(H * max(0.0, min(0.3, float(ov.get("safety_pad_height", 0.09)))))
            pad_a = int(255 * max(0.0, min(1.0, float(ov.get("safety_pad_opacity", 0.65)))))
            tint_rgb = np.array(_hex_rgb(ov.get("tint_color"), (57, 255, 20)), dtype=np.float32)
            tint_str = max(0.0, min(0.6, float(ov.get("tint_strength", 0.0))))
            fade_in = max(0.0, float(ov.get("fade_in", 0.6)))
            fade_out = max(0.0, float(ov.get("fade_out", 1.0)))
            letterbox_h = int(H * max(0.0, min(0.2, float(ov.get("letterbox", 0.0)))))
            scan_a = max(0.0, min(0.8, float(ov.get("scanlines", 0.0))))
            grain_a = max(0.0, min(0.5, float(ov.get("grain", 0.03))))
            chrom_px = max(0, int(round(float(ov.get("chromatic_aberration", 0.0)) * k)))
            beat_flash = max(0.0, min(0.6, float(ov.get("beat_flash", 0.08))))
            handle_txt = str(ov.get("handle_text") or "").strip()
            handle_font = _resolve_font(cfg["lyrics"]["font"], int(round(float(ov.get("handle_size", 26)) * k)), True) if handle_txt else None
            prog_color = _hex_rgb(ov.get("progress_color"), (57, 255, 20))
            meta_font_t = _resolve_font(cfg["lyrics"]["font"], int(round(42 * k)), True)
            meta_font_a = _resolve_font(cfg["lyrics"]["font"], int(round(26 * k)), False)
            tc_font = _resolve_font("Consolas", int(round(20 * k)), False)

            rng_grain = np.random.default_rng(7)
            assert enc.stdin is not None
            try:
                for fi in range(n_frames):
                    t = fi / float(fps)
                    bass = float(bass_env[fi])
                    beat = float(beat_env[fi])
                    lv = bands[fi]
                    peaks = np.maximum(lv, peaks * 0.94)

                    # 1. Background
                    if video_bg_proc and video_bg_proc.stdout:
                        raw_bg = video_bg_proc.stdout.read(W * H * 3)
                        if len(raw_bg) == W * H * 3:
                            arr = np.frombuffer(raw_bg, dtype=np.uint8).reshape((H, W, 3)).astype(np.float32) * float(bg_cfg.get("brightness", 0.72))
                        else:
                            arr = _render_procedural_bg(bg_cfg, W, H, t, bass, beat)
                    elif static_bg is not None:
                        arr = static_bg.copy()
                    else:
                        arr = _render_procedural_bg(bg_cfg, W, H, t, bass, beat)

                    # Camera Ken Burns / beat zoom / shake
                    zoom = 1.0 + (float(bg_cfg.get("ken_burns", 1.0)) - 1.0) * (fi / max(1, n_frames - 1)) + bass * float(bg_cfg.get("beat_zoom", 0.0))
                    if zoom > 1.003:
                        cw, ch = int(W / zoom), int(H / zoom)
                        shake_mag = beat * float(bg_cfg.get("beat_shake", 0.0)) * k
                        ox = max(0, min(W - cw, (W - cw) // 2 + int(math.sin(fi * 2.1) * shake_mag)))
                        oy = max(0, min(H - ch, (H - ch) // 2 + int(math.cos(fi * 2.7) * shake_mag)))
                        arr = np.asarray(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").crop((ox, oy, ox + cw, oy + ch)).resize((W, H), Image.Resampling.BILINEAR), dtype=np.float32)

                    # 2. Particles
                    psys.step_and_composite(arr, t, beat, fps)

                    # Switch to RGBA Pillow canvas for crisp vector layers
                    canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")

                    # 3. Safety pad
                    if pad_h > 0 and pad_a > 0:
                        pd = ImageDraw.Draw(canvas, "RGBA")
                        pd.rectangle([0, H - pad_h, W, H], fill=(0, 0, 0, pad_a))

                    # 4. Cover / Vinyl
                    if cover_disc is not None:
                        rpm = float(ov.get("cover_spin_rpm", 12.0))
                        disc = cover_disc.rotate(-t * rpm * 6.0, resample=Image.Resampling.BILINEAR, expand=False) if rpm > 0.1 else cover_disc
                        sc_c = 1.0 + bass * float(ov.get("cover_beat_pulse", 0.05))
                        if abs(sc_c - 1.0) > 0.005:
                            ns = max(16, int(round(disc.width * sc_c)))
                            disc = disc.resize((ns, ns), Image.Resampling.BILINEAR)
                        canvas.alpha_composite(disc, (int(W * float(ov.get("cover_x", 0.5)) - disc.width // 2), int(H * float(ov.get("cover_y", 0.27)) - disc.height // 2)))

                    # 5. Visualizer
                    viz_img = _draw_visualizer(W, H, cfg["visualizer"], lv, peaks, t, beat)
                    if viz_img is not None:
                        canvas.alpha_composite(viz_img)

                    # 6. Metadata + Progress Bar + @handle
                    od = ImageDraw.Draw(canvas, "RGBA")
                    if ov.get("show_metadata") and (ov.get("title_text") or ov.get("artist_text")):
                        my = int(H * 0.43)
                        if ov.get("title_text"):
                            od.text((W * 0.5, my), str(ov["title_text"]), font=meta_font_t, fill=(255, 255, 255, 240), anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0, 180))
                        if ov.get("artist_text"):
                            od.text((W * 0.5, my + int(40 * k)), str(ov["artist_text"]).upper(), font=meta_font_a, fill=(*prog_color, 215), anchor="mm")

                    if ov.get("progress_enabled"):
                        pw = W * float(ov.get("progress_width", 0.72))
                        px0 = (W - pw) * 0.5
                        py = H * float(ov.get("progress_y", 0.905))
                        frac = fi / float(max(1, n_frames - 1))
                        th_p = max(3, int(round(5 * k)))
                        od.rounded_rectangle([px0, py - th_p // 2, px0 + pw, py + th_p // 2], radius=th_p, fill=(255, 255, 255, 65))
                        od.rounded_rectangle([px0, py - th_p // 2, px0 + pw * frac, py + th_p // 2], radius=th_p, fill=(*prog_color, 235))
                        if ov.get("show_timecodes"):
                            od.text((px0, py + 16 * k), _fmt_timecode(t), font=tc_font, fill=(255, 255, 255, 170), anchor="lm")
                            od.text((px0 + pw, py + 16 * k), _fmt_timecode(out_dur), font=tc_font, fill=(255, 255, 255, 170), anchor="rm")

                    if handle_txt and handle_font is not None:
                        hx, hy, anc = _resolve_handle_xy(ov, W, H)
                        hcol = _hex_rgb(ov.get("handle_color"), (232, 245, 234))
                        ha = int(255 * max(0.0, min(1.0, float(ov.get("handle_opacity", 0.82)))))
                        od.text((hx, hy), handle_txt, font=handle_font, fill=(*hcol, ha), anchor=anc, stroke_width=max(1, int(2 * k)), stroke_fill=(0, 0, 0, int(ha * 0.8)))

                    # 7. Synced Karaoke Lyrics
                    _draw_karaoke_lyrics(canvas, lines, cfg["lyrics"], t, W, H)

                    # 8. Post-FX (vignette, tint, beat flash, chromatic aberration, scanlines, grain, letterbox, fades)
                    out_arr = np.asarray(canvas.convert("RGB"), dtype=np.float32)
                    if tint_str > 0.01:
                        out_arr = out_arr * (1.0 - tint_str) + tint_rgb * tint_str
                    if vig_strength > 0.01:
                        out_arr *= vig_mask
                    if beat_flash > 0.01 and beat > 0.35:
                        out_arr += (beat - 0.35) * beat_flash * 190.0
                    if chrom_px >= 1 and beat > 0.25:
                        sh = max(1, int(round(chrom_px * beat)))
                        out_arr[:, sh:, 0] = out_arr[:, :-sh, 0]
                        out_arr[:, :-sh, 2] = out_arr[:, sh:, 2]
                    if scan_a > 0.01:
                        out_arr[::3, :, :] *= (1.0 - scan_a * 0.55)
                    if grain_a > 0.01:
                        g_q = rng_grain.normal(0.0, grain_a * 38.0, (H // 2, W // 2)).astype(np.float32)
                        g_f = np.repeat(np.repeat(g_q, 2, axis=0), 2, axis=1)
                        out_arr += g_f[..., None]
                    if letterbox_h > 0:
                        out_arr[:letterbox_h, :, :] = 0.0
                        out_arr[-letterbox_h:, :, :] = 0.0
                    if fade_in > 0.02 and t < fade_in:
                        out_arr *= (t / fade_in)
                    if fade_out > 0.02 and (out_dur - t) < fade_out:
                        out_arr *= max(0.0, (out_dur - t) / fade_out)

                    enc.stdin.write(np.clip(out_arr, 0, 255).astype(np.uint8).tobytes())

                    now = time.perf_counter()
                    if now - last_emit >= 0.3 or fi == n_frames - 1:
                        last_emit = now
                        eff_fps = (fi + 1) / max(0.001, now - t0)
                        _emit_progress(18.0 + 81.0 * (fi + 1) / n_frames, f"Encoding video ({vc})", fi + 1, n_frames, eff_fps)
            finally:
                try:
                    enc.stdin.close()
                except Exception:
                    pass
                enc.wait()
                try:
                    err_fh.close()
                except Exception:
                    pass
            if enc.returncode != 0:
                err_tail = err_log_path.read_text(encoding="utf-8", errors="ignore")[-400:] if err_log_path.is_file() else ""
                sys.stderr.write(f"[render] encoder {vc} exited {enc.returncode}: {err_tail}\n")
                sys.stderr.flush()
            return enc.returncode

        used_vc = vcodec
        rc = _encode_pass(vcodec)
        if rc != 0 and vcodec != "libx264":
            sys.stderr.write(f"[render] WARNING: hardware encoder '{vcodec}' failed (code {rc}), falling back to libx264\n")
            sys.stderr.flush()
            used_vc = "libx264"
            rc = _encode_pass("libx264")
        if rc != 0:
            raise RuntimeError(f"FFmpeg encode failed with exit code {rc}")

        if video_bg_proc:
            video_bg_proc.terminate()
            video_bg_proc.wait()

        _emit_progress(100, "Complete", n_frames, n_frames)
        return {
            "output_path": str(out_path),
            "encoder": used_vc,
            "duration": round(out_dur, 2),
            "resolution": f"{W}x{H}",
            "fps": fps,
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
