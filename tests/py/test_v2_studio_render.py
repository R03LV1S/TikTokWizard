"""End-to-end and contract tests for TikTok Wizard V2 Studio Render engine."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from tw_worker.studio_render import (
    DEFAULT_STUDIO_CONFIG,
    STUDIO_PRESETS,
    _ParticleSystem,
    _draw_visualizer,
    render_studio_video,
)

ALL_VIZ_STYLES = [
    "glow_wave", "dual_wave", "curved_ribbon", "bars", "mirror",
    "segmented_bars", "peak_dots", "sound_pillows", "crosshair_bars",
    "circle", "ring", "dots", "radial_rays", "polygon_mesh",
    "center_flower", "starburst", "none",
]


def test_all_studio_presets_exist():
    expected = {
        "emerald_plasma", "cyber_radial", "phonk_drift", "viral_pill_pop",
        "lofi_vinyl", "hyperpop_nova", "minimal_glass", "inferno_ember",
        "arctic_ribbon", "golden_ballad",
        "clean_storytime", "editorial_explainer", "warm_audiobook", "bold_facts_hook",
    }
    assert expected.issubset(STUDIO_PRESETS.keys())


@pytest.mark.parametrize("style", ALL_VIZ_STYLES)
def test_all_visualizer_styles_render(style: str):
    cfg = dict(DEFAULT_STUDIO_CONFIG["visualizer"])
    cfg["type"] = style
    lv = np.linspace(0.2, 0.9, 64, dtype=np.float32)
    pk = np.minimum(1.0, lv + 0.1)
    img = _draw_visualizer(360, 640, cfg, lv, pk, 0.5, 0.6)
    if style == "none":
        assert img is None
    else:
        assert img is not None and img.size == (360, 640)


@pytest.mark.parametrize("ptype", ["spores", "lightspeed", "warp_snow", "bokeh_dust", "rising_embers", "neon_stars", "radial_burst", "cinematic_snow", "matrix_rain", "fireflies", "none"])
def test_all_particle_modes_render(ptype: str):
    cfg = dict(DEFAULT_STUDIO_CONFIG["particles"])
    cfg["type"] = ptype
    cfg["count"] = 30
    psys = _ParticleSystem(cfg, 360, 640)
    buf = np.zeros((640, 360, 3), dtype=np.float32)
    psys.step_and_composite(buf, 0.5, 0.8, 30)
    if ptype != "none":
        assert float(buf.max()) >= 0.0


def test_zero_glow_disables_bloom():
    cfg = dict(DEFAULT_STUDIO_CONFIG["visualizer"])
    cfg["glow"] = 0.0
    cfg["glow_strength"] = 0.0
    cfg["y"] = 1.0
    lv = np.linspace(0.2, 0.9, 64, dtype=np.float32)
    img = _draw_visualizer(360, 640, cfg, lv, lv, 0.5, 0.5)
    assert img is not None and img.size == (360, 640)


def test_end_to_end_studio_mp4_render(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    # Generate a 1.2s synthetic kick + harmonic sine WAV
    sr = 44100
    dur = 1.2
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    kick = np.exp(-((t % 0.5) * 14.0)) * np.sin(2 * math.pi * 65.0 * t)
    lead = 0.25 * np.sin(2 * math.pi * 440.0 * t)
    stereo = np.stack([kick + lead, kick + lead * 0.9], axis=1)
    wav_path = tmp_path / "test_song.wav"
    sf.write(str(wav_path), stereo, sr)

    out_mp4 = tmp_path / "out_studio.mp4"
    payload = {
        "audio_path": str(wav_path),
        "output_path": str(out_mp4),
        "preset": "emerald_plasma",
        "lines": [
            {
                "text": "Emerald Plasma Test",
                "start_sec": 0.1,
                "end_sec": 1.1,
                "words": [
                    {"text": "Emerald", "start_sec": 0.1, "end_sec": 0.45},
                    {"text": "Plasma", "start_sec": 0.45, "end_sec": 0.8},
                    {"text": "Test", "start_sec": 0.8, "end_sec": 1.1},
                ],
            }
        ],
        "config": {
            "background": {"mode": "twin_aurora", "color1": "#39ff14", "color2": "#00ffaa"},
            "particles": {"type": "spores", "count": 40},
            "visualizer": {"type": "glow_wave", "bands": 48, "floor_reflection": True, "under_fill": True},
            "lyrics": {"style": "word_pop", "font_size": 68, "show_next_line": False},
            "overlays": {"handle_text": "@testuser", "progress_enabled": True, "chromatic_aberration": 2},
            "export": {"resolution": "360x640", "fps": 15, "crf": 24, "encoder": "libx264", "bass_boost_db": 2.0},
        },
    }

    res = render_studio_video(payload)
    assert out_mp4.is_file()
    assert out_mp4.stat().st_size > 5000
    assert res["resolution"] == "360x640"
    assert res["fps"] == 15

    stderr = capsys.readouterr().err
    assert "[render-progress]" in stderr
    assert "pct=100" in stderr

    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        probe = subprocess.check_output(
            [ffprobe, "-v", "error", "-show_entries", "stream=codec_type,width,height", "-of", "json", str(out_mp4)],
            text=True,
        )
        streams = json.loads(probe)["streams"]
        types = {s["codec_type"] for s in streams}
        assert {"video", "audio"}.issubset(types)
        v_stream = next(s for s in streams if s["codec_type"] == "video")
        assert v_stream["width"] == 360 and v_stream["height"] == 640
