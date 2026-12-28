"""Sentence-boundary equal-power crossfades, RMS loudness norm, and FFmpeg export."""
from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


def polish_sentence_wav(wav_path: Path, fade_ms: float = 8.0, target_db: float = -18.0) -> int:
    """Apply 5-10ms equal-power cosine fade at boundaries + speech RMS norm (no baked pauses).

    Returns final duration in milliseconds.
    """
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if data.size == 0:
        return 0
    # Trim leading/trailing near-silence so paragraph/sentence pauses stay purely dynamic
    mono_abs = np.max(np.abs(data), axis=1)
    active = np.where(mono_abs > 0.0025)[0]
    if active.size > 0:
        pad = int(sr * 0.015)
        s0 = max(0, int(active[0]) - pad)
        s1 = min(len(data), int(active[-1]) + pad)
        data = data[s0:s1]

    # RMS normalize to target dBFS without clipping
    rms = float(np.sqrt(np.mean(data ** 2))) + 1e-9
    target_lin = 10.0 ** (target_db / 20.0)
    gain = min(6.0, target_lin / rms)
    data = data * gain
    peak = float(np.max(np.abs(data)))
    if peak > 0.94:
        data = data * (0.94 / peak)

    # Equal-power cosine fade-in / fade-out (5-10ms)
    fade_n = min(len(data) // 4, max(0, int(round(sr * (fade_ms / 1000.0)))))
    if fade_n > 2:
        t = np.linspace(0.0, math.pi * 0.5, fade_n, dtype=np.float32)[:, None]
        data[:fade_n] *= np.sin(t)
        data[-fade_n:] *= np.cos(t)

    tmp = wav_path.with_suffix(".tmp.wav")
    sf.write(str(tmp), data, sr, subtype="PCM_16")
    tmp.replace(wav_path)
    return int(round((len(data) / float(sr)) * 1000.0))


def trim_and_validate_voice_sample(src_path: Path, dst_wav: Path, trim_start: float = 0.0, trim_end: float | None = None) -> tuple[float, int]:
    """Load, trim silence/range, validate 3.0s-30.0s duration, and save canonical 24kHz mono WAV."""
    data, sr = sf.read(str(src_path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    s0 = max(0, int(round(trim_start * sr)))
    s1 = len(mono) if trim_end is None else min(len(mono), int(round(trim_end * sr)))
    if s1 <= s0:
        raise ValueError("Invalid trim range for reference voice sample.")
    mono = mono[s0:s1]
    # Trim leading/trailing silence
    active = np.where(np.abs(mono) > 0.004)[0]
    if active.size == 0:
        raise ValueError("Reference voice sample appears to be silent.")
    pad = int(sr * 0.08)
    mono = mono[max(0, int(active[0]) - pad) : min(len(mono), int(active[-1]) + pad)]
    dur = len(mono) / float(sr)
    if dur < 3.0 or dur > 30.0:
        raise ValueError(f"Reference voice sample must be between 3.0s and 30.0s after silence trim (got {dur:.2f}s).")
    if sr != 24000:
        import soxr  # noqa: PLC0415

        mono = soxr.resample(mono, sr, 24000)
        sr = 24000
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_wav.with_suffix(".tmp.wav")
    sf.write(str(tmp), mono, sr, subtype="PCM_16")
    tmp.replace(dst_wav)
    return round(dur, 3), sr


def probe_ffmpeg_has_rubberband(ffmpeg_bin: str) -> bool:
    try:
        r = subprocess.run([ffmpeg_bin, "-hide_banner", "-filters"], capture_output=True, text=True, timeout=10)
        return "rubberband" in (r.stdout or "")
    except Exception:
        return False


def build_speed_filter(speed: float, ffmpeg_bin: str | None = None) -> tuple[str, str]:
    """Build export speed filter (probe rubberband, else chained atempo stages)."""
    spd = max(0.5, min(3.0, float(speed)))
    if abs(spd - 1.0) < 0.01:
        return "", "none"
    ff = ffmpeg_bin or shutil.which("ffmpeg") or "ffmpeg"
    if probe_ffmpeg_has_rubberband(ff):
        return f"rubberband=tempo={spd:.4f}:pitch=1.0", "rubberband"
    stages: list[str] = []
    rem = spd
    while rem > 2.0:
        stages.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        stages.append("atempo=0.5")
        rem /= 0.5
    stages.append(f"atempo={rem:.4f}")
    return ",".join(stages), "atempo_chain"
