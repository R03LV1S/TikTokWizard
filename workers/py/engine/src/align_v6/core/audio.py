"""Audio loading, 4-stream analysis, VAD, F0, BPM/echo-clone and LUFS leveling.

All operations are read-only on the input audio/stems.  Every helper is a pure
function of numpy arrays so it can be unit-tested with synthetic signals.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import soxr
from scipy import ndimage, signal

from .schema import MultiStreamAudio

WORKING_SAMPLE_RATE = 16000
STEM_NAMES = (
    "acapella_full",
    "acapella_lead_dry",
    "acapella_backing_echo",
    "original_mix_vocal_band",
)

# ITU-R BS.1770-4 K-weighting coefficients (48 kHz).
_K_B1 = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64)
_K_A1 = np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64)
_K_B2 = np.array([1.0, -2.0, 1.0], dtype=np.float64)
_K_A2 = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)


@dataclass
class VadResult:
    hop_sec: float
    frame_sec: float
    times: np.ndarray
    rms: np.ndarray
    log_rms_db: np.ndarray
    mask: np.ndarray
    segments: list[tuple[float, float]]
    threshold_rms: float
    otsu_rms: float
    p90_rms: float
    voiced_ratio: float
    dynamic_range_db: float
    quality: str

    def active_fraction(self, start_sec: float, end_sec: float) -> float:
        if end_sec <= start_sec or self.mask.size == 0:
            return 0.0
        i0 = int(max(0, math.floor(start_sec / self.hop_sec)))
        i1 = int(min(self.mask.size, math.ceil(end_sec / self.hop_sec)))
        if i1 <= i0:
            return 0.0
        return float(np.mean(self.mask[i0:i1]))

    def rms_in(self, start_sec: float, end_sec: float) -> float:
        if end_sec <= start_sec or self.rms.size == 0:
            return 0.0
        i0 = int(max(0, math.floor(start_sec / self.hop_sec)))
        i1 = int(min(self.rms.size, math.ceil(end_sec / self.hop_sec)))
        if i1 <= i0:
            return 0.0
        return float(np.mean(self.rms[i0:i1]))


@dataclass
class F0Result:
    hop_sec: float
    frame_sec: float
    times: np.ndarray
    f0_hz: np.ndarray
    voiced: np.ndarray
    lag_min: int
    lag_max: int
    median_f0: float | None
    voiced_ratio: float

    def voiced_fraction(self, start_sec: float, end_sec: float) -> float:
        if end_sec <= start_sec or self.voiced.size == 0:
            return 0.0
        i0 = int(max(0, math.floor(start_sec / self.hop_sec)))
        i1 = int(min(self.voiced.size, math.ceil(end_sec / self.hop_sec)))
        if i1 <= i0:
            return 0.0
        return float(np.mean(self.voiced[i0:i1]))

    def median_in(self, start_sec: float, end_sec: float) -> float | None:
        if end_sec <= start_sec or self.f0_hz.size == 0:
            return None
        i0 = int(max(0, math.floor(start_sec / self.hop_sec)))
        i1 = int(min(self.f0_hz.size, math.ceil(end_sec / self.hop_sec)))
        if i1 <= i0:
            return None
        vals = self.f0_hz[i0:i1]
        vals = vals[np.isfinite(vals)]
        return float(np.median(vals)) if vals.size else None


@dataclass
class BpmResult:
    bpm: float
    beat_period_sec: float
    beat_phase_sec: float
    n_beats: int
    onset_autocorr_peak: float
    echo_lag_sec: float | None
    echo_ncc: float
    echo_clone_detected: bool
    beat_times_sec: list[float] = field(default_factory=list)


@dataclass
class StreamAnalysis:
    name: str
    lufs_in: float
    gain_db: float
    lufs_out: float
    vad: VadResult | None = None
    f0: F0Result | None = None


@dataclass
class AudioAnalysis:
    duration_sec: float
    sample_rate: int
    streams: dict[str, StreamAnalysis]
    primary_stream: str
    bpm: BpmResult | None = None
    target_lufs: float = -16.0


# ---------------------------------------------------------------------------
# Decoding / loading
# ---------------------------------------------------------------------------

def _to_mono(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim > 1:
        a = a.mean(axis=1)
    return np.ascontiguousarray(a.astype(np.float32, copy=False))


def _read_wav_mono(path: str, target_sr: int) -> tuple[np.ndarray, int]:
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32", always_2d=False)
    channels = 1 if np.ndim(data) == 1 else int(data.shape[1])
    mono = _to_mono(data)
    if sr != target_sr:
        mono = soxr.resample(mono, sr, target_sr, quality="HQ").astype(np.float32)
    return mono, channels


def decode_audio_mono(path: str, target_sr: int = WORKING_SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Decode any ffmpeg/librosa-readable file to mono float32 at target_sr."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"audio file not found: {path}")
    try:
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32", always_2d=False)
        channels = 1 if np.ndim(data) == 1 else int(data.shape[1])
        mono = _to_mono(data)
        if sr != target_sr:
            mono = soxr.resample(mono, sr, target_sr, quality="HQ").astype(np.float32)
        return mono, channels
    except Exception:
        import librosa

        data, sr = librosa.load(path, sr=target_sr, mono=False)
        if np.ndim(data) == 1:
            channels = 1
            mono = np.asarray(data, dtype=np.float32)
        else:
            channels = int(data.shape[0])
            mono = np.mean(np.asarray(data, dtype=np.float32), axis=0)
        return np.ascontiguousarray(mono.astype(np.float32)), channels


def bandpass_zero_phase(x: np.ndarray, sr: int, low_hz: float = 200.0, high_hz: float = 4200.0) -> np.ndarray:
    """Zero-phase Butterworth band-pass used to build the vocal band."""
    nyq = sr / 2.0
    lo = max(10.0, min(low_hz, nyq * 0.95)) / nyq
    hi = max(lo + 1e-4, min(high_hz, nyq * 0.98)) / nyq
    sos = signal.butter(4, [lo, hi], btype="bandpass", output="sos")
    y = signal.sosfiltfilt(sos, np.asarray(x, dtype=np.float64))
    return np.ascontiguousarray(y.astype(np.float32))


def load_multistream(
    audio_path: str,
    stems_dir: str | None = None,
    target_sr: int = WORKING_SAMPLE_RATE,
) -> MultiStreamAudio:
    """Load the 4-stream audio bundle read-only.

    When ``stems_dir`` contains pre-separated stems they are loaded directly.
    Otherwise the vocal-band stream is derived from the source file with a
    zero-phase 200-4200 Hz band-pass and the remaining streams fall back to
    derived views (no stem separation is run implicitly here).
    """
    streams: dict[str, Any] = {}
    paths: dict[str, str | None] = {}
    channels: dict[str, int] = {}
    sr_used = target_sr

    if stems_dir and os.path.isdir(stems_dir):
        for name in STEM_NAMES:
            candidate = os.path.join(stems_dir, name + ".wav")
            if os.path.isfile(candidate):
                arr, ch = _read_wav_mono(candidate, target_sr)
                streams[name] = arr
                paths[name] = candidate
                channels[name] = ch

    need_decode = ("acapella_full" not in streams) or ("original_mix_vocal_band" not in streams)
    decoded: np.ndarray | None = None
    decoded_channels = 0
    if need_decode:
        decoded, decoded_channels = decode_audio_mono(audio_path, target_sr)
        paths.setdefault("source", audio_path)

    if "original_mix_vocal_band" not in streams:
        assert decoded is not None
        streams["original_mix_vocal_band"] = bandpass_zero_phase(decoded, target_sr, 200.0, 4200.0)
        paths["original_mix_vocal_band"] = None
        channels["original_mix_vocal_band"] = decoded_channels

    if "acapella_full" not in streams:
        assert decoded is not None
        # Fallback vocal view: wider band-pass on the decoded mix.
        streams["acapella_full"] = bandpass_zero_phase(decoded, target_sr, 150.0, 6000.0)
        paths["acapella_full"] = None
        channels["acapella_full"] = decoded_channels

    # Optional auxiliary streams fall back to derived empty views if absent.
    for name in ("acapella_lead_dry", "acapella_backing_echo"):
        if name not in streams:
            streams[name] = np.zeros(0, dtype=np.float32)
            paths[name] = None
            channels[name] = 0

    max_len = max((len(v) for v in streams.values()), default=0)
    duration_sec = max_len / float(target_sr) if target_sr else 0.0
    return MultiStreamAudio(
        sr=target_sr,
        duration_sec=duration_sec,
        streams=streams,
        paths=paths,
        channels=channels,
        source=audio_path,
    )


# ---------------------------------------------------------------------------
# LUFS measurement and leveling (BS.1770-4)
# ---------------------------------------------------------------------------

def measure_lufs(x: np.ndarray, sr: int) -> float:
    """Integrated loudness in LUFS (BS.1770-4, 400 ms blocks, 100 ms hop)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0 or not np.any(np.isfinite(arr)):
        return -70.0
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if sr != 48000:
        arr = np.asarray(soxr.resample(arr, sr, 48000, quality="HQ"), dtype=np.float64)
        sr = 48000
    y = signal.lfilter(_K_B1, _K_A1, arr)
    y = signal.lfilter(_K_B2, _K_A2, y)
    block = int(round(0.4 * sr))
    step = int(round(0.1 * sr))
    if y.size < block:
        y = np.concatenate([y, np.zeros(block - y.size, dtype=np.float64)])
    cs = np.concatenate([[0.0], np.cumsum(y * y)])
    starts = np.arange(0, y.size - block + 1, step, dtype=np.int64)
    energies = (cs[starts + block] - cs[starts]) / float(block)
    energies = np.maximum(energies, 1e-12)
    abs_loud = -0.691 + 10.0 * np.log10(energies)
    keep_abs = abs_loud > -70.0
    if not np.any(keep_abs):
        return -70.0
    rel_energy = float(np.mean(energies[keep_abs]))
    rel_gate = -0.691 + 10.0 * math.log10(max(rel_energy, 1e-12)) - 10.0
    keep_rel = keep_abs & (abs_loud > rel_gate)
    if not np.any(keep_rel):
        keep_rel = keep_abs
    integrated = -0.691 + 10.0 * math.log10(max(float(np.mean(energies[keep_rel])), 1e-12))
    return float(integrated)


def level_to_target_lufs(x: np.ndarray, sr: int, target_lufs: float = -16.0) -> tuple[np.ndarray, dict[str, float]]:
    """Gain a signal to ``target_lufs`` using ``gain_db = target - current``."""
    cur = measure_lufs(x, sr)
    gain_db = float(target_lufs) - float(cur)
    gain_lin = 10.0 ** (gain_db / 20.0)
    out = (np.asarray(x, dtype=np.float32) * np.float32(gain_lin)).astype(np.float32)
    info = {
        "lufs_in": float(cur),
        "gain_db": float(gain_db),
        "lufs_out": float(measure_lufs(out, sr)),
        "target_lufs": float(target_lufs),
    }
    return out, info


def level_streams_to_lufs(msa: MultiStreamAudio, target_lufs: float = -16.0) -> dict[str, dict[str, float]]:
    """Apply -16 LUFS leveling to every non-empty stream in-place, returning info."""
    info: dict[str, dict[str, float]] = {}
    for name in list(msa.streams.keys()):
        arr = msa.streams.get(name)
        if arr is None or len(arr) == 0:
            info[name] = {"lufs_in": -70.0, "gain_db": 0.0, "lufs_out": -70.0, "target_lufs": target_lufs}
            continue
        out, rec = level_to_target_lufs(arr, msa.sr, target_lufs)
        msa.streams[name] = out
        msa.lufs[name] = rec["lufs_out"]
        info[name] = rec
    return info


# ---------------------------------------------------------------------------
# Adaptive sliding-window VAD
# ---------------------------------------------------------------------------

def rms_envelope(x: np.ndarray, sr: int, hop_sec: float = 0.01, frame_sec: float = 0.025) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(x, dtype=np.float64)
    hop = max(1, int(round(hop_sec * sr)))
    frame = max(1, int(round(frame_sec * sr)))
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    if arr.size < frame:
        arr = np.concatenate([arr, np.zeros(frame - arr.size, dtype=np.float64)])
    cs = np.concatenate([[0.0], np.cumsum(arr * arr)])
    starts = np.arange(0, arr.size - frame + 1, hop, dtype=np.int64)
    energies = (cs[starts + frame] - cs[starts]) / float(frame)
    rms = np.sqrt(np.maximum(energies, 0.0))
    times = starts / float(sr)
    return times, rms


def _otsu_threshold_1d(values: np.ndarray, bins: int = 128) -> float:
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return -90.0
    if float(vals.max() - vals.min()) < 1e-9:
        return float(vals.max())
    hist, edges = np.histogram(vals, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    total = float(hist.sum())
    if total <= 0:
        return float(np.median(vals))
    w1 = np.cumsum(hist).astype(np.float64)
    w2 = total - w1
    mean_total = float(np.sum(hist * centers))
    csum = np.cumsum(hist * centers)
    with np.errstate(divide="ignore", invalid="ignore"):
        m1 = np.where(w1 > 0, csum / np.maximum(w1, 1e-9), 0.0)
        m2 = np.where(w2 > 0, (mean_total - csum) / np.maximum(w2, 1e-9), 0.0)
        between = w1 * w2 * (m1 - m2) ** 2
    between = np.nan_to_num(between, nan=0.0)
    idx = int(np.argmax(between))
    return float(centers[idx])


def compute_vad(
    x: np.ndarray,
    sr: int,
    hop_sec: float = 0.01,
    frame_sec: float = 0.025,
    close_gap_sec: float = 0.15,
    min_segment_sec: float = 0.06,
    hysteresis_low: float = 0.65,
) -> VadResult:
    """Otsu log-RMS VAD with hysteresis, morphological closing and opening."""
    times, rms = rms_envelope(x, sr, hop_sec=hop_sec, frame_sec=frame_sec)
    if rms.size == 0:
        empty_f = np.zeros(0, dtype=np.float64)
        return VadResult(
            hop_sec=hop_sec,
            frame_sec=frame_sec,
            times=empty_f,
            rms=empty_f,
            log_rms_db=empty_f,
            mask=np.zeros(0, dtype=bool),
            segments=[],
            threshold_rms=1e-6,
            otsu_rms=1e-6,
            p90_rms=0.0,
            voiced_ratio=0.0,
            dynamic_range_db=0.0,
            quality="unreliable",
        )
    log_db = 20.0 * np.log10(np.maximum(rms, 1e-9))
    p90 = float(np.percentile(rms, 90.0))
    p10 = float(np.percentile(rms, 10.0))
    otsu_db = _otsu_threshold_1d(log_db)
    otsu_rms = float(10.0 ** (otsu_db / 20.0))
    low_bound = 0.12 * p90
    high_bound = 0.40 * p90
    if high_bound <= low_bound:
        threshold = max(p90 * 0.20, 1e-6)
    else:
        threshold = float(np.clip(otsu_rms, low_bound, high_bound))
        if threshold <= 1e-7:
            threshold = max(0.20 * p90, 1e-6)
    mask = rms > threshold
    if np.any(mask) and not np.all(mask):
        low_mask = rms > (threshold * hysteresis_low)
        seed = mask.copy()
        mask = ndimage.binary_propagation(seed, mask=low_mask)
    if mask.size:
        close_n = max(1, int(round(close_gap_sec / hop_sec)))
        mask = ndimage.binary_closing(mask, structure=np.ones(close_n, dtype=bool))
        open_n = max(1, int(round(min_segment_sec / hop_sec)))
        mask = ndimage.binary_opening(mask, structure=np.ones(open_n, dtype=bool))
    segments: list[tuple[float, float]] = []
    if mask.size:
        padded = np.concatenate([[False], mask, [False]])
        diff = np.diff(padded.astype(np.int8))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        for s, e in zip(starts, ends):
            t0 = float(s * hop_sec)
            t1 = float(e * hop_sec)
            if t1 - t0 >= min_segment_sec * 0.5:
                segments.append((t0, t1))
    voiced_ratio = float(mask.mean()) if mask.size else 0.0
    dyn = 20.0 * math.log10(max(p90, 1e-9) / max(p10, 1e-9)) if p90 > 0 else 0.0
    if p90 < 1e-5:
        quality = "unreliable"
    elif voiced_ratio < 0.01 or dyn < 3.0:
        quality = "degraded"
    else:
        quality = "clean"
    return VadResult(
        hop_sec=hop_sec,
        frame_sec=frame_sec,
        times=times,
        rms=rms,
        log_rms_db=log_db,
        mask=mask,
        segments=segments,
        threshold_rms=threshold,
        otsu_rms=otsu_rms,
        p90_rms=p90,
        voiced_ratio=voiced_ratio,
        dynamic_range_db=float(dyn),
        quality=quality,
    )


# ---------------------------------------------------------------------------
# F0 / voicing tracker
# ---------------------------------------------------------------------------

def track_f0(
    x: np.ndarray,
    sr: int,
    hop_sec: float = 0.02,
    frame_sec: float = 0.04,
    fmin: float = 65.0,
    fmax: float = 1050.0,
    min_rms: float = 1e-4,
    voicing_threshold: float = 0.30,
) -> F0Result:
    """Autocorrelation F0 tracker. Lag search is strictly ``[sr/fmax, sr/fmin]``."""
    arr = np.asarray(x, dtype=np.float64)
    hop = max(1, int(round(hop_sec * sr)))
    frame = max(8, int(round(frame_sec * sr)))
    lag_min = max(1, int(math.floor(sr / float(fmax))))
    lag_max = max(lag_min + 1, int(math.ceil(sr / float(fmin))))
    if arr.size < frame:
        empty = np.zeros(0, dtype=np.float64)
        return F0Result(
            hop_sec=hop_sec,
            frame_sec=frame_sec,
            times=empty,
            f0_hz=empty,
            voiced=np.zeros(0, dtype=bool),
            lag_min=lag_min,
            lag_max=lag_max,
            median_f0=None,
            voiced_ratio=0.0,
        )
    n_frames = 1 + (arr.size - frame) // hop
    times = (np.arange(n_frames) * hop + frame * 0.5) / float(sr)
    f0 = np.full(n_frames, np.nan, dtype=np.float64)
    voiced = np.zeros(n_frames, dtype=bool)
    window = np.hanning(frame)
    nfft = 1 << (2 * frame - 1).bit_length()
    upper_lag = min(lag_max, frame - 2)
    if upper_lag <= lag_min:
        upper_lag = lag_min + 1
    for i in range(n_frames):
        seg = arr[i * hop : i * hop + frame]
        if float(np.sqrt(np.mean(seg * seg))) < min_rms:
            continue
        seg = (seg - float(np.mean(seg))) * window
        energy = float(np.dot(seg, seg))
        if energy <= 1e-12:
            continue
        spec = np.fft.rfft(seg, n=nfft)
        ac = np.fft.irfft(spec * np.conjugate(spec), n=nfft)[: frame]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        search = ac[lag_min : upper_lag + 1]
        if search.size == 0:
            continue
        rel = int(np.argmax(search))
        peak = float(search[rel])
        if peak < voicing_threshold:
            continue
        lag = lag_min + rel
        # Parabolic refinement when possible.
        if 0 < lag < ac.size - 1:
            y0, y1, y2 = float(ac[lag - 1]), float(ac[lag]), float(ac[lag + 1])
            denom = (y0 - 2.0 * y1 + y2)
            if abs(denom) > 1e-12:
                delta = 0.5 * (y0 - y2) / denom
                if abs(delta) < 1.0:
                    lag = lag + delta
        freq = float(sr / lag)
        if fmin <= freq <= fmax:
            f0[i] = freq
            voiced[i] = True
    valid = f0[np.isfinite(f0)]
    return F0Result(
        hop_sec=hop_sec,
        frame_sec=frame_sec,
        times=times,
        f0_hz=f0,
        voiced=voiced,
        lag_min=lag_min,
        lag_max=lag_max,
        median_f0=float(np.median(valid)) if valid.size else None,
        voiced_ratio=float(voiced.mean()) if voiced.size else 0.0,
    )


# ---------------------------------------------------------------------------
# BPM + beat-grid echo-clone detector
# ---------------------------------------------------------------------------

def detect_bpm_echo(
    x: np.ndarray,
    sr: int,
    bpm_min: float = 60.0,
    bpm_max: float = 180.0,
    echo_threshold: float = 0.80,
) -> BpmResult:
    """Estimate BPM from onset-envelope autocorrelation and check beat-lag echo NCC."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size < sr:
        return BpmResult(
            bpm=0.0,
            beat_period_sec=0.0,
            beat_phase_sec=0.0,
            n_beats=0,
            onset_autocorr_peak=0.0,
            echo_lag_sec=None,
            echo_ncc=0.0,
            echo_clone_detected=False,
            beat_times_sec=[],
        )
    hop_sec = 0.01
    times, rms = rms_envelope(arr, sr, hop_sec=hop_sec, frame_sec=0.025)
    if rms.size < 16:
        return BpmResult(
            bpm=0.0,
            beat_period_sec=0.0,
            beat_phase_sec=0.0,
            n_beats=0,
            onset_autocorr_peak=0.0,
            echo_lag_sec=None,
            echo_ncc=0.0,
            echo_clone_detected=False,
            beat_times_sec=[],
        )
    onset = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    onset = onset - float(np.mean(onset))
    ac = np.correlate(onset, onset, mode="full")[onset.size - 1 :]
    if ac[0] <= 1e-12:
        ac = np.zeros_like(ac)
    else:
        ac = ac / ac[0]
    lag_lo = max(1, int(round(60.0 / bpm_max / hop_sec)))
    lag_hi = min(ac.size - 1, int(round(60.0 / bpm_min / hop_sec)))
    if lag_hi <= lag_lo:
        bpm = 0.0
        autopeak = 0.0
        best_lag = 0
    else:
        seg = ac[lag_lo : lag_hi + 1]
        rel = int(np.argmax(seg))
        best_lag = lag_lo + rel
        autopeak = float(seg[rel])
        period_sec = best_lag * hop_sec
        bpm = 60.0 / period_sec if period_sec > 0 else 0.0
    period_sec = (best_lag * hop_sec) if best_lag > 0 else 0.0
    phase_sec = 0.0
    if period_sec > 0:
        period_frames = max(1, int(round(period_sec / hop_sec)))
        first = onset[: min(period_frames, onset.size)]
        if first.size:
            phase_sec = float(int(np.argmax(first)) * hop_sec)
    beat_times: list[float] = []
    if period_sec > 0:
        duration = arr.size / float(sr)
        t = phase_sec
        while t <= duration + 1e-6 and len(beat_times) < 20000:
            beat_times.append(round(float(t), 4))
            t += period_sec
    echo_lag_sec: float | None = None
    best_ncc = 0.0
    if period_sec > 0:
        target_sr = min(sr, 8000)
        y = np.asarray(soxr.resample(arr, sr, target_sr, quality="HQ"), dtype=np.float64) if sr != target_sr else arr
        for mult in (0.5, 1.0, 2.0):
            lag_sec = period_sec * mult
            lag_samples = int(round(lag_sec * target_sr))
            if lag_samples < 1 or lag_samples >= y.size:
                continue
            a = y[: y.size - lag_samples]
            b = y[lag_samples:]
            denom = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
            if denom <= 1e-12:
                continue
            ncc = float(np.dot(a, b) / denom)
            if ncc > best_ncc:
                best_ncc = ncc
                echo_lag_sec = float(lag_sec)
    return BpmResult(
        bpm=float(bpm),
        beat_period_sec=float(period_sec),
        beat_phase_sec=float(phase_sec),
        n_beats=len(beat_times),
        onset_autocorr_peak=float(autopeak),
        echo_lag_sec=echo_lag_sec,
        echo_ncc=float(best_ncc),
        echo_clone_detected=bool(best_ncc >= echo_threshold),
        beat_times_sec=beat_times,
    )


# ---------------------------------------------------------------------------
# Analysis bundle
# ---------------------------------------------------------------------------

def analyze_audio(
    msa: MultiStreamAudio,
    leveling_info: dict[str, dict[str, float]],
    target_lufs: float = -16.0,
    compute_f0: bool = True,
) -> AudioAnalysis:
    """Compute VAD/F0/BPM analysis on the (already leveled) streams."""
    stream_stats: dict[str, StreamAnalysis] = {}
    acapella = msa.streams.get("acapella_full")
    for name in msa.available():
        arr = msa.streams[name]
        rec = leveling_info.get(name, {})
        vad = compute_vad(arr, msa.sr)
        f0: F0Result | None = None
        if compute_f0 and name in ("acapella_full", "original_mix_vocal_band"):
            f0 = track_f0(arr, msa.sr, min_rms=max(vad.threshold_rms * 0.5, 1e-5))
        stream_stats[name] = StreamAnalysis(
            name=name,
            lufs_in=float(rec.get("lufs_in", -70.0)),
            gain_db=float(rec.get("gain_db", 0.0)),
            lufs_out=float(rec.get("lufs_out", -70.0)),
            vad=vad,
            f0=f0,
        )
    primary = "original_mix_vocal_band" if "original_mix_vocal_band" in msa.available() else "acapella_full"
    if "acapella_full" in msa.available():
        ac_vad = stream_stats["acapella_full"].vad
        if ac_vad is not None and ac_vad.quality != "unreliable" and ac_vad.voiced_ratio > 0.01:
            primary = "acapella_full"
    bpm: BpmResult | None = None
    bpm_audio = msa.streams.get(primary)
    if bpm_audio is not None and len(bpm_audio) > 0:
        bpm = detect_bpm_echo(bpm_audio, msa.sr)
    return AudioAnalysis(
        duration_sec=float(msa.duration_sec),
        sample_rate=int(msa.sr),
        streams=stream_stats,
        primary_stream=primary,
        bpm=bpm,
        target_lufs=float(target_lufs),
    )


def stream_activity_fraction(msa: MultiStreamAudio, analysis: AudioAnalysis | None, stream: str, start_sec: float, end_sec: float) -> float:
    if analysis and stream in analysis.streams and analysis.streams[stream].vad is not None:
        return analysis.streams[stream].vad.active_fraction(start_sec, end_sec)  # type: ignore[union-attr]
    arr = msa.streams.get(stream)
    if arr is None or len(arr) == 0:
        return 0.0
    i0 = int(max(0, start_sec * msa.sr))
    i1 = int(min(len(arr), end_sec * msa.sr))
    if i1 <= i0:
        return 0.0
    rms = float(np.sqrt(np.mean(np.asarray(arr[i0:i1], dtype=np.float64) ** 2)))
    return 1.0 if rms > 0.01 else 0.0


def active_runs(vad: VadResult, start_sec: float, end_sec: float, merge_gap_sec: float = 0.6) -> list[tuple[float, float]]:
    """Return merged active regions overlapping ``[start_sec, end_sec]``."""
    if vad.mask.size == 0:
        return []
    i0 = int(max(0, math.floor(start_sec / vad.hop_sec)))
    i1 = int(min(vad.mask.size, math.ceil(end_sec / vad.hop_sec)))
    if i1 <= i0:
        return []
    sub = vad.mask[i0:i1]
    runs: list[tuple[float, float]] = []
    if not np.any(sub):
        return runs
    padded = np.concatenate([[False], sub, [False]])
    diff = np.diff(padded.astype(np.int8))
    for s, e in zip(np.where(diff == 1)[0], np.where(diff == -1)[0]):
        runs.append(((i0 + s) * vad.hop_sec, (i0 + e) * vad.hop_sec))
    merged: list[tuple[float, float]] = []
    for s, e in runs:
        if merged and s - merged[-1][1] <= merge_gap_sec:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged
