"""Audio-First Acoustic Frame & Echo-Clone Analysis (Zero Lyric Bias)."""

from __future__ import annotations

import numpy as np

from .schema import AcousticFrameTrack, MultiStreamAudio


def compute_sliding_adaptive_vad(
    signal: np.ndarray,
    sr: int = 16000,
    hop_sec: float = 0.02,
    window_sec: float = 12.0,
    abs_floor_rms: float = 0.004,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute sliding-window adaptive vocal activity mask and per-frame RMS.

    Replaces blind global Otsu thresholding so quiet ad-libs and bridges next to
    loud choruses are never censored as silence.
    """
    sig = np.asarray(signal, dtype=np.float32)
    hop = max(1, int(round(hop_sec * sr)))
    n_frames = max(1, (sig.shape[0] + hop - 1) // hop)
    padded_len = n_frames * hop
    if sig.shape[0] < padded_len:
        sig = np.pad(sig, (0, padded_len - sig.shape[0]))
    frames = sig.reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)

    half_w = max(10, int(round(0.5 * window_sec / hop_sec)))
    vad = np.zeros(n_frames, dtype=bool)
    for i in range(n_frames):
        lo = max(0, i - half_w)
        hi = min(n_frames, i + half_w + 1)
        local = rms[lo:hi]
        floor = float(np.percentile(local, 20))
        peak = float(np.percentile(local, 95))
        thresh = max(abs_floor_rms, floor + 0.14 * max(0.0, peak - floor))
        vad[i] = rms[i] >= thresh
    return vad, rms


def compute_f0_voicing_track(
    signal: np.ndarray,
    sr: int = 16000,
    hop_sec: float = 0.02,
    fmin: float = 65.0,
    fmax: float = 1050.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized normalized autocorrelation F0 & voicing tracker.

    Searches lags strictly inside [sr/fmax, sr/fmin] (never lag=0).
    """
    sig = np.asarray(signal, dtype=np.float32)
    hop = max(1, int(round(hop_sec * sr)))
    win = max(hop * 2, int(round(0.04 * sr)))
    min_lag = max(2, int(sr / fmax))
    max_lag = max(min_lag + 2, min(win - 2, int(sr / fmin)))
    n_frames = max(1, int(np.ceil(sig.shape[0] / hop)))

    f0_hz = np.zeros(n_frames, dtype=np.float32)
    voicing = np.zeros(n_frames, dtype=np.float32)

    pad_needed = (n_frames - 1) * hop + win - sig.shape[0]
    if pad_needed > 0:
        sig = np.pad(sig, (0, pad_needed))

    for idx in range(n_frames):
        i0 = idx * hop
        seg = sig[i0 : i0 + win].astype(np.float64)
        seg = seg - np.mean(seg)
        energy = float(np.dot(seg, seg))
        if energy < 1e-6:
            continue
        # FFT autocorrelation
        nfft = 1 << (2 * win - 1).bit_length()
        spec = np.fft.rfft(seg, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[: max_lag + 1]
        search = ac[min_lag : max_lag + 1] / (energy + 1e-12)
        if search.size == 0:
            continue
        best_rel = int(np.argmax(search))
        best_val = float(np.clip(search[best_rel], 0.0, 1.0))
        voicing[idx] = best_val
        if best_val >= 0.35:
            lag = min_lag + best_rel
            f0_hz[idx] = float(sr) / float(lag)

    return f0_hz, voicing


def detect_echo_clone_frames(
    rms: np.ndarray,
    fps: float = 50.0,
    bpm: float = 120.0,
    ncc_threshold: float = 0.80,
) -> np.ndarray:
    """Flag mechanical studio delay echo clones on beat-grid subdivisions."""
    n = int(rms.shape[0])
    mask = np.zeros(n, dtype=bool)
    if n < 20 or bpm <= 20.0:
        return mask
    beat_sec = 60.0 / float(bpm)
    lags = sorted(
        {
            max(1, int(round(mult * beat_sec * fps)))
            for mult in (0.25, 0.333, 0.5, 0.667, 0.75, 1.0)
        }
    )
    win = max(6, int(round(0.20 * fps)))
    env = rms.astype(np.float64)
    for lag in lags:
        if lag >= n - win:
            continue
        for i in range(lag, n - win):
            a = env[i - lag : i - lag + win]
            b = env[i : i + win]
            na = np.linalg.norm(a)
            nb = np.linalg.norm(b)
            if na < 1e-4 or nb < 1e-4:
                continue
            # Echo clones decay or stay <= source energy
            if nb > na * 0.98:
                continue
            ncc = float(np.dot(a, b) / (na * nb))
            if ncc >= ncc_threshold:
                mask[i : i + win] = True
    return mask


def select_best_stream_for_window(
    audio: MultiStreamAudio,
    start_sec: float,
    end_sec: float,
    is_parenthetical: bool = False,
) -> str:
    """Select the strongest vocal stream for a window across all 4 synchronized stems."""
    def _rms(arr: np.ndarray) -> float:
        if arr.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))

    r_ac = _rms(audio.slice_stream("acapella_full", start_sec, end_sec))
    r_lead = _rms(audio.slice_stream("lead_dry", start_sec, end_sec))
    r_back = _rms(audio.slice_stream("backing_echo", start_sec, end_sec))
    r_mix = _rms(audio.slice_stream("mix_vocal_band", start_sec, end_sec))

    if is_parenthetical and r_back >= max(0.008, r_lead * 0.65):
        return "backing_echo"
    if r_ac < 0.006 and r_mix >= 0.015:
        return "mix_vocal_band"
    if r_lead >= r_ac * 0.90 and r_lead >= 0.008:
        return "lead_dry"
    return "acapella_full"


def build_acoustic_frame_track(
    audio: MultiStreamAudio,
    hop_sec: float = 0.02,
    bpm: float = 120.0,
) -> AcousticFrameTrack:
    """Build fused 50 fps acoustic evidence track for V6.0."""
    vad, rms = compute_sliding_adaptive_vad(audio.acapella_full, sr=audio.sr, hop_sec=hop_sec)
    f0_hz, voicing = compute_f0_voicing_track(audio.mix_vocal_band, sr=audio.sr, hop_sec=hop_sec)
    flux = np.zeros_like(rms, dtype=np.float32)
    if rms.size > 1:
        flux[1:] = np.maximum(0.0, np.diff(rms)).astype(np.float32)

    _, r_lead = compute_sliding_adaptive_vad(audio.lead_dry, sr=audio.sr, hop_sec=hop_sec)
    _, r_back = compute_sliding_adaptive_vad(audio.backing_echo, sr=audio.sr, hop_sec=hop_sec)
    n = min(rms.size, r_lead.size, r_back.size, voicing.size)
    lead_ratio = (r_lead[:n] / (r_lead[:n] + r_back[:n] + 1e-6)).astype(np.float32)
    echo_mask = detect_echo_clone_frames(rms[:n], fps=1.0 / hop_sec, bpm=bpm)

    return AcousticFrameTrack(
        fps=1.0 / hop_sec,
        adaptive_vad=vad[:n],
        f0_hz=f0_hz[:n],
        voicing_prob=voicing[:n],
        spectral_flux=flux[:n],
        lead_ratio=lead_ratio,
        bpm=float(bpm),
        echo_clone_mask=echo_mask,
    )
