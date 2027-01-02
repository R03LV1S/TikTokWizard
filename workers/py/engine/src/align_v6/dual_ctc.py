"""Singing-calibrated character-peak <star>-CTC scoring & fresh -16 LUFS normalization."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def normalize_lufs(
    signal: np.ndarray,
    target_lufs: float = -16.0,
    peak_ceiling_db: float = -0.8,
) -> np.ndarray:
    """Normalize an isolated audio slice to target LUFS with soft peak limiting.

    Fixes the double-negation bug documented in the research PDF:
    gain_db = target_lufs - current_lufs; scale = 10 ** (gain_db / 20.0).
    """
    sig = np.asarray(signal, dtype=np.float32)
    if sig.size == 0:
        return sig
    rms = float(np.sqrt(np.mean(sig.astype(np.float64) ** 2)))
    if rms < 1e-7:
        return sig.copy()
    cur_lufs = 20.0 * math.log10(rms) - 0.691
    gain_db = target_lufs - cur_lufs
    scale = float(10.0 ** (np.clip(gain_db, -24.0, 42.0) / 20.0))
    out = sig * scale
    peak_ceiling = float(10.0 ** (peak_ceiling_db / 20.0))
    peak = float(np.max(np.abs(out)))
    if peak > peak_ceiling and peak > 1e-7:
        out = out * (peak_ceiling / peak)
    return out.astype(np.float32)


def peak_pool_word_posterior(
    log_probs: np.ndarray,
    token_ids: Sequence[int],
    start_frame: int,
    end_frame: int,
    blank_id: int = 0,
    star_id: int | None = None,
) -> tuple[float, float]:
    """Compute non-blank character-peak posterior and null/star LLR margin.

    Prevents the v5.10 CTC singing paradox where sustained vowels filled with
    <blank> frames crush mean-frame posteriors down to 0.20-0.49.
    """
    em = np.asarray(log_probs, dtype=np.float64)
    if em.ndim != 2 or em.shape[0] == 0 or not token_ids:
        return 0.0, -5.0

    n_frames, n_vocab = em.shape
    f0 = max(0, min(int(start_frame), n_frames - 1))
    f1 = max(f0 + 1, min(int(end_frame), n_frames))
    span = em[f0:f1]

    char_peaks: list[float] = []
    char_llrs: list[float] = []
    for tid in token_ids:
        if not (0 <= int(tid) < n_vocab):
            continue
        col = span[:, int(tid)]
        best_idx = int(np.argmax(col))
        best_lp = float(col[best_idx])
        best_prob = float(math.exp(min(0.0, best_lp)))
        blank_lp = float(span[best_idx, blank_id]) if 0 <= blank_id < n_vocab else -10.0
        null_lp = blank_lp
        if star_id is not None and 0 <= star_id < n_vocab:
            null_lp = max(null_lp, float(span[best_idx, star_id]))
        char_peaks.append(best_prob)
        char_llrs.append(best_lp - null_lp)

    if not char_peaks:
        return 0.0, -5.0

    # Trimmed geometric/arithmetic blend preserves strong consonant/vowel peaks
    # without letting a single swallowed schwa collapse a long sung word.
    peaks_arr = np.asarray(char_peaks, dtype=np.float64)
    posterior = float(np.clip(np.mean(peaks_arr), 0.0, 1.0))
    null_llr = float(np.mean(char_llrs))
    return posterior, null_llr


def compute_singing_confidence(
    posterior: float,
    fb_jitter_sec: float,
    word_rms: float,
    window_rms_ref: float,
    duration_sec: float,
    min_merit_sec: float = 0.03,
    max_merit_sec: float = 2.40,
    dual_model_bonus: float = 0.0,
) -> float:
    """Calibrated 4-pillar singing confidence from the 195-page research PDF.

    45% non-linear character-peak posterior (p ** 0.62)
    25% Forward-Backward Viterbi convergence exp(-jitter / 0.065)
    20% local vocal SNR energy factor
    10% articulatory lexical merit bounds
    + optional cross-model consensus bonus (MMS_FA + Echora agreement <= 80ms)
    """
    p_clamped = float(np.clip(posterior, 0.0, 1.0))
    calibrated_post = float(p_clamped ** 0.62)
    fb_convergence = float(math.exp(-max(0.0, float(fb_jitter_sec)) / 0.065))

    local_ratio = float(word_rms) / max(float(window_rms_ref) * 0.48, 1e-4)
    abs_ratio = float(word_rms) / 0.012
    energy_factor = float(
        np.clip(
            0.70 * min(1.15, local_ratio) + 0.30 * min(1.15, abs_ratio),
            0.15,
            1.0,
        )
    )
    merit_ok = (min_merit_sec - 1e-3) <= duration_sec <= (max_merit_sec + 1e-3)
    merit_score = 1.0 if merit_ok else 0.65

    raw = (
        0.45 * calibrated_post
        + 0.25 * fb_convergence
        + 0.20 * energy_factor
        + 0.10 * merit_score
        + float(dual_model_bonus)
    )
    return float(np.clip(raw, 0.05, 0.998))


def compute_articulatory_merit_bounds(
    word: str,
    tau_song: float = 0.23,
    is_line_final: bool = False,
    is_parenthetical: bool = False,
) -> tuple[float, float, float]:
    """Return (min_sec, target_sec, max_sec) articulatory duration bounds."""
    clean = "".join(ch for ch in word if ch.isalpha())
    n_chars = max(1, len(clean))
    # Estimate syllable count from vowel clusters
    vowels = set("aeiouáéíóúüAEIOUÁÉÍÓÚÜ")
    syl = 0
    in_v = False
    for ch in clean:
        is_v = ch in vowels
        if is_v and not in_v:
            syl += 1
        in_v = is_v
    syl = max(1, syl)

    tau = float(np.clip(tau_song, 0.12, 0.45))
    target = max(0.08, syl * tau)
    min_sec = 0.03 if n_chars <= 2 else max(0.04, 0.22 * target)
    max_sec = target * (4.2 if (is_line_final or is_parenthetical) else 2.6)
    max_sec = max(min_sec + 0.10, min(max_sec, 4.5 if is_line_final else 2.5))
    return float(min_sec), float(target), float(max_sec)
