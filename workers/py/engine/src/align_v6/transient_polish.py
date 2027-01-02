"""2ms consonant/sibilant transient micro-snapper & strict monotonicity guard."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .schema import AlignedWord


def snap_word_onsets_2ms(
    words: Sequence[AlignedWord],
    signal: np.ndarray,
    sr: int = 16000,
    search_pad_sec: float = 0.055,
    min_word_sec: float = 0.03,
) -> list[AlignedWord]:
    """Refine word onsets using 2ms energy-flux transient peaks within neighbor bounds."""
    if not words:
        return []
    sig = np.asarray(signal, dtype=np.float32)
    n_samples = int(sig.shape[0])
    hop = max(1, int(round(0.002 * sr)))  # 2 ms (32 samples @ 16 kHz)
    dur = float(n_samples) / float(max(1, sr))

    out: list[AlignedWord] = []
    for idx, w in enumerate(words):
        prev_end = out[-1].end_sec if out else 0.0
        next_start = words[idx + 1].start_sec if idx + 1 < len(words) else dur
        s = max(prev_end, float(w.start_sec))
        e = max(s + min_word_sec, min(dur, float(w.end_sec)))

        # Snap onset toward nearest sharp 2ms energy rise inside [s - pad, s + pad]
        if n_samples > hop * 4:
            lo_s = max(prev_end, s - search_pad_sec)
            hi_s = min(e - min_word_sec, s + search_pad_sec)
            if hi_s > lo_s + 0.006:
                i0 = max(0, int(round(lo_s * sr)))
                i1 = min(n_samples, int(round(hi_s * sr)))
                seg = sig[i0:i1]
                n_f = seg.shape[0] // hop
                if n_f >= 3:
                    env = np.sqrt(
                        np.mean(seg[: n_f * hop].reshape(n_f, hop).astype(np.float64) ** 2, axis=1)
                    )
                    flux = np.diff(env, prepend=env[0])
                    peak_idx = int(np.argmax(flux))
                    peak_val = float(flux[peak_idx])
                    med_flux = float(np.median(np.abs(flux))) + 1e-6
                    if peak_val > max(0.004, med_flux * 3.0):
                        snapped_s = lo_s + float(peak_idx) * 0.002
                        if prev_end <= snapped_s <= e - min_word_sec:
                            s = snapped_s

        if s >= e:
            e = min(dur, s + min_word_sec)
        if next_start > prev_end and e > next_start and idx + 1 < len(words):
            e = max(s + 0.01, min(e, next_start))

        out.append(
            AlignedWord(
                word=w.word,
                line_index=w.line_index,
                start_sec=round(s, 6),
                end_sec=round(e, 6),
                posterior=w.posterior,
                null_llr=w.null_llr,
                fb_jitter_sec=w.fb_jitter_sec,
                rms=w.rms,
                confidence=w.confidence,
                is_cemented=w.is_cemented,
                is_parenthetical=w.is_parenthetical,
                winning_stream=w.winning_stream,
                alignment_status=w.alignment_status,
                render=w.render,
                reject_reason=w.reject_reason,
            )
        )
    return out


def enforce_strict_monotonicity(words: Sequence[AlignedWord]) -> list[AlignedWord]:
    """Guarantee prev.end_sec <= curr.start_sec < curr.end_sec across all words."""
    if not words:
        return []
    out: list[AlignedWord] = []
    cursor = 0.0
    for w in words:
        s = max(cursor, float(w.start_sec))
        e = max(s + 0.03, float(w.end_sec))
        out.append(
            AlignedWord(
                word=w.word,
                line_index=w.line_index,
                start_sec=round(s, 6),
                end_sec=round(e, 6),
                posterior=w.posterior,
                null_llr=w.null_llr,
                fb_jitter_sec=w.fb_jitter_sec,
                rms=w.rms,
                confidence=w.confidence,
                is_cemented=w.is_cemented,
                is_parenthetical=w.is_parenthetical,
                winning_stream=w.winning_stream,
                alignment_status=w.alignment_status,
                render=w.render,
                reject_reason=w.reject_reason,
            )
        )
        cursor = e
    return out
