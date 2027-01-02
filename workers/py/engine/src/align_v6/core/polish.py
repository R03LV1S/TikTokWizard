"""Post-alignment onset micro-snapping, centisecond export and monotonicity."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .audio import rms_envelope

MAX_SNAP_SEC = 0.030
SNAP_HOP_SEC = 0.005
SNAP_FRAME_SEC = 0.020


class OnsetSnapper:
    """Energy-flux onset detector used for <=30 ms word-start micro-snapping."""

    def __init__(self, wav: np.ndarray, sr: int, max_shift_sec: float = MAX_SNAP_SEC) -> None:
        self.max_shift_sec = float(max_shift_sec)
        times, rms = rms_envelope(wav, sr, hop_sec=SNAP_HOP_SEC, frame_sec=SNAP_FRAME_SEC)
        self.times = times
        if rms.size < 4:
            self.onset_times = np.zeros(0, dtype=np.float64)
            self.flux = np.zeros(0, dtype=np.float64)
            return
        energy = rms.astype(np.float64) ** 2
        # Log-energy positive flux is robust to level changes.
        log_e = np.log(energy + 1e-9)
        flux = np.diff(log_e, prepend=log_e[0])
        flux = np.maximum(0.0, flux)
        # Light smoothing (3 frames ~ 15 ms)
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        flux = np.convolve(flux, kernel, mode="same")
        self.flux = flux
        finite = flux[np.isfinite(flux)]
        if finite.size == 0:
            self.onset_times = np.zeros(0, dtype=np.float64)
            return
        thr = float(np.percentile(finite, 75.0))
        if thr <= 1e-6:
            thr = float(np.mean(finite) + 0.5 * np.std(finite))
        peaks = []
        for k in range(1, flux.size - 1):
            if flux[k] >= thr and flux[k] >= flux[k - 1] and flux[k] > flux[k + 1]:
                peaks.append(times[k])
        if peaks:
            self.onset_times = np.asarray(peaks, dtype=np.float64)
        else:
            # Fallback: top local maxima regardless of absolute threshold.
            order = np.argsort(flux)[::-1][: max(1, flux.size // 50)]
            self.onset_times = np.sort(times[np.asarray(order, dtype=np.int64)])

    def snap(self, t: float) -> float:
        if self.onset_times.size == 0:
            return t
        lo = np.searchsorted(self.onset_times, t - self.max_shift_sec, side="left")
        hi = np.searchsorted(self.onset_times, t + self.max_shift_sec, side="right")
        if hi <= lo:
            return t
        cands = self.onset_times[lo:hi]
        j = int(np.argmin(np.abs(cands - t)))
        return float(cands[j])


def seconds_to_cs(t: float) -> int:
    return int(round(float(t) * 100.0))


@dataclass
class PolishStats:
    snapped: int = 0
    snap_shift_total_sec: float = 0.0
    monotonic_repairs: int = 0
    length_repairs: int = 0


def snap_spans_seconds(
    spans: list[tuple[float, float]],
    snapper: OnsetSnapper | None,
    window_start: float,
    window_end: float,
) -> tuple[list[tuple[float, float]], int, float]:
    """Snap word starts to nearby onsets (<=30 ms), keeping order inside window."""
    if snapper is None:
        return list(spans), 0, 0.0
    out: list[tuple[float, float]] = []
    snapped = 0
    shift_total = 0.0
    prev_end = window_start
    for s, e in spans:
        new_s = snapper.snap(s)
        if new_s < prev_end:
            new_s = s
        new_s = max(window_start, min(new_s, max(window_start, e - 0.01)))
        if abs(new_s - s) > 1e-9:
            snapped += 1
            shift_total += abs(new_s - s)
        out.append((float(new_s), float(e)))
        prev_end = e
    return out, snapped, shift_total


def enforce_monotonic_cs(
    spans_cs: list[tuple[int, int]],
    protected_starts: set[int] | None = None,
    zero_ok: set[int] | None = None,
) -> tuple[list[tuple[int, int]], PolishStats]:
    """Forward-only repair so ``prev_end <= curr_start < curr_end`` globally.

    ``zero_ok`` lists indices (decoupled placeholders only) that may keep a
    zero-length ``start == end`` span; they are never expanded because that
    would push into the next grounded anchor.
    """
    stats = PolishStats()
    out: list[tuple[int, int]] = []
    prev_end = 0
    protected = protected_starts or set()
    zero = zero_ok or set()
    for idx, (s, e) in enumerate(spans_cs):
        s = max(0, int(s))
        e = max(0, int(e))
        if idx not in protected and s < prev_end:
            s = prev_end
            stats.monotonic_repairs += 1
        if e <= s:
            if idx in zero:
                e = s
            else:
                e = s + 1
                stats.length_repairs += 1
        out.append((s, e))
        prev_end = e
    return out, stats


def equalize_repeated_spans(
    spans: list[tuple[float, float]],
    tokens: list[str],
    syllables: list[int],
    tau_song: float,
    window_start: float,
    window_end: float,
    max_ratio: float = 1.5,
) -> tuple[list[tuple[float, float]], int]:
    """Gently balance durations of identical tokens repeated in the same line.

    When the same lexical token appears >= 2 times in a line and its
    durations differ by more than ``max_ratio``, each occurrence's end is
    moved toward the group mean (clamped to articulatory bounds and to the
    next token start).  This prevents e.g. ``barra barra`` becoming
    0.34s vs 0.62s purely from Viterbi boundary drift.
    """
    n = len(spans)
    if n < 2 or len(tokens) != n:
        return list(spans), 0
    from .aligner import duration_bounds
    from .textutil import normalize_lexical

    keys = [normalize_lexical(t) for t in tokens]
    groups: dict[str, list[int]] = {}
    for i, k in enumerate(keys):
        if k:
            groups.setdefault(k, []).append(i)
    out = [[float(s), float(e)] for s, e in spans]
    changed = 0
    for _key, idxs in groups.items():
        if len(idxs) < 2:
            continue
        durs = [out[i][1] - out[i][0] for i in idxs]
        lo_d = min(durs)
        hi_d = max(durs)
        if lo_d <= 1e-6 or hi_d / lo_d <= max_ratio:
            continue
        lo, hi = duration_bounds(syllables[idxs[0]], tau_song)
        target = max(lo, min(hi, sum(durs) / len(durs)))
        for i in idxs:
            s0 = out[i][0]
            limit = out[i + 1][0] - 0.005 if i + 1 < n else window_end
            limit = max(limit, s0 + 0.01)
            new_e = min(limit, max(s0 + 0.01, s0 + target))
            if abs(new_e - out[i][1]) > 1e-6:
                out[i][1] = new_e
                changed += 1
        # Keep the line locally monotonic after boundary moves.
        prev = window_start
        for j in range(n):
            if out[j][0] < prev:
                out[j][0] = prev
            if out[j][1] <= out[j][0]:
                out[j][1] = min(window_end, out[j][0] + 0.01)
                if out[j][1] <= out[j][0]:
                    out[j][0] = max(window_start, out[j][1] - 0.01)
            prev = out[j][1]
    result: list[tuple[float, float]] = []
    prev = window_start
    for s, e in out:
        s = max(window_start, min(s, window_end - 0.01))
        s = max(s, prev)
        if s >= window_end:
            s = max(window_start, window_end - 0.01)
        e = min(window_end, max(e, s + 0.01))
        if e <= s:
            e = min(window_end, s + 0.01)
            if e <= s:
                s = max(window_start, e - 0.01)
        result.append((float(s), float(e)))
        prev = e
    return result, int(changed)


def build_decoupled_placeholders(
    n: int,
    gap_start_cs: int,
    gap_end_cs: int,
) -> list[tuple[int, int]]:
    """Create 1cs placeholder spans inside ``(gap_start_cs, gap_end_cs)``.

    Placeholders never touch the gap boundaries so grounded anchors on both
    sides keep their exact centisecond timestamps.
    """
    if n <= 0:
        return []
    gap = max(0, gap_end_cs - gap_start_cs)
    if gap >= 2 * n:
        # Spread evenly across the gap, staying 1 cs clear of both anchors.
        span = gap - 2
        return [
            (gap_start_cs + 1 + (span * i) // n, gap_start_cs + 2 + (span * i) // n)
            for i in range(n)
        ]
    if gap >= n:
        # Tight but fits: adjacent 1cs spans centered inside the gap.
        start = gap_start_cs + max(0, (gap - n) // 2)
        return [(start + i, start + i + 1) for i in range(n)]
    # Pathological fallback (gap smaller than the token count): fill every
    # available centisecond slot with a 1cs span, and emit the remaining
    # tokens as zero-length markers pinned at ``gap_end_cs``.  Nothing
    # overflows the gap, so grounded anchors on either side never move.
    spans = [(gap_start_cs + i, gap_start_cs + i + 1) for i in range(max(0, gap))]
    spans.extend([(gap_end_cs, gap_end_cs)] * (n - len(spans)))
    return spans
