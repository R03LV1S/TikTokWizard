#!/usr/bin/env python3
"""TikTok Wizard — R20 Phase 2: echo/tail classification (defense-in-depth).

Purpose (docs/designs/r20-occurrence-safe-alignment.md, Phase 2): give
candidate generation a SHAPE-based exclusion for delay-echo material, so a
new song's echo bleed cannot become a placement target merely by being
loud. The amplitude floors (F1 1.6x snap gate, 1.3x sung floor, 2.5x
orphan-backing floor) are single-song calibrations under the >= 2-song
rule; this classifier adds an orthogonal, geometry-based axis.

Measured signature (PaoPao forensics 2026-12-22/23 SUPERSEDES the design
doc's guessed "200-800ms after primary + >= 6dB decay + spectral
resemblance" - the data refutes every clause of it):
  * PaoPao's real tails start 0.04s after their primary's end (417.04
    after li 93 @417.00; the espejo tail after li 71's ~313.8 end) -
    immediate, not 200-800ms delayed;
  * the espejo tail's BACKING RISES after the primary (1.54x -> 2.44x) -
    a decay requirement on total/backing energy would misclassify it; the
    decay lives in the LEAD channel only (1.86x -> 1.24x);
  * spectral resemblance buys nothing measurable on the acceptance cases.

Classification of a candidate run [t0, t1) on the LEAD channel:
  vocal_event   lead RMS ratio >= ECHO_VOCAL_FLOOR (default: the measured
                F1 snap floor 1.6x - real ad-libs 1.90-2.03x, sung lines
                1.69-2.66x). A new vocal event regardless of contiguity
                (PaoPao 85.20: lead 2.03x, flush against the previous
                line's end - NOT an echo).
  echo_tail     lead sub-floor AND a primary vocal (lead >= floor) ended
                within ECHO_CONTIGUOUS_SEC (1.0s) before t0 - the run is
                material trailing a vocal it cannot re-trigger. (PaoPao
                417.04-425: lead 0.68x after li 93; espejo 314-316.5:
                lead 1.24x after li 71.)
  unclassified  neither - no primary nearby to trail (PaoPao 198.76-202.38:
                lead 1.37-1.47x, 22s after the previous vocal end, mid-
                void). NOT an echo under any honest definition; such
                material is excluded by the evidence FLOORS (back 2.29x <
                2.5x orphan floor; lead < 1.6x snap floor), which is the
                correct mechanism for it. The design doc's "198.76 ->
                echo" acceptance line is CORRECTED accordingly.

Wiring status: standalone + golden-validated; NOT wired into live P2/P4
paths (their measured floors already exclude every PaoPao echo case -
changing live behavior without a second song's validation is the
overclaim pattern this project retired). Consumed as the candidate-shape
filter when the occurrence aligner is wired (TW_OCCURRENCE_ALIGN gate).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .correct import RENDER_MIN_LEAD_RATIO  # noqa: F401  (documented sibling floor)
from .placement import P4_MIN_LEAD_RATIO

ECHO_VOCAL_FLOOR = P4_MIN_LEAD_RATIO  # 1.6x sung/ad-lib level (measured gap)
# Contiguous bound, measured 2026-12-23 (golden acceptance, real stems):
# trailing gaps 0.04s (417.04 after li 93's span end), 0.5s (espejo, via the
# last >= floor window), 1.5s (417.04 vs li 93's last strong window at
# 415.54 - a sub-floor decay gap intervenes); nearest independent void
# material >= 5.0s (198.76 sits 22s after any vocal). The bound sits in the
# measured gap. Both error directions are safe here: the classifier is
# defense-in-depth - the amplitude floors remain the primary exclusion.
ECHO_CONTIGUOUS_SEC = 2.0
ECHO_LOOKBACK_SCAN_SEC = 3.0          # how far back to hunt the primary's
# last >= floor window (a phrase tail can dip sub-floor in its final ~2s
# before the echo starts)
_PRIMARY_WIN_SEC = 0.5


def _ratio(sig: np.ndarray, sr: int, med: float, t0: float, t1: float) -> float:
    if med <= 0.0 or t1 <= t0:
        return 0.0
    i0 = max(0, int(t0 * sr))
    i1 = min(len(sig), int(t1 * sr))
    if i1 <= i0:
        return 0.0
    seg = sig[i0:i1]
    return float(np.sqrt((seg.astype(np.float64) ** 2).mean())) / float(med)


def find_primary_end(
    lead_sig: np.ndarray,
    lead_sr: int,
    lead_med: float,
    t0: float,
    vocal_floor: float = ECHO_VOCAL_FLOOR,
    scan_sec: float = ECHO_LOOKBACK_SCAN_SEC,
) -> float | None:
    """End of the last lead>=floor vocal window before t0 (0.5s windows,
    contiguous run), or None when no vocal sits within scan_sec."""
    best_end: float | None = None
    t = t0 - scan_sec
    while t < t0 - 0.01:
        if _ratio(lead_sig, lead_sr, lead_med, t, t + _PRIMARY_WIN_SEC) >= vocal_floor:
            # extend to the end of this contiguous vocal run
            end = t + _PRIMARY_WIN_SEC
            probe = end
            while (
                probe < t0 - 0.01
                and _ratio(lead_sig, lead_sr, lead_med, probe, probe + _PRIMARY_WIN_SEC)
                >= vocal_floor
            ):
                end = probe + _PRIMARY_WIN_SEC
                probe += _PRIMARY_WIN_SEC
            if best_end is None or end > best_end:
                best_end = end
        t += _PRIMARY_WIN_SEC
    return best_end


def classify_run(
    lead_sig: np.ndarray,
    lead_sr: int,
    lead_med: float,
    back_sig: np.ndarray,
    back_sr: int,
    back_med: float,
    t0: float,
    t1: float,
    vocal_floor: float = ECHO_VOCAL_FLOOR,
    contiguous_sec: float = ECHO_CONTIGUOUS_SEC,
) -> dict[str, Any]:
    """Classify a candidate run [t0, t1). Returns
    {"class": "vocal_event"|"echo_tail"|"unclassified", "lead_r": x,
     "back_r": y, "primary_end": t|None, "primary_gap_sec": g|None}."""
    lead_r = _ratio(lead_sig, lead_sr, lead_med, t0, t1)
    back_r = _ratio(back_sig, back_sr, back_med, t0, t1)
    out: dict[str, Any] = {
        "lead_r": round(lead_r, 3),
        "back_r": round(back_r, 3),
        "primary_end": None,
        "primary_gap_sec": None,
    }
    if lead_r >= vocal_floor:
        out["class"] = "vocal_event"
        return out
    primary_end = find_primary_end(lead_sig, lead_sr, lead_med, t0, vocal_floor)
    out["primary_end"] = None if primary_end is None else round(primary_end, 3)
    if primary_end is not None:
        gap = t0 - primary_end
        out["primary_gap_sec"] = round(gap, 3)
        if -contiguous_sec <= gap <= contiguous_sec:
            out["class"] = "echo_tail"
            return out
    out["class"] = "unclassified"
    return out
