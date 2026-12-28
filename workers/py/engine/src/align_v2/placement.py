#!/usr/bin/env python3
"""TikTok Wizard — R19 placement fixes (timestamp surgery).

P4: repeat-line snap-back (causally misplaced ad-libs).
P1: stretched-line compression (dead-air removal).
P2: late-onset snapping (ASR-anchored + energy-dip fallback).

P4 evidence (2026-12-21, maintainer ear-test + ASR forensics, confirmed
"exactly 100%"): PaoPao line 32 "(Gracias) Gracias" was DP-matched to the
ECHO occurrence at 109.4s while the real ad-lib at 85.2-89.0s — flush
against line 31's end, inside vocal island 1 — got no text. Symptom:
"no text at 1:26, text at 1:49". Repeated ad-lib phrases are ambiguous
(the song sings them many times), so the CTC/DP consensus can lock onto a
later echo; the causal-locality principle says the line belongs at the
FIRST occurrence consistent with the preceding line.

Fix: short repeated ad-lib lines that jump > max_jump_sec past the previous
line's end snap back to the first free vocal run adjacent to that end.
Safety gates: first line never snaps (no causal anchor); line must be
short (ad-lib class); line must be REPEAT-LIKE (every normalized token
appears in >= 2 OTHER lyric lines — the ambiguity signature); the run must
start within adjacent_sec of the previous end; the run must fit the line's
duration ([0.5x, 2.5x+1s]). Durations/order preserved; lines only move
EARLIER; cross-line monotonicity preserved by construction.

Runs BEFORE P1 compression in the pipeline (fit check needs the line's full
pre-compression span); P1 excludes snapped lines (their internal gaps are
real vocal sustain inside the run, not dead air).

Evidence (2026-12-21 diagnosis, Temp\\opencode\\audit\\r19_p1_diagnosis.py):
the freeze class is NOT low vocal coverage. The gate mask reads ~100%
coverage over stretched line 89 because BS-Roformer bleed/pads count as
"vocal" at the low Otsu threshold (0.0179). The real pathology is DEAD
AIR BETWEEN CONSECUTIVE WORDS of one lyric line: line 89's words sit at
370.76 / 386.92 / 388.76 — a 15.2s gap mid-ad-lib — so the karaoke
display hangs on the line for 18.5s.

Fix: detect consecutive-word gaps > max_gap_sec within a line; pull each
outlying word (and its successors in the stretch) back to
prev_end + inter_word_gap, preserving durations and order. Words are
never pushed later; healthy lines are untouched; monotonicity is
preserved by construction (a line's anchor word never moves, so no new
cross-line overlaps can appear).

The coverage/mask signal is deliberately NOT used for detection — the
diagnosis proved it too coarse (bleed makes stretched lines look
"healthy"). Lines whose words are evenly spread but misplaced are the
island-assignment class (P4), not this pass.
"""

from __future__ import annotations

import os
from typing import Any

MAX_LINE_WORD_GAP = 2.0  # consecutive-word gap beyond this = dead air
INTER_WORD_GAP = 0.06    # spacing applied when pulling a word back
MIN_WORD_SEC = 0.06      # duration floor (engine parity)

# P4 snap-back tuning (PaoPao-confirmed bug class; see module docstring)
P4_MAX_JUMP_SEC = 5.0    # line starts this far past prev end = misplacement suspect
P4_ADJACENT_SEC = 2.0    # candidate run must start within this of the prev end
P4_MIN_FIT_RATIO = 0.5   # run must cover >= 50% of the line's span
P4_MAX_FIT_RATIO = 2.5   # run must not exceed 2.5x span + 1s (whole-verse guard)
P4_MAX_WORDS = 4         # ad-lib class only (long lines are never snapped)
P4_MIN_RUN_SEC = 0.15    # ignore mask noise below this
P4_EDGE = 0.05           # window edge margin around prev_end / line_start
# F1 (2026-12-22/23 void audit): a snap TARGET must carry sung-level LEAD
# energy. The Otsu mask reads backing bleed as "vocal" (proven in
# r19_p1_diagnosis; live bug: P4 snapped the real 3:42 chorus ad-lib from
# 222.04 into the 3:18 backing-echo void on mask evidence alone). Measured
# on PaoPao (lead-stem void probe): ear-confirmed ad-lib runs sit at
# 1.90-2.03x the song-wide lead frame-RMS median; the void target measured
# 1.47x. The floor sits in that measured gap and errs conservative — an
# unverifiable target is REJECTED fail-loud, never snapped on mask alone.
P4_MIN_LEAD_RATIO = 1.6


def _max_gap_default() -> float:
    raw = os.environ.get("TW_P1_MAX_GAP")
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    return MAX_LINE_WORD_GAP


def fix_stretched_lines(
    words: list[dict[str, Any]],
    max_gap_sec: float | None = None,
    inter_word_gap: float = INTER_WORD_GAP,
    exclude_lines: set[int] | None = None,
) -> dict[str, Any]:
    """Compress dead-air gaps within lyric lines (mutates ``words`` in place).

    ``words``: engine merged-word dicts (word/text, start_sec, end_sec,
    duration_cs, line_index). ``exclude_lines``: line indices the caller
    knows are vocal-sustain rather than dead air (P4-snapped lines — their
    internal gaps sit inside a confirmed continuous vocal run).

    Returns {"compressed": [line_index...],
             "detail": {line_index: [(word, old_start, new_start), ...]}}.
    """
    if max_gap_sec is None:
        max_gap_sec = _max_gap_default()
    words = list(words or [])
    if not words:
        return {"compressed": [], "detail": {}}

    groups: dict[int, list[dict[str, Any]]] = {}
    for w in words:
        groups.setdefault(int(w.get("line_index", 0)), []).append(w)

    compressed: list[int] = []
    detail: dict[int, list[tuple]] = {}
    excl = exclude_lines or set()

    for li, gwords in groups.items():
        if li in excl:
            continue
        gwords.sort(key=lambda w: (float(w["start_sec"]), float(w["end_sec"])))
        if len(gwords) < 2:
            continue

        # Detection: any consecutive-word gap beyond the threshold.
        stretched = any(
            float(b["start_sec"]) - float(a["end_sec"]) > max_gap_sec
            for a, b in zip(gwords, gwords[1:], strict=False)  # adjacent pairs, off-by-one by design
        )
        if not stretched:
            continue

        # Compression: the line's anchor (first word) never moves; every
        # word after a dead-air gap is pulled back, durations preserved.
        prev_end = float(gwords[0]["end_sec"])
        li_detail: list[tuple] = []
        for w in gwords[1:]:
            orig_start = float(w["start_sec"])
            dur = max(MIN_WORD_SEC, float(w["end_sec"]) - orig_start)
            gap = orig_start - prev_end
            new_start = prev_end + inter_word_gap if gap > max_gap_sec else max(orig_start, prev_end)
            new_end = new_start + dur
            w["start_sec"] = round(new_start, 4)
            w["end_sec"] = round(new_end, 4)
            w["duration_cs"] = max(3, int(round(dur * 100)))
            li_detail.append((w.get("word", w.get("text", "")), round(orig_start, 4), round(new_start, 4)))
            prev_end = new_end
        compressed.append(li)
        detail[li] = li_detail

    return {"compressed": compressed, "detail": detail}


# ---------------------------------------------------------------------------
# P4: repeat-line snap-back
# ---------------------------------------------------------------------------


def _word_tokens(gwords: list[dict[str, Any]]) -> set[str]:
    """Normalized token set of a line's words (lowercase alnum, accents kept)."""
    toks: set[str] = set()
    for w in gwords:
        t = "".join(
            ch for ch in str(w.get("word", w.get("text", ""))).lower() if ch.isalnum()
        )
        if t:
            toks.add(t)
    return toks


def _free_vocal_runs(
    vocal_active: Any,
    spf: float,
    occupied: list[tuple[float, float]],
    lo: float,
    hi: float,
    min_len: float,
) -> list[tuple[float, float]]:
    """Contiguous vocal runs within (lo, hi) with no word overlap, chronological."""
    if vocal_active is None:
        return []
    try:
        n = len(vocal_active)
    except TypeError:
        return []
    if n == 0 or spf <= 0:
        return []
    f0 = max(0, int(lo / spf))
    f1 = min(n, int(hi / spf) + 1)
    runs: list[tuple[float, float]] = []
    i = f0
    while i < f1:
        if not vocal_active[i]:
            i += 1
            continue
        j = i
        while j < f1 and vocal_active[j]:
            j += 1
        rs, re_ = i * spf, j * spf
        cur = rs
        for ws, we in occupied:  # sorted by start
            if we <= cur or ws >= re_:
                continue
            if ws > cur:
                runs.append((cur, min(ws, re_)))
            cur = max(cur, we)
            if cur >= re_:
                break
        if cur < re_:
            runs.append((cur, re_))
        i = j
    return [(a, b) for (a, b) in runs if b - a >= min_len]


def snap_repeat_lines(
    words: list[dict[str, Any]],
    vocal_active: Any,
    spf: float = 0.02,
    max_jump_sec: float = P4_MAX_JUMP_SEC,
    adjacent_sec: float = P4_ADJACENT_SEC,
    min_fit_ratio: float = P4_MIN_FIT_RATIO,
    max_fit_ratio: float = P4_MAX_FIT_RATIO,
    max_words: int = P4_MAX_WORDS,
    lead_sig: Any = None,
    lead_sr: int = 16000,
    lead_median_rms: float | None = None,
) -> dict[str, Any]:
    """Snap causally misplaced repeated ad-lib lines back to first occurrence.

    ``words``: engine merged-word dicts (mutated in place). ``vocal_active``:
    per-frame vocal-activity mask (True = vocal; frame i covers
    [i*spf, (i+1)*spf)), e.g. the engine's ``active_mask``. ``lead_sig`` /
    ``lead_sr`` / ``lead_median_rms``: the LEAD stem (acapella_lead_dry) and
    its song-wide median frame RMS — the F1 energy evidence a snap target
    must carry (>= P4_MIN_LEAD_RATIO x median). Without lead evidence NO
    snap is performed (``lead_gate="unavailable"``): mask-only snapping is
    the exact bug class that moved a real chorus ad-lib into a void.

    A line is snapped when ALL gates pass: it is not the first line; it
    jumps > max_jump_sec past the previous line's end; it has <= max_words
    words; it is repeat-like (every token appears in >= 2 OTHER lines); and
    a free vocal run starting within adjacent_sec of the previous end fits
    the line's span ([min_fit_ratio, max_fit_ratio] x duration + 1s). The
    whole line shifts EARLIER by the run-start delta; durations/order are
    preserved; cross-line monotonicity holds by construction.

    Returns {"snapped": [line_index...],
             "detail": {line_index: {"old_start", "new_start", "delta",
                                     "run": (rs, re_)}},
             "rejected": {line_index: {"old_start", "run", "lead_rms",
                                        "required", "ratio"}},
             "lead_gate": "ok" | "unavailable"}.
    """
    words = list(words or [])
    if not words:
        return {"snapped": [], "detail": {}}

    groups: dict[int, list[dict[str, Any]]] = {}
    for w in words:
        groups.setdefault(int(w.get("line_index", 0)), []).append(w)
    token_sets = {li: _word_tokens(g) for li, g in groups.items()}

    _lead_ok = (
        lead_sig is not None
        and lead_median_rms is not None
        and float(lead_median_rms) > 0.0
    )
    _lead_floor = float(P4_MIN_LEAD_RATIO) * float(lead_median_rms) if _lead_ok else None

    snapped: list[int] = []
    detail: dict[int, dict[str, Any]] = {}
    rejected: dict[int, dict[str, Any]] = {}
    lead_gate = "ok"
    prev_end: float | None = None

    for li in sorted(groups):
        g = sorted(groups[li], key=lambda w: (float(w["start_sec"]), float(w["end_sec"])))
        line_start = float(g[0]["start_sec"])
        line_end = float(g[-1]["end_sec"])
        pe = 0.0 if prev_end is None else prev_end
        prev_end = line_end  # provisional; replaced below if the line snaps

        # Gate 1: no causal anchor for the first line (intro-hum guard).
        if pe <= 0.0:
            continue
        # Gate 2: healthy placements are left alone.
        if line_start - pe <= max_jump_sec:
            continue
        # Gate 3: ad-lib class only.
        if len(g) > max_words:
            continue
        # Gate 4: repeat-like — every token must appear in >= 2 OTHER lines.
        toks = token_sets[li]
        if not toks:
            continue
        others = [s for k, s in token_sets.items() if k != li]
        if any(sum(1 for s in others if t in s) < 2 for t in toks):
            continue

        # Candidate runs: free vocal inside the causal window.
        occupied = sorted(
            (float(w["start_sec"]), float(w["end_sec"]))
            for w in words
            if int(w.get("line_index", 0)) != li
        )
        runs = _free_vocal_runs(
            vocal_active, spf, occupied, pe + P4_EDGE, line_start - P4_EDGE, P4_MIN_RUN_SEC
        )
        dur = line_end - line_start
        for rs, re_ in runs:
            if rs - pe > adjacent_sec:
                break  # chronological: later runs are even further from the cue
            if (re_ - rs) < min_fit_ratio * dur:
                continue
            if (re_ - rs) > max_fit_ratio * dur + 1.0:
                continue
            # F1 gate: the target run must carry sung-level LEAD energy.
            # No evidence -> no snap (fail-loud status, caller warns);
            # below floor -> reject this run with the measurement recorded.
            if not _lead_ok:
                lead_gate = "unavailable"
                continue
            _lrms = _rms_span(lead_sig, lead_sr, rs, re_)
            if _lrms < _lead_floor:
                rejected[li] = {
                    "old_start": round(line_start, 4),
                    "run": (round(rs, 4), round(re_, 4)),
                    "lead_rms": round(_lrms, 5),
                    "required": round(float(_lead_floor), 5),
                    "ratio": round(_lrms / float(lead_median_rms), 3),
                }
                continue
            # Snap: shift the whole line EARLIER by (run_start - line_start).
            delta = rs - line_start
            for w in g:
                ns = round(float(w["start_sec"]) + delta, 4)
                ne = round(float(w["end_sec"]) + delta, 4)
                w["start_sec"] = ns
                w["end_sec"] = ne
                w["duration_cs"] = max(3, int(round((ne - ns) * 100)))
            snapped.append(li)
            detail[li] = {
                "old_start": round(line_start, 4),
                "new_start": round(rs, 4),
                "delta": round(delta, 4),
                "run": (round(rs, 4), round(re_, 4)),
            }
            prev_end = float(g[-1]["end_sec"])  # updated for the next line
            break

    return {
        "snapped": snapped,
        "detail": detail,
        "rejected": rejected,
        "lead_gate": lead_gate,
    }


# ---------------------------------------------------------------------------
# P2: late-onset snapping (ASR-anchored + energy-dip fallback)
# ---------------------------------------------------------------------------
#
# Confirmed bug class (PaoPao 2026-12-21, maintainer ear-test on renders v2-v4,
# independent ASR + lead-stem energy forensics): lines whose first word is
# placed LATER than the actual vocal onset — "(Hello?)" flashing at 0:35.38
# while the ad-lib vocal sits at 34.36-34.96, "(Gracias, gracias)" at 5:28.80
# inside an energy dip while the vocal runs from ~327.5, "A pesar de todos los
# traumas" 0.9s late vs its ASR onset. Renders v2-v4 shipped these verbatim
# because the fix was designed but never implemented (P2 queued behind P1).
#
# Pass A (ASR anchor): ASR word onsets inside the causal window
# [prev_end - prev_guard, line_start + lookahead]; onsets whose token
# lexically matches any token of the line are preferred (echo garble such as
# "darte darte darte" must not drag a "(Gracias, gracias)" line onto the
# previous line's echo tail); otherwise the earliest candidate. The whole
# line shifts EARLIER to max(onset, prev_end + edge). Gates: shift must land
# in [min_late, max_shift] — beyond that it is a re-assignment (P4's class),
# and long jumps across instrumental breaks are exactly where echo-hunts
# live (v4 traps: -6.8s break-hunt, -23.4s prev-line echo, -4.1s tail).
# A single short word (flash class, < flash_max_dur) whose ASR slot is
# longer is extended to the slot end when the next line leaves room.
#
# Pass B (energy-dip fallback): when the ASR heard NOTHING in the window
# (whisper-small silence on echo/ad-lib material), short REPEAT-LIKE lines
# (P4 gates) placed in a local energy dip while the equal-length slot right
# after the previous line's end is > dip_ratio louder snap back to
# prev_end + edge. The Otsu mask cannot see this class (bleed reads ~100%
# active — proven in r19_p1_diagnosis); raw lead RMS can.
#
# Durations and word order are preserved; lines only ever move EARLIER;
# cross-line monotonicity is preserved by construction (target clamped to
# prev_end + edge; ends only move earlier). Runs AFTER P1 (whole-line shifts
# preserve P1's packing) and AFTER P4 (P4-snapped lines are excluded —
# their onsets are already echo-run-evidenced).

P2_MIN_LATE = 0.35    # line must start at least this much later than the anchor
P2_MAX_SHIFT = 2.5    # onset-fix band; beyond this = re-assignment (P4 class)
P2_LOOKAHEAD = 0.75   # ASR onset may sit this far past the line start
P2_PREV_GUARD = 0.35  # ASR word may start this far before prev_end (tail overlap)
P2_EDGE = 0.05        # target floor above prev_end (no zero-gap collisions)
# PaoPao 5:28 measured: post-prev slot 0.082 RMS vs placed-slot 0.046 = 1.77x.
# Raw RMS is the honest signal (transient/diff energy overstates the dip ~8x by
# killing sustained vowels); 1.5 keeps evidence headroom above the measured case.
P2_DIP_RATIO = 1.5    # post-prev slot must be this many x louder than current
P2_FLASH_MAX_DUR = 0.40  # line spans shorter than this are flash-crush class

# P2 end-evidence (v6, maintainer: "después dicen end early & then the bullshit
# begins"): a uniform earlier-shift preserves duration, so a line whose END was
# already correct gets its end dragged delta seconds early ("Después dicen"
# ended 174.96 while 'dicen' is sung to 176.46 per ASR; same disease on
# "traumas"). Fix: when the line's LAST tokens have ASR matches ending past
# the shifted end, extend the end to that ASR evidence, capped by the next
# line's start. Last-tokens-only + cap keeps it from bleeding into the next
# line's ASR material ("que" of the following line) or over-extending.
P2_END_MIN_GAIN = 0.05  # only extend when ASR end is meaningfully past current

# P2 dead-air echo-tail snap (v6, same complaint's "bullshit begins"): a short
# low-confidence ad-lib whose whole span sits in dead lead air (BS-Roformer
# suppresses the backing echo; RMS <= dead threshold) and for which ASR heard
# NOTHING snaps back to the first energy bump after prev_end (the faint echo
# tail — PaoPao "(Gracias, gracias)" @178.80 in RMS ~0.003 air, tail @176.5)
# and covers at least P2_TAIL_MIN_SEC when the echo supports it.
P2_DEAD_RMS = 0.01     # span RMS at/below this = dead air
P2_GHOST_MAX_CONF = 0.5  # ghost class = low-confidence lines only
# Causal ad-lib slot floor (v7). An unanchorable ad-lib (short, low-conf,
# ASR-silent, no separable vocal — e.g. a backing "gracias" echo that stem
# separation strips and no ASR model recovers) cannot be pinned to an energy
# bump: the bump may be reverb decaying off the PREVIOUS line (PaoPao 2:56 —
# the 176.51 "bump" was reverb off "dicen", confirmed by large-v3 hallucinating
# English + small/es hearing only the "dicen" tail). Honest behavior: place the
# line in its CAUSAL SLOT (right after the previous line, where a buried ad-lib
# would sit) and give it a minimum readable duration so it is not a 0.38s flash.
# This is a causal placement, NOT a claim of a verified vocal — the mode is
# logged as "causal" and the engine makes no acoustic-content assertion.
P2_AD_LIB_MIN_DUR = 1.2  # minimum readable span for a causal ad-lib slot


def _rms_span(sig: Any, sr: int, t0: float, t1: float) -> float:
    """RMS of ``sig[t0:sr:t1]``; stdlib-only so placement stays numpy-free."""
    try:
        i0 = max(0, int(t0 * sr))
        i1 = min(len(sig), int(t1 * sr))
    except TypeError:
        return 0.0
    if i1 <= i0:
        return 0.0
    total = 0.0
    n = 0
    for x in sig[i0:i1]:
        v = float(x)
        total += v * v
        n += 1
    return (total / n) ** 0.5 if n else 0.0


def _is_repeat_like(li: int, token_sets: dict[int, set[str]]) -> bool:
    """Every normalized token of the line appears in >= 2 OTHER lines (P4 gate)."""
    toks = token_sets[li]
    if not toks:
        return False
    others = [s for k, s in token_sets.items() if k != li]
    return all(sum(1 for s in others if t in s) >= 2 for t in toks)


def _last_token(word: dict[str, Any]) -> str:
    """Normalized token of a word dict (end-evidence matching)."""
    return "".join(
        ch for ch in str(word.get("word", word.get("text", ""))).lower() if ch.isalnum()
    )


def _mean_conf(gwords: list[dict[str, Any]]) -> float:
    """Mean confidence of a line's words (missing confidence = 1.0, never ghost)."""
    confs = [float(w.get("confidence", 1.0)) for w in gwords]
    return sum(confs) / len(confs) if confs else 1.0


def _enforce_min_dur(
    g: list[dict[str, Any]], min_dur: float, nxt_start: float | None
) -> float | None:
    """Extend the last word so the line covers >= min_dur (causal ad-lib slot
    readability), capped by the next line's start. Mutates in place; returns the
    new end if extended, else None. Used for UNANCHORABLE ad-libs only — this
    is a causal placement, not an acoustic-content claim."""
    new_start = float(g[0]["start_sec"])
    cur_end = float(g[-1]["end_sec"])
    if cur_end - new_start >= min_dur:
        return None
    target_end = new_start + min_dur
    if nxt_start is not None:
        target_end = min(target_end, nxt_start - P2_EDGE)
    if target_end <= cur_end + 0.05:
        return None
    g[-1]["end_sec"] = round(target_end, 4)
    g[-1]["duration_cs"] = max(
        3, int(round((target_end - float(g[-1]["start_sec"])) * 100))
    )
    return target_end


def _next_line_start(
    order: list[int], groups: dict[int, list[dict[str, Any]]], idx: int
) -> float | None:
    if idx + 1 >= len(order):
        return None
    nxt = sorted(
        groups[order[idx + 1]], key=lambda x: (float(x["start_sec"]), float(x["end_sec"]))
    )
    return float(nxt[0]["start_sec"])


def snap_late_lines(
    words: list[dict[str, Any]],
    asr_words: list[tuple] | None = None,
    acapella_sig: Any = None,
    sr: int = 16000,
    min_late_sec: float = P2_MIN_LATE,
    max_shift_sec: float = P2_MAX_SHIFT,
    lookahead_sec: float = P2_LOOKAHEAD,
    prev_guard_sec: float = P2_PREV_GUARD,
    exclude_lines: set[int] | None = None,
) -> dict[str, Any]:
    """Snap lines placed later than their vocal onset back onto the onset.

    ``words``: engine merged-word dicts (mutated in place). ``asr_words``:
    ASR cache tuples ``(start_sec, end_sec, token)`` (whisper format; may be
    empty). ``acapella_sig``: vocal stem samples (Pass B energy evidence;
    None disables the fallback).

    Returns {"shifted": [line_index...], "extended": [line_index...],
             "detail": {line_index: {...}}}.
    """
    words = list(words or [])
    if not words:
        return {"shifted": [], "extended": [], "detail": {}}

    groups: dict[int, list[dict[str, Any]]] = {}
    for w_ in words:
        groups.setdefault(int(w_.get("line_index", 0)), []).append(w_)
    token_sets = {li: _word_tokens(g) for li, g in groups.items()}
    order = sorted(groups)

    asr: list[tuple[float, float, str]] = []
    for t in asr_words or []:
        try:
            asr.append(
                (
                    float(t[0]),
                    float(t[1]),
                    "".join(ch for ch in str(t[2]).lower() if ch.isalnum()),
                )
            )
        except (TypeError, ValueError, IndexError):
            continue

    shifted: list[int] = []
    extended: list[int] = []
    detail: dict[int, dict[str, Any]] = {}
    excl = exclude_lines or set()

    for idx, li in enumerate(order):
        if li in excl:
            continue
        g = sorted(groups[li], key=lambda x: (float(x["start_sec"]), float(x["end_sec"])))
        line_start = float(g[0]["start_sec"])
        line_end = float(g[-1]["end_sec"])
        if idx == 0:
            # First line has no previous line; allow lexical ASR onset match within
            # [max(0.0, line_start - max_shift_sec), line_start + lookahead_sec].
            prev_end = max(0.0, line_start - max_shift_sec)
        else:
            prev_g = sorted(
                groups[order[idx - 1]], key=lambda x: (float(x["start_sec"]), float(x["end_sec"]))
            )
            prev_end = float(prev_g[-1]["end_sec"])

        fired = False
        had_candidates = False

        # --- Pass A: ASR-anchored onset snap -------------------------------
        if asr:
            lo = prev_end - prev_guard_sec
            hi = line_start + lookahead_sec
            cands = [c for c in asr if lo <= c[0] <= hi]
            if cands:
                had_candidates = True
                toks = token_sets[li]
                # Lexical matches starting before prev_end are the PREVIOUS
                # line's material (v4 bug: the ad-lib "no?" token matched the
                # next line's "no" and dragged it 0.55s early; the clamp saved
                # monotonicity but not the onset). 0.05s tolerance = boundary
                # rounding only. The no-match fallback keeps the full window
                # (a genuine ad-lib onset may sit a hair after prev_end).
                match = [
                    c for c in cands
                    if c[2] and c[2] in toks and c[0] >= prev_end - 0.05
                ]
                if match:
                    onset = min(c[0] for c in match)
                    slot_end = max(c[1] for c in match)
                elif idx == 0:
                    onset = None
                    slot_end = line_end
                else:
                    onset = cands[0][0]
                    slot_end = cands[0][1]
                # flash-extension slot: only ASR events starting BEFORE the
                # line's current position (onsets at/after it are the next
                # line's territory, e.g. "Ya" after the crushed "(Hello?)")
                pre = [c for c in cands if c[0] < line_start]
                if pre and onset is not None:
                    slot_end = max(c[1] for c in pre)

                target = max(onset, prev_end + P2_EDGE) if onset is not None else line_start
                shift = line_start - target
                if min_late_sec <= shift <= max_shift_sec:
                    for x in g:
                        ns = round(float(x["start_sec"]) - shift, 4)
                        ne = round(float(x["end_sec"]) - shift, 4)
                        x["start_sec"] = ns
                        x["end_sec"] = ne
                        x["duration_cs"] = max(3, int(round((ne - ns) * 100)))
                    shifted.append(li)
                    detail[li] = {
                        "mode": "asr",
                        "old_start": round(line_start, 4),
                        "new_start": round(target, 4),
                        "delta": round(shift, 4),
                        "onset": round(onset, 4),
                    }
                    fired = True

                    nxt_start = None
                    if idx + 1 < len(order):
                        nxt_g = sorted(
                            groups[order[idx + 1]],
                            key=lambda x: (float(x["start_sec"]), float(x["end_sec"])),
                        )
                        nxt_start = float(nxt_g[0]["start_sec"])
                    end_cap = nxt_start - P2_EDGE if nxt_start is not None else float("inf")

                    # flash-crush extension: one short word over a longer slot
                    line_dur = line_end - line_start
                    if line_dur < P2_FLASH_MAX_DUR and slot_end - target > line_dur:
                        if nxt_start is not None:
                            cap = min(slot_end, end_cap)
                            cur_end = float(g[-1]["end_sec"])
                            if cap > cur_end:
                                g[-1]["end_sec"] = round(cap, 4)
                                g[-1]["duration_cs"] = max(
                                    3,
                                    int(round((cap - float(g[-1]["start_sec"])) * 100)),
                                )
                                extended.append(li)
                                detail[li]["extended_to"] = round(cap, 4)

                    # end-evidence extension: the uniform shift preserves
                    # duration, so a line whose END was already correct gets
                    # its end dragged delta early ("Después dicen" ended 174.96
                    # while 'dicen' is sung to 176.46 per ASR). When the LAST
                    # token has ASR matches ending past the shifted end, extend
                    # to that evidence, capped by the next line (last-token-only
                    # keeps the following line's "que" etc. out of the evidence).
                    last_tok = _last_token(g[-1])
                    if last_tok:
                        end_cands = [
                            c for c in asr
                            if c[2] == last_tok and onset - 0.1 <= c[0] <= end_cap
                        ]
                        if end_cands:
                            me = min(max(c[1] for c in end_cands), end_cap)
                            cur_end = float(g[-1]["end_sec"])
                            if me > cur_end + P2_END_MIN_GAIN:
                                g[-1]["end_sec"] = round(me, 4)
                                g[-1]["duration_cs"] = max(
                                    3,
                                    int(round((me - float(g[-1]["start_sec"])) * 100)),
                                )
                                extended.append(li)
                                detail[li]["end_extended_to"] = round(me, 4)

        # --- Pass B: energy-dip fallback (ASR-silent class) ------------------
        if (
            not fired
            and not had_candidates
            and acapella_sig is not None
            and len(g) <= P4_MAX_WORDS
            and _is_repeat_like(li, token_sets)
        ):
            gap = line_start - prev_end
            if gap >= min_late_sec:
                rms_target = _rms_span(acapella_sig, sr, prev_end + P2_EDGE, prev_end + 0.55)
                rms_cur = _rms_span(acapella_sig, sr, line_start, line_start + 0.5)
                if rms_cur > 0.0 and rms_target > P2_DIP_RATIO * rms_cur:
                    target = prev_end + P2_EDGE
                    shift = line_start - target
                    # F2 (2026-12-22/23 void audit): the SAME band as Pass A.
                    # A dip target beyond max_shift_sec is a re-assignment,
                    # not an onset fix — the -23.3s class is exactly what
                    # dragged the real 3:42 chorus ad-lib toward the 3:18
                    # backing-echo void. Out-of-band dip targets are left
                    # alone (nothing moves; the caller's shift log stays
                    # honest because nothing shifted).
                    if min_late_sec <= shift <= max_shift_sec:
                        for x in g:
                            ns = round(float(x["start_sec"]) - shift, 4)
                            ne = round(float(x["end_sec"]) - shift, 4)
                            x["start_sec"] = ns
                            x["end_sec"] = ne
                            x["duration_cs"] = max(3, int(round((ne - ns) * 100)))
                        shifted.append(li)
                        detail[li] = {
                            "mode": "dip",
                            "old_start": round(line_start, 4),
                            "new_start": round(target, 4),
                            "delta": round(shift, 4),
                            "rms_target": round(rms_target, 5),
                            "rms_current": round(rms_cur, 5),
                        }
                        # Causal-slot readability floor: an unanchorable ad-lib
                        # snapped here gets a minimum span so it is not a flash.
                        # (The slot target may hold reverb off the previous line —
                        # this is a causal placement, NOT a verified-vocal claim.)
                        _ext = _enforce_min_dur(g, P2_AD_LIB_MIN_DUR, _next_line_start(order, groups, idx))
                        if _ext is not None:
                            detail[li]["min_dur_extended_to"] = _ext
                        # CRITICAL: mark fired so Pass C (ghost snap) cannot
                        # double-fire on this line with stale line_start/end
                        # coords (v6 re-run bug: double shift pushed the line
                        # before prev_end -> monotonicity violation).
                        fired = True

        # --- Pass C: causal ad-lib slot (ghost / unanchorable class) ----------
        # A short low-confidence line whose whole span sits in dead air and for
        # which ASR heard NOTHING is unanchorable: the backing echo is stripped
        # by stem separation and no ASR model recovers it (large-v3 hallucinates
        # English on the PaoPao 2:56 window; small/es hears only the previous
        # line's tail). Do NOT pin it to an energy bump — the bump may be reverb
        # decaying off the previous line, and snapping to it would assert a
        # vocal that isn't verifiably there. Place it in its CAUSAL SLOT (right
        # after the previous line, where a buried ad-lib would sit) with a
        # minimum readable duration. This is a causal placement, NOT a
        # verified-vocal claim.
        if (
            not fired
            and acapella_sig is not None
            and asr
            and len(g) <= P4_MAX_WORDS
            and _mean_conf(g) < P2_GHOST_MAX_CONF
        ):
            asr_silent = not any(c[0] <= line_end and c[1] >= line_start for c in asr)
            rms_span = _rms_span(acapella_sig, sr, line_start, line_end)
            if asr_silent and rms_span <= P2_DEAD_RMS:
                target = prev_end + P2_EDGE
                if target < line_start:  # causal slot is always earlier (monotonic input)
                    shift = line_start - target
                    for x in g:
                        ns = round(float(x["start_sec"]) - shift, 4)
                        ne = round(float(x["end_sec"]) - shift, 4)
                        x["start_sec"] = ns
                        x["end_sec"] = ne
                        x["duration_cs"] = max(3, int(round((ne - ns) * 100)))
                    shifted.append(li)
                    detail[li] = {
                        "mode": "causal",
                        "old_start": round(line_start, 4),
                        "new_start": round(target, 4),
                        "delta": round(shift, 4),
                    }
                    fired = True
                    _ext = _enforce_min_dur(g, P2_AD_LIB_MIN_DUR, _next_line_start(order, groups, idx))
                    if _ext is not None:
                        detail[li]["min_dur_extended_to"] = _ext

    return {"shifted": shifted, "extended": extended, "detail": detail}