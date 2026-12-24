"""R19 P4 (v1): repeat-line snap-back — causally misplaced ad-libs.

Confirmed bug (PaoPao 2026-12-21, maintainer ear-test + ASR forensics):
line 32 "(Gracias) Gracias" was DP-matched to the ECHO occurrence at
109.4s while the real ad-lib at 85.2-89.0s — flush against line 31's end,
inside vocal island 1 — got no text. Symptom: "no text at 1:26, text at 1:49".

Fix: short repeated ad-lib lines that jump > max_jump_sec past the previous
line's end snap back to the FIRST free vocal run adjacent to that end
(earliest-occurrence principle). Safety gates, in order:
  1. first line (no previous end) never snaps — no causal anchor;
  2. jump > max_jump_sec required (healthy placements untouched);
  3. line must be short (<= max_words) — ad-lib class only;
  4. line must be REPEAT-LIKE: every normalized token appears in >= 2 OTHER
     lyric lines — the ambiguity signature that makes DP echo-matching
     possible (blocks line 33 "Nunca he sido de tener" and intro-hum cases);
  5. candidate run must start within adjacent_sec of the previous end;
  6. run length must fit the line: [min_fit_ratio, max_fit_ratio] x duration.

Durations and word order are preserved; lines only ever move EARLIER;
cross-line monotonicity is preserved by construction.

Runs BEFORE P1 compression in the pipeline (the fit check needs the line's
full pre-compression span), and P1 excludes snapped lines (their internal
gaps are real vocal sustain inside the run, not dead air).
"""

from __future__ import annotations

import functools

import numpy as np

from src.align_v2.placement import snap_repeat_lines

SPF = 0.1  # test frame rate (engine uses 0.02)
SR = 16000  # lead-stem test rate (engine stems are 16 kHz)


def w(text, st, en, li):
    return {
        "word": text,
        "start_sec": st,
        "end_sec": en,
        "duration_cs": max(3, int(round((en - st) * 100))),
        "line_index": li,
        "confidence": 0.5,
    }


def mask_from(spans, total=130.0):
    n = int(total / SPF) + 2
    m = [False] * n
    for a, b in spans:
        for i in range(int(a / SPF), min(int(b / SPF), n)):
            m[i] = True
    return m


def base_words():
    """Line-32-shaped fixture (0-based line_index like the engine).

    li 16 = manifest 17 "(Gracias, gracias)"  [repeat token source #1]
    li 21 = manifest 22 "(Gracias)"           [repeat token source #2]
    li 30 = manifest 31 cue line, ends 85.1
    li 31 = manifest 32 "(Gracias) Gracias" @ echo occurrence 109.4-112.76
    li 32 = manifest 33 "Nunca he sido de tener" @ 117.9 (must NOT snap)
    """
    return [
        w("(Gracias,", 60.0, 60.4, 16),
        w("gracias)", 60.6, 61.0, 16),
        w("(Gracias)", 65.0, 65.4, 21),
        w("A", 81.8, 82.0, 30),
        w("mi", 82.05, 82.23, 30),
        w("pai", 82.3, 82.52, 30),
        w("por", 82.55, 82.82, 30),
        w("enseñarme", 82.84, 83.92, 30),
        w("de", 83.93, 84.02, 30),
        w("distancia", 84.6, 85.1, 30),
        w("(Gracias)", 109.4, 109.82, 31),
        w("Gracias", 112.58, 112.76, 31),
        w("Nunca", 117.9, 118.2, 32),
        w("he", 118.27, 118.4, 32),
        w("sido", 118.45, 118.7, 32),
        w("de", 118.75, 118.9, 32),
        w("tener", 118.95, 119.5, 32),
    ]


BASE_MASK_SPANS = [(60.0, 61.2), (65.0, 65.6), (81.8, 85.1), (85.2, 89.0), (109.4, 112.8), (117.9, 119.5)]


def line(words, li):
    return sorted((x for x in words if x["line_index"] == li), key=lambda x: x["start_sec"])


# F1 (2026-12-22/23 void audit): snap targets require sung-level LEAD energy.
# These tests exercise the snap MECHANICS, so the lead fixture is loud
# everywhere (every candidate run passes the energy gate); the gate itself is
# covered by tests/test_r19_void_gates.py.
_LEAD_ALL_LOUD = np.full(int(130.0 * SR), 0.5, dtype=np.float32)
_LEAD_MED = 0.01  # explicit floor basis: 1.6 x 0.01 = 0.016 << 0.5 amplitude

snap_with_lead = functools.partial(
    snap_repeat_lines, lead_sig=_LEAD_ALL_LOUD, lead_sr=SR, lead_median_rms=_LEAD_MED
)


# ---------------------------------------------------------------------------
# core snap
# ---------------------------------------------------------------------------

def test_line32_shape_snaps_back_to_first_occurrence():
    words = base_words()
    result = snap_with_lead(words, mask_from(BASE_MASK_SPANS), spf=SPF)
    assert result["snapped"] == [31]
    lw = line(words, 31)
    # snapped to the run start (85.2), durations preserved
    assert abs(lw[0]["start_sec"] - 85.2) < 0.011
    assert abs(lw[1]["start_sec"] - 88.38) < 0.011  # 112.58 - 24.2
    assert abs((lw[0]["end_sec"] - lw[0]["start_sec"]) - 0.42) < 0.011
    assert abs((lw[1]["end_sec"] - lw[1]["start_sec"]) - 0.18) < 0.011
    # moved EARLIER only
    assert lw[0]["start_sec"] < 109.4
    # cross-line monotonicity: prev end 85.1 <= new start; new end <= next start
    assert lw[0]["start_sec"] >= 85.1 - 1e-9
    assert lw[1]["end_sec"] <= 117.9 + 1e-9
    assert lw[0]["end_sec"] <= lw[1]["start_sec"] + 1e-9


def test_healthy_line_untouched():
    words = base_words()
    # move line 31 next to the cue line (small jump) — must not snap
    for x in line(words, 31):
        x["start_sec"] -= 24.0
        x["end_sec"] -= 24.0
    before = [(x["start_sec"], x["end_sec"]) for x in words]
    result = snap_with_lead(words, mask_from(BASE_MASK_SPANS), spf=SPF)
    assert result["snapped"] == []
    assert before == [(x["start_sec"], x["end_sec"]) for x in words]


def test_non_repeat_line_never_snaps():
    # line 33 protection: unique tokens + jump + adjacent fitting run -> no snap
    words = base_words()
    lw = line(words, 31)
    lw[0]["word"] = "Vamonos"
    lw[1]["word"] = "ya"
    result = snap_with_lead(words, mask_from(BASE_MASK_SPANS), spf=SPF)
    assert result["snapped"] == []
    assert lw[0]["start_sec"] == 109.4


def test_first_line_never_snaps():
    # intro hum at 1.5-3.8s, first lyric line at 18.12 — no causal anchor (pe=0)
    words = [
        w("Llevo", 18.12, 18.5, 0),
        w("días", 18.6, 19.0, 0),
        w("que", 19.1, 19.3, 0),
        w("no", 19.4, 19.6, 0),
        w("salgo", 19.7, 20.1, 0),
        w("de", 20.2, 20.4, 0),
        w("la", 20.5, 20.7, 0),
        w("casa", 20.8, 21.1, 0),
        w("(Gracias)", 60.0, 60.4, 16),
        w("(Gracias)", 65.0, 65.4, 21),
    ]
    mask = mask_from([(1.5, 3.8), (18.1, 21.2), (60.0, 60.6), (65.0, 65.6)])
    result = snap_with_lead(words, mask, spf=SPF)
    assert result["snapped"] == []
    assert words[0]["start_sec"] == 18.12


def test_long_line_never_snaps():
    # repeat-like but 5 words > max_words(4) — the ad-lib class only
    words = [x for x in base_words() if x["line_index"] != 31]
    words += [
        w("(Gracias)", 109.4, 109.7, 31),
        w("(Gracias)", 110.2, 110.5, 31),
        w("(Gracias)", 111.0, 111.3, 31),
        w("(Gracias)", 111.8, 112.1, 31),
        w("(Gracias)", 112.5, 112.76, 31),
    ]
    result = snap_with_lead(words, mask_from(BASE_MASK_SPANS), spf=SPF)
    assert result["snapped"] == []


def test_run_not_adjacent_no_snap():
    # free vocal run exists but starts 8s after the cue line end (> adjacent 2.0)
    words = base_words()
    spans = [(s, e) for (s, e) in BASE_MASK_SPANS if s != 85.2]
    spans += [(93.0, 96.8)]
    result = snap_with_lead(words, mask_from(spans), spf=SPF)
    assert result["snapped"] == []


def test_run_too_short_no_snap():
    words = base_words()
    spans = [(s, e) for (s, e) in BASE_MASK_SPANS if s != 85.2]
    spans += [(85.2, 85.7)]  # 0.5s < min_fit 0.5 x 3.36s
    result = snap_with_lead(words, mask_from(spans), spf=SPF)
    assert result["snapped"] == []


def test_run_too_long_no_snap():
    words = base_words()
    spans = [(s, e) for (s, e) in BASE_MASK_SPANS if s != 85.2]
    spans += [(85.2, 105.0)]  # 19.8s > max_fit 2.5 x 3.36 + 1
    result = snap_with_lead(words, mask_from(spans), spf=SPF)
    assert result["snapped"] == []


def test_single_word_adlib_snaps():
    words = [x for x in base_words() if x["line_index"] != 31]
    words += [w("(Gracias)", 109.4, 109.9, 31)]
    spans = [(s, e) for (s, e) in BASE_MASK_SPANS if s != 85.2]
    spans += [(85.2, 85.9)]  # 0.7s fits [0.25, 2.25] for a 0.5s line
    result = snap_with_lead(words, mask_from(spans), spf=SPF)
    assert result["snapped"] == [31]
    assert abs(line(words, 31)[0]["start_sec"] - 85.2) < 0.011


def test_chain_two_snaps_prev_end_updates():
    # after line 31 snaps (ends 88.56), line 32 (also repeat ad-lib) uses the
    # NEW prev end; consecutive runs snap in order without overlap
    words = base_words()
    # replace li 32 with a repeat ad-lib at 117.9-121.3
    words = [x for x in words if x["line_index"] != 32]
    words += [
        w("(Gracias)", 117.9, 118.3, 32),
        w("Gracias", 121.0, 121.3, 32),
    ]
    spans = [(s, e) for (s, e) in BASE_MASK_SPANS if s != 117.9]
    spans += [(81.8, 93.0)]  # continuous vocal: run A 85.2-89.0, then run B
    result = snap_with_lead(words, mask_from(spans), spf=SPF)
    assert 31 in result["snapped"]
    assert 32 in result["snapped"]
    l31, l32 = line(words, 31), line(words, 32)
    assert l32[0]["start_sec"] >= l31[-1]["end_sec"] - 1e-6  # no overlap
    assert l32[0]["start_sec"] < 117.9  # moved earlier


def test_duration_cs_updated():
    words = base_words()
    snap_with_lead(words, mask_from(BASE_MASK_SPANS), spf=SPF)
    for x in words:
        expect = max(3, int(round((x["end_sec"] - x["start_sec"]) * 100)))
        assert x["duration_cs"] == expect


def test_empty_and_short_mask_safe():
    assert snap_repeat_lines([], mask_from([]), spf=SPF) == {"snapped": [], "detail": {}}
    words = base_words()
    result = snap_with_lead(words, [], spf=SPF)  # mask shorter than needed
    assert result["snapped"] == []
    result = snap_with_lead(words, None, spf=SPF)
    assert result["snapped"] == []


def test_detail_reports_movement():
    words = base_words()
    result = snap_with_lead(words, mask_from(BASE_MASK_SPANS), spf=SPF)
    d = result["detail"][31]
    assert abs(d["old_start"] - 109.4) < 1e-6
    assert abs(d["new_start"] - 85.2) < 0.011
    assert d["delta"] < 0
    assert d["run"][0] <= 85.21