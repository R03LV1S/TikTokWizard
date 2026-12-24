"""R19 P2: late-onset snapping — ASR-anchored + energy-dip fallback.

Confirmed bug class (PaoPao 2026-12-21, maintainer ear-test on renders v2-v4,
independent ASR + lead-stem energy forensics): lines whose first word is
placed LATER than the actual vocal onset. Two evidence-backed passes:

Pass A (ASR anchor): for each line (chronological), gather ASR word onsets
inside the causal window [prev_end - prev_guard, line_start + lookahead];
prefer onsets whose token lexically matches any token of the line (echo
garble like "darte darte darte" must not drag a "(Gracias, gracias)" line
onto the previous line's echo tail); fallback to the earliest candidate.
The whole line shifts EARLIER so its first word starts at max(onset,
prev_end + edge). Gates: shift must be in [min_late, max_shift] — beyond
that it is a re-assignment (P4's class), not an onset fix, and long jumps
across instrumental breaks are exactly where echo-hunts live. A single
short word (flash class, < 0.4s span) whose ASR slot is longer is also
extended to the slot end when the next line leaves room.

Pass B (energy-dip fallback): ASR-silent short REPEAT-LIKE lines (P4 gates)
placed in a local energy dip while the equal-length slot right after the
previous line's end is > 2x louder snap back to prev_end + edge. This is
the 5:28-class "(Gracias, gracias)" case: the Otsu mask cannot see it
(bleed reads ~100% active — proven in r19_p1_diagnosis), the raw lead RMS
can, and the maintainer's ear confirmed the dip signature.

Durations and word order are preserved; lines only ever move EARLIER;
cross-line monotonicity is preserved by construction (target clamped to
prev_end + edge, ends only move earlier).

Runs AFTER P1 compression (whole-line shifts preserve P1's packing) and
AFTER P4 snap-backs (P4-snapped lines are excluded — their onsets are
already echo-run-evidenced).
"""

from __future__ import annotations

import numpy as np

from src.align_v2.placement import snap_late_lines

SR = 16000


def w(text, st, en, li, paren=False):
    return {
        "word": text,
        "start_sec": st,
        "end_sec": en,
        "duration_cs": max(3, int(round((en - st) * 100))),
        "line_index": li,
        "confidence": 0.8,
        "is_parenthetical": paren,
    }


def two_lines():
    """Line 0: words 1.0-3.0; line 1: words 5.0-6.5 (gap 2.0s after prev end)."""
    return [
        w("contesto", 2.5, 3.0, 0),
        w("(Hello?)", 5.0, 5.4, 1, paren=True),
    ]


def test_asr_shift_moves_line_earlier_to_onset():
    words = two_lines()
    asr = [(3.2, 3.8, "o")]  # onset 0.2s before prev end? no: inside window
    # window = [3.0 - 0.35, 5.0 + 0.75]; onset 3.2, shift 5.0-3.25=1.75 (clamped 3.05 -> use unclamped)
    res = snap_late_lines(words, asr_words=asr, acapella_sig=None)
    assert 1 in res["shifted"]
    li1 = [x for x in words if x["line_index"] == 1]
    assert li1[0]["start_sec"] == 3.2
    assert abs((li1[0]["end_sec"] - li1[0]["start_sec"]) - 0.4) < 1e-6
    assert li1[0]["duration_cs"] == 40


def test_lexical_preference_picks_matching_onset_over_earlier():
    # line-68 class: echo garble "darte" earlier than the real "gracias" onset
    words = [
        w("gracias", 2.5, 3.0, 0),
        w("(Gracias,", 5.5, 7.2, 1, paren=True),
        w("gracias)", 7.2, 8.9, 1, paren=True),
    ]
    asr = [
        (3.6, 4.0, "darte,"),
        (4.4, 4.6, "darte,"),
        (4.7, 5.0, "Gracias,"),
    ]
    res = snap_late_lines(words, asr_words=asr, acapella_sig=None)
    assert 1 in res["shifted"]
    li1 = sorted((x for x in words if x["line_index"] == 1), key=lambda x: x["start_sec"])
    # must anchor to the lexical match "gracias" @4.7, not the echo @3.6
    assert li1[0]["start_sec"] == 4.7


def test_skip_when_shift_exceeds_max_shift():
    # line-60/92 class: long jump across a break = re-assignment, not onset fix
    words = [
        w("descanse,", 3.0, 3.4, 0),
        w("(Gracias,", 30.0, 31.5, 1, paren=True),
        w("gracias)", 31.5, 33.0, 1, paren=True),
    ]
    asr = [(3.6, 4.0, "gracias")]
    res = snap_late_lines(words, asr_words=asr, acapella_sig=None)
    assert res["shifted"] == []
    assert words[1]["start_sec"] == 30.0


def test_skip_when_shift_below_min_late():
    words = two_lines()
    asr = [(4.8, 5.0, "hola")]  # line starts 5.0; shift 0.2 < 0.35
    res = snap_late_lines(words, asr_words=asr, acapella_sig=None)
    assert res["shifted"] == []
    assert words[1]["start_sec"] == 5.0


def test_clamp_to_prev_end():
    words = two_lines()
    asr = [(2.7, 3.1, "hola")]  # onset inside prev line; clamp to prev_end + 0.05
    res = snap_late_lines(words, asr_words=asr, acapella_sig=None)
    if 1 in res["shifted"]:
        li1 = [x for x in words if x["line_index"] == 1]
        assert li1[0]["start_sec"] == 3.05
    else:
        # shift after clamp (5.0-3.05=1.95) is within band -> must have fired
        pytest_fail("clamped shift should fire")


def pytest_fail(msg):
    raise AssertionError(msg)


def test_first_line_never_shifts():
    words = two_lines()
    asr = [(0.2, 0.5, "contesto")]
    res = snap_late_lines(words, asr_words=asr, acapella_sig=None)
    assert 0 not in res["shifted"]
    assert words[0]["start_sec"] == 2.5


def test_flash_extend_short_word():
    # line-9 class: 0.34s word crushed against a 0.6s ASR slot, next line far
    words = [
        w("contesto", 2.5, 3.0, 0),
        w("(Hello?)", 5.0, 5.34, 1, paren=True),
        w("Ya", 6.5, 6.8, 2),
    ]
    asr = [(3.2, 3.6, "o"), (3.6, 3.8, "no?")]
    res = snap_late_lines(words, asr_words=asr, acapella_sig=None)
    assert 1 in res["shifted"]
    assert 1 in res["extended"]
    li1 = [x for x in words if x["line_index"] == 1]
    assert li1[0]["start_sec"] == 3.2
    assert li1[0]["end_sec"] == 3.8  # extended to ASR slot end


def _dip_sig(prev_end=10.0, line_start=11.3):
    """Loud 0.5s slot after prev_end, quiet slot at line_start."""
    sig = np.zeros(int(14 * SR), dtype=np.float32)

    def fill(t0, t1, amp):
        i0, i1 = int(t0 * SR), int(t1 * SR)
        sig[i0:i1] = amp

    fill(prev_end + 0.05, prev_end + 0.55, 1.0)
    fill(line_start, line_start + 0.5, 0.01)
    return sig


def _dip_line_pair():
    # repeat-like short ad-lib line: tokens "gracias" appear in 2 other lines
    return [
        w("gracias", 8.0, 8.5, 0),
        w("gracias", 9.0, 9.5, 1),
        w("A mi pai por enseñarme", 12.0, 13.0, 2),
        w("de sustancias", 13.0, 14.0, 2),
        w("(Gracias,", 11.3, 12.0, 3, paren=True),
        w("gracias)", 12.0, 12.7, 3, paren=True),
    ]


def test_dip_fallback_snaps_to_post_prev_slot():
    words = _dip_line_pair()
    # line 3 prev line is 2 (ends 14.0)? no: chronological prev = line 2 end 14.0...
    # restructure: make the dip line FOLLOW a loud previous line directly
    words = [
        w("gracias", 8.0, 8.5, 0),
        w("gracias", 9.0, 9.5, 1),
        w("A mi mai que en paz", 9.5, 10.0, 2),
        w("(Gracias,", 11.3, 12.0, 3, paren=True),
        w("gracias)", 12.0, 12.7, 3, paren=True),
    ]
    sig = _dip_sig(prev_end=10.0, line_start=11.3)
    res = snap_late_lines(words, asr_words=None, acapella_sig=sig, sr=SR)
    assert 3 in res["shifted"]
    li3 = sorted((x for x in words if x["line_index"] == 3), key=lambda x: x["start_sec"])
    assert li3[0]["start_sec"] == 10.05  # prev_end + edge


def test_dip_fallback_no_fire_when_not_quieter():
    words = [
        w("gracias", 8.0, 8.5, 0),
        w("gracias", 9.0, 9.5, 1),
        w("A mi mai que en paz", 9.5, 10.0, 2),
        w("(Gracias,", 11.3, 12.0, 3, paren=True),
        w("gracias)", 12.0, 12.7, 3, paren=True),
    ]
    sig = np.ones(int(14 * SR), dtype=np.float32) * 0.5  # equal energy everywhere
    res = snap_late_lines(words, asr_words=None, acapella_sig=sig, sr=SR)
    assert 3 not in res["shifted"]
    assert words[3]["start_sec"] == 11.3


def test_dip_fallback_respects_ratio_threshold():
    # ratio 1.0/0.7 = 1.43 < P2_DIP_RATIO (1.5) -> no fire (PaoPao 5:28
    # measured 1.77x and MUST fire; 1.43x is below the evidence bar)
    words = [
        w("gracias", 8.0, 8.5, 0),
        w("gracias", 9.0, 9.5, 1),
        w("A mi mai que en paz", 9.5, 10.0, 2),
        w("(Gracias,", 11.3, 12.0, 3, paren=True),
        w("gracias)", 12.0, 12.7, 3, paren=True),
    ]
    sig = np.zeros(int(14 * SR), dtype=np.float32)
    i0, i1 = int(10.05 * SR), int(10.55 * SR)
    sig[i0:i1] = 1.0
    i2, i3 = int(11.3 * SR), int(11.8 * SR)
    sig[i2:i3] = 0.7
    res = snap_late_lines(words, asr_words=None, acapella_sig=sig, sr=SR)
    assert 3 not in res["shifted"]


def test_dip_fallback_requires_repeat_like_short_line():
    words = [
        w("gracias", 8.0, 8.5, 0),
        w("gracias", 9.0, 9.5, 1),
        w("A mi mai que en paz descanse", 9.5, 10.0, 2),
        w("Y me la doy por donde estoy aqui", 11.3, 12.7, 3),
    ]
    sig = _dip_sig(prev_end=10.0, line_start=11.3)
    res = snap_late_lines(words, asr_words=None, acapella_sig=sig, sr=SR)
    assert 3 not in res["shifted"]  # not repeat-like AND > 4 words


def test_exclude_lines_respected():
    words = two_lines()
    asr = [(3.2, 3.8, "o")]
    res = snap_late_lines(words, asr_words=asr, acapella_sig=None, exclude_lines={1})
    assert res["shifted"] == []
    assert words[1]["start_sec"] == 5.0


def test_empty_inputs_noop_shape():
    res = snap_late_lines([], asr_words=None, acapella_sig=None)
    assert res == {"shifted": [], "extended": [], "detail": {}}


def test_end_evidence_extends_after_shift():
    # "Después dicen" class (v6 complaint): the uniform shift preserves
    # duration, dragging a correct END delta early. ASR last-token evidence
    # ('dicen' sung to 5.8) must extend the end back out.
    words = [
        w("algo", 2.5, 3.0, 0),
        w("Después", 4.0, 4.6, 1),
        w("dicen", 4.6, 5.2, 1),
        w("siguiente", 8.0, 8.5, 2),
    ]
    asr = [(3.4, 4.0, "después"), (4.0, 5.8, "dicen")]
    res = snap_late_lines(words, asr_words=asr, acapella_sig=None)
    assert 1 in res["shifted"]
    li1 = sorted((x for x in words if x["line_index"] == 1), key=lambda x: x["start_sec"])
    assert li1[0]["start_sec"] == 3.4   # onset snap
    assert li1[-1]["end_sec"] == 5.8    # end-evidence extension
    assert 1 in res["extended"]


def test_end_evidence_capped_by_next_line():
    words = [
        w("algo", 2.5, 3.0, 0),
        w("Después", 4.0, 4.6, 1),
        w("dicen", 4.6, 5.2, 1),
        w("siguiente", 5.4, 5.9, 2),
    ]
    asr = [(3.4, 4.0, "después"), (4.0, 5.8, "dicen")]
    snap_late_lines(words, asr_words=asr, acapella_sig=None)
    li1 = sorted((x for x in words if x["line_index"] == 1), key=lambda x: x["start_sec"])
    assert li1[-1]["end_sec"] == 5.35  # capped at next_start - edge


def test_ghost_dead_air_causal_slot_min_dur():
    # PaoPao 2:56 class: "(Gracias, gracias)" @4.2 in dead air (conf 0.2, ASR
    # silent) is UNANCHORABLE. It must go to its CAUSAL SLOT (prev_end + edge =
    # 3.05, right after the previous line) with the minimum readable duration
    # (1.2s) — NOT be pinned to an energy bump (which may be reverb off the
    # previous line). The loud region at 3.05-4.1 is irrelevant to placement.
    words = [
        w("gracias", 2.5, 3.0, 0),
        w("(Gracias,", 4.2, 4.4, 1, paren=True),
        w("gracias)", 4.4, 4.6, 1, paren=True),
        w("A mi pai", 6.0, 6.5, 2),
    ]
    for x in words:
        if x["line_index"] == 1:
            x["confidence"] = 0.2
    sig = np.zeros(int(8 * SR), dtype=np.float32)
    sig[int(3.05 * SR):int(4.1 * SR)] = 1.0
    asr = [(6.0, 6.4, "pai")]  # silent over the ghost span
    res = snap_late_lines(words, asr_words=asr, acapella_sig=sig, sr=SR)
    assert 1 in res["shifted"]
    assert res["detail"][1]["mode"] == "causal"
    li1 = sorted((x for x in words if x["line_index"] == 1), key=lambda x: x["start_sec"])
    assert li1[0]["start_sec"] == 3.05   # causal slot = prev_end + edge
    assert li1[-1]["end_sec"] == 4.25    # minimum readable duration (1.2s)


def test_ghost_not_pinned_to_bump_after_causal_slot():
    # Reverb-guard regression: a loud bump FAR from the causal slot must NOT
    # pull an unanchorable ad-lib off its causal position. prev_end=3.0 ->
    # causal slot 3.05; a loud bump sits at 5.0 (just before line_start 5.3).
    # Old bump-snapping would chase it; causal-slot placement stays at 3.05.
    words = [
        w("gracias", 2.5, 3.0, 0),
        w("(Gracias,", 5.3, 5.5, 1, paren=True),
        w("gracias)", 5.5, 5.7, 1, paren=True),
        w("A mi pai", 7.0, 7.5, 2),
    ]
    for x in words:
        if x["line_index"] == 1:
            x["confidence"] = 0.2
    sig = np.zeros(int(9 * SR), dtype=np.float32)
    sig[int(5.0 * SR):int(5.3 * SR)] = 1.0  # loud bump NEAR line_start, not causal slot
    asr = [(7.0, 7.4, "pai")]
    res = snap_late_lines(words, asr_words=asr, acapella_sig=sig, sr=SR)
    assert 1 in res["shifted"]
    li1 = sorted((x for x in words if x["line_index"] == 1), key=lambda x: x["start_sec"])
    assert li1[0]["start_sec"] == 3.05  # causal slot, NOT the 5.0 bump


def test_ghost_requires_low_confidence():
    words = [
        w("gracias", 2.5, 3.0, 0),
        w("(Gracias,", 4.2, 4.4, 1, paren=True),
        w("gracias)", 4.4, 4.6, 1, paren=True),
        w("A mi pai", 6.0, 6.5, 2),
    ]
    sig = np.zeros(int(8 * SR), dtype=np.float32)
    sig[int(3.05 * SR):int(4.1 * SR)] = 1.0
    asr = [(6.0, 6.4, "pai")]
    res = snap_late_lines(words, asr_words=asr, acapella_sig=sig, sr=SR)
    assert 1 not in res["shifted"]  # default conf 0.8 >= 0.5


def test_ghost_requires_asr_silence():
    words = [
        w("gracias", 2.5, 3.0, 0),
        w("(Gracias,", 4.2, 4.4, 1, paren=True),
        w("gracias)", 4.4, 4.6, 1, paren=True),
        w("A mi pai", 6.0, 6.5, 2),
    ]
    sig = np.zeros(int(8 * SR), dtype=np.float32)
    sig[int(3.05 * SR):int(4.1 * SR)] = 1.0
    asr = [(4.3, 4.5, "gracias")]  # overlaps the span -> not silent
    res = snap_late_lines(words, asr_words=asr, acapella_sig=sig, sr=SR)
    assert 1 not in res["shifted"]


def test_lexical_match_before_prev_end_is_ignored():
    # v4 bug class: the ad-lib line's "no?" token lexically matches the next
    # line's "no" token; a match starting before prev_end is the previous
    # line's material and must not drag the next line early.
    words = [
        w("algo", 4.5, 5.0, 0),
        w("Ya", 5.6, 5.8, 1),
        w("no", 5.8, 6.0, 1),
    ]
    asr = [(4.8, 5.0, "no"), (5.4, 5.6, "Ya")]
    res = snap_late_lines(words, asr_words=asr, acapella_sig=None)
    assert res["shifted"] == []
    assert words[1]["start_sec"] == 5.6


def test_monotonicity_preserved_after_shift():
    words = [
        w("contesto", 2.5, 3.0, 0),
        w("(Hello?)", 5.0, 5.4, 1, paren=True),
        w("Ya", 6.5, 6.8, 2),
        w("no", 6.8, 7.0, 2),
    ]
    asr = [(3.2, 3.6, "o")]
    snap_late_lines(words, asr_words=asr, acapella_sig=None)
    for a, b in zip(words, words[1:], strict=False):
        assert a["end_sec"] <= b["start_sec"] + 1e-9
