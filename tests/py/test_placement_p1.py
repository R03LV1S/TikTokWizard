"""R19 P1 (rev 2): stretched-line compression — dead-air removal.

REDESIGN NOTE (ledger-justified): the original P1 tested coverage/mask-based
void redistribution. The 2026-12-21 diagnosis (r19_p1_diagnosis.py) proved
the mask signal too coarse — BS-Roformer bleed reads ~100% "vocal" coverage
over the stretched line 89 — so detection moved to the actual pathology:
DEAD AIR BETWEEN CONSECUTIVE WORDS of one lyric line (line 89: 15.2s gap
mid-ad-lib). Tests rewritten accordingly; the qa.py lock is untouched.

The fix pulls outlying words back to their anchor (durations + order
preserved, never pushed later). Healthy lines are untouched.
"""

from __future__ import annotations

from src.align_v2.placement import fix_stretched_lines


def word(text, st, en, li=0):
    return {
        "word": text,
        "start_sec": st,
        "end_sec": en,
        "duration_cs": max(3, int(round((en - st) * 100))),
        "line_index": li,
        "confidence": 0.5,
    }


def line89_shape():
    """The actual complained-about artifact: 3 words, 15.2s dead air mid-line."""
    return [
        word("(Gracias,", 370.76, 371.74),
        word("gracias,", 386.92, 387.86),
        word("gracia...)", 388.76, 389.26),
    ]


# ---------------------------------------------------------------------------
# core compression
# ---------------------------------------------------------------------------

def test_line89_shape_gets_compressed():
    words = line89_shape()
    result = fix_stretched_lines(words)
    assert 0 in result["compressed"]
    # anchor untouched
    assert words[0]["start_sec"] == 370.76
    # outliers pulled back next to the anchor, durations preserved
    assert words[1]["start_sec"] < 373.0  # was 386.92
    assert words[2]["start_sec"] < 374.0  # was 388.76
    d1 = words[1]["end_sec"] - words[1]["start_sec"]
    d2 = words[2]["end_sec"] - words[2]["start_sec"]
    assert abs(d1 - 0.94) < 0.01  # 387.86 - 386.92
    assert abs(d2 - 0.50) < 0.01  # 389.26 - 388.76
    # total span collapsed from 18.5s to ~2.6s
    span = words[-1]["end_sec"] - words[0]["start_sec"]
    assert span < 3.5


def test_healthy_line_untouched():
    words = [word("a", 10.0, 10.4), word("b", 10.6, 11.0), word("c", 11.2, 11.6)]
    before = [(w["start_sec"], w["end_sec"]) for w in words]
    result = fix_stretched_lines(words)
    assert result["compressed"] == []
    after = [(w["start_sec"], w["end_sec"]) for w in words]
    assert before == after


def test_words_never_pushed_later():
    words = line89_shape()
    orig = [w["start_sec"] for w in words]
    fix_stretched_lines(words)
    for w, o in zip(words, orig, strict=True):
        assert w["start_sec"] <= o + 1e-9


def test_cascade_multiple_consecutive_outliers():
    words = [
        word("anchor", 10.0, 10.5),
        word("late1", 25.0, 25.5),
        word("late2", 40.0, 40.5),
        word("late3", 55.0, 55.5),
    ]
    result = fix_stretched_lines(words)
    assert 0 in result["compressed"]
    # each pulled back sequentially after its predecessor
    assert words[1]["start_sec"] < 11.0
    assert words[2]["start_sec"] < 12.0
    assert words[3]["start_sec"] < 13.0
    # order + durations preserved
    starts = [w["start_sec"] for w in words]
    assert starts == sorted(starts)
    for w in words[1:]:
        assert abs((w["end_sec"] - w["start_sec"]) - 0.5) < 0.01


def test_mixed_line_only_outliers_moved():
    # healthy gap (1.0s) kept; pathological gap (10s) pulled
    words = [word("a", 10.0, 10.4), word("b", 11.4, 11.8), word("c", 25.0, 25.4)]
    fix_stretched_lines(words)
    assert words[1]["start_sec"] == 11.4  # healthy gap untouched
    assert words[2]["start_sec"] < 12.5   # outlier pulled back


def test_monotonicity_preserved():
    words = line89_shape()
    fix_stretched_lines(words)
    prev_end = -1.0
    for w in sorted(words, key=lambda x: x["start_sec"]):
        assert w["start_sec"] >= prev_end - 1e-6
        assert w["start_sec"] < w["end_sec"]
        prev_end = w["end_sec"]


def test_duration_cs_updated():
    words = line89_shape()
    fix_stretched_lines(words)
    for w in words:
        expect = max(3, int(round((w["end_sec"] - w["start_sec"]) * 100)))
        assert w["duration_cs"] == expect


def test_cross_line_monotonicity_not_broken():
    # line 0 stretched; line 1 healthy after it. Compression pulls line 0
    # words EARLIER — must not collide with line 1.
    words = [
        word("a", 10.0, 10.4, 0),
        word("b", 25.0, 25.4, 0),
        word("c", 30.0, 30.4, 1),
    ]
    fix_stretched_lines(words)
    l0 = [w for w in words if w["line_index"] == 0]
    l1 = [w for w in words if w["line_index"] == 1]
    assert max(w["end_sec"] for w in l0) <= min(w["start_sec"] for w in l1) + 1e-6


def test_custom_max_gap():
    words = [word("a", 10.0, 10.4), word("b", 11.4, 11.8)]  # 1.0s gap
    r1 = fix_stretched_lines(words, max_gap_sec=2.0)
    assert r1["compressed"] == []  # healthy at 2.0
    words2 = [word("a", 10.0, 10.4), word("b", 11.4, 11.8)]
    r2 = fix_stretched_lines(words2, max_gap_sec=0.5)
    assert 0 in r2["compressed"]  # 1.0s gap is dead air at 0.5 threshold
    assert words2[1]["start_sec"] < 11.0


def test_single_word_line_untouched():
    words = [word("solo", 10.0, 11.0)]
    result = fix_stretched_lines(words)
    assert result["compressed"] == []
    assert words[0]["start_sec"] == 10.0


def test_multiple_lines_independent():
    words = [
        word("a", 10.0, 10.4, 0),
        word("b", 10.6, 11.0, 0),       # line 0 healthy
        word("x", 20.0, 20.4, 1),
        word("y", 35.0, 35.4, 1),       # line 1 stretched
    ]
    result = fix_stretched_lines(words)
    assert result["compressed"] == [1]
    l0 = [w for w in words if w["line_index"] == 0]
    assert [w["start_sec"] for w in l0] == [10.0, 10.6]  # untouched


def test_empty_safe():
    assert fix_stretched_lines([]) == {"compressed": [], "detail": {}}


def test_exclude_lines_skips_p4_snapped_lines():
    # P4-snapped lines have vocal-sustain internal gaps (not dead air):
    # the pipeline passes them via exclude_lines and P1 must not touch them.
    words = [
        word("anchor", 10.0, 10.5),
        word("sustain", 14.0, 14.5),  # 3.5s gap = real vocal sustain
    ]
    before = [(w["start_sec"], w["end_sec"]) for w in words]
    result = fix_stretched_lines(words, exclude_lines={0})
    assert result["compressed"] == []
    assert before == [(w["start_sec"], w["end_sec"]) for w in words]


def test_exclude_lines_others_still_compress():
    words = [
        word("a", 10.0, 10.4, 0),
        word("b", 10.6, 11.0, 0),
        word("x", 20.0, 20.4, 1),
        word("y", 35.0, 35.4, 1),  # line 1 stretched
    ]
    result = fix_stretched_lines(words, exclude_lines={0})
    assert result["compressed"] == [1]  # line 0 healthy anyway; line 1 fires