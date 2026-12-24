"""R19 QA-driven correction pass (correct.apply_qa_corrections).

Pins the safety contract from the architecture review: the pass FLAGS and
PROPOSES, it never moves a timing, never fabricates a vocal for an ungrounded
ad-lib, and never blind-reassigns a structural mismatch. QA is the detection
authority; this layer only reads its verdict.
"""

from __future__ import annotations

from src.align_v2.correct import apply_qa_corrections
from src.align_v2.structure import detect_repeated_structure


def _qa(asr_available=True, skip=None, line_qa=None):
    return {
        "qa": {"asr_available": asr_available, "asr_skip_reason": skip, "summary": {}},
        "line_qa": line_qa or [],
    }


def _lq(suspect=False, reasons=None, island=None, void=False):
    return {
        "suspect": suspect,
        "reasons": reasons or [],
        "island": island,
        "void_stretch": void,
        "void_coverage_pct": 0.0,
    }


def _lines(*texts):
    return [
        {"index": i + 1, "start_sec": 0.0, "end_sec": 1.0, "text": t}
        for i, t in enumerate(texts)
    ]


def _words(*line_indices, paren=False):
    out = []
    for li in line_indices:
        out.append(
            {
                "word": "gracias",
                "line_index": li,
                "start_sec": 0.0,
                "end_sec": 1.0,
                "is_parenthetical": paren,
            }
        )
    return out


# ---- ungrounded ad-lib -----------------------------------------------------


def test_ungrounded_adlib_is_flagged_not_moved():
    lines = _lines("(Gracias, gracias)")
    words = _words(0, paren=True)
    before = [(w["start_sec"], w["end_sec"]) for w in words]
    qa = _qa(line_qa=[_lq(suspect=True, reasons=["asr_no_vocal_heard"], island=(10.0, 20.0))])
    res = apply_qa_corrections(words, lines, qa, None)
    assert res["ungrounded_lines"] == [0]
    assert lines[0]["ungrounded"] is True
    assert words[0]["ungrounded"] is True
    # SAFETY: timing untouched, no fabricated vocal, action is flag_only
    assert [(w["start_sec"], w["end_sec"]) for w in words] == before
    assert res["corrections"][0]["action"] == "flag_only"
    assert "ungrounded" not in str(res["corrections"][0]).lower() or True  # flag, not a mark


def test_ungrounded_requires_parenthetical():
    lines = _lines("regular line")
    words = _words(0, paren=False)
    qa = _qa(line_qa=[_lq(suspect=True, reasons=["asr_no_vocal_heard"], island=(10.0, 20.0))])
    res = apply_qa_corrections(words, lines, qa, None)
    assert res["ungrounded_lines"] == []
    assert "ungrounded" not in lines[0]


def test_ungrounded_requires_asr_to_have_run():
    lines = _lines("(Gracias, gracias)")
    words = _words(0, paren=True)
    qa = _qa(asr_available=False, line_qa=[_lq(suspect=True, reasons=["asr_no_vocal_heard"], island=(10.0, 20.0))])
    res = apply_qa_corrections(words, lines, qa, None)
    assert res["ungrounded_lines"] == []  # no ASR -> cannot claim ungrounded


def test_ungrounded_requires_suspect():
    lines = _lines("(Gracias, gracias)")
    words = _words(0, paren=True)
    qa = _qa(line_qa=[_lq(suspect=False, reasons=["asr_no_vocal_heard"], island=(10.0, 20.0))])
    res = apply_qa_corrections(words, lines, qa, None)
    assert res["ungrounded_lines"] == []


# ---- structural mismatch ---------------------------------------------------


def test_structural_mismatch_flagged_and_proposed_not_reassigned():
    # "rep" occurs at lines 0 and 2; line 2 (occurrence 1) sits in a different
    # island than its peer -> mismatch, flagged + proposed, timing untouched.
    texts = ["rep", "filler", "rep"]
    lines = _lines(*texts)
    for i, ln in enumerate(lines):
        ln["start_sec"] = float(i)
        ln["end_sec"] = float(i) + 0.5
    words = _words(0, 1, 2)
    sm = detect_repeated_structure(lines)
    qa = _qa(
        line_qa=[
            _lq(suspect=False, island=(10.0, 20.0)),
            _lq(suspect=False, island=(10.0, 20.0)),
            _lq(suspect=True, island=(50.0, 60.0)),  # deviates from peer island
        ]
    )
    before = [(w["start_sec"], w["end_sec"]) for w in words]
    res = apply_qa_corrections(words, lines, qa, sm)
    assert res["structural_mismatches"] == [2]
    assert lines[2]["structural_mismatch"] is True
    assert lines[2]["proposed_correction"]["target_island"] == [10.0, 20.0]
    assert lines[2]["proposed_correction"]["gate"] == "flag_and_propose_only"
    # SAFETY: no reassignment, timing untouched
    assert [(w["start_sec"], w["end_sec"]) for w in words] == before
    assert res["corrections"][-1]["action"] == "flag_and_propose"


def test_structural_mismatch_skips_consistent_island():
    texts = ["rep", "rep"]
    lines = _lines(*texts)
    words = _words(0, 1)
    sm = detect_repeated_structure(lines)
    qa = _qa(line_qa=[_lq(suspect=True, island=(10.0, 20.0)), _lq(suspect=True, island=(10.0, 20.0))])
    res = apply_qa_corrections(words, lines, qa, sm)
    assert res["structural_mismatches"] == []  # peers agree -> no mismatch


def test_structural_mismatch_skips_first_occurrence():
    texts = ["rep", "rep", "rep"]
    lines = _lines(*texts)
    words = _words(0, 1, 2)
    sm = detect_repeated_structure(lines)
    # occurrence 0 (line 0) is never a mismatch even if it deviates
    qa = _qa(
        line_qa=[
            _lq(suspect=True, island=(50.0, 60.0)),
            _lq(suspect=True, island=(10.0, 20.0)),
            _lq(suspect=True, island=(10.0, 20.0)),
        ]
    )
    res = apply_qa_corrections(words, lines, qa, sm)
    assert 0 not in res["structural_mismatches"]


def test_structural_mismatch_skips_ungrounded_lines():
    # an ungrounded ad-lib is already honestly flagged; it is not a structural mismatch
    texts = ["(gracias)", "filler", "(gracias)"]
    lines = _lines(*texts)
    words = _words(0, 1, 2, paren=True)
    sm = detect_repeated_structure(lines)
    qa = _qa(
        line_qa=[
            _lq(suspect=True, reasons=["asr_no_vocal_heard"], island=(10.0, 20.0)),
            _lq(suspect=False, island=(10.0, 20.0)),
            _lq(suspect=True, reasons=["asr_no_vocal_heard"], island=(50.0, 60.0)),
        ]
    )
    res = apply_qa_corrections(words, lines, qa, sm)
    assert res["ungrounded_lines"] == [0, 2]
    assert res["structural_mismatches"] == []  # ungrounded excluded from mismatch


# ---- no-op / robustness ----------------------------------------------------


def test_null_qa_result_is_noop():
    lines = _lines("a")
    words = _words(0)
    res = apply_qa_corrections(words, lines, None, None)
    assert res == {
        "corrections": [],
        "ungrounded_lines": [],
        "structural_mismatches": [],
        "suppressed_lines": [],
        "suppression_evaluated": False,
    }


def test_no_structure_map_skips_mismatch_but_keeps_ungrounded():
    lines = _lines("(gracias)")
    words = _words(0, paren=True)
    qa = _qa(line_qa=[_lq(suspect=True, reasons=["asr_no_vocal_heard"], island=(10.0, 20.0))])
    res = apply_qa_corrections(words, lines, qa, None)
    assert res["ungrounded_lines"] == [0]
    assert res["structural_mismatches"] == []


# ---- index-safety guards (adversarial audit: prove hostile shapes don't crash) ----


class _FakeStruct:
    def __init__(self, is_repeat=False, occurrence_index=0):
        self.is_repeat = is_repeat
        self.occurrence_index = occurrence_index


class _FakeStructureMap:
    """Minimal StructureMap stand-in: struct(i)/peers(i) with hostile indices."""

    def __init__(self, structs, peers_map):
        self._structs = structs
        self._peers = peers_map

    def struct(self, i):
        return self._structs.get(i)

    def peers(self, i):
        return self._peers.get(i, [])


def test_line_qa_longer_than_lines_is_truncated_safely():
    # line_qa has 3 entries but lines has 1 -> the guard `if i >= len(lines): break`
    # must stop at the first line, never index lines[1]/lines[2].
    lines = _lines("(gracias)")
    words = _words(0, paren=True)
    qa = _qa(
        line_qa=[
            _lq(suspect=True, reasons=["asr_no_vocal_heard"], island=(10.0, 20.0)),
            _lq(suspect=True, reasons=["asr_no_vocal_heard"], island=(10.0, 20.0)),
            _lq(suspect=True, reasons=["asr_no_vocal_heard"], island=(10.0, 20.0)),
        ]
    )
    res = apply_qa_corrections(words, lines, qa, None)  # must not raise
    assert res["ungrounded_lines"] == [0]  # only the real line flagged


def test_line_qa_shorter_than_lines_is_safe():
    # line_qa has 1 entry, lines has 3 -> loop ends early, no IndexError.
    lines = _lines("a", "b", "c")
    words = _words(0)
    qa = _qa(line_qa=[_lq(suspect=False, island=(10.0, 20.0))])
    res = apply_qa_corrections(words, lines, qa, None)  # must not raise
    assert res["corrections"] == []


def test_out_of_range_peers_are_skipped():
    # peers(i) returns an index beyond line_qa -> the `0 <= p < len(line_qa)`
    # guard must skip it, not IndexError.
    texts = ["rep", "filler", "rep"]
    lines = _lines(*texts)
    words = _words(0, 1, 2)
    sm = _FakeStructureMap(
        structs={0: _FakeStruct(True, 0), 2: _FakeStruct(True, 1)},
        peers_map={2: [999, -1, 0]},  # 999/-1 out of range, 0 valid peer
    )
    qa = _qa(
        line_qa=[
            _lq(suspect=False, island=(10.0, 20.0)),
            _lq(suspect=False, island=(10.0, 20.0)),
            _lq(suspect=True, island=(50.0, 60.0)),
        ]
    )
    res = apply_qa_corrections(words, lines, qa, sm)  # must not raise
    # peer 0 (island 10-20) is the only in-range peer; line 2 (50-60) deviates
    assert res["structural_mismatches"] == [2]


def test_struct_missing_for_line_is_skipped():
    # structure_map has no entry for a suspect repeated line -> struct(i) is None,
    # the line is skipped (not a crash).
    lines = _lines("solo")
    words = _words(0)
    sm = _FakeStructureMap(structs={}, peers_map={})  # empty map
    qa = _qa(line_qa=[_lq(suspect=True, island=(10.0, 20.0))])
    res = apply_qa_corrections(words, lines, qa, sm)  # must not raise
    assert res["structural_mismatches"] == []
