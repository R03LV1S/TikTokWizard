"""R19 structural layer — repeated-lyric detection (StructureMap).

The QA correction pass consumes this to flag a repeated line whose placement
contradicts its structural peers. Tests pin: occurrence indexing, peer lookup,
normalization parity with qa.normalize_text, and the conservative exact-recurrence
rule (no multi-line block grouping in v1).
"""

from __future__ import annotations

from src.align_v2 import qa, structure
from src.align_v2.structure import detect_repeated_structure


def _lines(*texts):
    # engine lines_out shape: 1-based "index" + text
    return [{"index": i + 1, "start_sec": 0.0, "end_sec": 1.0, "text": t} for i, t in enumerate(texts)]


def test_single_line_is_not_repeat():
    sm = detect_repeated_structure(_lines("hello world"))
    st = sm.struct(0)
    assert st is not None
    assert st.is_repeat is False
    assert st.total_occurrences == 1
    assert st.occurrence_index == 0
    assert sm.repeat_keys() == []


def test_repeated_line_gets_occurrence_indices_in_lyric_order():
    sm = detect_repeated_structure(_lines("verse", "(gracias gracias)", "chorus", "(gracias gracias)", "outro", "(gracias gracias)"))
    # 0-based: line 1, 3, 5 are the repeats
    assert sm.struct(1).occurrence_index == 0
    assert sm.struct(3).occurrence_index == 1
    assert sm.struct(5).occurrence_index == 2
    for i in (1, 3, 5):
        assert sm.struct(i).is_repeat is True
        assert sm.struct(i).total_occurrences == 3
    assert sm.repeat_keys() == ["graciasgracias"]


def test_peers_returns_other_occurrences_only():
    sm = detect_repeated_structure(_lines("a", "rep", "b", "rep"))
    assert sm.peers(1) == [3]
    assert sm.peers(3) == [1]
    assert sm.peers(0) == []  # non-repeat has no peers
    assert sm.peers(99) == []  # out of range


def test_normalization_matches_qa_normalize_text():
    # structure and QA must agree on line identity (qué ≡ que, punctuation dropped)
    assert structure.normalize_line("¿Por qué?") == qa.normalize_text("¿Por qué?")
    assert structure.normalize_line("(Gracias, gracias)") == "graciasgracias"
    sm = detect_repeated_structure(_lines("¿Por qué?", "PORQUE", "por que"))
    # all three normalize to the same key -> one repeated unit
    assert sm.repeat_keys() == ["porque"]
    assert sm.struct(0).total_occurrences == 3


def test_empty_text_is_never_a_structural_unit():
    sm = detect_repeated_structure(_lines("", "   ", "real"))
    assert sm.struct(0) is None
    assert sm.struct(1) is None
    assert sm.struct(2) is not None
    assert sm.struct(2).is_repeat is False


def test_indexing_is_zero_based_and_matches_line_qa_position():
    texts = ["alpha", "beta", "alpha"]
    sm = detect_repeated_structure(_lines(*texts))
    # 0-based keys; lines_out[i]["index"] == i+1; line_qa list position == i
    assert set(sm.line_to_struct.keys()) == {0, 1, 2}
    assert sm.struct(0).norm_key == sm.struct(2).norm_key == "alpha"
