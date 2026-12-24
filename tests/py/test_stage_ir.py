"""R13 M1 acceptance: typed stage IR boundary types + invariant checkers.

Design authority: docs/designs/r13-stage-ir-proposal.md §2 (M1 = types +
property tests, ZERO production call-path change). These checkers become the
per-boundary gate for M3+ stage extractions.
"""

from __future__ import annotations

import dataclasses

import pytest

from src.align_v2.stage_ir import (
    Stage,
    StageLine,
    StageResult,
    StageWord,
    check_monotonicity,
    check_vocabulary,
    iter_words,
)


def _word(text: str, st: float, en: float, li: int = 0, dur: int | None = None) -> StageWord:
    return StageWord(
        text=text,
        start_sec=st,
        end_sec=en,
        duration_cs=dur if dur is not None else max(3, int(round((en - st) * 100))),
        line_index=li,
    )


def _line(idx: int, words: tuple[StageWord, ...]) -> StageLine:
    return StageLine(
        index=idx,
        words=words,
        start_sec=words[0].start_sec if words else 0.0,
        end_sec=words[-1].end_sec if words else 0.0,
        text=" ".join(w.text for w in words),
    )


def _valid_result() -> StageResult:
    return StageResult(
        stage_name="test_valid",
        lines=(
            _line(0, (_word("Hola", 1.0, 1.4), _word("mundo", 1.5, 1.9))),
            _line(1, (_word("Adiós", 2.5, 2.9),)),
        ),
        meta={"model": "test"},
    )


# ---------------------------------------------------------------------------
# Boundary types
# ---------------------------------------------------------------------------

def test_boundary_types_are_frozen() -> None:
    r = _valid_result()
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.stage_name = "mutated"  # type: ignore[misc]
    w = r.lines[0].words[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        w.start_sec = 99.0  # type: ignore[misc]


def test_iter_words_flattens_in_order() -> None:
    texts = [w.text for w in iter_words(_valid_result())]
    assert texts == ["Hola", "mundo", "Adiós"]


def test_stage_protocol_is_structurally_satisfied() -> None:
    class _Pass:
        name = "noop"

        def apply(self, prev: StageResult) -> StageResult:
            return prev

    assert isinstance(_Pass(), Stage)


# ---------------------------------------------------------------------------
# Monotonicity checker
# ---------------------------------------------------------------------------

def test_monotonicity_valid_boundary_has_no_errors() -> None:
    assert check_monotonicity(_valid_result()) == []


def test_monotonicity_catches_word_inversion() -> None:
    # Second word inverted (2.0 -> 1.5) while line bounds stay valid
    # (line start 1.0 < line end 1.5) -> exactly one word-level violation.
    bad = StageResult(
        stage_name="t",
        lines=(_line(0, (_word("a", 1.0, 1.4), _word("b", 2.0, 1.5))),),
        meta={},
    )
    errs = check_monotonicity(bad)
    assert len(errs) == 1 and "start_sec" in errs[0] and "'b'" in errs[0]


def test_monotonicity_catches_within_line_overlap() -> None:
    bad = StageResult(
        stage_name="t",
        lines=(_line(0, (_word("a", 1.0, 1.5), _word("b", 1.2, 1.8))),),
        meta={},
    )
    errs = check_monotonicity(bad)
    assert any("overlaps previous word" in e for e in errs)


def test_monotonicity_catches_cross_line_overlap() -> None:
    bad = StageResult(
        stage_name="t",
        lines=(
            _line(0, (_word("a", 1.0, 2.5),)),
            _line(1, (_word("b", 2.0, 2.5),)),
        ),
        meta={},
    )
    errs = check_monotonicity(bad)
    assert any("overlaps previous line" in e for e in errs)


def test_monotonicity_allows_touching_boundaries() -> None:
    ok = StageResult(
        stage_name="t",
        lines=(
            _line(0, (_word("a", 1.0, 2.0),)),
            _line(1, (_word("b", 2.0, 3.0),)),  # end == next start: legal
        ),
        meta={},
    )
    assert check_monotonicity(ok) == []


# ---------------------------------------------------------------------------
# Vocabulary checker (INV-VERIFY-01)
# ---------------------------------------------------------------------------

def test_vocabulary_exact_match_passes() -> None:
    r = _valid_result()
    assert check_vocabulary(r, ["Hola", "mundo", "Adiós"]) == []


def test_vocabulary_catches_dropped_word() -> None:
    r = _valid_result()
    errs = check_vocabulary(r, ["Hola", "mundo", "Adiós", "extra_verbo"])
    assert any("missing words" in e and "extra_verbo" in e for e in errs)


def test_vocabulary_catches_hallucinated_word() -> None:
    r = _valid_result()
    errs = check_vocabulary(r, ["Hola", "mundo"])
    assert any("extra words" in e and "Adiós" in e for e in errs)


def test_vocabulary_is_byte_exact_case_sensitive() -> None:
    r = StageResult(
        stage_name="t",
        lines=(_line(0, (_word("Hola", 1.0, 1.5),)),),
        meta={},
    )
    errs = check_vocabulary(r, ["hola"])
    assert any("missing" in e for e in errs) and any("extra" in e for e in errs)


def test_vocabulary_multiplicity_matters() -> None:
    r = StageResult(
        stage_name="t",
        lines=(_line(0, (_word("ya", 1.0, 1.3), _word("ya", 1.4, 1.7))),),
        meta={},
    )
    assert check_vocabulary(r, ["ya", "ya"]) == []
    errs = check_vocabulary(r, ["ya"])
    assert any("extra" in e for e in errs)