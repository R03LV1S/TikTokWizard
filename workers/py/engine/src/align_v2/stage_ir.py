#!/usr/bin/env python3
"""
TikTok Wizard — Typed Stage IR (R13 milestone M1, audit finding M1).

Design authority: docs/designs/r13-stage-ir-proposal.md.

M1 scope (ZERO production call-path change): immutable boundary types +
pure invariant checkers + their property tests. Later milestones wrap the
existing dict pipeline in adapters (M2) and migrate one pass at a time
(M3+), gated by these checkers at every stage boundary.

Invariants enforced (project INV-VERIFY-01 + temporal monotonicity):
  - ``check_monotonicity``: strict ``start_sec < end_sec`` per word/line;
    non-overlapping words within a line; non-overlapping lines across the
    result (``line[i].end_sec <= line[i+1].start_sec``).
  - ``check_vocabulary``: byte-exact multiset equality between the words a
    stage produced and the lyric ground truth (no dropped, added, or
    hallucinated words — case and punctuation preserved exactly).

Stdlib only; no imports from the mutable-dict pipeline (that coupling is
what M2/M3 remove).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class StageWord:
    """One aligned word at a stage boundary. Frozen: boundaries are immutable."""

    text: str                 # vocabulary-faithful (byte-preserved, INV-VERIFY-01)
    start_sec: float
    end_sec: float
    duration_cs: int          # authoritative \k hint (engine contract, R5 §4.2)
    line_index: int
    confidence: float = 0.0


@dataclass(frozen=True)
class StageLine:
    """One lyric line at a stage boundary."""

    index: int
    words: tuple[StageWord, ...]
    start_sec: float
    end_sec: float
    text: str                 # joined raw text (round-trip source)


@dataclass(frozen=True)
class StageResult:
    """The ONLY artifact a stage may emit: an immutable boundary snapshot."""

    stage_name: str
    lines: tuple[StageLine, ...]
    meta: Mapping[str, Any]   # provenance: pass params, timing model, versions


@runtime_checkable
class Stage(Protocol):
    """A pipeline pass: consumes the previous boundary, emits the next."""

    name: str

    def apply(self, prev: StageResult) -> StageResult: ...


def iter_words(result: StageResult) -> "tuple[StageWord, ...]":
    """Flatten a StageResult to its words (line order, then within-line order)."""
    return tuple(w for line in result.lines for w in line.words)


def check_monotonicity(result: StageResult) -> list[str]:
    """Return a list of violation messages; empty list == boundary is valid.

    Rules (strict; mirrors AGENTS.md temporal-monotonicity invariant):
      1. word.start_sec < word.end_sec
      2. words within a line do not overlap (prev.end <= next.start)
      3. line.start_sec < line.end_sec
      4. lines do not overlap across the result (prev.end <= next.start)
    """
    errors: list[str] = []
    prev_word_end: float | None = None
    prev_word_line: int | None = None
    prev_line_end: float | None = None

    for line in result.lines:
        for i, w in enumerate(line.words):
            where = f"{result.stage_name}: line {line.index} word {i} ({w.text!r})"
            if not w.start_sec < w.end_sec:
                errors.append(
                    f"{where}: start_sec {w.start_sec} >= end_sec {w.end_sec}"
                )
            if (
                prev_word_end is not None
                and prev_word_line == line.index
                and prev_word_end > w.start_sec
            ):
                errors.append(
                    f"{where}: overlaps previous word in line "
                    f"(prev end {prev_word_end} > start {w.start_sec})"
                )
            prev_word_end = w.end_sec
            prev_word_line = line.index

        if not line.start_sec < line.end_sec:
            errors.append(
                f"{result.stage_name}: line {line.index}: start_sec "
                f"{line.start_sec} >= end_sec {line.end_sec}"
            )
        if prev_line_end is not None and prev_line_end > line.start_sec:
            errors.append(
                f"{result.stage_name}: line {line.index} overlaps previous line "
                f"(prev end {prev_line_end} > start {line.start_sec})"
            )
        prev_line_end = line.end_sec

    return errors


def check_vocabulary(
    result: StageResult, ground_truth: Sequence[str]
) -> list[str]:
    """Byte-exact multiset comparison of produced words vs lyric ground truth.

    INV-VERIFY-01: 100% vocabulary coverage, no dropped or hallucinated words.
    Comparison is exact (case/punctuation preserved); callers pass the
    canonical tokenization of the source lyrics.
    """
    errors: list[str] = []
    produced = Counter(w.text for w in iter_words(result))
    expected = Counter(ground_truth)

    missing = expected - produced
    extra = produced - expected
    if missing:
        errors.append(
            f"{result.stage_name}: dropped/hallucinated-check failed — "
            f"missing words: {dict(sorted(missing.items()))}"
        )
    if extra:
        errors.append(
            f"{result.stage_name}: extra words not in ground truth: "
            f"{dict(sorted(extra.items()))}"
        )
    return errors