#!/usr/bin/env python3
"""TikTok Wizard — R19 structural layer: repeated-lyric detection.

The song repeats choruses/refrains; a lyrics-first forced aligner can match a
repeated line to the WRONG occurrence (the echo-misassignment class P4 patches
ad hoc via adjacency). This module builds a StructureMap: for each line, the
normalized identity of its repeated unit + which occurrence (0-based, lyric
order) it is, so the QA correction pass can flag a line whose placement
contradicts its structural peers — as an auditable proposal, never a blind
move.

Detection is text-driven and deliberately conservative: v1 treats two lines as
the same structural unit only on an EXACT normalized-text recurrence (same rule
as qa.normalize_text, so structure and QA agree on line identity). Multi-line
chorus-block grouping and structure-derived island boundaries are documented
future work (docs/designs/r19-qa-driven-correction.md); this layer ships the
occurrence map that makes mismatch flagging safe.

Indexing: keyed by 0-based line_index, which matches both the words'
`line_index` field and qa line_qa's list position (lines_out[i]["index"] == i+1).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any


def normalize_line(text: Any) -> str:
    """Lowercase, strip diacritics + punctuation/whitespace for recurrence
    matching. Mirrors qa.normalize_text so structure and QA agree on identity."""
    t = unicodedata.normalize("NFD", str(text).lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.sub(r"[^\w]+", "", t)


@dataclass(frozen=True)
class LineStructure:
    """Where one line sits in the song's repeated structure (0-based index)."""

    line_index: int
    norm_key: str            # normalized text — the repeated-unit identity
    occurrence_index: int    # 0-based: which time this line appears (lyric order)
    total_occurrences: int   # how many times this normalized line appears
    is_repeat: bool          # total_occurrences >= 2


@dataclass
class StructureMap:
    """line_index -> LineStructure, plus norm_key -> occurrence line indices."""

    line_to_struct: dict[int, LineStructure] = field(default_factory=dict)
    occurrences: dict[str, list[int]] = field(default_factory=dict)

    def repeat_keys(self) -> list[str]:
        """Normalized keys that occur >= 2 times."""
        return [k for k, v in self.occurrences.items() if len(v) >= 2]

    def peers(self, line_index: int) -> list[int]:
        """Other 0-based line_indices sharing this line's normalized text."""
        st = self.line_to_struct.get(line_index)
        if st is None:
            return []
        return [i for i in self.occurrences.get(st.norm_key, []) if i != line_index]

    def struct(self, line_index: int) -> LineStructure | None:
        return self.line_to_struct.get(line_index)


def detect_repeated_structure(lines: list[dict[str, Any]]) -> StructureMap:
    """Build the StructureMap from engine lines (lines_out shape: index 1-based,
    text). Returns a map keyed by 0-based line_index. Empty/whitespace text is
    skipped (never a structural unit)."""
    sm = StructureMap()
    order: list[tuple[int, str]] = []
    for i, ln in enumerate(lines or []):
        nk = normalize_line(ln.get("text", ""))
        if not nk:
            continue
        order.append((i, nk))

    counts = Counter(nk for _, nk in order)
    seen: dict[str, int] = defaultdict(int)
    for i, nk in order:
        total = counts[nk]
        occ = seen[nk]
        seen[nk] += 1
        sm.line_to_struct[i] = LineStructure(
            line_index=i,
            norm_key=nk,
            occurrence_index=occ,
            total_occurrences=total,
            is_repeat=total >= 2,
        )
        sm.occurrences.setdefault(nk, []).append(i)
    return sm
