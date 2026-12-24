#!/usr/bin/env python3
"""
TikTok Wizard — Shared ASS formatting core (R5 consolidation, Phase 1).

Single home for the format primitives that were duplicated verbatim across the
three ASS writers (audit H1 drift class):

  - ``ass_timestamp``        seconds -> ``H:MM:SS.cc`` (centiseconds)
  - ``apply_text_casing``    5-mode text casing transform
  - ``required_reading_sec`` CPS readability-hold duration for a line
  - ``write_ass_file``       LF + trailing-newline ASS file writer

Deliberate forks (NOT consolidated in Phase 1 — pinned byte-for-byte by
tests/golden/*.ass per docs/designs/r5-ass-writer-consolidation.md rev 2.1):

  - Per-writer header/style blocks (engine: two Arimo rows, no YCbCr;
    render: one dynamic row + YCbCr; batch: Arial Black row).
  - Per-writer ``\\k`` tag construction (float-gap vs int-cursor vs plain).
  - Per-writer readability-hold CLAMP semantics (last-line divergence:
    engine unclamped end+0.25 vs render self-clamped end+0.21 — witnessed by
    fixtures ass_w1_n_single_line_hold / ass_w2_w2_final_witness).

The shared constants below are the tuning knobs whose drift motivated H1;
changing them here changes every profile at once, by design.
"""

from __future__ import annotations

import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Readability-hold tuning constants (single source of truth)
# ---------------------------------------------------------------------------
CPS_READING_RATE: float = 14.5       # characters per second reading velocity
HOLD_FLOOR_SEC: float = 0.90         # minimum hold for any non-empty line
HOLD_CEILING_SEC: float = 3.50       # maximum CPS-derived hold
HOLD_EMPTY_LINE_SEC: float = 1.20    # hold when a line has zero readable chars
LEAD_OUT_SEC: float = 0.25           # perceptual lead-out after last word


def ass_timestamp(seconds: float) -> str:
    """Format seconds into ASS timestamp: H:MM:SS.cc (centiseconds)."""
    total_cs = max(0, int(round(float(seconds) * 100.0)))
    h = total_cs // 360000
    total_cs %= 360000
    m = total_cs // 6000
    total_cs %= 6000
    s = total_cs // 100
    cs = total_cs % 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def apply_text_casing(text: str, casing_mode: str) -> str:
    """
    Transform text casing according to configured mode:
      - 'all_caps' / 'upper' / 'uppercase': ALL CAPITAL LETTERS (homogenizes height, prevents baseline jitter)
      - 'title_case' / 'title': Capitalize Every Word
      - 'sentence_case' / 'sentence': Capitalize first letter of line
      - 'lower' / 'lowercase': all lowercase
      - 'as_is' / 'original': preserve original text casing
    """
    if not text:
        return text
    mode = str(casing_mode).lower().strip()
    if mode in ("upper", "all_caps", "uppercase"):
        return text.upper()
    if mode in ("lower", "lowercase"):
        return text.lower()
    if mode in ("title", "title_case"):
        return text.title()
    if mode in ("sentence", "sentence_case"):
        s = text.strip()
        if not s:
            return text
        return s[0].upper() + s[1:]
    return text


def required_reading_sec(char_count: int) -> float:
    """CPS-derived post-line readability hold duration for ``char_count`` readable chars.

    ``max(0.90, min(3.50, char_count / 14.5))`` for non-empty lines;
    ``1.20`` default when a line carries zero readable characters.
    """
    if char_count > 0:
        return max(HOLD_FLOOR_SEC, min(HOLD_CEILING_SEC, float(char_count) / CPS_READING_RATE))
    return HOLD_EMPTY_LINE_SEC


def readable_char_count(line_str: str) -> int:
    """Count readable characters (alphanumerics/underscore-excluded punctuation stripped)."""
    return len(re.sub(r"[\s\W_]+", "", line_str))


def write_ass_file(path: Path, lines: list[str]) -> None:
    """Write ASS lines with LF endings and a trailing newline (parents created)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")