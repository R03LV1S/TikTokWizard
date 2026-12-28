"""Multilingual sentence segmentation with exact raw char_start..char_end offsets."""
from __future__ import annotations

import re
from typing import Any

from .normalize import normalize_for_speech

# Common English/academic abbreviations that must not trigger a sentence break.
_NO_BREAK_ABBREVS = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc",
    "fig", "sec", "ch", "vol", "no", "pp", "ed", "inc", "ltd", "co",
    "al", "approx", "dept", "univ", "jan", "feb", "mar", "apr", "jun",
    "jul", "aug", "sep", "sept", "oct", "nov", "dec", "e.g", "i.e",
})

# Terminators across Latin, Persian/Arabic (۔ ؟ !), Devanagari (।), and CJK (。！？).
_SENT_END_CHARS = frozenset(".!?؟۔।。！？")


def _is_abbrev_before(text: str, dot_pos: int) -> bool:
    if dot_pos <= 0 or text[dot_pos] != ".":
        return False
    # Single-letter initials like "J. K. Rowling" or "U.S."
    start = dot_pos - 1
    while start >= 0 and (text[start].isalpha() or text[start] == "."):
        start -= 1
    token = text[start + 1 : dot_pos].lower()
    if token in _NO_BREAK_ABBREVS:
        return True
    if len(token) == 1 and token.isalpha():
        return True
    # Decimal / version number: "3.14" or "v2.0"
    if dot_pos + 1 < len(text) and text[dot_pos + 1].isdigit() and text[dot_pos - 1].isdigit():
        return True
    return False


def split_sentences_with_offsets(raw_text: str, max_chars: int = 420) -> list[dict[str, Any]]:
    """Split a paragraph into sentence dicts preserving exact [char_start, char_end) slices."""
    if not raw_text or not raw_text.strip():
        return []
    n = len(raw_text)
    spans: list[tuple[int, int]] = []
    cur_start = 0
    i = 0

    while i < n:
        ch = raw_text[i]
        if ch in _SENT_END_CHARS:
            # Consume consecutive terminators / closing quotes/brackets
            end = i + 1
            while end < n and raw_text[end] in _SENT_END_CHARS:
                end += 1
            while end < n and raw_text[end] in "\"')]}»”’":
                end += 1

            # CJK terminators may be followed immediately by non-whitespace.
            is_cjk_end = ch in "。！？"
            at_end = end >= n
            followed_by_ws = (not at_end) and raw_text[end].isspace()

            if (is_cjk_end or at_end or followed_by_ws) and not _is_abbrev_before(raw_text, i):
                # Trim leading/trailing whitespace within span
                s_idx, e_idx = cur_start, end
                while s_idx < e_idx and raw_text[s_idx].isspace():
                    s_idx += 1
                while e_idx > s_idx and raw_text[e_idx - 1].isspace():
                    e_idx -= 1
                if e_idx > s_idx:
                    spans.append((s_idx, e_idx))
                cur_start = end
                i = end
                continue
        i += 1

    # Remainder
    if cur_start < n:
        s_idx, e_idx = cur_start, n
        while s_idx < e_idx and raw_text[s_idx].isspace():
            s_idx += 1
        while e_idx > s_idx and raw_text[e_idx - 1].isspace():
            e_idx -= 1
        if e_idx > s_idx:
            spans.append((s_idx, e_idx))

    # Sub-split unusually long run-on sentences cleanly at clause/space boundaries
    final_spans: list[tuple[int, int]] = []
    for s_idx, e_idx in spans:
        if e_idx - s_idx <= max_chars:
            final_spans.append((s_idx, e_idx))
            continue
        pos = s_idx
        while pos < e_idx:
            if e_idx - pos <= max_chars:
                final_spans.append((pos, e_idx))
                break
            window = raw_text[pos : pos + max_chars]
            cut = max(window.rfind("; "), window.rfind(", "), window.rfind(" "))
            if cut < max_chars // 3:
                cut = max_chars
            else:
                cut += 1
            seg_e = pos + cut
            t_s, t_e = pos, seg_e
            while t_s < t_e and raw_text[t_s].isspace():
                t_s += 1
            while t_e > t_s and raw_text[t_e - 1].isspace():
                t_e -= 1
            if t_e > t_s:
                final_spans.append((t_s, t_e))
            pos = seg_e

    out: list[dict[str, Any]] = []
    for idx, (s_idx, e_idx) in enumerate(final_spans):
        slice_txt = raw_text[s_idx:e_idx]
        spoken = normalize_for_speech(slice_txt)
        if not spoken:
            continue
        out.append({
            "sentence_index": len(out),
            "raw_text": slice_txt,
            "spoken_text": spoken,
            "char_start": s_idx,
            "char_end": e_idx,
        })
    return out
