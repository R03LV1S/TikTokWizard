"""Versioned TTS text normalization (raw_text stays immutable for Reader display)."""
from __future__ import annotations

import re

NORM_RULES_VERSION = "1.0"

_ABBREV_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\be\.g\.", re.I), "for example"),
    (re.compile(r"\bi\.e\.", re.I), "that is"),
    (re.compile(r"\betc\.", re.I), "etcetera"),
    (re.compile(r"\bvs\.", re.I), "versus"),
    (re.compile(r"\bFig\.\s*(\d+)", re.I), r"Figure \1"),
    (re.compile(r"\bSec\.\s*(\d+)", re.I), r"Section \1"),
    (re.compile(r"\bCh\.\s*(\d+)", re.I), r"Chapter \1"),
    (re.compile(r"\bp\.\s*(\d+)", re.I), r"page \1"),
    (re.compile(r"\bpp\.\s*(\d+)", re.I), r"pages \1"),
)

_URL_RE = re.compile(r"https?://(?:www\.)?([A-Za-z0-9.-]+)(?:/\S*)?")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_WS_RE = re.compile(r"[ \t\r\f\v]+")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
_SMART_QUOTES = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": ", ", "\u2026": "...", "\u00a0": " ",
})


def normalize_for_speech(raw_text: str) -> str:
    """Convert raw display text into speakable TTS text without mutating the source AST."""
    if not raw_text:
        return ""
    s = raw_text.translate(_SMART_QUOTES)
    s = _HYPHEN_BREAK_RE.sub(r"\1\2", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _URL_RE.sub(lambda m: f"link to {m.group(1)}", s)
    s = _INLINE_CODE_RE.sub(r"\1", s)
    for pat, repl in _ABBREV_MAP:
        s = pat.sub(repl, s)
    s = s.replace("\n", " ")
    s = _WS_RE.sub(" ", s).strip()
    return s


def normalize_for_match(text: str) -> str:
    """Canonical lowercase alphanumeric form for bookmark fuzzy re-anchoring."""
    s = (text or "").lower().translate(_SMART_QUOTES)
    s = re.sub(r"[^\w\u0600-\u06ff\u4e00-\u9fff]+", " ", s)
    return _WS_RE.sub(" ", s).strip()


def detect_language(text: str) -> str:
    """Lightweight offline script heuristic for EN/FA/AR/ZH/JA/KO/RU fallback."""
    if not text:
        return "en"
    sample = text[:8000]
    counts = {"fa": 0, "cjk": 0, "ja": 0, "ko": 0, "ru": 0, "latin": 0}
    for ch in sample:
        cp = ord(ch)
        if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0xFB50 <= cp <= 0xFDFF:
            counts["fa"] += 1
        elif 0x3040 <= cp <= 0x30FF:
            counts["ja"] += 1
        elif 0xAC00 <= cp <= 0xD7AF:
            counts["ko"] += 1
        elif 0x4E00 <= cp <= 0x9FFF:
            counts["cjk"] += 1
        elif 0x0400 <= cp <= 0x04FF:
            counts["ru"] += 1
        elif ch.isalpha() and cp < 0x0250:
            counts["latin"] += 1
    if counts["ja"] >= 10:
        return "ja"
    if counts["ko"] >= 10:
        return "ko"
    if counts["cjk"] >= 15:
        return "zh"
    if counts["fa"] >= 15:
        return "fa"
    if counts["ru"] >= 15:
        return "ru"
    return "en"
