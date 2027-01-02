"""Text normalisation helpers for `tw_v3`.

Surface text is ALWAYS preserved verbatim in the schema/export layers.
These helpers only produce *derived* normalised keys used for acoustic
token IDs, fuzzy ASR<->lyric matching and syllable estimation.
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

# Cyrillic (and a few Greek) homoglyphs that appear in copy-pasted lyrics.
_HOMOGLYPHS: dict[str, str] = {
    "\u0430": "a",  # а
    "\u0432": "b",  # в
    "\u0435": "e",  # е
    "\u0451": "e",  # ё
    "\u043a": "k",  # к
    "\u043c": "m",  # м
    "\u043d": "n",  # н (visually h-like but phonetically n)
    "\u043e": "o",  # о
    "\u0440": "p",  # р
    "\u0441": "c",  # с
    "\u0442": "t",  # т
    "\u0443": "y",  # у
    "\u0445": "x",  # х
    "\u0456": "i",  # і
    "\u03b1": "a",  # α
    "\u03b5": "e",  # ε
    "\u03bf": "o",  # ο
    "\u03c1": "p",  # ρ
}

_APOSTROPHES = "'\u2019\u2018\u02bc`\u00b4"


def fold_homoglyphs(text: str) -> str:
    if not text:
        return ""
    return "".join(_HOMOGLYPHS.get(ch, ch) for ch in text)


def strip_diacritics(text: str) -> str:
    """NFD + drop combining marks (handles ñ -> n, á -> a, ü -> u)."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_lexical(token: str) -> str:
    """Lowercase, homoglyph-folded, accent-stripped a-z key for matching."""
    if not token:
        return ""
    text = fold_homoglyphs(token).lower()
    text = strip_diacritics(text)
    # Remove apostrophes entirely (tacha' -> tacha).
    for ap in _APOSTROPHES:
        text = text.replace(ap, "")
    text = re.sub(r"[^a-z]", "", text)
    return text


def normalize_text_surface(text: str) -> str:
    """Whitespace-preserving normalised phrase used for blacklists."""
    folded = strip_diacritics(fold_homoglyphs(text).lower())
    folded = re.sub(r"[^a-z0-9\s]", " ", folded)
    return re.sub(r"\s+", " ", folded).strip()


def aligner_clean(token: str) -> str:
    """MMS_FA-compatible token key (validated against the 29-class dictionary).

    - a-z only, accents/homoglyphs folded
    - ``ll`` -> ``y`` and a standalone ``y`` -> ``i`` (Spanish pronunciation)
    - never returns an empty string (falls back to ``"a"``)
    """
    text = normalize_lexical(token)
    text = text.replace("ll", "y")
    if text == "y":
        text = "i"
    text = re.sub(r"[^a-z]", "", text)
    return text or "a"


def phonetic_key(lexical: str) -> str:
    """Coarse Spanish phonetic key applied to a lexical-normalised token."""
    if not lexical:
        return ""
    s = lexical
    s = s.replace("qu", "k")
    s = re.sub(r"gu([ei])", r"g\1", s)
    s = s.replace("ch", "x")
    s = s.replace("ll", "y")
    # Soft c/g before e/i
    s = re.sub(r"c([ei])", r"s\1", s)
    s = re.sub(r"g([ei])", r"h\1", s)
    s = s.replace("c", "k").replace("q", "k")
    s = s.replace("z", "s").replace("j", "h")
    s = s.replace("v", "b").replace("w", "b")
    s = s.replace("h", "")
    s = s.replace("y", "i")
    return s


def token_similarity(lex_a: str, lex_b: str) -> float:
    """0..1 similarity combining orthographic and Spanish-phonetic keys."""
    if not lex_a or not lex_b:
        return 0.0
    if lex_a == lex_b:
        return 1.0
    lex_ratio = SequenceMatcher(None, lex_a, lex_b).ratio()
    pa, pb = phonetic_key(lex_a), phonetic_key(lex_b)
    if pa and pb:
        if pa == pb:
            phon_ratio = 1.0
        else:
            phon_ratio = SequenceMatcher(None, pa, pb).ratio()
    else:
        phon_ratio = 0.0
    best = max(lex_ratio, phon_ratio)
    short, long_ = (lex_a, lex_b) if len(lex_a) <= len(lex_b) else (lex_b, lex_a)
    if len(short) >= 2 and long_.startswith(short):
        best = max(best, 0.65 + 0.25 * (len(short) / len(long_)))
    return float(min(1.0, max(0.0, best)))


def syllable_count(token: str) -> int:
    """Approximate Spanish syllable count (vowel nuclei with diphthong rule)."""
    lex = normalize_lexical(token)
    if not lex:
        return 1
    s = lex.replace("qu", "k")
    s = re.sub(r"gu([ei])", r"g\1", s)
    count = 0
    for run in re.findall(r"[aeiou]+", s):
        strong = sum(1 for ch in run if ch in "aeo")
        count += strong if strong > 0 else 1
    return max(1, count)


def split_tokens(text: str) -> list[str]:
    """Whitespace tokenisation preserving surface punctuation."""
    return [tok for tok in text.split() if tok]


def is_parenthetical(text: str) -> bool:
    stripped = text.strip()
    return (stripped.startswith("(") and stripped.endswith(")")) or stripped.startswith("[")
