#!/usr/bin/env python3
"""TikTok Wizard — Alignment QA layer (R19, rev 2.2).

Pure functions per docs/designs/r19-qa-confidence-gating.md:
  - ``compute_qa``: Check B (void coverage) + Check C (confidence) primaries;
    Check A informational signals (rev 2.1: demoted by threshold-sweep data).
  - ``build_qa_hints`` / ``match_hints_to_entries``: N1 line-anchored
    content keying — (line_index, occurrence-ordinal, normalized text);
    timing is NOT part of the key (sync-editor start reconstruction drifts).

Role in the product: DETECTOR/INSTRUMENTATION for the placement fixes
(P1-P4). No placement changes, no rendering, no on-screen marks in v1.
Locked by tests/test_qa_layer.py (committed RED before this module).
"""

from __future__ import annotations

import os
import re
import unicodedata
from typing import Any

import numpy as np
from rapidfuzz import fuzz

# Engine grid: 0.02s per frame (mirrors align_v2 emissions / silence_mask).
SPF = 0.02

# Rev 2.1 pinned defaults (threshold-sweep artifact, design §10.4).
_PINNED: dict[str, float] = {
    "conf_mark": 0.50,
    "conf_line": 0.35,
    "void_coverage": 0.40,
    "asr_sim_pct": 55.0,
}
VOID_MIN_LINE_SEC = 1.5
EXTRA_CONTENT_CAP = 3

# N4 (ASS BGR palette — informational only in v1; no burn-in marks).
COLOR_VOID = "&H0000FF&"   # red
COLOR_LOW_CONF = "&H00FFFF&"  # yellow


def default_thresholds() -> dict[str, float]:
    """Pinned rev-2.1 defaults with optional TW_QA_* env overrides."""
    th = dict(_PINNED)
    env_map = {
        "conf_mark": "TW_QA_CONF_MARK",
        "conf_line": "TW_QA_CONF_LINE",
        "void_coverage": "TW_QA_VOID_COVERAGE",
        "asr_sim_pct": "TW_QA_ASR_SIM",
    }
    for key, var in env_map.items():
        raw = os.environ.get(var)
        if raw:
            try:
                th[key] = float(raw)
            except ValueError:
                pass
    return th


def normalize_text(tok: Any) -> str:
    """Lowercase, strip diacritics + punctuation (qué≡que for comparison)."""
    t = unicodedata.normalize("NFD", str(tok).lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.sub(r"[^\w]+", "", t)


def _frame(t: float, n_frames: int) -> int:
    return max(0, min(int(round(float(t) / SPF)), n_frames))


def compute_qa(
    words: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    asr_words: list[tuple] | None = None,
    asr_available: bool = False,
    asr_provenance: dict[str, Any] | None = None,
    resolved_lang: str | None = None,
    silence_mask: np.ndarray | None = None,
    islands: list[tuple[float, float]] | None = None,
    total_duration: float = 0.0,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute the QA block + per-word flags + per-line annotations.

    Returns {"qa": block, "word_flags": [[codes]...], "line_qa": [dict...],
             "word_meta": [{text, line_index, ordinal, norm}...]} —
    word_meta rides along for build_qa_hints (the result must be
    self-sufficient; see locked test test_build_hints_from_qa_result).
    """
    th = {**default_thresholds(), **(thresholds or {})}
    words = list(words or [])
    lines = list(lines or [])
    mask = np.zeros(0, dtype=bool) if silence_mask is None else np.asarray(silence_mask, dtype=bool)
    n_frames = len(mask)

    # ---- parenthetical detection per line (N2/N3; word flag or text shape)
    paren_lines: set[int] = set()
    for w in words:
        if w.get("is_parenthetical"):
            paren_lines.add(int(w.get("line_index", 0)))
    line_is_paren: list[bool] = []
    for i, ln in enumerate(lines):
        txt = str(ln.get("text", "")).strip()
        li0 = int(ln.get("index", i + 1)) - 1
        line_is_paren.append(li0 in paren_lines or (txt.startswith("(") and txt.endswith(")")))

    # ---- Check B (void coverage) + island lookup (N2 semantics)
    line_qa: list[dict[str, Any]] = []
    for ln in lines:
        st = float(ln.get("start_sec", 0.0))
        en = float(ln.get("end_sec", st))
        f0 = _frame(st, n_frames)
        f1 = max(f0, _frame(en, n_frames))
        seg = mask[f0:f1]
        cov = 0.0 if f1 <= f0 else float((~seg).sum()) / float(f1 - f0)
        dur = en - st
        void = bool(cov < th["void_coverage"] and dur > VOID_MIN_LINE_SEC)
        isl = None
        for a, b in islands or []:
            if float(a) <= st <= float(b):
                isl = [float(a), float(b)]
                break
        line_qa.append({
            "void_coverage_pct": round(cov * 100.0, 1),
            "void_stretch": void,
            "island": isl,
            "reasons": [],
            "suspect": False,
        })

    # ---- Check C (confidence) + word meta for hint keying
    word_flags: list[list[str]] = []
    word_meta: list[dict[str, Any]] = []
    ordinals: dict[tuple[int, str], int] = {}
    min_conf: dict[int, float] = {}
    for w in words:
        li = int(w.get("line_index", 0))
        flags: list[str] = []
        conf = float(w.get("confidence", 0.0) or 0.0)
        if conf < th["conf_mark"]:
            flags.append("low_conf")
        word_flags.append(flags)
        min_conf[li] = min(min_conf.get(li, 1.0), conf)
        raw = w.get("word", w.get("text", ""))
        nt = normalize_text(raw)
        o = ordinals.get((li, nt), 0)
        ordinals[(li, nt)] = o + 1
        word_meta.append({"text": raw, "line_index": li, "ordinal": o, "norm": nt})

    # ---- line suspect rollup (void OR min_conf < conf_line)
    for i, ln in enumerate(lines):
        li = int(ln.get("index", i + 1)) - 1
        lq = line_qa[i]
        lq["suspect"] = bool(lq["void_stretch"] or min_conf.get(li, 1.0) < th["conf_line"])

    # ---- Check A — INFORMATIONAL ONLY (rev 2.1): gates first
    qa_block: dict[str, Any] = {
        "schema": "tw.qa.v1",
        "thresholds": th,
        "asr_available": bool(asr_available),
    }
    if asr_provenance:
        qa_block["asr_provenance"] = dict(asr_provenance)

    skip_reason = None
    if not asr_available:
        skip_reason = "asr_unavailable"
    elif (
        asr_provenance
        and resolved_lang
        and str(asr_provenance.get("language", "")).lower() != str(resolved_lang).lower()
    ):
        skip_reason = "asr_language_mismatch"
    if skip_reason:
        qa_block["asr_skip_reason"] = skip_reason

    asr = list(asr_words or []) if (asr_available and not skip_reason) else []
    extra_count = 0

    if not skip_reason:
        for i, ln in enumerate(lines):
            lq = line_qa[i]
            st = float(ln.get("start_sec", 0.0))
            en = float(ln.get("end_sec", st))
            # N2: cap window to enclosing island ONLY when the line starts
            # inside one; void-spanning lines keep their own bounds.
            wa, wb = st - 0.5, en + 0.5
            if lq["island"]:
                wa = max(wa, float(lq["island"][0]))
                wb = min(wb, float(lq["island"][1]))
            win = [str(t) for (s, _e, t) in asr if wa <= float(s) <= wb]
            lq["n_asr"] = len(win)
            if not win:
                f0 = _frame(wa, n_frames)
                f1 = max(f0, _frame(wb, n_frames))
                vocal = bool(n_frames and (~mask[f0:f1]).any())
                if not vocal:
                    # N3: taxonomy total — regardless of parenthetical status.
                    lq["reasons"].append("asr_instrumental_gap")
                elif line_is_paren[i]:
                    lq["reasons"].append("asr_no_vocal_heard")
                # else: zero-ASR over vocal energy, non-parenthetical —
                # recorded via n_asr=0, no code (informational silence).
            else:
                ltxt = str(ln.get("text", ""))
                sim = fuzz.token_set_ratio(ltxt.lower(), " ".join(win).lower())
                ltoks = [normalize_text(t) for t in re.split(r"\s+", ltxt) if normalize_text(t)]
                atoks = [normalize_text(t) for t in win if normalize_text(t)]
                if ltoks and atoks:
                    covr = sum(
                        1 for t in ltoks if any(fuzz.ratio(t, a) >= 80 for a in atoks)
                    ) / len(ltoks)
                else:
                    covr = 0.0
                lq["asr_similarity_pct"] = round(float(sim), 1)
                lq["asr_coverage_pct"] = round(covr * 100.0, 1)
                if atoks and ltoks:
                    extras = [a for a in atoks if not any(fuzz.ratio(a, t) >= 80 for t in ltoks)]
                    if extras and extra_count < EXTRA_CONTENT_CAP:
                        extra_count += 1
                        lq["reasons"].append("asr_extra_content")

    qa_block["summary"] = {
        "lines_total": len(lines),
        "lines_suspect": sum(1 for lq in line_qa if lq.get("suspect")),
        "words_low_conf": sum(1 for f in word_flags if "low_conf" in f),
        "void_stretches": sum(1 for lq in line_qa if lq.get("void_stretch")),
        "asr_extra_content_bounded": extra_count,
    }

    return {
        "qa": qa_block,
        "word_flags": word_flags,
        "line_qa": line_qa,
        "word_meta": word_meta,
    }


def build_qa_hints(qa_result: dict[str, Any]) -> dict[tuple, dict[str, Any]]:
    """Build render hints keyed by (line_index, ordinal, norm_text) — N1.

    Timing is deliberately NOT in the key: sync-editor re-renders
    reconstruct starts as cumulative sums and drift; line+ordinal+text
    survive that path (locked test test_hint_key_uses_line_index_ordinal_text).
    """
    hints: dict[tuple, dict[str, Any]] = {}
    word_meta = qa_result.get("word_meta", [])
    word_flags = qa_result.get("word_flags", [])
    line_qa = qa_result.get("line_qa", [])
    # word_meta and word_flags are built in lockstep by compute_qa.
    for meta, flags in zip(word_meta, word_flags, strict=True):
        if not flags:
            continue
        li = int(meta["line_index"])
        lq = line_qa[li] if 0 <= li < len(line_qa) else None
        color = COLOR_VOID if (lq and lq.get("void_stretch")) else COLOR_LOW_CONF
        hints[(li, int(meta["ordinal"]), meta["norm"])] = {
            "color": color,
            "reasons": list(flags),
        }
    return hints


def match_hints_to_entries(
    entries: list[Any], hints: dict[tuple, dict[str, Any]]
) -> tuple[list[list[Any]], dict[str, int]]:
    """Match hints to render entries by (line_index, ordinal, norm_text).

    Returns (per-entry list of hint-or-None, coverage {"matched","total"}).
    No-match -> no-mark (never a wrong mark); coverage makes degradation
    visible instead of silent.
    """
    matched: list[list[Any]] = []
    n_match = 0
    n_total = 0
    for entry in entries:
        li = getattr(entry, "line_index", None)
        seen: dict[str, int] = {}
        em: list[Any] = []
        for w in getattr(entry, "words", []) or []:
            nt = normalize_text(getattr(w, "text", ""))
            o = seen.get(nt, 0)
            seen[nt] = o + 1
            n_total += 1
            h = hints.get((li, o, nt))
            em.append(h)
            if h is not None:
                n_match += 1
        matched.append(em)
    return matched, {"matched": n_match, "total": n_total}