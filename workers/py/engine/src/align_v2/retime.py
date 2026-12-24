#!/usr/bin/env python3
"""TikTok Wizard — R19 maintainer-verified retime (gated correction layer).

Why this exists (2026-12-23, PaoPao v8 ear-test): the engine's confidence
numbers (0.81-0.95 word-identity agreement between the dual CTC models)
measure WHICH word sits at a set of frames — never WHICH REPETITION of a
repeated lyric those frames are. On a song with "(gracias gracias)" x15 and
three chorus blocks, the DP + energy heuristics lock onto the wrong copy at
full confidence, and every distributional gate (confidence std, gap entropy,
SNR, monotonicity) passes anyway. The maintainer's ear is the only oracle
that sees occurrence errors; when it delivers a verified timeline, the
engine's job is to apply it under structural guards — not to re-litigate
content (policy: maintainer-provided data is the authority).

Contract:
  * GATED batch: song identity (audio size) + per-entry text match + batch
    monotonicity over FINAL spans. A violating entry is rejected fail-loud;
    the batch is never half-applied to a line.
  * Timing: linear proportional word remap within the line (order, relative
    offsets, karaoke feel preserved); line/word durations recomputed.
  * Render: a retimed line is explicitly render=True (maintainer verification
    overrides an earlier ungrounded/suppressed flag — the verified window has
    vocal energy on record in the entry's probe), with full provenance in the
    manifest correction record.
  * Detection stays with QA; this layer MOVES verified lines only. It never
    invents an entry, never guesses a target, never touches unlisted lines.

Table format (tw.maintainer_timing.v1): JSON with song identity, source
provenance, and entries [{line_index (0-based), match_text, start_sec,
end_sec, note?, probe?}]. Loaded from TW_TIMING_CORRECTIONS or
<out_dir>/timing_corrections.json.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

RETIME_SCHEMA = "tw.maintainer_timing.v1"
MIN_SPAN_SEC = 0.2   # a retimed line shorter than this is a flash, not a line
_CAUSAL_EPS = 1e-9   # strictly-causal epsilon between adjacent final spans


def _norm(text: Any) -> str:
    """Normalized token string for text-match guards (case/punct-insensitive)."""
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def load_retime_table(out_dir: str | os.PathLike | None, env_path: str | None = None):
    """Return (table|None, path|None). Missing file -> (None, path): the
    feature is optional per song. Malformed JSON raises — the caller
    fail-louds (R6/R7); a broken table must never pass as absent."""
    path = env_path or (
        os.path.join(str(out_dir), "timing_corrections.json") if out_dir else None
    )
    if not path or not os.path.exists(path):
        return None, path
    with open(path, encoding="utf-8") as f:
        return json.load(f), path


def apply_maintainer_retimes(
    words: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    table: dict[str, Any] | None,
    audio_file: str | None = None,
    audio_size_bytes: int | None = None,
    log=None,
) -> dict[str, Any]:
    """Apply a maintainer-verified timing table as a gated batch.

    ``words``/``lines`` are mutated in place for APPLIED entries only. Returns
    ``{"applied": [li...], "rejected": [{...reason}], "corrections": [...],
    "skipped_reason": str|None, "table_source": str|None}``.
    """
    result: dict[str, Any] = {
        "applied": [],
        "rejected": [],
        "corrections": [],
        "skipped_reason": None,
        "table_source": None,
    }
    if not table or not table.get("entries"):
        return result
    result["table_source"] = table.get("source")
    if table.get("schema") and table.get("schema") != RETIME_SCHEMA:
        result["skipped_reason"] = f"unknown schema {table.get('schema')!r}"
        if log:
            log(f"[v5] WARNING: retime table skipped: {result['skipped_reason']}")
        return result

    # ---- song identity guard ------------------------------------------------
    song = table.get("song") or {}
    t_size = song.get("audio_size_bytes")
    if (
        audio_size_bytes is not None
        and t_size is not None
        and int(t_size) != int(audio_size_bytes)
    ):
        result["skipped_reason"] = (
            f"song identity mismatch: table audio_size_bytes={t_size} != "
            f"current audio {audio_size_bytes}"
        )
        if log:
            log(f"[v5] WARNING: retime table skipped — {result['skipped_reason']}")
        return result

    words_by_line: dict[int, list[dict[str, Any]]] = {}
    for wd in words:
        words_by_line.setdefault(int(wd.get("line_index", 0)), []).append(wd)

    n = len(lines)

    def line_span(i: int):
        g = sorted(words_by_line.get(i, []), key=lambda x: float(x["start_sec"]))
        if not g:
            return None
        return float(g[0]["start_sec"]), float(g[-1]["end_sec"])

    # ---- per-entry validation (guards only; never content) ------------------
    proposals: dict[int, tuple[float, float, dict, float, float]] = {}
    for e in table.get("entries") or []:
        try:
            li = int(e.get("line_index"))
        except (TypeError, ValueError):
            result["rejected"].append({"line_index": e.get("line_index"), "reason": "malformed_entry"})
            continue
        if li < 0 or li >= n:
            result["rejected"].append({"line_index": li, "reason": "index_out_of_range"})
            continue
        if _norm(e.get("match_text")) != _norm(lines[li].get("text", "")):
            result["rejected"].append(
                {
                    "line_index": li,
                    "reason": "text_mismatch",
                    "table_text": e.get("match_text"),
                    "line_text": lines[li].get("text"),
                }
            )
            continue
        g = sorted(words_by_line.get(li, []), key=lambda x: float(x["start_sec"]))
        if not g:
            result["rejected"].append({"line_index": li, "reason": "no_words"})
            continue
        try:
            new_s = float(e["start_sec"])
            new_e = float(e["end_sec"])
        except (KeyError, TypeError, ValueError):
            result["rejected"].append({"line_index": li, "reason": "malformed_span"})
            continue
        if new_e - new_s < MIN_SPAN_SEC:
            result["rejected"].append(
                {"line_index": li, "reason": "invalid_span", "detail": f"{new_e - new_s:.2f}s < {MIN_SPAN_SEC}s"}
            )
            continue
        old_s, old_e = line_span(li)
        proposals[li] = (new_s, new_e, e, old_s, old_e)

    # ---- batch monotonicity over FINAL spans (entries + untouched lines) ----
    final_span: dict[int, tuple[float, float]] = {}
    for i in range(n):
        if i in proposals:
            final_span[i] = (proposals[i][0], proposals[i][1])
        else:
            sp = line_span(i)
            if sp is not None:
                final_span[i] = sp

    accepted: dict[int, tuple[float, float, dict, float, float]] = {}
    for li in sorted(proposals):
        new_s, new_e = proposals[li][0], proposals[li][1]
        bad: str | None = None
        prev = final_span.get(li - 1)
        nxt = final_span.get(li + 1)
        if prev is not None and new_s < prev[1] - _CAUSAL_EPS:
            bad = f"starts {new_s:.2f} before prev line end {prev[1]:.2f}"
        elif nxt is not None and new_e > nxt[0] + _CAUSAL_EPS:
            bad = f"ends {new_e:.2f} past next line start {nxt[0]:.2f}"
        if bad:
            result["rejected"].append({"line_index": li, "reason": "monotonicity", "detail": bad})
            if log:
                log(f"[v5] WARNING: retime REJECTED line {li + 1}: {bad} (structural invariant)")
        else:
            accepted[li] = proposals[li]

    # ---- commit (linear proportional word remap + provenance) ---------------
    for li in sorted(accepted):
        new_s, new_e, e, old_s, old_e = accepted[li]
        g = sorted(words_by_line[li], key=lambda x: float(x["start_sec"]))
        scale = (new_e - new_s) / (old_e - old_s) if old_e > old_s else 1.0
        for wd in g:
            ws = float(wd["start_sec"])
            we = float(wd["end_sec"])
            nws = new_s + (ws - old_s) * scale
            nwe = new_s + (we - old_s) * scale
            wd["start_sec"] = round(nws, 4)
            wd["end_sec"] = round(nwe, 4)
            wd["duration_cs"] = max(3, int(round((nwe - nws) * 100)))
            wd["render"] = True
        lines[li]["start_sec"] = round(new_s, 4)
        lines[li]["end_sec"] = round(new_e, 4)
        if "duration_sec" in lines[li]:
            lines[li]["duration_sec"] = round(new_e - new_s, 4)
        suppression_overridden = bool(
            lines[li].get("render", True) is False
            or lines[li].get("ungrounded")
            or lines[li].get("structural_mismatch")
        )
        lines[li]["render"] = True
        lines[li]["retime"] = {
            "source": table.get("source"),
            "note": e.get("note"),
            "old": [round(old_s, 4), round(old_e, 4)],
            "new": [round(new_s, 4), round(new_e, 4)],
            "scale": round(scale, 4),
            "probe": e.get("probe"),
        }
        result["applied"].append(li)
        result["corrections"].append(
            {
                "type": "maintainer_verified_retime",
                "line_index": li,
                "old": [round(old_s, 4), round(old_e, 4)],
                "new": [round(new_s, 4), round(new_e, 4)],
                "scale": round(scale, 4),
                "match_text": lines[li].get("text"),
                "source": table.get("source"),
                "note": e.get("note"),
                "probe": e.get("probe"),
                "suppression_overridden": suppression_overridden,
            }
        )
        if log:
            log(
                f"[v5] retime line {li + 1}: [{old_s:.2f},{old_e:.2f}] -> "
                f"[{new_s:.2f},{new_e:.2f}] (scale {scale:.2f}, "
                f"suppression_overridden={suppression_overridden}) — maintainer-verified"
            )

    for rj in result["rejected"]:
        if rj.get("reason") not in ("monotonicity",):  # already logged fail-loud
            if log:
                log(f"[v5] WARNING: retime entry rejected: {rj}")
    return result
