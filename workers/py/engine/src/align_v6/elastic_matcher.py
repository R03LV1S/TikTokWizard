"""Elastic Soft-Prior Lyric-to-Audio Synchronizer.

Treats the user lyrics file as a soft structural prior rather than a rigid
100% consumption lattice:
- Unwritten audio events (vocal chops, DJ repeats, delay echoes) can be skipped
  at minimal cost without pulling neighboring lyric lines off onset.
- Unsung/buried/high-repetition lyric lines receive reduced prior weight and
  can defer to inter-anchor resolution or ungrounded_conflict without cascading.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

from .schema import AcousticEvent, LineAssignment, LyricLine

_TOKEN_RE = re.compile(r"[^\w'áéíóúüñÁÉÍÓÚÜÑ]+")


def normalize_token(text: str) -> str:
    """Fold diacritics/punctuation for phonetic-lexical matching only (never alters display text)."""
    nfkd = unicodedata.normalize("NFKD", text.lower())
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return _TOKEN_RE.sub("", stripped).strip()


def prepare_lyric_lines(raw_lines: Sequence[str]) -> list[LyricLine]:
    """Build surface-immutable LyricLine objects with adaptive prior weights."""
    cleaned_lines: list[tuple[str, list[str], bool, list[str]]] = []
    norm_line_counts: Counter[str] = Counter()

    for raw in raw_lines:
        txt = raw.strip()
        if not txt:
            continue
        words = [w for w in txt.split() if w]
        if not words:
            continue
        is_paren = txt.startswith("(") and txt.endswith(")")
        norm_toks = [t for t in (normalize_token(w) for w in words) if t]
        norm_key = " ".join(norm_toks)
        norm_line_counts[norm_key] += 1
        cleaned_lines.append((txt, words, is_paren, norm_toks))

    result: list[LyricLine] = []
    for idx, (txt, words, is_paren, norm_toks) in enumerate(cleaned_lines):
        norm_key = " ".join(norm_toks)
        rep = norm_line_counts[norm_key]
        unique_toks = len(set(norm_toks))

        if is_paren:
            weight = 0.30
        elif len(words) == 1 and rep >= 4:
            # High-frequency single-word echo/chant lines (e.g. "Gracias" x 18)
            weight = 0.25
        elif len(words) <= 2 and rep >= 3:
            weight = 0.40
        elif unique_toks >= 4 and rep == 1:
            # Strong unique lexical anchor
            weight = 1.0
        elif unique_toks >= 3:
            weight = 0.85 if rep <= 2 else 0.70
        else:
            weight = 0.55

        result.append(
            LyricLine(
                line_index=idx,
                text=txt,
                words=words,
                is_parenthetical=is_paren,
                prior_weight=weight,
                repetition_count=rep,
                normalized_tokens=norm_toks,
            )
        )
    return result


def line_event_similarity(line: LyricLine, event: AcousticEvent) -> float:
    """Compute lexical-token F1 similarity between a user lyric line and an audio event."""
    if not line.normalized_tokens or not event.tokens:
        return 0.0
    lt = Counter(line.normalized_tokens)
    et = Counter(normalize_token(t) for t in event.tokens if normalize_token(t))
    if not et:
        return 0.0
    overlap = sum((lt & et).values())
    if overlap == 0:
        return 0.0
    precision = overlap / max(1, sum(et.values()))
    recall = overlap / max(1, sum(lt.values()))
    f1 = 2.0 * precision * recall / max(1e-9, precision + recall)
    if event.is_echo_clone and not line.is_parenthetical:
        f1 *= 0.35
    return float(f1)


def align_lines_to_events_elastic(
    lines: Sequence[LyricLine],
    events: Sequence[AcousticEvent],
    audio_skip_cost: float = 0.05,
    min_anchor_sim: float = 0.35,
) -> list[LineAssignment]:
    """Two-way skip-elastic DP aligning user lyric lines onto audio-discovered events.

    Guarantees:
    1. Unwritten audio events (echoes, chops, DJ repeats) are skipped cheaply.
    2. Unsung/conflicting lyric lines are marked deferred_inter_anchor or
       ungrounded_conflict without shifting neighboring strong anchors.
    3. Matched anchors are strictly monotonic in event index and time.
    """
    m = len(lines)
    k = len(events)
    if m == 0:
        return []
    if k == 0:
        return [
            LineAssignment(
                line_index=ln.line_index,
                status="ungrounded_conflict",
                prior_weight=ln.prior_weight,
            )
            for ln in lines
        ]

    # Precompute similarity matrix
    sim = [[line_event_similarity(lines[i], events[j]) for j in range(k)] for i in range(m)]

    # DP over (i lines consumed, j events consumed) maximizing net score
    neg_inf = -1e9
    dp = [[neg_inf] * (k + 1) for _ in range(m + 1)]
    back: list[list[str]] = [[""] * (k + 1) for _ in range(m + 1)]
    dp[0][0] = 0.0
    for i in range(1, m + 1):
        skip_pen = 0.12 * lines[i - 1].prior_weight
        dp[i][0] = dp[i - 1][0] - skip_pen
        back[i][0] = "skip_line"
    for j in range(1, k + 1):
        ev_pen = audio_skip_cost * (0.2 if events[j - 1].is_echo_clone else 1.0)
        dp[0][j] = dp[0][j - 1] - ev_pen
        back[0][j] = "skip_event"

    for i in range(1, m + 1):
        ln = lines[i - 1]
        lyric_skip_pen = 0.12 * ln.prior_weight
        for j in range(1, k + 1):
            ev = events[j - 1]
            ev_pen = audio_skip_cost * (0.2 if ev.is_echo_clone else 1.0)

            best = dp[i - 1][j] - lyric_skip_pen
            act = "skip_line"

            c_ev = dp[i][j - 1] - ev_pen
            if c_ev > best:
                best = c_ev
                act = "skip_event"

            s = sim[i - 1][j - 1]
            if s >= min_anchor_sim:
                match_gain = (1.5 * s * (0.5 + 0.5 * ln.prior_weight)) - 0.10
                c_match = dp[i - 1][j - 1] + match_gain
                if c_match > best:
                    best = c_match
                    act = "match"

            dp[i][j] = best
            back[i][j] = act

    # Backtrack
    assignments: dict[int, LineAssignment] = {}
    i, j = m, k
    while i > 0 or j > 0:
        act = back[i][j]
        if act == "match":
            ln = lines[i - 1]
            ev = events[j - 1]
            assignments[ln.line_index] = LineAssignment(
                line_index=ln.line_index,
                status="anchored",
                event_id=ev.event_id,
                start_sec=ev.start_sec,
                end_sec=ev.end_sec,
                score=sim[i - 1][j - 1],
                prior_weight=ln.prior_weight,
                stream=ev.stream,
            )
            i -= 1
            j -= 1
        elif act == "skip_line":
            ln = lines[i - 1]
            assignments[ln.line_index] = LineAssignment(
                line_index=ln.line_index,
                status="deferred_inter_anchor",
                prior_weight=ln.prior_weight,
            )
            i -= 1
        else:
            j -= 1

    return [assignments[ln.line_index] for ln in lines]
