"""Audio-first elastic lyric<->ASR matcher.

The lyric sheet is aligned against the *fused Whisper ASR word sequence* with
a global monotonic DP that:

- allows ASR words to be skipped for **free** (audio chops, ad-libs,
  hallucinations, extra repeats) so unmatched audio never drags lyrics,
- charges a penalty for skipping lyric tokens (soft decoupling),
- relaxes the match gain for short function words and repeated lines,
- never forces a lyric token into a poor match (``sim < threshold`` is
  forbidden), so arrangement mismatches such as ``fin`` x 8 are decoupled
  instead of crushed or stretched.

Per line we also compute the top-3 local candidate spans (N-best) for
diagnostics and for the aligner's escape-hatch decision.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .schema import AsrWord, LineMatch, LyricLine
from .textutil import (
    is_parenthetical,
    normalize_lexical,
    normalize_text_surface,
    split_tokens,
    syllable_count,
    token_similarity,
)

MATCH_SIM_THRESHOLD = 0.55
SKIP_TOKEN_PENALTY = 0.55
MIN_LINE_COVERAGE = 0.40


# ---------------------------------------------------------------------------
# Lyrics loading
# ---------------------------------------------------------------------------

def load_lyrics(lyrics_path: str | Path, max_bytes: int = 512_000, max_tokens: int = 10_000) -> list[LyricLine]:
    """Read the UTF-8 lyric file into ``LyricLine`` objects (surface preserved)."""
    path = Path(lyrics_path)
    if path.stat().st_size > max_bytes:
        raise ValueError(f"lyric file exceeds max_bytes={max_bytes}: {path}")
    raw = path.read_text(encoding="utf-8-sig")
    lines: list[LyricLine] = []
    raw_lines = raw.splitlines()
    norm_counts: dict[str, int] = {}
    pending: list[tuple[str, str, list[str], list[str], bool]] = []
    total_tokens = 0
    for raw_line in raw_lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        tokens = split_tokens(stripped)
        total_tokens += len(tokens)
        if total_tokens > max_tokens:
            raise ValueError(f"lyric file exceeds max_tokens={max_tokens}: {path}")
        normalized = [normalize_lexical(t) for t in tokens]
        norm_text = normalize_text_surface(stripped)
        norm_counts[norm_text] = norm_counts.get(norm_text, 0) + 1
        pending.append((stripped, raw_line, tokens, normalized, is_parenthetical(stripped)))
    for idx, (text, raw_line, tokens, normalized, parenthetical) in enumerate(pending):
        norm_text = normalize_text_surface(text)
        rep = norm_counts.get(norm_text, 1)
        # Down-weight high-repetition, short and parenthetical lines.
        prior = 1.0
        if rep > 1:
            prior *= 1.0 / (1.0 + 0.35 * (rep - 1))
        if len(tokens) <= 2 and rep > 1:
            prior *= 0.6
        if parenthetical:
            prior *= 0.5
        lines.append(
            LyricLine(
                index=idx,
                number=idx + 1,
                text=text,
                raw_text=raw_line,
                tokens=tokens,
                normalized=normalized,
                syllables=[syllable_count(t) for t in tokens],
                repetition_count=rep,
                parenthetical=parenthetical,
                prior_weight=float(prior),
            )
        )
    return lines


# ---------------------------------------------------------------------------
# Match gain model
# ---------------------------------------------------------------------------

def _token_length_weight(lex: str) -> float:
    n = len(lex)
    if n >= 3:
        return 1.0
    if n == 2:
        return 0.70
    return 0.40


def match_gain(sim: float, lex: str) -> float:
    """Positive gain for an accepted match, -inf below threshold."""
    if sim < MATCH_SIM_THRESHOLD:
        return float("-inf")
    return (1.40 * sim - 0.55) * _token_length_weight(lex)


def _skip_penalty(lex: str) -> float:
    # Skipping a content word is more costly than skipping a clitic.
    if len(lex) >= 3:
        return SKIP_TOKEN_PENALTY
    if len(lex) == 2:
        return SKIP_TOKEN_PENALTY * 0.8
    return SKIP_TOKEN_PENALTY * 0.6


# ---------------------------------------------------------------------------
# Global monotonic DP
# ---------------------------------------------------------------------------

@dataclass
class _TokenRef:
    line_index: int
    index_in_line: int
    token: str
    lex: str


@dataclass
class MatchResult:
    matches: list[LineMatch]
    token_refs: list[_TokenRef]
    total_gain: float
    anchored_lines: int
    decoupled_lines: int


def _similarity_matrix(token_refs: list[_TokenRef], asr_words: list[AsrWord]) -> list[list[float]]:
    sims: list[list[float]] = []
    asr_lex = [w.normalized or normalize_lexical(w.word) for w in asr_words]
    for ref in token_refs:
        # Optional exact phonetic boost is already folded into token_similarity.
        row = [token_similarity(ref.lex, w) if ref.lex else 0.0 for w in asr_lex]
        sims.append(row)
    return sims


def align_lyrics_to_asr(
    lines: list[LyricLine],
    asr_words: list[AsrWord],
    log=None,
) -> MatchResult:
    token_refs: list[_TokenRef] = []
    line_token_span: list[tuple[int, int]] = []
    for line in lines:
        start = len(token_refs)
        for k, (tok, lex) in enumerate(zip(line.tokens, line.normalized)):
            token_refs.append(_TokenRef(line.index, k, tok, lex))
        line_token_span.append((start, len(token_refs)))

    T = len(token_refs)
    M = len(asr_words)
    if T == 0:
        raise ValueError("lyric file produced zero tokens")
    if M == 0:
        empty = [
            LineMatch(line_index=ln.index, matched=False, token_map=[None] * len(ln.tokens),
                      token_similarity=[0.0] * len(ln.tokens), reason="no_asr_words")
            for ln in lines
        ]
        return MatchResult(empty, token_refs, 0.0, 0, len(lines))

    sims = _similarity_matrix(token_refs, asr_words)
    neg_inf = float("-inf")
    NEG = -1e12

    # dp[i][j] = best score aligning first i tokens using first j ASR words.
    dp = [[NEG] * (M + 1) for _ in range(T + 1)]
    choice = [[0] * (M + 1) for _ in range(T + 1)]  # 0=start/skip_asr,1=skip_token,2=match
    for j in range(M + 1):
        dp[0][j] = 0.0
        choice[0][j] = 0

    for i in range(1, T + 1):
        ref = token_refs[i - 1]
        row_prev = dp[i - 1]
        row = dp[i]
        crow = choice[i]
        sim_row = sims[i - 1]
        pen = _skip_penalty(ref.lex)
        # j = 0: can only skip tokens
        row[0] = row_prev[0] - pen
        crow[0] = 1
        for j in range(1, M + 1):
            best = row[j - 1]  # free skip of ASR word j
            ch = 0
            cand_skip_tok = row_prev[j] - pen
            if cand_skip_tok > best:
                best = cand_skip_tok
                ch = 1
            sim = sim_row[j - 1]
            if sim >= MATCH_SIM_THRESHOLD:
                g = match_gain(sim, ref.lex)
                cand_match = row_prev[j - 1] + g
                if cand_match > best + 1e-12 or (abs(cand_match - best) <= 1e-12 and ch == 0):
                    # prefer match on exact ties
                    if cand_match >= best - 1e-12:
                        best = cand_match
                        ch = 2
            row[j] = best
            crow[j] = ch

    # Backtrack
    token_match: list[int | None] = [None] * T
    token_sim: list[float] = [0.0] * T
    i, j = T, M
    while i > 0:
        ch = choice[i][j]
        if ch == 2 and j > 0:
            token_match[i - 1] = j - 1
            token_sim[i - 1] = sims[i - 1][j - 1]
            i -= 1
            j -= 1
        elif ch == 1:
            i -= 1
        elif ch == 0 and j > 0:
            j -= 1
        else:
            break
    total_gain = dp[T][M]

    matches: list[LineMatch] = []
    for line, (t0, t1) in zip(lines, line_token_span):
        n_tok = t1 - t0
        t_map = token_match[t0:t1]
        t_sim = token_sim[t0:t1]
        asr_indices = [m for m in t_map if m is not None]
        line_score = 0.0
        exact = 0
        matched_n = 0
        for k, (m, s) in enumerate(zip(t_map, t_sim)):
            if m is None:
                continue
            matched_n += 1
            line_score += max(0.0, 1.40 * s - 0.55) * _token_length_weight(line.normalized[k])
            if s >= 0.95:
                exact += 1
        coverage = matched_n / float(n_tok) if n_tok else 0.0
        exact_frac = exact / float(n_tok) if n_tok else 0.0
        matched = matched_n > 0 and coverage >= MIN_LINE_COVERAGE
        reason = ""
        if not matched:
            if matched_n == 0:
                if line.repetition_count >= 2 and n_tok <= 2:
                    reason = "repetition_collapse"
                else:
                    reason = "no_asr_match"
            else:
                reason = "low_coverage"
        m_start = min(asr_indices) if asr_indices else -1
        m_end = (max(asr_indices) + 1) if asr_indices else -1
        raw_start = asr_words[m_start].start_sec if m_start >= 0 else None
        raw_end = asr_words[m_end - 1].end_sec if m_end > 0 else None
        matches.append(
            LineMatch(
                line_index=line.index,
                matched=bool(matched),
                asr_start=m_start,
                asr_end=m_end,
                score=float(line_score),
                raw_start_sec=raw_start,
                raw_end_sec=raw_end,
                token_map=list(t_map),
                token_similarity=[float(x) for x in t_sim],
                reason=reason,
                exact_frac=float(exact_frac),
                coverage=float(coverage),
            )
        )

    anchored = sum(1 for m in matches if m.matched)
    if log:
        log(
            f"[match] tokens={T} asr_words={M} anchored_lines={anchored} "
            f"decoupled={len(matches) - anchored} total_gain={total_gain:.2f}"
        )
    return MatchResult(matches, token_refs, float(total_gain), anchored, len(matches) - anchored)


# ---------------------------------------------------------------------------
# N-best local candidate spans (diagnostics / escape hatch support)
# ---------------------------------------------------------------------------

@dataclass
class CandidateSpan:
    asr_start: int
    asr_end: int
    score: float
    raw_start_sec: float
    raw_end_sec: float
    text: str
    exact_frac: float = 0.0
    coverage: float = 0.0


def local_candidate_spans(
    line: LyricLine,
    asr_words: list[AsrWord],
    center_start: int,
    center_end: int,
    radius: int = 4,
    top_k: int = 3,
) -> list[CandidateSpan]:
    """Top-k local monotonic span candidates around the chosen match."""
    if not asr_words or not line.tokens:
        return []
    n_tok = len(line.tokens)
    lo = max(0, center_start - radius)
    hi = min(len(asr_words), max(center_end, center_start) + radius)
    if hi - lo < n_tok:
        hi = min(len(asr_words), lo + n_tok)
    # Token-level DP over the local ASR window.
    W = asr_words[lo:hi]
    Wn = len(W)
    asr_lex = [w.normalized or normalize_lexical(w.word) for w in W]
    sims = [[token_similarity(lex, w) for w in asr_lex] for lex in line.normalized]
    NEG = -1e12
    dp = [[NEG] * (Wn + 1) for _ in range(n_tok + 1)]
    for j in range(Wn + 1):
        dp[0][j] = 0.0
    for i in range(1, n_tok + 1):
        pen = _skip_penalty(line.normalized[i - 1])
        dp[i][0] = dp[i - 1][0] - pen
        for j in range(1, Wn + 1):
            best = dp[i][j - 1]
            cand = dp[i - 1][j] - pen
            if cand > best:
                best = cand
            s = sims[i - 1][j - 1]
            if s >= MATCH_SIM_THRESHOLD:
                cand = dp[i - 1][j - 1] + match_gain(s, line.normalized[i - 1])
                if cand > best:
                    best = cand
            dp[i][j] = best
    # Simple greedy enumeration of candidate spans: try every start index and
    # consume as many line tokens as match in order.
    cands: list[CandidateSpan] = []
    for a in range(0, min(Wn, Wn - 1) + 1):
        j = a
        matched = 0
        total = 0.0
        exact = 0
        first_idx: int | None = None
        last_idx: int | None = None
        for i in range(n_tok):
            # scan forward a little for this token
            best_j = None
            best_s = 0.0
            horizon = min(Wn, j + max(2, n_tok))
            for jj in range(j, horizon):
                s = sims[i][jj]
                if s >= MATCH_SIM_THRESHOLD and s > best_s:
                    best_s = s
                    best_j = jj
                    break
            if best_j is None:
                continue
            if first_idx is None:
                first_idx = best_j
            last_idx = best_j
            j = best_j + 1
            matched += 1
            total += max(0.0, 1.40 * best_s - 0.55) * _token_length_weight(line.normalized[i])
            if best_s >= 0.95:
                exact += 1
        if first_idx is None or last_idx is None:
            continue
        span_start = lo + first_idx
        span_end = lo + last_idx + 1
        if span_end <= span_start:
            continue
        cov = matched / float(n_tok)
        cands.append(
            CandidateSpan(
                asr_start=span_start,
                asr_end=span_end,
                score=float(total),
                raw_start_sec=asr_words[span_start].start_sec,
                raw_end_sec=asr_words[span_end - 1].end_sec,
                text=" ".join(w.word.strip() for w in asr_words[span_start:span_end]),
                exact_frac=exact / float(n_tok),
                coverage=float(cov),
            )
        )
    cands.sort(key=lambda c: (round(c.score, 4), c.coverage, -c.asr_start), reverse=True)
    seen: set[tuple[int, int]] = set()
    out: list[CandidateSpan] = []
    for c in cands:
        key = (c.asr_start, c.asr_end)
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
        if len(out) >= top_k:
            break
    return out


def line_match_summary(matches: list[LineMatch]) -> str:
    lines = []
    for m in matches:
        if m.matched:
            lines.append(f"L{m.line_index:02d}:OK[{m.asr_start}:{m.asr_end}] cov={m.coverage:.2f}")
        else:
            lines.append(f"L{m.line_index:02d}:--({m.reason})")
    return " ".join(lines)
