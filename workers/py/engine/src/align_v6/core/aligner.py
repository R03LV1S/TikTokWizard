"""Windowed MMS_FA forced alignment (star-CTC Viterbi) for ``tw_v3``.

Design highlights
-----------------
* ``MmsFaBundle(model, dictionary, star_id, blank_id)`` is the ONLY way the
  model/dictionary IDs enter this module; positional unpacking bugs are
  impossible by construction.
* Alignment is never run on isolated word slices.  Each line is aligned over
  its full (VAD-trimmed) phrase window while the MMS_FA convolutional encoder
  sees ``±context_sec`` of surrounding audio.  Emissions are sliced to the
  phrase bounds before the star-augmented CTC Viterbi.
* Both ``original_mix_vocal_band`` and ``acapella_full`` are scored and a
  calibrated fitness (null-normalised CTC margin, articulatory plausibility,
  repeated-word duration balance, ASR-source agreement) selects the stream.
* Forward-Backward gives a per-frame posterior along the Viterbi path for
  honest confidence signals.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .schema import MmsFaBundle
from .textutil import aligner_clean

FRAME_SEC = 0.02
STAR_PRIOR_LOGPROB = -1.85
MODEL_SAMPLE_RATE = 16000


# ---------------------------------------------------------------------------
# Bundle loading
# ---------------------------------------------------------------------------

def load_mms_fa(device: str | None = None) -> tuple[MmsFaBundle, str]:
    """Load torchaudio's MMS_FA bundle and wrap it in the typed dataclass."""
    import torch
    import torchaudio

    bundle = torchaudio.pipelines.MMS_FA
    dictionary = dict(bundle.get_dict(star="*"))
    star_id = int(dictionary["*"])
    blank_id = int(dictionary["-"])
    model = bundle.get_model(with_star=True).eval()
    if device is None:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            device = "xpu"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    model = model.to(device)
    typed = MmsFaBundle(model=model, dictionary=dictionary, star_id=star_id, blank_id=blank_id)
    return typed, device


def word_token_ids(bundle: MmsFaBundle, word: str) -> list[int]:
    """Map a surface word to MMS_FA token IDs using the validated cleaning."""
    cleaned = aligner_clean(word)
    ids = [
        int(bundle.dictionary[ch])
        for ch in cleaned
        if ch in bundle.dictionary and bundle.dictionary[ch] not in (bundle.blank_id, bundle.star_id)
    ]
    if not ids:
        ids = [int(bundle.dictionary.get("a", 1))]
    return ids


# ---------------------------------------------------------------------------
# Core star-CTC Viterbi / Forward-Backward
# ---------------------------------------------------------------------------

def _build_targets(bundle: MmsFaBundle, words: list[str]) -> tuple[np.ndarray, list[tuple[int, int]]]:
    star = bundle.star_id
    targets: list[int] = [star]
    ranges: list[tuple[int, int]] = []
    for w in words:
        ids = word_token_ids(bundle, w)
        cs = len(targets)
        targets.extend(ids)
        ce = len(targets)
        ranges.append((cs, ce))
        targets.append(star)
    return np.asarray(targets, dtype=np.int32), ranges


def viterbi_star_ctc(
    lp: np.ndarray,
    targets: np.ndarray,
    blank_id: int,
) -> tuple[np.ndarray, float]:
    """Force-align ``targets`` (already star-delimited) to frame log-probs."""
    T = int(lp.shape[0])
    L = int(targets.shape[0])
    S = 2 * L + 1
    states = np.empty(S, dtype=np.int32)
    states[0::2] = blank_id
    states[1::2] = targets
    can_skip = np.zeros(S, dtype=bool)
    for k in range(1, L):
        if targets[k] != targets[k - 1]:
            can_skip[2 * k + 1] = True

    neg = np.float32(-1e15)
    dp = np.full(S, neg, dtype=np.float32)
    bp = np.zeros((T, S), dtype=np.int16)
    dp[0] = lp[0, states[0]]
    if S > 1:
        dp[1] = lp[0, states[1]]
    idx = np.arange(S, dtype=np.int32)
    idx_m1 = np.maximum(0, idx - 1)
    idx_m2 = np.maximum(0, idx - 2)
    for f in range(1, T):
        emit = lp[f, states]
        best = dp.copy()
        prev = idx.copy()
        c1 = np.full(S, neg, dtype=np.float32)
        if S > 1:
            c1[1:] = dp[:-1]
        m = c1 > best
        best = np.where(m, c1, best)
        prev = np.where(m, idx_m1, prev)
        if S > 2:
            c2 = np.full(S, neg, dtype=np.float32)
            c2[2:] = np.where(can_skip[2:], dp[:-2], neg)
            m = c2 > best
            best = np.where(m, c2, best)
            prev = np.where(m, idx_m2, prev)
        dp = best + emit
        bp[f] = prev.astype(np.int16)

    if S >= 2 and dp[S - 2] >= dp[S - 1]:
        end = S - 2
    else:
        end = S - 1
    seq = np.empty(T, dtype=np.int32)
    cur = int(end)
    for f in range(T - 1, -1, -1):
        seq[f] = cur
        cur = int(bp[f, cur]) if f > 0 else cur
    return seq, float(dp[end])


def _logsumexp_axis0(vals: np.ndarray) -> np.ndarray:
    m = np.max(vals, axis=0)
    finite = np.isfinite(m) & (m > -1e29)
    out = np.full(vals.shape[1], -1e30, dtype=np.float64)
    if np.any(finite):
        v = vals[:, finite]
        mm = m[finite]
        s = np.sum(np.exp(v - mm), axis=0)
        out[finite] = mm + np.log(s)
    return out


def forward_backward_star_ctc(
    lp: np.ndarray,
    targets: np.ndarray,
    blank_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Log-space forward-backward over the star-CTC lattice.

    Returns ``(states, gamma_path, logZ, seq)`` where ``states`` maps lattice
    states to token IDs, ``gamma_path[f]`` is the posterior of the Viterbi
    state at frame ``f``.
    """
    T = int(lp.shape[0])
    L = int(targets.shape[0])
    S = 2 * L + 1
    states = np.empty(S, dtype=np.int32)
    states[0::2] = blank_id
    states[1::2] = targets
    can_skip = np.zeros(S, dtype=bool)
    for k in range(1, L):
        if targets[k] != targets[k - 1]:
            can_skip[2 * k + 1] = True
    emit = lp[:, states].astype(np.float64)
    neg = -1e30
    alpha = np.full((T, S), neg, dtype=np.float64)
    alpha[0, 0] = emit[0, 0]
    if S > 1:
        alpha[0, 1] = emit[0, 1]
    for f in range(1, T):
        prev = alpha[f - 1]
        vals = np.full((3, S), neg, dtype=np.float64)
        vals[0] = prev
        if S > 1:
            vals[1, 1:] = prev[:-1]
        if S > 2:
            vals[2, 2:] = np.where(can_skip[2:], prev[:-2], neg)
        alpha[f] = emit[f] + _logsumexp_axis0(vals)
    beta = np.full((T, S), neg, dtype=np.float64)
    beta[T - 1, S - 1] = 0.0
    if S >= 2:
        beta[T - 1, S - 2] = 0.0
    for f in range(T - 2, -1, -1):
        eb = emit[f + 1] + beta[f + 1]
        vals = np.full((3, S), neg, dtype=np.float64)
        vals[0] = eb
        if S > 1:
            vals[1, :-1] = eb[1:]
        if S > 2:
            vals[2, :-2] = np.where(can_skip[2:], eb[2:], neg)
        beta[f] = _logsumexp_axis0(vals)
    logZ = float(np.logaddexp(alpha[T - 1, S - 1], alpha[T - 1, S - 2])) if S >= 2 else float(alpha[T - 1, S - 1])
    seq, _ = viterbi_star_ctc(lp, targets, blank_id)
    gamma_path = np.zeros(T, dtype=np.float64)
    for f in range(T):
        g = alpha[f, int(seq[f])] + beta[f, int(seq[f])] - logZ
        gamma_path[f] = float(np.clip(np.exp(g), 0.0, 1.0)) if math.isfinite(g) else 0.0
    return states, gamma_path, logZ, seq


# ---------------------------------------------------------------------------
# Phrase alignment result
# ---------------------------------------------------------------------------

@dataclass
class WordSpan:
    token: str
    start_sec: float | None
    end_sec: float | None
    posterior: float = 0.0
    llr_mean: float = 0.0
    n_frames: int = 0

    @property
    def duration_sec(self) -> float:
        if self.start_sec is None or self.end_sec is None:
            return 0.0
        return max(0.0, self.end_sec - self.start_sec)


@dataclass
class PhraseAlignment:
    stream: str
    window_start: float
    window_end: float
    context_start: float
    context_end: float
    score: float
    null_score: float
    n_lex_symbols: int
    n_words: int
    n_frames: int
    words: list[WordSpan] = field(default_factory=list)
    frame_posterior_mean: float = 0.0
    fitness: float = 0.0
    violation: float = 0.0
    balance_penalty: float = 0.0
    margin_per_symbol: float = 0.0
    margin_per_word: float = 0.0
    posterior_lex: float = 0.0
    lex_margin: float = 0.0

    @property
    def window_duration(self) -> float:
        return max(0.0, self.window_end - self.window_start)

    def times(self) -> list[tuple[float | None, float | None]]:
        return [(w.start_sec, w.end_sec) for w in self.words]

    def summary(self) -> dict[str, Any]:
        return {
            "stream": self.stream,
            "window": [round(self.window_start, 3), round(self.window_end, 3)],
            "score": round(self.score, 3),
            "null_score": round(self.null_score, 3),
            "n_frames": self.n_frames,
            "n_words": self.n_words,
            "margin_per_symbol": round(self.margin_per_symbol, 4),
            "margin_per_word": round(self.margin_per_word, 4),
            "violation": round(self.violation, 4),
            "balance_penalty": round(self.balance_penalty, 4),
            "fitness": round(self.fitness, 4),
            "frame_posterior_mean": round(self.frame_posterior_mean, 4),
            "posterior_lex": round(self.posterior_lex, 4),
            "lex_margin": round(self.lex_margin, 4),
        }


def lexical_evidence(
    lp: np.ndarray,
    targets: np.ndarray,
    seq: np.ndarray,
    gamma_path: np.ndarray,
    star_id: int,
) -> tuple[float, float]:
    """Return ``(posterior_lex, lex_margin)`` measured on lexical frames.

    ``seq`` is the Viterbi state path (odd states are target symbols, even
    states are blanks).  A frame is *lexical* when the path carries a non-star
    target symbol there.  ``posterior_lex`` is the mean forward-backward path
    posterior and ``lex_margin`` is the mean log-prob gap (in nats, ``<= 0``)
    between the chosen class and the best competing class.  When the path has
    no lexical frame at all the pair is ``(0.0, -9.0)``.
    """
    lp = np.asarray(lp)
    targets = np.asarray(targets, dtype=np.int32)
    seq = np.asarray(seq)
    gamma_path = np.asarray(gamma_path)
    T = int(lp.shape[0])
    ti = np.where(seq % 2 == 1, (seq - 1) // 2, -1)
    lex_mask = np.zeros(T, dtype=bool)
    valid = ti >= 0
    if np.any(valid):
        lex_mask[valid] = targets[np.clip(ti[valid], 0, len(targets) - 1)] != star_id
    if not np.any(lex_mask):
        return 0.0, -9.0
    frames = np.flatnonzero(lex_mask)
    target_ids = targets[ti[frames]]
    frame_best = lp[frames].max(axis=1)
    lex_margin = float(np.mean(lp[frames, target_ids] - frame_best))
    posterior_lex = float(np.mean(gamma_path[frames]))
    return posterior_lex, lex_margin


# ---------------------------------------------------------------------------
# Aligner
# ---------------------------------------------------------------------------

class MmsFaAligner:
    def __init__(
        self,
        bundle: MmsFaBundle,
        device: str = "cpu",
        context_sec: float = 1.5,
        rms_target: float = 0.1,
    ) -> None:
        self.bundle = bundle
        self.device = device
        self.context_sec = float(context_sec)
        self.rms_target = float(rms_target)
        self.n_nonstar = len(bundle.dictionary) - 1
        if bundle.star_id != self.n_nonstar:
            # The star column is expected to be the last class index.
            raise ValueError(
                f"MMS_FA star_id ({bundle.star_id}) is not the last class index ({self.n_nonstar})"
            )
        self._torch = None
        try:
            import torch

            self._torch = torch
        except Exception as exc:  # pragma: no cover - torch is required for real runs
            raise RuntimeError(f"torch is required for MMS_FA alignment: {exc}") from exc

    # -- emissions ---------------------------------------------------------
    def compute_logprobs(
        self,
        wav: np.ndarray,
        sr: int,
        ctx_start: float,
        ctx_end: float,
    ) -> np.ndarray:
        torch = self._torch
        if sr != MODEL_SAMPLE_RATE:
            import soxr

            wav = np.asarray(soxr.resample(wav, sr, MODEL_SAMPLE_RATE, quality="HQ"), dtype=np.float32)
            sr = MODEL_SAMPLE_RATE
        s = max(0, int(round(ctx_start * sr)))
        e = min(len(wav), int(round(ctx_end * sr)))
        if e - s < int(0.05 * sr):
            e = min(len(wav), s + int(0.05 * sr))
        seg = np.asarray(wav[s:e], dtype=np.float32)
        if seg.size == 0:
            raise ValueError("empty audio segment for MMS_FA")
        rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        if rms > 1e-5:
            seg = (seg * (self.rms_target / rms)).astype(np.float32)
        tensor = torch.from_numpy(np.ascontiguousarray(seg)).float().unsqueeze(0).to(self.device)
        with torch.inference_mode():
            raw, _ = self.bundle.model(tensor)
        raw = raw.squeeze(0).detach().cpu().float()
        lp = torch.log_softmax(raw[:, : self.n_nonstar], dim=-1)
        star_col = torch.full((lp.shape[0], 1), STAR_PRIOR_LOGPROB, dtype=lp.dtype)
        lp = torch.cat([lp, star_col], dim=-1)
        return lp.numpy().astype(np.float32, copy=False)

    # -- phrase alignment --------------------------------------------------
    def align(
        self,
        wav: np.ndarray,
        sr: int,
        phrase_start: float,
        phrase_end: float,
        words: list[str],
        stream: str = "unknown",
        context_sec: float | None = None,
        syllable_counts: list[int] | None = None,
        tau_song: float = 0.27,
        preferred_stream: str | None = None,
    ) -> PhraseAlignment:
        if phrase_end <= phrase_start:
            raise ValueError("phrase_end must be greater than phrase_start")
        ctx_sec = self.context_sec if context_sec is None else float(context_sec)
        duration = len(wav) / float(sr)
        ctx_start = max(0.0, phrase_start - ctx_sec)
        ctx_end = min(duration, phrase_end + ctx_sec)
        lp_all = self.compute_logprobs(wav, sr, ctx_start, ctx_end)
        T_all = int(lp_all.shape[0])
        f0 = max(0, int(round((phrase_start - ctx_start) / FRAME_SEC)))
        f1 = min(T_all, int(round((phrase_end - ctx_start) / FRAME_SEC)))
        if f1 <= f0:
            f1 = min(T_all, f0 + 1)
        f0 = max(0, min(f0, T_all - 1))
        if f1 <= f0:
            raise ValueError("phrase window collapsed to zero frames")
        lp = lp_all[f0:f1]
        pstart = ctx_start + f0 * FRAME_SEC

        targets, ranges = _build_targets(self.bundle, words)
        seq, score = viterbi_star_ctc(lp, targets, self.bundle.blank_id)
        _, gamma_path, _logZ, _ = forward_backward_star_ctc(lp, targets, self.bundle.blank_id)
        # Length-matched null: the same number of symbols, all star-class.  A
        # single-star null is useless because blanks are free, so it always
        # outscores a real lexical path regardless of audio content.
        null_targets = np.full(len(targets), self.bundle.star_id, dtype=np.int32)
        _, null_score = viterbi_star_ctc(lp, null_targets, self.bundle.blank_id)

        T = int(lp.shape[0])
        # token index per frame (-1 for blank)
        ti = np.where(seq % 2 == 1, (seq - 1) // 2, -1)
        states = np.empty(2 * len(targets) + 1, dtype=np.int32)
        states[0::2] = self.bundle.blank_id
        states[1::2] = targets
        posterior_lex, lex_margin = lexical_evidence(
            lp, targets, seq, gamma_path, self.bundle.star_id
        )
        blank_star_best = np.maximum(lp[:, self.bundle.blank_id], lp[:, self.bundle.star_id]) if lp.shape[1] > self.bundle.star_id else lp[:, self.bundle.blank_id]

        spans: list[WordSpan] = []
        used_frames = 0
        for wi, (tok, (cs, ce)) in enumerate(zip(words, ranges)):
            frames = np.where((ti >= cs) & (ti < ce))[0]
            if frames.size == 0:
                spans.append(WordSpan(token=tok, start_sec=None, end_sec=None, posterior=0.0, llr_mean=-5.0, n_frames=0))
                continue
            f_first = int(frames[0])
            f_last = int(frames[-1])
            start = pstart + f_first * FRAME_SEC
            end = pstart + (f_last + 1) * FRAME_SEC
            # Measure posterior & LLR on the actual assigned lexical (non-blank) frames
            # inside the word span, preventing held-vowel <blank> dilution. For short
            # clitics (<=3 frames), include +-1 neighbor frame so 20ms boundary shift
            # doesn't collapse a real vowel peak to 0.
            lex_frames = frames[seq[frames] % 2 == 1]
            eval_frames = lex_frames if lex_frames.size > 0 else frames
            if eval_frames.size <= 3:
                f_lo = max(0, int(eval_frames[0]) - 1)
                f_hi = min(T, int(eval_frames[-1]) + 2)
                peak_pool_frames = np.arange(f_lo, f_hi, dtype=np.int32)
                target_toks = set(int(targets[k]) for k in range(cs, ce))
                peak_post = float(np.max(gamma_path[peak_pool_frames]))
                mean_post = float(np.mean(gamma_path[eval_frames]))
                best_tok_lp = np.max(lp[peak_pool_frames][:, sorted(target_toks)], axis=1) if target_toks else lp[eval_frames, states[seq[eval_frames]]]
                llr_peak = float(np.max(best_tok_lp - blank_star_best[peak_pool_frames]))
                llr_mean = float(np.mean(lp[eval_frames, states[seq[eval_frames]]] - blank_star_best[eval_frames]))
                post = 0.45 * mean_post + 0.55 * peak_post
                llr = 0.45 * llr_mean + 0.55 * llr_peak
            else:
                mean_post = float(np.mean(gamma_path[eval_frames]))
                peak_post = float(np.max(gamma_path[eval_frames]))
                post = 0.55 * mean_post + 0.45 * peak_post
                vstate_vals = lp[eval_frames, states[seq[eval_frames]]]
                llr_vals = vstate_vals - blank_star_best[eval_frames]
                llr = float(0.55 * np.mean(llr_vals) + 0.45 * np.max(llr_vals))
            spans.append(
                WordSpan(
                    token=tok,
                    start_sec=float(start),
                    end_sec=float(end),
                    posterior=post,
                    llr_mean=llr,
                    n_frames=int(frames.size),
                )
            )
            used_frames += int(frames.size)

        n_symbols = int(np.sum(targets != self.bundle.star_id))
        n_words = max(1, len(words))
        margin = float(score - null_score)
        pa = PhraseAlignment(
            stream=stream,
            window_start=float(phrase_start),
            window_end=float(phrase_end),
            context_start=float(ctx_start),
            context_end=float(ctx_end),
            score=float(score),
            null_score=float(null_score),
            n_lex_symbols=int(n_symbols),
            n_words=int(len(words)),
            n_frames=int(T),
            words=spans,
            frame_posterior_mean=float(gamma_path.mean()) if T else 0.0,
            margin_per_symbol=float(margin / max(1, n_symbols)),
            margin_per_word=float(margin / n_words),
            posterior_lex=float(posterior_lex),
            lex_margin=float(lex_margin),
        )
        if syllable_counts is not None:
            pa.violation, pa.balance_penalty = duration_penalties(
                spans, words, syllable_counts, tau_song=tau_song
            )
            pa.fitness = compute_fitness(pa, preferred_stream=preferred_stream)
        return pa


# ---------------------------------------------------------------------------
# Articulatory plausibility / stream fitness
# ---------------------------------------------------------------------------

def duration_bounds(syllables: int, tau_song: float) -> tuple[float, float]:
    """Return ``(min_dur, max_dur)`` in seconds for a word with N syllables."""
    s = max(1, int(syllables))
    min_d = min(0.45, 0.05 + 0.10 * (s - 1))
    max_d = min(1.60, max(0.55, 0.55 + 0.35 * s))
    # Keep bounds loosely coupled to the song's pace.
    scale = max(0.75, min(1.35, tau_song / 0.27))
    return min_d * scale, max_d * scale


def duration_penalties(
    spans: list[WordSpan],
    words: list[str],
    syllables: list[int],
    tau_song: float = 0.27,
) -> tuple[float, float]:
    """Return (mean violation ratio, repeated-word duration imbalance)."""
    from .textutil import normalize_lexical

    n = max(1, len(words))
    viol = 0.0
    missing = 0.0
    for w, span, syl in zip(words, spans, syllables):
        if span.start_sec is None or span.end_sec is None:
            missing += 1.0
            continue
        d = max(0.0, span.end_sec - span.start_sec)
        lo, hi = duration_bounds(syl, tau_song)
        if d < lo:
            viol += (lo - d) / max(lo, 1e-6)
        elif d > hi:
            viol += (d - hi) / max(hi, 1e-6)
    violation = (viol + missing) / n

    # Duration balance across repeated words in the same line.
    buckets: dict[str, list[float]] = {}
    for w, span, _ in zip(words, spans, syllables):
        if span.start_sec is None or span.end_sec is None:
            continue
        key = normalize_lexical(w)
        buckets.setdefault(key, []).append(max(0.0, span.end_sec - span.start_sec))
    balance = 0.0
    groups = 0
    for key, vals in buckets.items():
        if len(vals) < 2:
            continue
        lo = max(1e-3, min(vals))
        hi = max(vals)
        ratio = hi / lo
        if ratio > 1.5:
            balance += (ratio - 1.5) / 1.5
            groups += 1
    if groups:
        balance = balance / groups
    return float(violation), float(balance)


def compute_fitness(pa: PhraseAlignment, preferred_stream: str | None = None) -> float:
    """Higher is better: null-normalised CTC margin minus plausibility losses."""
    fit = pa.margin_per_symbol
    fit -= 0.55 * pa.violation
    fit -= 0.60 * pa.balance_penalty
    if preferred_stream and pa.stream == preferred_stream:
        fit += 0.04
    return float(fit)


# ---------------------------------------------------------------------------
# Articulatory rebalancing of raw Viterbi word spans
# ---------------------------------------------------------------------------

def rebalance_spans(
    times: list[tuple[float | None, float | None]],
    tokens: list[str],
    syllables: list[int],
    tau_song: float,
    window_start: float,
    window_end: float,
) -> tuple[list[tuple[float, float]], int]:
    """Fill missing spans and gently enforce articulatory min/max durations.

    Returns ``(spans, n_adjustments)``.  Spans stay inside ``[window_start,
    window_end]`` and are monotonic non-overlapping.
    """
    n = len(tokens)
    if n == 0:
        return [], 0
    starts: list[float] = []
    ends: list[float] = []
    for i, (s, e) in enumerate(times):
        if s is None or e is None or e <= s:
            starts.append(float("nan"))
            ends.append(float("nan"))
        else:
            starts.append(float(max(window_start, s)))
            ends.append(float(min(window_end, e)))

    # Fill missing durations between neighbours.
    valid_idx = [i for i in range(n) if math.isfinite(starts[i]) and math.isfinite(ends[i])]
    if not valid_idx:
        # No frames assigned at all: distribute uniformly across the window.
        span = max(0.05 * n, min(window_end - window_start, 0.22 * n))
        base = window_start
        for i in range(n):
            starts[i] = base + span * i / n
            ends[i] = base + span * (i + 1) / n
        valid_idx = list(range(n))
    # Leading missing
    for i in range(0, valid_idx[0]):
        nxt = starts[valid_idx[0]]
        prev = window_start
        block = max(0.04, nxt - prev)
        k = valid_idx[0]
        for j in range(i, k):
            starts[j] = prev + block * (j - i) / max(1, k - i)
            ends[j] = prev + block * (j - i + 1) / max(1, k - i)
    # Trailing missing
    last = valid_idx[-1]
    for i in range(last + 1, n):
        prev = ends[last] if i == last + 1 else ends[i - 1]
        ends[i] = min(window_end, max(prev + 0.04, prev + 0.08))
        starts[i] = min(prev, ends[i] - 0.01)
        if starts[i] < window_start:
            starts[i] = window_start
    # Interior missing
    for idx_pos in range(len(valid_idx) - 1):
        a = valid_idx[idx_pos]
        b = valid_idx[idx_pos + 1]
        if b - a <= 1:
            continue
        lo = ends[a]
        hi = starts[b]
        k = b - a - 1
        block = max(0.03 * k, hi - lo)
        for m in range(k):
            j = a + 1 + m
            starts[j] = lo + block * m / k
            ends[j] = lo + block * (m + 1) / k

    adjustments = 0
    # Enforce monotonicity first (forward pass).
    prev_end = window_start
    for i in range(n):
        s = max(starts[i], prev_end, window_start)
        e = max(ends[i], s + 0.01)
        if s != starts[i] or e != ends[i]:
            adjustments += 1
        starts[i], ends[i] = s, min(e, window_end)
        if ends[i] <= starts[i]:
            starts[i] = max(window_start, min(starts[i], window_end - 0.01))
            ends[i] = max(starts[i] + 0.01, min(window_end, starts[i] + 0.02))
        prev_end = ends[i]

    # Articulatory min/max (two passes, conservative).
    for _pass in range(2):
        for i in range(n):
            lo, hi = duration_bounds(syllables[i], tau_song)
            d = ends[i] - starts[i]
            if d < lo - 1e-9:
                need = lo - d
                # 1) borrow from gap before
                prev_e = ends[i - 1] if i > 0 else window_start
                gap_prev = starts[i] - prev_e
                take = min(need, max(0.0, gap_prev))
                starts[i] -= take
                need -= take
                # 2) borrow from gap after
                next_s = starts[i + 1] if i + 1 < n else window_end
                gap_next = next_s - ends[i]
                take = min(need, max(0.0, gap_next))
                ends[i] += take
                need -= take
                # 3) steal from next word above its minimum (respect window)
                j = i + 1
                while need > 1e-9 and j < n:
                    j_lo, _ = duration_bounds(syllables[j], tau_song)
                    slack = (ends[j] - starts[j]) - j_lo
                    if slack > 1e-9:
                        take = min(need, slack)
                        starts[j] += take
                        ends[i] += take
                        need -= take
                    j += 1
                if need > 1e-9 and i == n - 1:
                    ends[i] = min(window_end, ends[i] + need)
                    if ends[i] - starts[i] < lo - 1e-9:
                        starts[i] = max(window_start, ends[i] - lo)
                adjustments += 1
            elif d > hi + 1e-9:
                new_end = starts[i] + hi
                next_s = starts[i + 1] if i + 1 < n else window_end + 1.0
                if new_end <= next_s + 1e-9:
                    ends[i] = max(new_end, starts[i] + 0.01)
                    adjustments += 1
        # Re-monotonize after modifications.
        prev_end = window_start
        for i in range(n):
            if starts[i] < prev_end:
                starts[i] = prev_end
            if ends[i] <= starts[i]:
                ends[i] = min(window_end, starts[i] + 0.01)
                if ends[i] <= starts[i]:
                    starts[i] = max(window_start, ends[i] - 0.01)
            prev_end = ends[i]

    # Final clip and guarantee positive duration.
    out: list[tuple[float, float]] = []
    prev = window_start
    for i in range(n):
        s = max(window_start, min(starts[i], window_end - 0.01))
        e = min(window_end, max(ends[i], s + 0.01))
        s = max(s, prev)
        if s >= window_end:
            s = max(window_start, window_end - 0.01)
        e = max(e, min(window_end, s + 0.01))
        if e <= s:
            e = min(window_end, s + 0.01)
            if e <= s:
                s = max(window_start, e - 0.01)
        out.append((float(s), float(e)))
        prev = e
    return out, int(adjustments)
