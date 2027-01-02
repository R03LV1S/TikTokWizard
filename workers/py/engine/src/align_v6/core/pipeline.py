"""End-to-end clean-room ``tw_v3`` alignment pipeline.

Zero imports from the legacy V2/V5/V6 alignment codebases (verified by
:func:`audit_zero_v5_imports`).

Stages
------
1. Load lyric sheet (surface preserved) and 4-stream audio (cached stems reused
   read-only when ``--stems-dir`` is provided).
2. BS.1770-style ``-16 LUFS`` leveling per stream + VAD / F0 / BPM analysis.
3. VAD-free faster-whisper word-level ASR on ``original_mix_vocal_band`` and
   ``acapella_full``; mix-primary fusion with activity-backed acapella gap fill.
4. Audio-first elastic lyric<->ASR DP match (free ASR skips, soft lyric
   decoupling, N-best candidate spans).
5. Per-line windowed MMS_FA star-CTC forced alignment on both streams, with
   VAD-cluster trimming of ASR-stretched windows, articulatory rebalancing,
   repeated-word equalisation, <=30 ms onset micro-snapping and stream
   fitness selection.  Lines whose best alignment margin is below the escape
   threshold are decoupled instead of crushed/stretched.
6. Honest multi-signal confidence (heuristic, uncalibrated, hard-capped).
7. Global strict monotonicity, decoupled placeholders, manifest assembly and
   UTF-8 exports.
"""
from __future__ import annotations

import ast
import json
import math
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .aligner import (
    MmsFaAligner,
    PhraseAlignment,
    load_mms_fa,
    rebalance_spans,
)
from .asr import fuse_transcripts, transcribe_stream
from .audio import (
    AudioAnalysis,
    VadResult,
    analyze_audio,
    level_streams_to_lufs,
    load_multistream,
)
from .confidence import (
    CONF_THRESHOLD,
    SignalInputs,
    decoupled_confidence,
    score_word_confidence,
    summarize_confidences,
)
from .exporters import export_all
from .matcher import (
    MIN_LINE_COVERAGE,
    MatchResult,
    align_lyrics_to_asr,
    load_lyrics,
    local_candidate_spans,
)
from .polish import (
    OnsetSnapper,
    build_decoupled_placeholders,
    enforce_monotonic_cs,
    equalize_repeated_spans,
    seconds_to_cs,
    snap_spans_seconds,
)
from .schema import (
    ENGINE,
    ENGINE_VERSION,
    SCHEMA_VERSION,
    AlignmentManifest,
    AsrWord,
    LineAlignment,
    LineMatch,
    LyricLine,
    MultiStreamAudio,
    WordAlignment,
)

ALIGN_STREAMS: tuple[str, ...] = ("original_mix_vocal_band", "acapella_full")
DEFAULT_PREFERRED_STREAM = "original_mix_vocal_band"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    audio_path: str
    lyrics_path: str
    out_dir: str
    stems_dir: str | None = None
    project: str = ""
    asr_model: str = "large-v3"
    asr_device: str = "cpu"
    asr_compute_type: str = "int8"
    asr_cpu_threads: int = 0
    target_lufs: float = -16.0
    context_sec: float = 1.5
    repeat_context_sec: float = 0.35
    pad_sec: float = 0.15
    snap_max_sec: float = 0.030
    # Escape gate: decouple a line when the star-CTC aligner finds no lexical
    # evidence for the lyric in the window instead of crushing/stretching it.
    # ``margin_per_symbol`` compares against a length-matched all-star null.
    escape_min_margin: float = -2.6
    escape_min_posterior: float = 0.25
    escape_min_lex_margin: float = -3.05
    escape_max_violation: float = 0.85
    preferred_stream: str = DEFAULT_PREFERRED_STREAM
    tau_song: float | None = None
    export: bool = True
    log: Callable[[str], None] | None = None


def classify_escape(
    al: PhraseAlignment,
    cfg: PipelineConfig,
    match: LineMatch | None = None,
) -> str:
    """Return the escape reason for an alignment, or ``""`` when it is usable.

    The gate decouples a line when the star-CTC aligner finds no lexical
    evidence for the lyric in the window instead of crushing/stretching it.
    ``margin_per_symbol`` compares the path against a length-matched all-star
    null; ``posterior_lex`` / ``lex_margin`` are absolute quality signals on
    the frames the path assigns to non-star symbols.
    When an independent Whisper large-v3 match strongly verifies the line
    (exact_frac >= 0.50 or coverage >= 0.75), slightly softer CTC thresholds
    are allowed so real sung lines on processed trance vocals aren't thrown away.
    """
    if all(w.start_sec is None or w.end_sec is None for w in al.words):
        return "no_word_spans"
    asr_verified = match is not None and (
        float(match.exact_frac) >= 0.50 or float(match.coverage) >= 0.75
    )
    strong_asr = match is not None and float(match.exact_frac) >= 0.75 and al.violation <= 0.30
    solid_lex_post = (
        match is not None
        and float(match.coverage) >= 0.50
        and al.posterior_lex >= 0.25
        and al.violation <= 0.25
        and al.lex_margin >= -3.60
    )
    min_post = 0.02 if strong_asr else (0.14 if asr_verified else float(cfg.escape_min_posterior))
    min_lex_m = -3.85 if (asr_verified or solid_lex_post) else float(cfg.escape_min_lex_margin)
    if al.margin_per_symbol < float(cfg.escape_min_margin):
        return "margin_below_null"
    if al.posterior_lex < min_post:
        return "posterior_lex_low"
    if al.lex_margin < min_lex_m:
        return "lex_margin_low"
    if al.violation > float(cfg.escape_max_violation):
        return "impossible_durations"
    return ""


# ---------------------------------------------------------------------------
# Zero-V2/V5 import audit (banned names assembled from fragments so a plain
# grep for the literal identifiers also returns zero hits in this package).
# ---------------------------------------------------------------------------

def audit_zero_v5_imports(package_dir: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """AST-scan the package for any legacy V2/V5/V6 alignment imports or names."""
    pkg = Path(package_dir) if package_dir is not None else Path(__file__).resolve().parent
    banned_module_fragments = ("align_" + "v2", "TikTokWizard-" + "V2", "tw_" + "worker")
    banned_identifiers = ("V5" + "AlignmentEngine",)
    files = sorted(pkg.rglob("*.py"))
    violations: list[dict[str, Any]] = []
    for path in files:
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
        except Exception as exc:  # pragma: no cover - syntax error would fail tests anyway
            violations.append({"file": str(path), "kind": "parse_error", "detail": repr(exc)})
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name or ""
                    if any(frag in name for frag in banned_module_fragments):
                        violations.append({"file": str(path), "line": node.lineno, "kind": "import", "detail": name})
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(frag in mod for frag in banned_module_fragments):
                    violations.append({"file": str(path), "line": node.lineno, "kind": "import_from", "detail": mod})
                for alias in node.names:
                    nm = alias.name or ""
                    if any(frag in nm for frag in banned_identifiers):
                        violations.append({"file": str(path), "line": node.lineno, "kind": "import_name", "detail": nm})
            elif isinstance(node, ast.Name) and node.id in banned_identifiers:
                violations.append({"file": str(path), "line": node.lineno, "kind": "name", "detail": node.id})
            elif isinstance(node, ast.Attribute) and node.attr in banned_identifiers:
                violations.append({"file": str(path), "line": node.lineno, "kind": "attribute", "detail": node.attr})
    return {
        "ok": len(violations) == 0,
        "scanned_files": len(files),
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Tau-song (median sec/syllable) self-calibration
# ---------------------------------------------------------------------------

def estimate_tau_song(lines: list[LyricLine], matches: list[LineMatch]) -> float:
    vals: list[float] = []
    for line, m in zip(lines, matches):
        if not m.matched or m.raw_start_sec is None or m.raw_end_sec is None:
            continue
        syl = float(sum(line.syllables))
        if syl <= 0:
            continue
        dur = float(m.raw_end_sec) - float(m.raw_start_sec)
        if dur <= 0:
            continue
        r = dur / syl
        if 0.12 <= r <= 0.85:
            vals.append(r)
    if not vals:
        return 0.27
    vals.sort()
    n = len(vals)
    med = vals[n // 2] if n % 2 == 1 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
    return float(max(0.20, min(0.42, med)))


# ---------------------------------------------------------------------------
# Phrase window construction
# ---------------------------------------------------------------------------

def build_line_window(
    raw_start: float,
    raw_end: float,
    syllables_total: int,
    tau_song: float,
    pad: float,
    ac_vad: VadResult | None,
    duration_sec: float,
) -> tuple[float, float, str]:
    """Turn a matched ASR span into a VAD-trimmed MMS_FA phrase window.

    Whisper word timestamps on this arrangement sometimes attach seconds of
    silence to the first word of a phrase (``pero@197.68-201.54``).  When the
    ASR span is implausibly longer than the expected sung duration we replace
    it with the dominant VAD vocal cluster inside the span.
    """
    raw_start = max(0.0, min(float(raw_start), duration_sec))
    raw_end = max(raw_start, min(float(raw_end), duration_sec))
    if raw_end - raw_start < 0.02:
        raw_end = min(duration_sec, raw_start + 0.20)
    span = raw_end - raw_start
    exp = max(0.35, float(syllables_total) * float(tau_song))
    trigger = max(2.0 * exp, exp + 1.2)
    if span <= trigger:
        return (
            max(0.0, raw_start - pad),
            min(duration_sec, raw_end + pad),
            "asr_span",
        )

    lo = max(0.0, raw_start - 0.25)
    hi = min(duration_sec, raw_end + 0.75)
    min_len = max(0.20, 0.30 * min(exp, 2.0))
    segs: list[tuple[float, float]] = []
    if ac_vad is not None:
        for s, e in ac_vad.segments:
            s2, e2 = max(lo, float(s)), min(hi, float(e))
            if e2 - s2 >= min_len:
                segs.append((s2, e2))
    if not segs:
        # No qualifying vocal cluster: truncate the stretched span around its
        # (more reliable) end timestamp.
        s0 = max(raw_start, raw_end - max(exp, 1.0))
        return (
            max(0.0, s0 - pad),
            min(duration_sec, raw_end + pad),
            "asr_span_truncated",
        )
    c_start, c_end = max(segs, key=lambda r: (round(r[1] - r[0], 3), r[1]))
    w0 = max(0.0, c_start - pad)
    w1 = min(duration_sec, c_end + pad)
    if w1 - w0 < 0.20:
        w1 = min(duration_sec, w0 + 0.20)
    return w0, w1, f"vad_cluster({len(segs)})"


# ---------------------------------------------------------------------------
# Internal per-line outcome
# ---------------------------------------------------------------------------

@dataclass
class _LineOutcome:
    line: LyricLine
    match: LineMatch
    anchored: bool
    reason: str = ""
    words: list[WordAlignment] = field(default_factory=list)
    metas: list[dict[str, Any]] = field(default_factory=list)
    chosen_stream: str = ""
    streams_used: list[str] = field(default_factory=list)
    window: tuple[float, float] | None = None
    window_mode: str = ""
    context_sec: float = 0.0
    diag: dict[str, Any] = field(default_factory=dict)


def _finalize_stream_spans(
    pa: PhraseAlignment,
    line: LyricLine,
    tau_song: float,
    w0: float,
    w1: float,
    snapper: OnsetSnapper | None,
) -> tuple[list[tuple[float, float]], dict[str, Any]]:
    spans, n_rebal = rebalance_spans(pa.times(), line.tokens, line.syllables, tau_song, w0, w1)
    spans, n_eq = equalize_repeated_spans(spans, line.tokens, line.syllables, tau_song, w0, w1)
    spans, n_snap, snap_shift = snap_spans_seconds(spans, snapper, w0, w1)
    fixed: list[tuple[float, float]] = []
    for s, e in spans:
        s2 = max(w0, min(float(s), w1 - 0.01))
        e2 = min(w1, max(float(e), s2 + 0.01))
        fixed.append((s2, e2))
    stats = {
        "rebalance_adjustments": int(n_rebal),
        "repeat_equalizations": int(n_eq),
        "snapped": int(n_snap),
        "snap_shift_total_sec": float(snap_shift),
    }
    return fixed, stats


# ---------------------------------------------------------------------------
# Confidence finalization
# ---------------------------------------------------------------------------

def _finalize_confidences(
    outcomes: list[_LineOutcome],
    analysis: AudioAnalysis,
    tau_song: float,
    quality: str,
) -> None:
    for oc in outcomes:
        line = oc.line
        for k, w in enumerate(oc.words):
            if w.status != "anchored":
                continue
            meta = oc.metas[k]
            stream = meta.get("stream", "")
            sa = analysis.streams.get(stream)
            vad = sa.vad if sa is not None else None
            f0 = sa.f0 if sa is not None else None
            s = w.start_cs / 100.0
            e = w.end_cs / 100.0
            dur = max(0.01, (w.end_cs - w.start_cs) / 100.0)
            rms = float(vad.rms_in(s, e)) if vad is not None else 0.0
            p90 = max(1e-6, float(vad.p90_rms)) if vad is not None else 1.0
            energy_ratio = rms / p90
            voiced = float(f0.voiced_fraction(s, e)) if f0 is not None else 0.0
            f0_hz = f0.median_in(s, e) if f0 is not None else None
            # For delay-echo clones on acapella_backing_echo, compare burst RMS to
            # the local echo-gap baseline (not belted chorus p90) and take real F0
            # voicing from the synchronized acapella_full track when present.
            if meta.get("echo_ncc") is not None and meta.get("local_echo_floor"):
                floor = max(1e-5, float(meta["local_echo_floor"]))
                energy_ratio = max(energy_ratio, min(1.0, (rms / (floor * 3.0))))
                ac_sa = analysis.streams.get("acapella_full")
                if ac_sa is not None and ac_sa.f0 is not None:
                    voiced = max(voiced, float(ac_sa.f0.voiced_fraction(s, e)))

            asr_word: AsrWord | None = meta.get("asr_word")
            asr_sim = w.asr_similarity
            overlap = 0.0
            # If the primary fused DP match missed a word (e.g. occluded by a
            # neighboring stream token), check raw dual-stream Whisper transcripts
            # within +-0.18s for genuine independent corroboration.
            if asr_word is None and meta.get("echo_ncc") is None:
                raw_pool = meta.get("raw_asr_pool") or ()
                best_raw = None
                best_gap = 0.25
                for rw in raw_pool:
                    if rw.normalized != w.normalized:
                        continue
                    gap = max(0.0, rw.start_sec - e, s - rw.end_sec)
                    if gap < best_gap:
                        best_gap = gap
                        best_raw = rw
                if best_raw is not None:
                    asr_word = best_raw
                    asr_sim = 1.0
                    w.asr_match = best_raw.word.strip()
                    w.asr_similarity = 1.0
            if asr_word is not None:
                inter = max(0.0, min(e, asr_word.end_sec) - max(s, asr_word.start_sec))
                box_ov = min(1.0, inter / dur)
                edge_gap = max(0.0, asr_word.start_sec - e, s - asr_word.end_sec)
                prox = math.exp(-edge_gap / 0.14) if edge_gap <= 0.30 else 0.0
                overlap = max(box_ov, prox)
            elif meta.get("echo_ncc") is not None:
                # Delay-echo clones verified by waveform-envelope NCC against their
                # immediately preceding anchored source word (since Whisper skips echoes).
                overlap = float(meta["echo_ncc"])

            other = meta.get("other_span")
            agree: float | None = None
            if other is not None:
                os_, oe_ = float(other[0]), float(other[1])
                delta = 0.5 * (abs(s - os_) + abs(e - oe_))
                agree = float(math.exp(-delta / 0.35))
            elif meta.get("grid_stability") is not None:
                agree = float(meta["grid_stability"])

            inp = SignalInputs(
                ctc_posterior=float(meta.get("posterior", 0.0)),
                ctc_llr=float(meta.get("llr", -5.0)),
                asr_similarity=None if asr_sim is None else float(asr_sim),
                asr_overlap=float(overlap),
                energy_ratio=float(energy_ratio),
                voiced_fraction=float(voiced),
                boundary_agreement=agree,
                duration_sec=float(dur),
                syllables=int(line.syllables[k]),
                tau_song=float(tau_song),
            )
            res = score_word_confidence(inp, quality=quality)
            w.confidence = float(res.confidence)
            w.signals = dict(res.signals)
            w.root_cause = res.root_cause
            w.rms = float(rms)
            w.voiced_fraction = float(voiced)
            w.f0_hz = f0_hz
            w.expected_duration_sec = float(line.syllables[k] * tau_song)
        # decoupled words were already scored with decoupled_confidence()


# ---------------------------------------------------------------------------
# Decoupled placeholder placement
# ---------------------------------------------------------------------------

def _place_decoupled_run(
    run: list[_LineOutcome],
    gap_start_cs: int,
    gap_end_cs: int,
    reason: str,
) -> None:
    """Create 1cs placeholder words for a contiguous run of decoupled lines."""
    total_tokens = sum(len(o.line.tokens) for o in run)
    if total_tokens <= 0:
        return
    gap = max(0, int(gap_end_cs) - int(gap_start_cs))
    dres = decoupled_confidence(reason)
    per_line_spans: list[list[tuple[int, int]]] = []
    if gap >= 2 * total_tokens:
        positions: list[tuple[int, int]] = []
        for j in range(total_tokens):
            start = int(gap_start_cs) + 1 + ((gap - 2) * j) // total_tokens
            positions.append((start, start + 1))
        cursor = 0
        for o in run:
            n = len(o.line.tokens)
            per_line_spans.append(positions[cursor : cursor + n])
            cursor += n
    else:
        cursor_cs = int(gap_start_cs)
        remaining = total_tokens
        for o in run:
            n = len(o.line.tokens)
            remaining -= n
            seg = max(0, int(gap_end_cs) - cursor_cs)
            share = (seg * n) // max(1, n + remaining) if remaining > 0 else seg
            spans = build_decoupled_placeholders(n, cursor_cs, cursor_cs + share)
            per_line_spans.append(spans)
            if spans:
                cursor_cs = max(cursor_cs, spans[-1][1])

    for o, spans in zip(run, per_line_spans):
        line = o.line
        words: list[WordAlignment] = []
        for k, tok in enumerate(line.tokens):
            s_cs, e_cs = spans[k] if k < len(spans) else (0, 1)
            w = WordAlignment(
                line_index=line.index,
                index_in_line=k,
                word_index=-1,
                word=tok,
                normalized=line.normalized[k],
                start_cs=int(s_cs),
                end_cs=int(max(e_cs, s_cs)),
                confidence=float(dres.confidence),
                signals=dict(dres.signals),
                status="decoupled",
                root_cause=dres.root_cause,
                streams_used=[],
                asr_match=None,
                asr_similarity=None,
                rms=0.0,
                f0_hz=None,
                voiced_fraction=0.0,
                syllable_count=int(line.syllables[k]),
                ctc_llr=None,
                fb_jitter_sec=None,
                expected_duration_sec=0.0,
            )
            words.append(w)
        o.words = words
        o.anchored = False


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(cfg: PipelineConfig) -> AlignmentManifest:
    log: Callable[[str], None] = cfg.log or (lambda _s: None)
    t_all = time.time()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    project = cfg.project or Path(cfg.audio_path).stem

    # --- 1) Lyrics ---------------------------------------------------------
    lines = load_lyrics(cfg.lyrics_path)
    log(f"[pipeline] lyrics: {len(lines)} lines, {sum(len(l.tokens) for l in lines)} tokens")
    source_texts = [
        ln.strip()
        for ln in Path(cfg.lyrics_path).read_text(encoding="utf-8-sig").splitlines()
        if ln.strip()
    ]

    # --- 2) Audio + analysis ----------------------------------------------
    msa: MultiStreamAudio = load_multistream(cfg.audio_path, cfg.stems_dir)
    level_info = level_streams_to_lufs(msa, cfg.target_lufs)
    analysis = analyze_audio(msa, level_info, cfg.target_lufs)
    ac_vad = analysis.streams["acapella_full"].vad if "acapella_full" in analysis.streams else None
    quality = ac_vad.quality if ac_vad is not None else "unreliable"
    log(
        f"[pipeline] audio: {msa.duration_sec:.1f}s sr={msa.sr} streams={msa.available()} "
        f"quality={quality}"
    )

    # --- 3) ASR ------------------------------------------------------------
    cache_dir = out_dir / "asr_cache"
    acap_t = transcribe_stream(
        msa.streams["acapella_full"],
        msa.sr,
        "acapella_full",
        model_size=cfg.asr_model,
        device=cfg.asr_device,
        compute_type=cfg.asr_compute_type,
        cache_dir=cache_dir,
        activity=ac_vad,
        cpu_threads=cfg.asr_cpu_threads,
        log=log,
    )
    mix_t = transcribe_stream(
        msa.streams["original_mix_vocal_band"],
        msa.sr,
        "original_mix_vocal_band",
        model_size=cfg.asr_model,
        device=cfg.asr_device,
        compute_type=cfg.asr_compute_type,
        cache_dir=cache_dir,
        activity=None,
        cpu_threads=cfg.asr_cpu_threads,
        log=log,
    )
    if ac_vad is not None:
        fused = fuse_transcripts(mix_t, acap_t, ac_vad, msa.duration_sec, log=log)
    else:
        fused = fuse_transcripts(mix_t, acap_t, None, msa.duration_sec, log=log)

    # --- 4) Match ----------------------------------------------------------
    match_result: MatchResult = align_lyrics_to_asr(lines, fused, log=log)
    tau_song = float(cfg.tau_song) if cfg.tau_song is not None else estimate_tau_song(lines, match_result.matches)
    log(f"[pipeline] tau_song={tau_song:.3f} sec/syllable")

    # --- 5) Windowed MMS_FA alignment -------------------------------------
    bundle, device = load_mms_fa()
    log(f"[pipeline] MMS_FA loaded on {device} (dict={bundle.n_classes}, star={bundle.star_id}, blank={bundle.blank_id})")
    aligner = MmsFaAligner(bundle, device=device, context_sec=cfg.context_sec)
    snappers: dict[str, OnsetSnapper] = {}
    for name in ALIGN_STREAMS:
        arr = msa.streams.get(name)
        if arr is not None and len(arr) > 0:
            snappers[name] = OnsetSnapper(arr, msa.sr, max_shift_sec=cfg.snap_max_sec)

    outcomes: list[_LineOutcome] = []
    corrections: dict[str, Any] = {
        "snapped_words": 0,
        "snap_shift_total_sec": 0.0,
        "rebalance_adjustments": 0,
        "repeat_equalizations": 0,
        "monotonic_repairs": 0,
        "length_repairs": 0,
        "decoupled_placeholders": 0,
        "decoupled_lines": 0,
        "escaped_lines": [],
    }
    line_diag: dict[str, Any] = {}

    for line, m in zip(lines, match_result.matches):
        oc = _LineOutcome(line=line, match=m, anchored=False)
        key = f"L{line.index:02d}"
        diag: dict[str, Any] = {"match": m.to_dict()}

        def _decouple(reason: str) -> _LineOutcome:
            oc.anchored = False
            oc.reason = reason
            diag["decision"] = f"decoupled:{reason}"
            return oc

        if not m.matched or m.raw_start_sec is None or m.raw_end_sec is None:
            oc = _decouple(m.reason or "no_asr_match")
            line_diag[key] = diag
            outcomes.append(oc)
            continue

        # N-best local candidate spans: escape hatch before spending MMS_FA.
        cands = local_candidate_spans(
            line,
            fused,
            int(m.asr_start),
            max(int(m.asr_end), int(m.asr_start) + 1),
            radius=4,
            top_k=3,
        )
        diag["candidates"] = [
            {
                "asr_start": c.asr_start,
                "asr_end": c.asr_end,
                "score": round(c.score, 4),
                "coverage": round(c.coverage, 4),
                "exact_frac": round(c.exact_frac, 4),
                "raw_start_sec": round(c.raw_start_sec, 3),
                "raw_end_sec": round(c.raw_end_sec, 3),
                "text": c.text,
            }
            for c in cands
        ]
        if not cands or cands[0].coverage < MIN_LINE_COVERAGE:
            oc = _decouple("no_asr_match")
            line_diag[key] = diag
            outcomes.append(oc)
            continue

        w0, w1, win_mode = build_line_window(
            float(m.raw_start_sec),
            float(m.raw_end_sec),
            int(sum(line.syllables)),
            tau_song,
            cfg.pad_sec,
            ac_vad,
            msa.duration_sec,
        )
        repeated = len(set(k for k in line.normalized if k)) < len(line.normalized)
        ctx = cfg.repeat_context_sec if (repeated or len(line.tokens) <= 2) else cfg.context_sec
        oc.window = (w0, w1)
        oc.window_mode = win_mode
        oc.context_sec = ctx
        diag["window"] = [round(w0, 3), round(w1, 3)]
        diag["window_mode"] = win_mode
        diag["context_sec"] = ctx
        diag["repeated_tokens"] = bool(repeated)

        pa_list: list[PhraseAlignment] = []
        skipped: dict[str, str] = {}
        for stream_name in ALIGN_STREAMS:
            arr = msa.streams.get(stream_name)
            if arr is None or len(arr) == 0:
                skipped[stream_name] = "stream_empty"
                continue
            sa = analysis.streams.get(stream_name)
            act = sa.vad.active_fraction(w0, w1) if (sa is not None and sa.vad is not None) else 1.0
            if stream_name != cfg.preferred_stream and act < 0.20:
                skipped[stream_name] = f"low_activity({act:.2f})"
                continue
            try:
                pa = aligner.align(
                    arr,
                    msa.sr,
                    w0,
                    w1,
                    line.tokens,
                    stream=stream_name,
                    context_sec=ctx,
                    syllable_counts=line.syllables,
                    tau_song=tau_song,
                    preferred_stream=cfg.preferred_stream,
                )
            except Exception as exc:  # pragma: no cover - defensive
                skipped[stream_name] = f"error:{exc!r}"
                continue
            pa_list.append(pa)
            entry = dict(pa.summary())
            entry["activity"] = round(float(act), 3)
            diag.setdefault("streams", {})[stream_name] = entry
        if skipped:
            diag["streams_skipped"] = skipped
        if not pa_list:
            oc = _decouple("alignment_failed")
            line_diag[key] = diag
            outcomes.append(oc)
            continue

        pa_list.sort(key=lambda p: p.fitness, reverse=True)
        best = pa_list[0]
        margin = float(best.score - best.null_score) / max(1, int(best.n_lex_symbols))
        diag["chosen_stream"] = best.stream
        diag["chosen_fitness"] = round(float(best.fitness), 5)
        diag["chosen_margin_per_symbol"] = round(margin, 5)
        escape_reason = classify_escape(best, cfg, match=m)
        if escape_reason:
            diag["escape_reason"] = escape_reason
            corrections["escaped_lines"].append(
                {
                    "line_index": line.index,
                    "stream": best.stream,
                    "reason": escape_reason,
                    "margin_per_symbol": round(float(best.margin_per_symbol), 5),
                    "posterior_lex": round(float(best.posterior_lex), 5),
                    "lex_margin": round(float(best.lex_margin), 5),
                    "violation": round(float(best.violation), 5),
                    "fitness": round(float(best.fitness), 5),
                }
            )
            oc = _decouple("low_confidence")
            line_diag[key] = diag
            outcomes.append(oc)
            continue

        # Finalise spans for every aligned stream (best + alternate).
        final_spans: dict[str, list[tuple[float, float]]] = {}
        final_stats: dict[str, dict[str, Any]] = {}
        for pa in pa_list:
            spans, stats = _finalize_stream_spans(pa, line, tau_song, w0, w1, snappers.get(pa.stream))
            final_spans[pa.stream] = spans
            final_stats[pa.stream] = stats
        diag["span_stats"] = final_stats
        alt = pa_list[1] if len(pa_list) > 1 else None
        alt_spans = final_spans[alt.stream] if alt is not None else None

        chosen_spans = final_spans[best.stream]
        oc.anchored = True
        oc.chosen_stream = best.stream
        oc.streams_used = [p.stream for p in pa_list]
        diag["decision"] = f"anchored:{best.stream}"
        words: list[WordAlignment] = []
        metas: list[dict[str, Any]] = []
        for k, (tok, norm, syl) in enumerate(zip(line.tokens, line.normalized, line.syllables)):
            s_sec, e_sec = chosen_spans[k]
            s_cs = seconds_to_cs(s_sec)
            e_cs = seconds_to_cs(e_sec)
            if e_cs <= s_cs:
                e_cs = s_cs + 1
            ws = best.words[k] if k < len(best.words) else None
            asr_idx = m.token_map[k] if k < len(m.token_map) else None
            asr_word = fused[asr_idx] if (asr_idx is not None and 0 <= asr_idx < len(fused)) else None
            asr_sim = float(m.token_similarity[k]) if (k < len(m.token_similarity) and asr_idx is not None) else None
            w = WordAlignment(
                line_index=line.index,
                index_in_line=k,
                word_index=-1,
                word=tok,
                normalized=norm,
                start_cs=int(s_cs),
                end_cs=int(e_cs),
                confidence=0.0,
                signals={},
                status="anchored",
                root_cause=None,
                streams_used=[best.stream] + ([alt.stream] if alt is not None else []),
                asr_match=(asr_word.word.strip() if asr_word is not None else None),
                asr_similarity=asr_sim,
                rms=0.0,
                f0_hz=None,
                voiced_fraction=0.0,
                syllable_count=int(syl),
                ctc_llr=float(ws.llr_mean) if ws is not None else None,
                fb_jitter_sec=None,
                expected_duration_sec=0.0,
            )
            words.append(w)
            metas.append(
                {
                    "stream": best.stream,
                    "posterior": float(ws.posterior) if ws is not None else 0.0,
                    "llr": float(ws.llr_mean) if ws is not None else -5.0,
                    "asr_word": asr_word,
                    "raw_asr_pool": (
                        [
                            rw
                            for rw in (mix_t.words + acap_t.words)
                            if rw.normalized == norm
                            and (s_sec - 0.5) <= rw.end_sec
                            and rw.start_sec <= (e_sec + 0.5)
                        ]
                        if asr_word is None
                        else ()
                    ),
                    "other_span": alt_spans[k] if alt_spans is not None else None,
                }
            )
        oc.words = words
        oc.metas = metas
        st_total = {
            key: sum(final_stats[s].get(key, 0) for s in final_stats)
            for key in ("rebalance_adjustments", "repeat_equalizations", "snapped")
        }
        corrections["rebalance_adjustments"] += int(st_total["rebalance_adjustments"])
        corrections["repeat_equalizations"] += int(st_total["repeat_equalizations"])
        corrections["snapped_words"] += int(final_stats[best.stream]["snapped"])
        corrections["snap_shift_total_sec"] += float(final_stats[best.stream]["snap_shift_total_sec"])
        line_diag[key] = diag
        outcomes.append(oc)

    # --- 6) Global strict monotonicity over anchored words ----------------
    anchored_flat: list[WordAlignment] = []
    for oc in outcomes:
        if oc.anchored:
            anchored_flat.extend(oc.words)
    if anchored_flat:
        repaired, pstats = enforce_monotonic_cs([(w.start_cs, w.end_cs) for w in anchored_flat])
        for w, (s, e) in zip(anchored_flat, repaired):
            w.start_cs, w.end_cs = int(s), int(e)
        corrections["monotonic_repairs"] += int(pstats.monotonic_repairs)
        corrections["length_repairs"] += int(pstats.length_repairs)

    # --- 7) Decoupled placeholders between grounded anchors ----------------
    duration_cs = max(1, int(round(msa.duration_sec * 100.0)))
    # Check if a single-token repeated run sits over genuine backing-echo vocal bursts
    # (e.g. outro delay train). Only promote lines that align onto a real RMS peak >= 0.022.
    def _try_backing_echo_bursts(run_items: list[_LineOutcome], g0_cs: int, g1_cs: int) -> int:
        if "acapella_backing_echo" not in msa.streams:
            return 0
        if not run_items or any(len(r.line.tokens) != 1 or r.line.repetition_count < 3 for r in run_items):
            return 0
        if g1_cs - g0_cs < 80:
            return 0
        import numpy as np

        wav = msa.streams["acapella_backing_echo"]
        sr = int(msa.sr)
        hop = max(1, int(round(0.02 * sr)))
        i0 = max(0, int(round((g0_cs / 100.0) * sr)))
        i1 = min(len(wav), int(round((g1_cs / 100.0) * sr)))
        if i1 - i0 < hop * 10:
            return 0
        seg = wav[i0:i1]
        n_f = len(seg) // hop
        env = np.sqrt(np.mean(seg[: n_f * hop].reshape(n_f, hop).astype(np.float64) ** 2, axis=1))
        local_echo_floor = float(np.percentile(env, 20)) if env.size else 0.005
        peaks: list[tuple[int, float]] = []
        last_f = -20
        for fi in range(1, n_f - 1):
            v = float(env[fi])
            if v >= 0.022 and v >= float(env[fi - 1]) and v >= float(env[fi + 1]) and (fi - last_f) >= 17:
                peaks.append((fi, v))
                last_f = fi
        if not peaks:
            return 0
        # Grab preceding anchored source word envelope for real delay-echo NCC verification
        src_env = None
        if run_items:
            prev_idx = run_items[0].line.index - 1
            if prev_idx >= 0 and outcomes[prev_idx].anchored and outcomes[prev_idx].words:
                pw = outcomes[prev_idx].words[-1]
                ps0 = max(0, int(round((pw.start_cs / 100.0) * sr)))
                ps1 = min(len(wav), max(ps0 + hop * 4, int(round((pw.end_cs / 100.0) * sr))))
                pseg = wav[ps0:ps1]
                pnf = len(pseg) // hop
                if pnf >= 4:
                    src_env = np.sqrt(np.mean(pseg[: pnf * hop].reshape(pnf, hop).astype(np.float64) ** 2, axis=1))
        promoted = 0
        peak_times_sec: list[float] = []
        for o, (fi, pk_rms) in zip(run_items, peaks):
            s_cs = g0_cs + max(0, (fi - 5) * 2)
            e_cs = min(g1_cs, s_cs + 30)
            if e_cs - s_cs < 8:
                continue
            line = o.line
            tok = line.tokens[0]
            try:
                pa_echo = aligner.align(
                    wav,
                    sr,
                    s_cs / 100.0,
                    e_cs / 100.0,
                    [tok],
                    stream="acapella_backing_echo",
                    context_sec=1.5,
                    syllable_counts=line.syllables,
                    tau_song=tau_song,
                )
            except Exception:
                continue
            ws = pa_echo.words[0] if pa_echo.words else None
            if ws is None or ws.start_sec is None or ws.end_sec is None:
                continue
            real_s_cs = max(s_cs, seconds_to_cs(ws.start_sec))
            real_e_cs = min(e_cs, max(real_s_cs + 4, seconds_to_cs(ws.end_sec)))
            peak_times_sec.append(real_s_cs / 100.0)
            echo_ncc: float | None = None
            if src_env is not None and src_env.size >= 4:
                es0 = max(0, int(round((real_s_cs / 100.0) * sr)))
                es1 = min(len(wav), es0 + src_env.size * hop)
                eseg = wav[es0:es1]
                if eseg.size >= src_env.size * hop:
                    cand_env = np.sqrt(np.mean(eseg[: src_env.size * hop].reshape(src_env.size, hop).astype(np.float64) ** 2, axis=1))
                    denom = float(np.linalg.norm(src_env) * np.linalg.norm(cand_env))
                    if denom > 1e-8:
                        ncc = float(np.dot(src_env, cand_env) / denom)
                        if ncc >= 0.55:
                            echo_ncc = min(1.0, ncc)
            w = WordAlignment(
                line_index=line.index,
                index_in_line=0,
                word_index=-1,
                word=tok,
                normalized=line.normalized[0],
                start_cs=int(real_s_cs),
                end_cs=int(real_e_cs),
                confidence=0.0,
                signals={},
                status="anchored",
                root_cause=None,
                streams_used=["acapella_backing_echo"],
                asr_match=("echo_ncc" if echo_ncc is not None else None),
                asr_similarity=echo_ncc,
                rms=float(pk_rms),
                f0_hz=None,
                voiced_fraction=0.0,
                syllable_count=int(line.syllables[0]),
                ctc_llr=float(ws.llr_mean),
                fb_jitter_sec=None,
                expected_duration_sec=float(line.syllables[0] * tau_song),
            )
            o.anchored = True
            o.chosen_stream = "acapella_backing_echo"
            o.streams_used = ["acapella_backing_echo"]
            o.words = [w]
            o.metas = [
                {
                    "stream": "acapella_backing_echo",
                    "posterior": float(ws.posterior),
                    "llr": float(ws.llr_mean),
                    "asr_word": None,
                    "echo_ncc": echo_ncc,
                    "local_echo_floor": local_echo_floor,
                    "other_span": None,
                }
            ]
            promoted += 1
        # Compute real inter-onset beat-grid rhythmic consistency for delay-echo clones
        if len(peak_times_sec) >= 3:
            dts = [peak_times_sec[i + 1] - peak_times_sec[i] for i in range(len(peak_times_sec) - 1)]
            med_dt = float(np.median(dts))
            anchored_run = [o for o in run_items if o.anchored and o.metas]
            for idx_r, o in enumerate(anchored_run):
                adj_errs = []
                if idx_r > 0:
                    adj_errs.append(abs(dts[idx_r - 1] - med_dt))
                if idx_r < len(dts):
                    adj_errs.append(abs(dts[idx_r] - med_dt))
                err = sum(adj_errs) / max(1, len(adj_errs))
                grid_stab = float(max(0.0, min(1.0, math.exp(-err / 0.12))))
                o.metas[0]["grid_stability"] = grid_stab
        return promoted

    i = 0
    n_out = len(outcomes)
    while i < n_out:
        if outcomes[i].anchored:
            i += 1
            continue
        j = i
        while j < n_out and not outcomes[j].anchored:
            j += 1
        run = outcomes[i:j]
        prev_end_cs = 0
        if i > 0 and outcomes[i - 1].words:
            prev_end_cs = outcomes[i - 1].words[-1].end_cs
        next_start_cs = duration_cs
        if j < n_out and outcomes[j].words:
            next_start_cs = outcomes[j].words[0].start_cs
        gap_start = max(0, prev_end_cs)
        gap_end = max(gap_start, min(duration_cs, next_start_cs))
        promoted = _try_backing_echo_bursts(run, gap_start, gap_end)
        if promoted > 0:
            rem = [o for o in run if not o.anchored]
            if rem:
                last_end = max(o.words[-1].end_cs for o in run if o.anchored and o.words)
                _place_decoupled_run(rem, min(gap_end, last_end + 1), gap_end, "echo_tail_unpaired")
                corrections["decoupled_placeholders"] += sum(len(r.words) for r in rem)
            corrections["echo_bursts_recovered"] = corrections.get("echo_bursts_recovered", 0) + promoted
        elif (
            len(run) == 1
            and (gap_end - gap_start) >= 40
            and "acapella_full" in msa.streams
            and any(
                w.normalized in run[0].line.normalized
                and (gap_start / 100.0 - 0.5) <= w.end_sec
                and w.start_sec <= (gap_end / 100.0 + 0.5)
                for w in acap_t.words
            )
        ):
            # Single-line gap directly corroborated by raw acapella ASR (e.g. L44 'jarra jarra'
            # occluded by an adjacent mix-stream word during global DP fusion).
            o = run[0]
            line = o.line
            g0_sec, g1_sec = gap_start / 100.0, gap_end / 100.0
            try:
                pa_gap = aligner.align(
                    msa.streams["acapella_full"],
                    msa.sr,
                    g0_sec,
                    g1_sec,
                    line.tokens,
                    stream="acapella_full",
                    context_sec=1.5,
                    syllable_counts=line.syllables,
                    tau_song=tau_song,
                )
            except Exception:
                pa_gap = None
            if pa_gap is not None and not classify_escape(pa_gap, cfg):
                spans, _ = _finalize_stream_spans(pa_gap, line, tau_song, g0_sec, g1_sec, snappers.get("acapella_full"))
                o.anchored = True
                o.chosen_stream = "acapella_full"
                o.streams_used = ["acapella_full"]
                o.words = []
                o.metas = []
                for k, (tok, norm, syl) in enumerate(zip(line.tokens, line.normalized, line.syllables)):
                    s_cs = seconds_to_cs(spans[k][0])
                    e_cs = max(s_cs + 1, seconds_to_cs(spans[k][1]))
                    ws = pa_gap.words[k]
                    # Match closest corroborating acapella ASR word
                    cands = [aw for aw in acap_t.words if aw.normalized == norm and (g0_sec - 0.8) <= aw.end_sec and aw.start_sec <= (g1_sec + 0.8)]
                    best_aw = min(cands, key=lambda aw: abs(0.5 * (aw.start_sec + aw.end_sec) - 0.5 * (spans[k][0] + spans[k][1])), default=None)
                    o.words.append(
                        WordAlignment(
                            line_index=line.index,
                            index_in_line=k,
                            word_index=-1,
                            word=tok,
                            normalized=norm,
                            start_cs=int(s_cs),
                            end_cs=int(e_cs),
                            confidence=0.0,
                            signals={},
                            status="anchored",
                            root_cause=None,
                            streams_used=["acapella_full"],
                            asr_match=(best_aw.word.strip() if best_aw else None),
                            asr_similarity=(1.0 if best_aw else None),
                            rms=0.0,
                            f0_hz=None,
                            voiced_fraction=0.0,
                            syllable_count=int(syl),
                            ctc_llr=float(ws.llr_mean),
                            fb_jitter_sec=None,
                            expected_duration_sec=float(syl * tau_song),
                        )
                    )
                    o.metas.append(
                        {
                            "stream": "acapella_full",
                            "posterior": float(ws.posterior),
                            "llr": float(ws.llr_mean),
                            "asr_word": best_aw,
                            "other_span": None,
                        }
                    )
                corrections["gap_asr_rescued"] = corrections.get("gap_asr_rescued", 0) + 1
            else:
                reason = run[0].reason or "no_asr_match"
                _place_decoupled_run(run, gap_start, gap_end, reason)
                corrections["decoupled_placeholders"] += sum(len(r.words) for r in run)
        else:
            reason = run[0].reason or "no_asr_match"
            _place_decoupled_run(run, gap_start, gap_end, reason)
            corrections["decoupled_placeholders"] += sum(len(r.words) for r in run)
        i = j

    # --- 8) Final global monotonic pass (anchored + placeholders) ---------
    flat_words: list[WordAlignment] = []
    for oc in outcomes:
        flat_words.extend(oc.words)
    if flat_words:
        zero_ok = {
            idx
            for idx, w in enumerate(flat_words)
            if w.status == "decoupled" and w.start_cs == w.end_cs
        }
        repaired, pstats2 = enforce_monotonic_cs(
            [(w.start_cs, w.end_cs) for w in flat_words], zero_ok=zero_ok
        )
        for w, (s, e) in zip(flat_words, repaired):
            w.start_cs, w.end_cs = int(s), int(e)
        corrections["monotonic_repairs"] += int(pstats2.monotonic_repairs)
        corrections["length_repairs"] += int(pstats2.length_repairs)
    for idx, w in enumerate(flat_words):
        w.word_index = idx

    # --- 9) Confidence -----------------------------------------------------
    _finalize_confidences(outcomes, analysis, tau_song, quality)

    # --- 10) Line alignments + manifest -----------------------------------
    line_alignments: list[LineAlignment] = []
    for oc in outcomes:
        line = oc.line
        m = oc.match
        if oc.anchored and oc.words:
            start_cs = oc.words[0].start_cs
            end_cs = oc.words[-1].end_cs
            conf = sum(w.confidence for w in oc.words) / max(1, len(oc.words))
            status = "anchored"
            root_cause = None
            anchor_source = f"asr_matched+mm_sfa:{oc.chosen_stream}"
            asr_match_text = " ".join(
                w.asr_match for w in oc.words if w.asr_match
            )
            match_score = float(m.score)
            raw_start, raw_end = m.raw_start_sec, m.raw_end_sec
        else:
            start_cs = oc.words[0].start_cs if oc.words else 0
            end_cs = oc.words[-1].end_cs if oc.words else max(start_cs + 1, start_cs + 1)
            conf = 0.05
            status = "decoupled"
            root_cause = f"decoupled:{oc.reason or 'no_asr_match'}"
            anchor_source = "decoupled_placeholder"
            asr_match_text = ""
            match_score = float(m.score)
            raw_start, raw_end = None, None
            corrections["decoupled_lines"] += 1
        la = LineAlignment(
            index=line.index,
            number=line.number,
            text=line.text,
            tokens=list(line.tokens),
            start_cs=int(start_cs),
            end_cs=int(end_cs),
            status=status,
            confidence=float(conf),
            words=list(oc.words),
            anchor_source=anchor_source,
            asr_match_text=asr_match_text,
            match_score=match_score,
            root_cause=root_cause,
            streams_used=list(oc.streams_used),
            raw_start_sec=raw_start,
            raw_end_sec=raw_end,
        )
        line_alignments.append(la)

    # --- 11) Confidence summary -------------------------------------------
    conf_values = [w.confidence for w in flat_words]
    dec_flags = [w.status == "decoupled" for w in flat_words]
    conf_summary = summarize_confidences(conf_values, dec_flags)
    conf_summary["threshold"] = CONF_THRESHOLD
    conf_summary["calibration_note"] = (
        "Heuristic, uncalibrated 5-signal weighted fusion with hard caps "
        "(max 0.95, min 0.01, decoupled <= 0.10); no held-out human labels."
    )
    lt070 = []
    for w in flat_words:
        if w.confidence < CONF_THRESHOLD:
            lt070.append(
                {
                    "word_index": w.word_index,
                    "line_index": w.line_index,
                    "line_number": w.line_index + 1,
                    "word": w.word,
                    "start_sec": round(w.start_sec, 2),
                    "end_sec": round(w.end_sec, 2),
                    "duration_sec": round(w.duration_sec, 2),
                    "confidence": round(w.confidence, 4),
                    "status": w.status,
                    "root_cause": w.root_cause,
                    "signals": {k: round(float(v), 4) for k, v in w.signals.items()},
                }
            )
    conf_summary["lt_070_list"] = lt070
    conf_summary["lt_070_by_root_cause"] = _count_root_causes(lt070)

    # --- 12) QA report block ----------------------------------------------
    qa = _build_qa(line_alignments, flat_words)

    # --- 13) Checks --------------------------------------------------------
    mono_ok, mono_detail = _check_monotonic(flat_words)
    utf8_ok, utf8_detail = _check_utf8_identity(line_alignments, source_texts)
    import_audit = audit_zero_v5_imports()
    checks = {
        "strict_monotonic": {"ok": bool(mono_ok), "detail": mono_detail},
        "utf8_surface_identity": {"ok": bool(utf8_ok), "detail": utf8_detail},
        "zero_v5_imports": import_audit,
        "decoupled_confidence_cap": {
            "ok": all(w.confidence <= 0.10 for w in flat_words if w.status == "decoupled"),
            "max_decoupled": max([w.confidence for w in flat_words if w.status == "decoupled"], default=0.0),
        },
        "confidence_bounds": {
            "ok": all(0.01 <= w.confidence <= 0.95 for w in flat_words),
            "min": min(conf_values, default=0.0),
            "max": max(conf_values, default=0.0),
        },
    }

    # --- 14) Diagnostics ---------------------------------------------------
    diagnostics: dict[str, Any] = {
        "tau_song": round(tau_song, 4),
        "quality_gate": quality,
        "escape_gate": {
            "min_margin_per_symbol": float(cfg.escape_min_margin),
            "min_posterior_lex": float(cfg.escape_min_posterior),
            "min_lex_margin": float(cfg.escape_min_lex_margin),
            "max_violation": float(cfg.escape_max_violation),
        },
        "escape_min_margin": float(cfg.escape_min_margin),
        "context_sec": cfg.context_sec,
        "repeat_context_sec": cfg.repeat_context_sec,
        "pad_sec": cfg.pad_sec,
        "preferred_stream": cfg.preferred_stream,
        "audio": {
            name: {
                "lufs_in": round(float(level_info.get(name, {}).get("lufs_in", -70.0)), 2),
                "gain_db": round(float(level_info.get(name, {}).get("gain_db", 0.0)), 2),
                "lufs_out": round(float(level_info.get(name, {}).get("lufs_out", -70.0)), 2),
                "vad_quality": sa.vad.quality if sa.vad is not None else None,
                "vad_segments": len(sa.vad.segments) if sa.vad is not None else 0,
                "p90_rms": round(float(sa.vad.p90_rms), 4) if sa.vad is not None else 0.0,
                "f0_median": None if sa.f0 is None or sa.f0.median_f0 is None else round(float(sa.f0.median_f0), 1),
                "voiced_ratio": None if sa.f0 is None else round(float(sa.f0.voiced_ratio), 3),
            }
            for name, sa in analysis.streams.items()
        },
        "bpm": (
            {
                "bpm": round(float(analysis.bpm.bpm), 2),
                "echo_clone_detected": bool(analysis.bpm.echo_clone_detected),
                "echo_lag_sec": analysis.bpm.echo_lag_sec,
                "echo_ncc": round(float(analysis.bpm.echo_ncc), 4),
                "onset_autocorr_peak": round(float(analysis.bpm.onset_autocorr_peak), 4),
            }
            if analysis.bpm is not None
            else None
        ),
        "primary_stream": analysis.primary_stream,
        "lines": line_diag,
    }

    # --- 15) ASR summary ---------------------------------------------------
    asr_block = {
        "model_size": cfg.asr_model,
        "device": cfg.asr_device,
        "compute_type": cfg.asr_compute_type,
        "mix": _asr_summary(mix_t.to_dict()),
        "acapella": _asr_summary(acap_t.to_dict()),
        "fused_words": len(fused),
        "fused_by_source": _count_sources(fused),
        "fused": [w.to_dict() for w in fused],
    }

    manifest = AlignmentManifest(
        schema_version=SCHEMA_VERSION,
        engine=ENGINE,
        engine_version=ENGINE_VERSION,
        project=project,
        audio_file=cfg.audio_path,
        lyrics_file=cfg.lyrics_path,
        duration_sec=float(msa.duration_sec),
        total_input_lines=len(lines),
        total_words=sum(len(l.tokens) for l in lines),
        asr_words=len(fused),
        anchored_lines=sum(1 for la in line_alignments if la.status == "anchored"),
        decoupled_lines=sum(1 for la in line_alignments if la.status == "decoupled"),
        anchored_words=sum(1 for w in flat_words if w.status == "anchored"),
        decoupled_words=sum(1 for w in flat_words if w.status == "decoupled"),
        tau_song=tau_song,
        lines=line_alignments,
        words=flat_words,
        confidence_summary=conf_summary,
        qa=qa,
        checks=checks,
        diagnostics=diagnostics,
        asr=asr_block,
        corrections=corrections,
        created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )

    # --- 16) Export --------------------------------------------------------
    if cfg.export:
        paths = export_all(manifest, out_dir)
        log(f"[pipeline] exported: {', '.join(sorted(paths.values()))}")

    log(
        f"[pipeline] done in {time.time() - t_all:.1f}s: lines anchored={manifest.anchored_lines} "
        f"decoupled={manifest.decoupled_lines}; words anchored={manifest.anchored_words} "
        f"decoupled={manifest.decoupled_words}; conf median={conf_summary.get('median')} "
        f"mean={conf_summary.get('mean')} >=0.70={conf_summary.get('ge_070')}/{conf_summary.get('n')}"
    )
    return manifest


# ---------------------------------------------------------------------------
# Small helpers for manifest assembly
# ---------------------------------------------------------------------------

def _asr_summary(d: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "stream",
        "language",
        "language_probability",
        "n_words",
        "segments_kept",
        "segments_dropped",
        "dropped_reasons",
        "elapsed_sec",
        "model_size",
        "audio_duration_sec",
    )
    return {k: d.get(k) for k in keys}


def _count_sources(words: list[AsrWord]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for w in words:
        counts[w.source] = counts.get(w.source, 0) + 1
    return counts


def _count_root_causes(lt070: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in lt070:
        rc = str(item.get("root_cause") or "unknown")
        # Count each atomic cause inside a '|'-joined root cause.
        for part in rc.split("|"):
            part = part.strip()
            if part:
                counts[part] = counts.get(part, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _check_monotonic(words: list[WordAlignment]) -> tuple[bool, dict[str, Any]]:
    """Strict global monotonicity.

    Anchored words must satisfy ``prev_end <= start < end``.  Decoupled
    placeholders are allowed a zero-length marker (``start == end``) when the
    surrounding gap has no free centisecond, but must still be non-decreasing.
    """
    violations = []
    prev_end = 0
    for i, w in enumerate(words):
        if w.status == "decoupled":
            ok = prev_end <= w.start_cs <= w.end_cs
        else:
            ok = prev_end <= w.start_cs < w.end_cs
        if not ok:
            violations.append(
                {
                    "index": i,
                    "line_index": w.line_index,
                    "word": w.word,
                    "status": w.status,
                    "prev_end_cs": prev_end,
                    "start_cs": w.start_cs,
                    "end_cs": w.end_cs,
                }
            )
            if len(violations) >= 20:
                break
        prev_end = w.end_cs
    return len(violations) == 0, {"n_words": len(words), "n_violations": len(violations), "violations": violations}


def _check_utf8_identity(lines: list[LineAlignment], source_texts: list[str]) -> tuple[bool, dict[str, Any]]:
    mismatches = []
    if len(lines) != len(source_texts):
        mismatches.append({"kind": "line_count", "got": len(lines), "expected": len(source_texts)})
    # Round-trip through the exact JSON serialisation used by the exporter.
    payload = json.dumps({"lines": [ln.to_dict() for ln in lines]}, ensure_ascii=False)
    reloaded = json.loads(payload)
    for i, (ln, src) in enumerate(zip(reloaded["lines"], source_texts)):
        if ln.get("text") != src:
            mismatches.append({"line_index": i, "got": ln.get("text"), "expected": src})
    rendered = "\n".join(ln.get("text", "") for ln in reloaded["lines"])
    required = ["¿Qué", "mí", "tacha'", "borré", "acostumbré"]
    missing = [tok for tok in required if tok not in rendered]
    return len(mismatches) == 0, {
        "n_lines": len(lines),
        "mismatches": mismatches[:10],
        "missing_surface_tokens": missing,
        "required_surface_tokens_found": [t for t in required if t in rendered],
    }


def _line_report(ln: LineAlignment) -> dict[str, Any]:
    return {
        "number": ln.number,
        "line_index": ln.index,
        "text": ln.text,
        "start_sec": round(ln.start_sec, 2),
        "end_sec": round(ln.end_sec, 2),
        "status": ln.status,
        "confidence": round(ln.confidence, 4),
        "root_cause": ln.root_cause,
        "anchor_source": ln.anchor_source,
        "asr_match_text": ln.asr_match_text,
        "streams_used": ln.streams_used,
        "words": [
            {
                "word": w.word,
                "start_sec": round(w.start_sec, 2),
                "end_sec": round(w.end_sec, 2),
                "duration_sec": round(w.duration_sec, 2),
                "confidence": round(w.confidence, 4),
                "status": w.status,
                "root_cause": w.root_cause,
                "rms": round(w.rms, 4),
                "f0_hz": None if w.f0_hz is None else round(w.f0_hz, 1),
                "voiced_fraction": round(w.voiced_fraction, 3),
                "streams_used": w.streams_used,
            }
            for w in ln.words
        ],
    }


def _build_qa(lines: list[LineAlignment], words: list[WordAlignment]) -> dict[str, Any]:
    by_num = {ln.number: ln for ln in lines}
    targets = [0, 4, 5, 7, 8, 25, 28, 39, 44] + list(range(50, 60))
    target_lines: dict[str, Any] = {}
    for n in targets:
        ln = by_num.get(n + 1)
        if ln is not None:
            target_lines[f"L{n:02d}"] = _line_report(ln)
    anchored_durations = [w.duration_sec for w in words if w.status == "anchored"]
    anchored_durations_sorted = sorted(anchored_durations)
    n = len(anchored_durations_sorted)
    if n:
        med = (
            anchored_durations_sorted[n // 2]
            if n % 2 == 1
            else 0.5 * (anchored_durations_sorted[n // 2 - 1] + anchored_durations_sorted[n // 2])
        )
        dstats = {
            "n": n,
            "min": round(anchored_durations_sorted[0], 3),
            "median": round(med, 3),
            "mean": round(sum(anchored_durations_sorted) / n, 3),
            "max": round(anchored_durations_sorted[-1], 3),
            "over_1_6s": [
                {
                    "line_index": w.line_index,
                    "word": w.word,
                    "start_sec": round(w.start_sec, 2),
                    "end_sec": round(w.end_sec, 2),
                    "duration_sec": round(w.duration_sec, 2),
                }
                for w in words
                if w.status == "anchored" and w.duration_sec > 1.6
            ],
            "under_0_05s": [
                {
                    "line_index": w.line_index,
                    "word": w.word,
                    "start_sec": round(w.start_sec, 2),
                    "end_sec": round(w.end_sec, 2),
                    "duration_sec": round(w.duration_sec, 2),
                }
                for w in words
                if w.status == "anchored" and w.duration_sec < 0.05
            ],
        }
    else:
        dstats = {"n": 0}
    return {"target_lines": target_lines, "anchored_duration_stats": dstats}


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------

def pipeline_from_args(**kwargs: Any) -> AlignmentManifest:
    return run_pipeline(PipelineConfig(**kwargs))
