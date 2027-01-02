"""Multilingual faster-whisper word-level ASR + multi-stem fusion.

- Runs VAD-free auto-language transcription with word timestamps.
- Drops known hallucination patterns and (for isolated acapella) segments that
  do not sit on detected vocal activity.
- Mix transcript is primary; acapella fills time gaps where the mix transcript
  is empty and the acapella word is backed by vocal activity.
"""
from __future__ import annotations

import math
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from .audio import VadResult
from .schema import AsrTranscript, AsrWord
from .textutil import fold_homoglyphs, normalize_lexical, normalize_text_surface

CACHE_VERSION = 1

HALLUCINATION_PHRASES: tuple[str, ...] = (
    "gracias por ver",
    "gracias por mirar",
    "suscribete",
    "suscribirse",
    "suscribete al canal",
    "no olvides suscribirte",
    "activa la campanita",
    "campanita",
    "dale like",
    "comparte el video",
    "la biblia",
    "subtitulos",
    "subtitulado",
    "amara org",
    "amara.org",
    "www.",
    "http",
    "traducido por",
    "editado por",
    "musica por",
    "por favor",
    "muchas gracias",
    "hasta luego",
    "nos vemos",
)

_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}


def _get_whisper_model(
    model_size: str,
    device: str = "cpu",
    compute_type: str = "int8",
    cpu_threads: int = 0,
) -> Any:
    from faster_whisper import WhisperModel

    key = (model_size, device, compute_type, int(cpu_threads))
    if key not in _MODEL_CACHE:
        kwargs: dict[str, Any] = {"device": device, "compute_type": compute_type}
        if int(cpu_threads) > 0:
            kwargs["cpu_threads"] = int(cpu_threads)
        _MODEL_CACHE[key] = WhisperModel(model_size, **kwargs)
    return _MODEL_CACHE[key]


def _sha16(x: np.ndarray) -> str:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def _cache_path(cache_dir: str | os.PathLike[str], stream: str, model_size: str, sha: str) -> Path:
    safe_model = model_size.replace("/", "_").replace("\\", "_").replace(":", "_")
    return Path(cache_dir) / f"asr_raw_{stream}_{safe_model}_{sha}.json"


def _transcript_from_dict(d: dict[str, Any]) -> AsrTranscript:
    words: list[AsrWord] = []
    for w in d.get("words", []):
        words.append(
            AsrWord(
                word=str(w["word"]),
                start_sec=float(w["start_sec"]),
                end_sec=float(w["end_sec"]),
                probability=float(w.get("probability", 0.0)),
                source=str(w.get("source", d.get("stream", "unknown"))),
                normalized=str(w.get("normalized", "")),
                phrase_id=int(w.get("phrase_id", -1)),
                segment_id=int(w.get("segment_id", -1)),
            )
        )
    return AsrTranscript(
        stream=str(d.get("stream", "unknown")),
        language=str(d.get("language", "unknown")),
        language_probability=float(d.get("language_probability", 0.0)),
        words=words,
        segments_kept=int(d.get("segments_kept", 0)),
        segments_dropped=int(d.get("segments_dropped", 0)),
        elapsed_sec=float(d.get("elapsed_sec", 0.0)),
        model_size=str(d.get("model_size", "")),
        audio_duration_sec=float(d.get("audio_duration_sec", 0.0)),
        dropped_reasons={str(k): int(v) for k, v in d.get("dropped_reasons", {}).items()},
    )


def _is_blacklisted(text: str) -> str | None:
    norm = normalize_text_surface(text)
    low = fold_homoglyphs(str(text)).lower()
    if not norm and not low:
        return None
    for phrase in HALLUCINATION_PHRASES:
        # Punctuation-bearing patterns such as "www." / "http" only survive in
        # the raw lowercase text; word phrases match the normalised surface.
        if phrase in norm or phrase in low:
            return phrase
    return None


def transcribe_stream(
    wav: np.ndarray,
    sr: int,
    stream_name: str,
    model_size: str = "large-v3",
    device: str = "cpu",
    compute_type: str = "int8",
    cache_dir: str | os.PathLike[str] | None = None,
    activity: VadResult | None = None,
    cpu_threads: int = 0,
    log: Any = None,
) -> AsrTranscript:
    """Transcribe one audio stream with word timestamps (cached by content hash)."""
    arr = np.ascontiguousarray(wav, dtype=np.float32)
    if sr != 16000:
        import soxr

        arr = np.asarray(soxr.resample(arr, sr, 16000, quality="HQ"), dtype=np.float32)
        sr = 16000
    duration_sec = arr.size / float(sr) if sr else 0.0
    sha = _sha16(arr)
    cache_file: Path | None = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = _cache_path(cache_dir, stream_name, model_size, sha)
        if cache_file.is_file():
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
                cached_dur = float(data.get("audio_duration_sec", 0.0) or 0.0)
                if (
                    int(data.get("cache_version", 0)) == CACHE_VERSION
                    and math.isfinite(cached_dur)
                    and abs(cached_dur - duration_sec) <= 1.0
                ):
                    if log:
                        log(f"[asr] cache hit {stream_name} ({len(data.get('words', []))} words)")
                    return _transcript_from_dict(data)
            except Exception:
                pass
    if log:
        log(f"[asr] transcribing {stream_name} ({duration_sec:.1f}s, model={model_size}, device={device}, compute_type={compute_type})")
    t0 = time.time()
    model = _get_whisper_model(model_size, device=device, compute_type=compute_type, cpu_threads=cpu_threads)
    segments_iter, info = model.transcribe(
        arr,
        language=None,
        beam_size=5,
        best_of=5,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
        temperature=0.0,
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.4,
        without_timestamps=False,
    )
    words: list[AsrWord] = []
    segments_kept = 0
    segments_dropped = 0
    dropped: dict[str, int] = {}
    seg_idx = 0

    def _drop(reason: str) -> None:
        nonlocal segments_dropped
        segments_dropped += 1
        dropped[reason] = dropped.get(reason, 0) + 1

    for seg in segments_iter:
        seg_idx += 1
        text = str(getattr(seg, "text", "") or "")
        start = float(getattr(seg, "start", 0.0) or 0.0)
        end = float(getattr(seg, "end", start) or start)
        avg_logprob = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
        no_speech_prob = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        compression_ratio = float(getattr(seg, "compression_ratio", 1.0) or 1.0)
        seg_words = list(getattr(seg, "words", None) or [])
        if not seg_words:
            _drop("no_words")
            continue
        if _is_blacklisted(text):
            _drop("blacklist")
            continue
        if compression_ratio > 2.8:
            _drop("compression")
            continue
        if avg_logprob < -1.2:
            _drop("low_logprob")
            continue
        if no_speech_prob > 0.85 and avg_logprob < -0.5:
            _drop("no_speech")
            continue
        if stream_name == "acapella_full" and activity is not None:
            frac = activity.active_fraction(max(0.0, start), min(duration_sec, max(end, start + 0.01)))
            if frac < 0.12:
                _drop("inactive")
                continue
        kept_here = 0
        for w in seg_words:
            raw_word = str(getattr(w, "word", "") or "")
            norm = normalize_lexical(raw_word)
            if not norm:
                continue
            ws = float(getattr(w, "start", start) or start)
            we = float(getattr(w, "end", ws) or ws)
            if not np.isfinite(ws) or not np.isfinite(we):
                continue
            if we < ws:
                ws, we = we, ws
            ws = max(0.0, min(ws, duration_sec))
            we = max(ws, min(we, duration_sec))
            prob = float(getattr(w, "probability", 0.0) or 0.0)
            words.append(
                AsrWord(
                    word=raw_word,
                    start_sec=ws,
                    end_sec=we,
                    probability=prob,
                    source=stream_name,
                    normalized=norm,
                    phrase_id=-1,
                    segment_id=seg_idx,
                )
            )
            kept_here += 1
        if kept_here > 0:
            segments_kept += 1
    words.sort(key=lambda w: (w.start_sec, w.end_sec))
    transcript = AsrTranscript(
        stream=stream_name,
        language=str(getattr(info, "language", "unknown") or "unknown"),
        language_probability=float(getattr(info, "language_probability", 0.0) or 0.0),
        words=words,
        segments_kept=segments_kept,
        segments_dropped=segments_dropped,
        elapsed_sec=float(time.time() - t0),
        model_size=model_size,
        audio_duration_sec=duration_sec,
        dropped_reasons=dropped,
    )
    if log:
        log(
            f"[asr] {stream_name}: kept {len(words)} words in {segments_kept} segs "
            f"({segments_dropped} dropped {dropped}) lang={transcript.language} "
            f"p={transcript.language_probability:.3f} elapsed={transcript.elapsed_sec:.1f}s"
        )
    if cache_file is not None:
        payload = transcript.to_dict()
        payload["cache_version"] = CACHE_VERSION
        payload["audio_sha16"] = sha
        cache_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return transcript


def _significant_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> bool:
    inter = min(a_end, b_end) - max(a_start, b_start)
    if inter <= 0:
        return False
    min_dur = max(1e-4, min(a_end - a_start, b_end - b_start))
    return inter > 0.50 * min_dur


def fuse_transcripts(
    mix: AsrTranscript,
    acapella: AsrTranscript,
    activity: VadResult | None,
    duration_sec: float,
    log: Any = None,
) -> list[AsrWord]:
    """Mix-primary fusion with acapella gap filling backed by vocal activity."""
    fused: list[AsrWord] = []
    mix_words = [w for w in mix.words if w.end_sec > w.start_sec]
    for w in mix_words:
        fused.append(
            AsrWord(
                word=w.word,
                start_sec=w.start_sec,
                end_sec=w.end_sec,
                probability=w.probability,
                source="original_mix_vocal_band",
                normalized=w.normalized or normalize_lexical(w.word),
                segment_id=w.segment_id,
            )
        )
    added_acapella = 0
    for w in acapella.words:
        if w.end_sec <= w.start_sec:
            continue
        if activity is not None:
            frac = activity.active_fraction(max(0.0, w.start_sec), min(duration_sec, w.end_sec))
            if frac < 0.15:
                continue
        if w.end_sec - w.start_sec > 6.5:
            continue
        overlap = False
        for m in mix_words:
            # Do not let a stretched (>1.2s) or hallucinated MIX word block a clean
            # acapella vocal word with strong probability.
            if (m.end_sec - m.start_sec) > 1.2 and (w.end_sec - w.start_sec) <= 1.2:
                continue
            if _significant_overlap(w.start_sec, w.end_sec, m.start_sec, m.end_sec):
                if m.normalized != w.normalized and w.probability > m.probability + 0.20:
                    continue
                overlap = True
                break
        if overlap:
            continue
        fused.append(
            AsrWord(
                word=w.word,
                start_sec=w.start_sec,
                end_sec=w.end_sec,
                probability=w.probability,
                source="acapella_full",
                normalized=w.normalized or normalize_lexical(w.word),
                segment_id=w.segment_id,
            )
        )
        added_acapella += 1
    fused.sort(key=lambda w: (w.start_sec, w.end_sec, w.word))
    # Remove near-duplicate leftovers (same word, heavily overlapping time).
    deduped: list[AsrWord] = []
    for w in fused:
        dup = False
        for prev in reversed(deduped[-4:]):
            if prev.normalized == w.normalized and _significant_overlap(prev.start_sec, prev.end_sec, w.start_sec, w.end_sec):
                dup = True
                break
        if not dup:
            deduped.append(w)
    # Assign phrase ids (group words separated by <= 0.75 s).
    phrase_id = 0
    prev_end: float | None = None
    for idx, w in enumerate(deduped):
        if prev_end is not None and (w.start_sec - prev_end) > 0.75:
            phrase_id += 1
        w.phrase_id = phrase_id
        prev_end = w.end_sec if prev_end is None else max(prev_end, w.end_sec)
    if log:
        log(
            f"[asr] fused words={len(deduped)} (mix={len(mix_words)}, "
            f"acapella_gap_fill={added_acapella})"
        )
    return deduped
