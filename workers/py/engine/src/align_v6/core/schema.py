"""Typed dataclasses shared by the clean-room ``tw_v3`` engine.

Design rules enforced here:
- ``MmsFaBundle`` is a frozen dataclass with validated ``star_id`` /
  ``blank_id`` so the dictionary/ID ordering can never be silently swapped
  (dataclasses are not iterable, so tuple unpacking fails loudly).
- All surface text is stored verbatim (UTF-8); normalisation only happens in
  separate helper fields / functions.
- Every timestamp exposed to exporters is represented in integer centiseconds
  (``*_cs``) in addition to float seconds.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

SCHEMA_VERSION = "tw_v3.alignment_manifest.v1"
ENGINE = "tw_v3_cleanroom_audio_first"
ENGINE_VERSION = "3.0.0"

AlignmentStatus = Literal["anchored", "decoupled"]


def _validate_seconds(start: float, end: float, label: str) -> None:
    if end < start:
        raise ValueError(f"{label}: end_sec ({end}) < start_sec ({start})")
    if start < -1e-6:
        raise ValueError(f"{label}: negative start_sec ({start})")


@dataclass(frozen=True)
class MmsFaBundle:
    """Typed MMS_FA bundle preventing swapped ``star_id`` / ``blank_id`` bugs."""

    model: Any = field(repr=False, compare=False)
    dictionary: dict[str, int]
    star_id: int
    blank_id: int

    def __post_init__(self) -> None:
        if not isinstance(self.dictionary, dict) or not self.dictionary:
            raise ValueError("MmsFaBundle.dictionary must be a non-empty dict")
        if not isinstance(self.star_id, int) or not isinstance(self.blank_id, int):
            raise TypeError("MmsFaBundle star_id/blank_id must be ints")
        if self.star_id == self.blank_id:
            raise ValueError("MmsFaBundle star_id and blank_id must differ")
        if self.dictionary.get("*") != self.star_id:
            raise ValueError(
                "MmsFaBundle star_id does not match dictionary['*'] "
                f"({self.star_id} != {self.dictionary.get('*')})"
            )
        if self.dictionary.get("-") != self.blank_id:
            raise ValueError(
                "MmsFaBundle blank_id does not match dictionary['-'] "
                f"({self.blank_id} != {self.dictionary.get('-')})"
            )
        upper = len(self.dictionary)
        if not (0 <= self.blank_id < upper and 0 <= self.star_id < upper):
            raise ValueError("MmsFaBundle ids must lie inside the dictionary range")
        if self.star_id == 0:
            raise ValueError("star_id must not be the CTC blank (0)")

    @property
    def star_token(self) -> str:
        return "*"

    @property
    def blank_token(self) -> str:
        return "-"

    @property
    def n_classes(self) -> int:
        return len(self.dictionary)

    def token_to_id(self, token: str) -> int:
        return int(self.dictionary[token])


@dataclass
class MultiStreamAudio:
    """Decoded 4-stream mono audio at a single working sample rate."""

    sr: int
    duration_sec: float
    streams: dict[str, Any]  # name -> np.ndarray float32 mono 1-D
    paths: dict[str, str | None] = field(default_factory=dict)
    channels: dict[str, int] = field(default_factory=dict)
    source: str = "unknown"
    lufs: dict[str, float] = field(default_factory=dict)

    def get(self, name: str) -> Any:
        if name not in self.streams:
            raise KeyError(f"audio stream {name!r} not available; have {sorted(self.streams)}")
        return self.streams[name]

    def available(self) -> list[str]:
        return [n for n, a in self.streams.items() if a is not None and len(a) > 0]


@dataclass
class AsrWord:
    word: str
    start_sec: float
    end_sec: float
    probability: float = 0.0
    source: str = "unknown"
    normalized: str = ""
    phrase_id: int = -1
    segment_id: int = -1

    def __post_init__(self) -> None:
        _validate_seconds(self.start_sec, self.end_sec, "AsrWord")

    def to_dict(self) -> dict[str, Any]:
        return {
            "word": self.word,
            "start_sec": round(float(self.start_sec), 3),
            "end_sec": round(float(self.end_sec), 3),
            "probability": round(float(self.probability), 4),
            "source": self.source,
            "normalized": self.normalized,
            "phrase_id": int(self.phrase_id),
            "segment_id": int(self.segment_id),
        }


@dataclass
class AsrTranscript:
    stream: str
    language: str
    language_probability: float
    words: list[AsrWord]
    segments_kept: int = 0
    segments_dropped: int = 0
    elapsed_sec: float = 0.0
    model_size: str = ""
    audio_duration_sec: float = 0.0
    dropped_reasons: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stream": self.stream,
            "language": self.language,
            "language_probability": round(float(self.language_probability), 5),
            "words": [w.to_dict() for w in self.words],
            "n_words": len(self.words),
            "segments_kept": self.segments_kept,
            "segments_dropped": self.segments_dropped,
            "elapsed_sec": round(float(self.elapsed_sec), 3),
            "model_size": self.model_size,
            "audio_duration_sec": round(float(self.audio_duration_sec), 3),
            "dropped_reasons": dict(self.dropped_reasons),
        }


@dataclass
class AcousticPhrase:
    index: int
    start_sec: float
    end_sec: float
    text: str
    words: list[AsrWord] = field(default_factory=list)
    stream: str = "fused"

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "start_sec": round(float(self.start_sec), 3),
            "end_sec": round(float(self.end_sec), 3),
            "text": self.text,
            "n_words": len(self.words),
            "stream": self.stream,
        }


@dataclass
class LyricLine:
    index: int
    number: int
    text: str
    raw_text: str
    tokens: list[str]
    normalized: list[str]
    syllables: list[int]
    repetition_count: int = 1
    parenthetical: bool = False
    prior_weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "number": self.number,
            "text": self.text,
            "tokens": list(self.tokens),
            "normalized": list(self.normalized),
            "syllables": list(self.syllables),
            "repetition_count": self.repetition_count,
            "parenthetical": self.parenthetical,
            "prior_weight": round(float(self.prior_weight), 4),
        }


@dataclass
class LineMatch:
    line_index: int
    matched: bool
    asr_start: int = -1
    asr_end: int = -1
    score: float = 0.0
    raw_start_sec: float | None = None
    raw_end_sec: float | None = None
    token_map: list[int | None] = field(default_factory=list)
    token_similarity: list[float] = field(default_factory=list)
    reason: str = ""
    exact_frac: float = 0.0
    coverage: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_index": self.line_index,
            "matched": self.matched,
            "asr_start": self.asr_start,
            "asr_end": self.asr_end,
            "score": round(float(self.score), 5),
            "raw_start_sec": None if self.raw_start_sec is None else round(self.raw_start_sec, 3),
            "raw_end_sec": None if self.raw_end_sec is None else round(self.raw_end_sec, 3),
            "token_map": list(self.token_map),
            "token_similarity": [round(x, 4) for x in self.token_similarity],
            "reason": self.reason,
            "exact_frac": round(float(self.exact_frac), 4),
            "coverage": round(float(self.coverage), 4),
        }


@dataclass
class WordAlignment:
    line_index: int
    index_in_line: int
    word_index: int
    word: str
    normalized: str
    start_cs: int
    end_cs: int
    confidence: float = 0.0
    signals: dict[str, float] = field(default_factory=dict)
    status: AlignmentStatus = "anchored"
    root_cause: str | None = None
    streams_used: list[str] = field(default_factory=list)
    asr_match: str | None = None
    asr_similarity: float | None = None
    rms: float = 0.0
    f0_hz: float | None = None
    voiced_fraction: float = 0.0
    syllable_count: int = 1
    ctc_llr: float | None = None
    fb_jitter_sec: float | None = None
    expected_duration_sec: float = 0.0

    @property
    def start_sec(self) -> float:
        return self.start_cs / 100.0

    @property
    def end_sec(self) -> float:
        return self.end_cs / 100.0

    @property
    def duration_cs(self) -> int:
        return self.end_cs - self.start_cs

    @property
    def duration_sec(self) -> float:
        return self.duration_cs / 100.0

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "line_index": int(self.line_index),
            "index_in_line": int(self.index_in_line),
            "word_index": int(self.word_index),
            "word": self.word,
            "normalized": self.normalized,
            "start_sec": round(self.start_sec, 2),
            "end_sec": round(self.end_sec, 2),
            "duration_sec": round(self.duration_sec, 2),
            "duration_cs": int(self.duration_cs),
            "start_cs": int(self.start_cs),
            "end_cs": int(self.end_cs),
            "confidence": round(float(self.confidence), 5),
            "signals": {k: round(float(v), 5) for k, v in self.signals.items()},
            "status": self.status,
            "root_cause": self.root_cause,
            "streams_used": list(self.streams_used),
            "asr_match": self.asr_match,
            "asr_similarity": None if self.asr_similarity is None else round(float(self.asr_similarity), 4),
            "rms": round(float(self.rms), 6),
            "f0_hz": None if self.f0_hz is None else round(float(self.f0_hz), 2),
            "voiced_fraction": round(float(self.voiced_fraction), 4),
            "syllable_count": int(self.syllable_count),
            "ctc_llr": None if self.ctc_llr is None else round(float(self.ctc_llr), 4),
            "fb_jitter_sec": None if self.fb_jitter_sec is None else round(float(self.fb_jitter_sec), 4),
            "expected_duration_sec": round(float(self.expected_duration_sec), 4),
        }
        return d


@dataclass
class LineAlignment:
    index: int
    number: int
    text: str
    tokens: list[str]
    start_cs: int
    end_cs: int
    status: AlignmentStatus
    confidence: float
    words: list[WordAlignment] = field(default_factory=list)
    anchor_source: str = ""
    asr_match_text: str = ""
    match_score: float = 0.0
    root_cause: str | None = None
    streams_used: list[str] = field(default_factory=list)
    raw_start_sec: float | None = None
    raw_end_sec: float | None = None

    @property
    def start_sec(self) -> float:
        return self.start_cs / 100.0

    @property
    def end_sec(self) -> float:
        return self.end_cs / 100.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": int(self.number),
            "line_index": int(self.index),
            "start_sec": round(self.start_sec, 2),
            "end_sec": round(self.end_sec, 2),
            "start_cs": int(self.start_cs),
            "end_cs": int(self.end_cs),
            "text": self.text,
            "tokens": list(self.tokens),
            "status": self.status,
            "confidence": round(float(self.confidence), 5),
            "anchor_source": self.anchor_source,
            "asr_match_text": self.asr_match_text,
            "match_score": round(float(self.match_score), 5),
            "root_cause": self.root_cause,
            "streams_used": list(self.streams_used),
            "raw_start_sec": None if self.raw_start_sec is None else round(float(self.raw_start_sec), 3),
            "raw_end_sec": None if self.raw_end_sec is None else round(float(self.raw_end_sec), 3),
            "words": [w.to_dict() for w in self.words],
        }


@dataclass
class AlignmentManifest:
    schema_version: str
    engine: str
    engine_version: str
    project: str
    audio_file: str
    lyrics_file: str
    duration_sec: float
    total_input_lines: int
    total_words: int
    asr_words: int
    anchored_lines: int
    decoupled_lines: int
    anchored_words: int
    decoupled_words: int
    tau_song: float
    lines: list[LineAlignment]
    words: list[WordAlignment]
    confidence_summary: dict[str, Any] = field(default_factory=dict)
    qa: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    asr: dict[str, Any] = field(default_factory=dict)
    corrections: dict[str, Any] = field(default_factory=dict)
    created_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "engine": self.engine,
            "engine_version": self.engine_version,
            "created_utc": self.created_utc,
            "project": self.project,
            "audio_file": self.audio_file,
            "lyrics_file": self.lyrics_file,
            "total_duration_sec": round(float(self.duration_sec), 2),
            "total_input_lines": int(self.total_input_lines),
            "total_words": int(self.total_words),
            "asr_words": int(self.asr_words),
            "anchored_lines": int(self.anchored_lines),
            "decoupled_lines": int(self.decoupled_lines),
            "anchored_words": int(self.anchored_words),
            "decoupled_words": int(self.decoupled_words),
            "tau_song": round(float(self.tau_song), 4),
            "confidence_summary": self.confidence_summary,
            "qa": self.qa,
            "checks": self.checks,
            "diagnostics": self.diagnostics,
            "asr": self.asr,
            "corrections": self.corrections,
            "lines": [ln.to_dict() for ln in self.lines],
            "words": [w.to_dict() for w in self.words],
        }


def manifest_to_dict(manifest: AlignmentManifest) -> dict[str, Any]:
    return manifest.to_dict()


def word_list_to_dicts(words: list[WordAlignment]) -> list[dict[str, Any]]:
    return [w.to_dict() for w in words]


def line_to_dict(line: LineAlignment) -> dict[str, Any]:
    return asdict(line)
