"""Typed schemas and constants for Greenfield Alignment Engine v6.0."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

ENGINE_V6: str = "greenfield_v6_elastic_audio_first"
ENGINE_VERSION: str = "6.0"
ENGINE_DISPLAY_NAME: str = (
    "Greenfield Universal Engine v6.0 (Audio-First Soft-Prior Dual-CTC)"
)
SCHEMA_VERSION: str = "alignment_manifest.v6.0"


@dataclass
class MultiStreamAudio:
    """Four sample-synchronized 16 kHz mono streams derived from stereo decode."""

    sr: int
    lead_dry: np.ndarray
    backing_echo: np.ndarray
    acapella_full: np.ndarray
    mix_vocal_band: np.ndarray

    @property
    def duration_sec(self) -> float:
        return float(self.acapella_full.shape[0]) / float(max(1, self.sr))

    def slice_stream(self, name: str, start_sec: float, end_sec: float) -> np.ndarray:
        arr = getattr(self, name, self.acapella_full)
        n = int(arr.shape[0])
        i0 = max(0, min(int(round(start_sec * self.sr)), n))
        i1 = max(i0, min(int(round(end_sec * self.sr)), n))
        return arr[i0:i1]


@dataclass
class AcousticFrameTrack:
    """50 fps (20 ms hop) frame-level acoustic evidence tracks."""

    fps: float
    adaptive_vad: np.ndarray
    f0_hz: np.ndarray
    voicing_prob: np.ndarray
    spectral_flux: np.ndarray
    lead_ratio: np.ndarray
    bpm: float = 120.0
    echo_clone_mask: np.ndarray | None = None


@dataclass
class AcousticEvent:
    """An audio-discovered vocal phrase or burst segmented without lyric bias."""

    event_id: int
    start_sec: float
    end_sec: float
    text: str = ""
    tokens: list[str] = field(default_factory=list)
    mean_rms: float = 0.0
    mean_voicing: float = 0.0
    stream: str = "acapella_full"
    is_echo_clone: bool = False
    echo_clone_prob: float = 0.0


@dataclass
class LyricLine:
    """Surface-immutable user lyric line with adaptive soft prior weight."""

    line_index: int
    text: str
    words: list[str]
    is_parenthetical: bool = False
    prior_weight: float = 1.0
    repetition_count: int = 1
    normalized_tokens: list[str] = field(default_factory=list)


@dataclass
class LineAssignment:
    """Result of elastic soft-prior matching for one user lyric line."""

    line_index: int
    status: str  # "anchored", "deferred_inter_anchor", "ungrounded_conflict"
    event_id: int | None = None
    start_sec: float | None = None
    end_sec: float | None = None
    score: float = 0.0
    prior_weight: float = 1.0
    stream: str = "acapella_full"


@dataclass
class AlignedWord:
    """Word-level alignment output with 4-pillar singing confidence telemetry."""

    word: str
    line_index: int
    start_sec: float
    end_sec: float
    posterior: float = 0.0
    null_llr: float = 0.0
    fb_jitter_sec: float = 0.0
    rms: float = 0.0
    confidence: float = 0.0
    is_cemented: bool = False
    is_parenthetical: bool = False
    winning_stream: str = "acapella_full"
    alignment_status: str = "aligned"
    render: bool = True
    reject_reason: str = ""

    def to_manifest_dict(self) -> dict[str, Any]:
        dur_cs = max(3, int(round((self.end_sec - self.start_sec) * 100.0)))
        return {
            "word": self.word,
            "start_sec": round(self.start_sec, 6),
            "end_sec": round(self.end_sec, 6),
            "duration_cs": dur_cs,
            "confidence": round(self.confidence, 6),
            "posterior": round(self.posterior, 6),
            "null_llr": round(self.null_llr, 4),
            "fb_jitter_sec": round(self.fb_jitter_sec, 5),
            "rms": round(self.rms, 6),
            "is_cemented": bool(self.is_cemented),
            "is_parenthetical": bool(self.is_parenthetical),
            "immutable_anchor": bool(self.is_cemented),
            "anchor_tier": "cemented_peak_ctc" if self.is_cemented else self.alignment_status,
            "confidence_source": f"v6_peak_ctc+{self.winning_stream}",
            "winning_stream": self.winning_stream,
            "alignment_status": self.alignment_status,
            "render": bool(self.render),
            "line_index": int(self.line_index),
            "reject_reason": self.reject_reason,
        }
