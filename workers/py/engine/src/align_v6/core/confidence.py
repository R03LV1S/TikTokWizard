"""Honest multi-signal confidence for ``tw_v3``.

The fusion here is **heuristic and uncalibrated** (there is no manual
held-out labelling set for this song), so all outputs are explicitly labelled
as heuristic probabilities and hard-capped:

- global cap: ``0.01 <= confidence <= 0.95``
- decoupled words/lines are capped at ``<= 0.10``

Signals (each mapped to 0..1 with saturating transforms):
1. ``ctc``       - MMS_FA star-CTC posterior along the Viterbi path and the
                   per-frame log-likelihood ratio vs the blank/star null path.
2. ``asr``       - Whisper lexical/phonetic agreement AND temporal overlap
                   with the matched ASR word (0 when ASR never heard the token
                   or its timing disagrees).
3. ``voice``     - vocal energy (RMS / p90) and F0 voicing fraction.
4. ``stability`` - dual-stream (mix vs acapella) boundary agreement, falling
                   back to the CTC posterior when a second stream is absent.
5. ``duration``  - articulatory duration plausibility against syllable bounds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .aligner import duration_bounds

WEIGHTS = {
    "ctc": 0.30,
    "asr": 0.30,
    "voice": 0.15,
    "stability": 0.15,
    "duration": 0.10,
}
# VAD/F0 quality gate: when the acapella stream is degraded/unreliable the
# voice & stability signals are down-weighted or disabled and the remaining
# mass is shifted to ASR/CTC/duration (ASR-only fallback).
QUALITY_WEIGHTS: dict[str, dict[str, float]] = {
    "clean": dict(WEIGHTS),
    "degraded": {"ctc": 0.30, "asr": 0.40, "voice": 0.05, "stability": 0.10, "duration": 0.15},
    "unreliable": {"ctc": 0.35, "asr": 0.45, "voice": 0.00, "stability": 0.00, "duration": 0.20},
}
CONF_MIN = 0.01
CONF_MAX = 0.95
DECOUPLED_MAX = 0.10
CONF_THRESHOLD = 0.70


def _clip01(x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    return float(max(0.0, min(1.0, x)))


@dataclass
class SignalInputs:
    ctc_posterior: float
    ctc_llr: float
    asr_similarity: float | None
    asr_overlap: float
    energy_ratio: float
    voiced_fraction: float
    boundary_agreement: float | None
    duration_sec: float
    syllables: int
    tau_song: float


@dataclass
class ConfidenceResult:
    confidence: float
    signals: dict[str, float] = field(default_factory=dict)
    root_cause: str | None = None


def compute_signals(inp: SignalInputs) -> dict[str, float]:
    # 1) CTC (calibrated for sung/reverb MMS_FA logits where real p90 LLR is ~+1.0 nats)
    post_comp = _clip01((inp.ctc_posterior - 0.15) / 0.70)
    llr_comp = _clip01((inp.ctc_llr + 2.2) / 3.8)
    s_ctc = 0.5 * post_comp + 0.5 * llr_comp

    # 2) ASR lexical + temporal agreement
    if inp.asr_similarity is None or inp.asr_similarity <= 0.0:
        s_asr = 0.0
    else:
        temporal = _clip01(inp.asr_overlap)
        s_asr = _clip01(inp.asr_similarity) * (0.25 + 0.75 * temporal)

    # 3) Voice energy + F0 voicing
    energy_comp = _clip01((inp.energy_ratio - 0.05) / 0.40)
    voicing_comp = _clip01(inp.voiced_fraction / 0.60)
    s_voice = 0.45 * energy_comp + 0.55 * voicing_comp

    # 4) Stability
    if inp.boundary_agreement is not None:
        s_stability = _clip01(inp.boundary_agreement)
    else:
        s_stability = _clip01((inp.ctc_posterior - 0.10) / 0.80)

    # 5) Duration plausibility
    lo, hi = duration_bounds(inp.syllables, inp.tau_song)
    d = max(0.0, inp.duration_sec)
    if d < lo:
        s_duration = _clip01(d / max(lo, 1e-6))
    elif d > hi:
        s_duration = _clip01(1.0 - (d - hi) / max(hi, 1e-6))
    else:
        s_duration = 1.0

    return {
        "ctc": float(s_ctc),
        "asr": float(s_asr),
        "voice": float(s_voice),
        "stability": float(s_stability),
        "duration": float(s_duration),
    }


def weights_for_quality(quality: str) -> dict[str, float]:
    return dict(QUALITY_WEIGHTS.get(quality, WEIGHTS))


def fuse_signals(signals: dict[str, float], weights: dict[str, float] | None = None) -> float:
    w_map = WEIGHTS if weights is None else weights
    total = 0.0
    for key, w in w_map.items():
        total += w * _clip01(float(signals.get(key, 0.0)))
    return _clip01(total)


def _root_causes(signals: dict[str, float], inp: SignalInputs) -> list[str]:
    causes: list[str] = []
    if signals["ctc"] < 0.45:
        if inp.ctc_posterior < 0.30:
            causes.append("low_ctc_posterior")
        else:
            causes.append("low_ctc_margin")
    if signals["asr"] < 0.45:
        if inp.asr_similarity is None or inp.asr_similarity <= 0.0:
            causes.append("asr_no_match")
        elif inp.asr_overlap < 0.25:
            causes.append("asr_timing_mismatch")
        else:
            causes.append("asr_low_similarity")
    if signals["voice"] < 0.35:
        causes.append("weak_vocal_energy_or_voicing")
    if signals["stability"] < 0.45:
        if inp.boundary_agreement is not None:
            causes.append("dual_stream_boundary_disagreement")
        else:
            causes.append("unstable_ctc_posterior")
    if signals["duration"] < 0.50:
        causes.append("duration_implausible")
    return causes


def score_word_confidence(inp: SignalInputs, quality: str = "clean") -> ConfidenceResult:
    signals = compute_signals(inp)
    weights = weights_for_quality(quality)
    if quality != "clean":
        # ASR-only fallback: zero voice/stability contribution explicitly.
        signals = dict(signals)
        for key, w in weights.items():
            if w <= 0.0:
                signals[key] = 0.0
    fused = fuse_signals(signals, weights)
    causes = _root_causes(signals, inp)
    root_cause: str | None = None
    if fused < CONF_THRESHOLD:
        if causes:
            # Report the weakest contributing signal(s) first.
            causes_sorted = sorted(causes, key=lambda c: _cause_severity(c, signals, inp))
            root_cause = "|".join(causes_sorted[:3])
        else:
            root_cause = "borderline_low_fusion"
    else:
        root_cause = None
    conf = max(CONF_MIN, min(CONF_MAX, fused))
    return ConfidenceResult(confidence=float(conf), signals=signals, root_cause=root_cause)


def _cause_severity(cause: str, signals: dict[str, float], inp: SignalInputs) -> float:
    if cause.startswith("asr"):
        return signals["asr"]
    if cause.startswith("low_ctc") or cause.startswith("unstable"):
        return signals["ctc"]
    if cause.startswith("weak_vocal"):
        return signals["voice"]
    if cause.startswith("dual_stream"):
        return signals["stability"]
    if cause.startswith("duration"):
        return signals["duration"]
    return 1.0


def decoupled_confidence(reason: str) -> ConfidenceResult:
    conf = 0.05
    signals = {"ctc": 0.0, "asr": 0.0, "voice": 0.0, "stability": 0.0, "duration": 0.0}
    return ConfidenceResult(
        confidence=float(conf),
        signals=signals,
        root_cause=f"decoupled:{reason}",
    )


def confidence_cap(conf: float, decoupled: bool) -> float:
    c = max(CONF_MIN, min(CONF_MAX, float(conf)))
    if decoupled:
        c = min(c, DECOUPLED_MAX)
    return float(c)


def summarize_confidences(values: list[float], decoupled_flags: list[bool] | None = None) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "min": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "max": 0.0,
            "ge_070": 0,
            "ge_070_pct": 0.0,
            "lt_070": 0,
            "lt_070_pct": 0.0,
            "calibration": "heuristic_uncalibrated",
        }
    vals = sorted(float(v) for v in values)
    ge = sum(1 for v in vals if v >= CONF_THRESHOLD)
    median = vals[n // 2] if n % 2 == 1 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
    out: dict[str, Any] = {
        "n": n,
        "min": round(vals[0], 5),
        "median": round(median, 5),
        "mean": round(sum(vals) / n, 5),
        "max": round(vals[-1], 5),
        "ge_070": int(ge),
        "ge_070_pct": round(100.0 * ge / n, 2),
        "lt_070": int(n - ge),
        "lt_070_pct": round(100.0 * (n - ge) / n, 2),
        "calibration": "heuristic_uncalibrated_signals_fusion",
        "weights": dict(WEIGHTS),
        "caps": {"min": CONF_MIN, "max": CONF_MAX, "decoupled_max": DECOUPLED_MAX},
    }
    if decoupled_flags is not None and len(decoupled_flags) == n:
        dec_vals = [v for v, d in zip(values, decoupled_flags) if d]
        anc_vals = [v for v, d in zip(values, decoupled_flags) if not d]
        out["anchored"] = summarize_confidences(anc_vals)
        out["decoupled"] = summarize_confidences(dec_vals)
    return out
