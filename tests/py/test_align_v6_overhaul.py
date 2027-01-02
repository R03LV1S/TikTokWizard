"""Unit and invariant tests for Greenfield Alignment Engine v6.0 (`src/align_v6`)."""

from __future__ import annotations

import math

import numpy as np

from src.align_v6.audio_graph import (
    compute_f0_voicing_track,
    compute_sliding_adaptive_vad,
    detect_echo_clone_frames,
    select_best_stream_for_window,
)
from src.align_v6.dual_ctc import (
    compute_articulatory_merit_bounds,
    compute_singing_confidence,
    normalize_lufs,
    peak_pool_word_posterior,
)
from src.align_v6.elastic_matcher import (
    align_lines_to_events_elastic,
    prepare_lyric_lines,
)
from src.align_v6.schema import (
    ENGINE_V6,
    AcousticEvent,
    AlignedWord,
    MultiStreamAudio,
)
from src.align_v6.transient_polish import (
    enforce_strict_monotonicity,
    snap_word_onsets_2ms,
)
from src.version import resolve_engine_class


def test_version_auto_discovers_v6_and_preserves_v2_alias():
    auto_cls = resolve_engine_class("auto")
    assert auto_cls.ENGINE_ID == ENGINE_V6
    assert auto_cls.VERSION == "6.0"

    v6_cls = resolve_engine_class("v6")
    assert v6_cls.ENGINE_ID == ENGINE_V6

    v2_cls = resolve_engine_class("v2")
    assert v2_cls.ENGINE_ID == "greenfield_v5_dual_ctc_consensus"


def test_peak_pool_posterior_resists_blank_dilution_on_sustained_sung_vowel():
    # 20 frames, vocab size 5 (0=blank, 1=a, 2=b, 4=star)
    lp = np.full((20, 5), -6.0, dtype=np.float64)
    lp[:, 0] = math.log(0.95)  # mostly <blank> frames across held vowel
    lp[2, 1] = math.log(0.92)  # sharp attack spike for token 1
    lp[2, 0] = math.log(0.05)
    lp[12, 2] = math.log(0.90)  # sharp attack spike for token 2
    lp[12, 0] = math.log(0.06)

    post, null_llr = peak_pool_word_posterior(lp, [1, 2], 0, 20, blank_id=0, star_id=4)
    assert post >= 0.90
    assert null_llr > 2.0

    conf = compute_singing_confidence(
        posterior=post,
        fb_jitter_sec=0.01,
        word_rms=0.08,
        window_rms_ref=0.08,
        duration_sec=0.40,
    )
    assert conf >= 0.90


def test_normalize_lufs_boosts_quiet_vocal_without_double_negation():
    sr = 16000
    t = np.linspace(0, 0.5, sr // 2, endpoint=False)
    quiet = (0.01 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)  # ~-40 dBFS
    leveled = normalize_lufs(quiet, target_lufs=-16.0, peak_ceiling_db=-0.8)
    in_rms = float(np.sqrt(np.mean(quiet**2)))
    out_rms = float(np.sqrt(np.mean(leveled**2)))
    assert out_rms > in_rms * 5.0
    assert float(np.max(np.abs(leveled))) <= 0.92


def test_elastic_matcher_skips_unwritten_chops_and_decouples_unsung_conflicts():
    lines = prepare_lyric_lines(
        [
            "Llevo días que no salgo de la casa",
            "Gracias",
            "Gracias",
            "Gracias",
            "Gracias",
            "(Ghost ad-lib not in audio)",
            "A mi pai por enseñarme de sustancias",
        ]
    )
    # High-frequency single-word repeat & parenthetical get reduced prior weight
    assert lines[0].prior_weight == 1.0
    assert lines[1].prior_weight <= 0.30
    assert lines[5].prior_weight <= 0.35

    events = [
        AcousticEvent(0, 18.0, 21.0, "Llevo días que no salgo de la casa", ["Llevo", "días", "que", "no", "salgo", "de", "la", "casa"]),
        AcousticEvent(1, 21.2, 21.8, "eh oh chop", ["eh", "oh", "chop"]),  # unwritten chop
        AcousticEvent(2, 22.0, 22.6, "Gracias", ["Gracias"]),
        AcousticEvent(3, 23.0, 23.6, "Gracias", ["Gracias"]),
        AcousticEvent(4, 24.0, 26.5, "A mi pai por enseñarme de sustancias", ["A", "mi", "pai", "por", "enseñarme", "de", "sustancias"]),
    ]

    assignments = align_lines_to_events_elastic(lines, events)
    by_idx = {a.line_index: a for a in assignments}
    assert by_idx[0].status == "anchored" and by_idx[0].event_id == 0
    assert by_idx[6].status == "anchored" and by_idx[6].event_id == 4
    # Unsung ghost parenthetical must NOT steal line 6's anchor
    assert by_idx[5].status == "deferred_inter_anchor"


def test_4stream_selection_rescues_mix_vocal_band_when_acapella_empty():
    sr = 16000
    n = sr
    t = np.linspace(0, 1.0, n, endpoint=False)
    mix_sig = (0.12 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    zero = np.zeros(n, dtype=np.float32)
    audio = MultiStreamAudio(
        sr=sr,
        lead_dry=zero,
        backing_echo=zero,
        acapella_full=zero,
        mix_vocal_band=mix_sig,
    )
    assert select_best_stream_for_window(audio, 0.0, 1.0) == "mix_vocal_band"


def test_sliding_vad_and_f0_voicing_and_echo_clone_detection():
    sr = 16000
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False)
    sig = np.zeros_like(t, dtype=np.float32)
    sig[(t >= 0.4) & (t <= 1.2)] = 0.08 * np.sin(2 * np.pi * 220 * t[(t >= 0.4) & (t <= 1.2)])
    vad, rms = compute_sliding_adaptive_vad(sig, sr=sr, hop_sec=0.02)
    assert float(np.mean(vad[25:55])) >= 0.90

    f0, voicing = compute_f0_voicing_track(sig, sr=sr, hop_sec=0.02)
    assert float(np.mean(voicing[25:55])) >= 0.70
    assert 190.0 <= float(np.median(f0[25:55])) <= 250.0

    # Studio echo clone at 0.5s (1 beat @ 120 BPM) with decayed amplitude
    env = np.zeros(120, dtype=np.float64)
    env[10:25] = np.hanning(15) * 1.0
    env[35:50] = np.hanning(15) * 0.5
    mask = detect_echo_clone_frames(env, fps=50.0, bpm=120.0, ncc_threshold=0.80)
    assert bool(np.any(mask[35:50]))


def test_transient_snap_2ms_and_monotonicity_and_merit_bounds():
    sr = 16000
    sig = np.zeros(sr, dtype=np.float32)
    # Sharp consonant transient at 0.210s
    sig[int(0.210 * sr) : int(0.260 * sr)] = 0.25
    words = [
        AlignedWord("enseñarme", 0, 0.200, 0.500),
        AlignedWord("(Gracias,", 0, 0.480, 0.750),  # intentional overlap
    ]
    snapped = snap_word_onsets_2ms(words, sig, sr=sr)
    mono = enforce_strict_monotonicity(snapped)
    assert abs(mono[0].start_sec - 0.210) <= 0.015
    assert mono[0].end_sec <= mono[1].start_sec
    assert mono[0].word == "enseñarme"
    assert mono[1].word == "(Gracias,"

    min_m, _, max_m = compute_articulatory_merit_bounds("y", tau_song=0.23)
    assert min_m == 0.03
    assert max_m > min_m
