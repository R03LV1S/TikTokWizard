"""Regression tests for full-repository audit & remediation pass (P0/P1/P2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src import automate, cli, cli_interactive
from src.align.integrity_verifier import IntegrityVerifier
from src.align.mms_fa import align_words_star_ctc
from src.align_v2.consensus import ConsensusPolicy, merge_model_candidates
from src.align_v2.ctc_engine import align_global_words
from src.align_v2.occurrence import (
    align_occurrences,
    compute_calibrated_stem_reference,
)
from src.align_v2.schema import ENGINE_V5, validate_manifest
from src.core import hardware
from src.pipeline.lyrics_editor import (
    import_sync_editor_to_entries,
    parse_ass_to_easy_lyrics,
)
from src.pipeline.render import _escape_ffmpeg_drawtext
from src.pipeline.vocal_exporter import export_vocal_stems

SR = 16000


def _sig(spans, total=120.0, amp=0.05, base=0.001):
    s = np.full(int(total * SR), base, dtype=np.float32)
    for a, b in spans:
        s[int(a * SR) : int(b * SR)] = amp
    return s


def _w(text, st, en, li, **extra):
    d = {
        "word": text,
        "start_sec": st,
        "end_sec": en,
        "duration_cs": max(3, int(round((en - st) * 100))),
        "line_index": li,
        "confidence": 0.9,
    }
    d.update(extra)
    return d


# ---------------------------------------------------------------------------
# P0-1: lyric discovery excludes lyrics_sync_editor.txt and manifests
# ---------------------------------------------------------------------------


def test_lyric_discovery_excludes_sync_editor_and_render_manifests(tmp_path: Path):
    proj = tmp_path / "New Love"
    proj.mkdir()
    (proj / "track.mp3").write_bytes(b"fake")
    (proj / "lyrics_sync_editor.txt").write_text(
        "# TIKTOK WIZARD — SYNC & HIGHLIGHT TIMINGS EDITOR\n# [MACHINE_DATA_START]\n{}\n",
        encoding="utf-8",
    )
    (proj / "render_v1.mp4").write_bytes(b"vid")
    (proj / "render_v1.txt").write_text(
        "TIKTOK WIZARD VIDEO RENDER SPECIFICATION & SETTINGS MANIFEST\n",
        encoding="utf-8",
    )
    (proj / "notes_manifest.txt").write_text(
        "SETTINGS MANIFEST\nfoo: bar\n",
        encoding="utf-8",
    )
    real_lyric = proj / "new_love.txt"
    real_lyric.write_text("Hello world\n", encoding="utf-8")

    cli_lyr, _ = cli._find_sources(str(proj))
    assert cli_lyr is not None and Path(cli_lyr) == real_lyric
    assert cli_interactive.find_lyrics(proj) == real_lyric
    assert automate.find_lyrics(proj) == real_lyric


# ---------------------------------------------------------------------------
# P0-3: CTC silence masking actually mutates emissions & marginal_mass set
# ---------------------------------------------------------------------------


def test_ctc_align_global_words_applies_silence_mask_and_sets_marginal_mass():
    rng = np.random.default_rng(42)
    T, V = 40, 29
    logits = torch.from_numpy(rng.normal(0.0, 0.2, size=(T, V)).astype(np.float32))
    # Boost target tokens in BOTH early (silent) and late (active) windows.
    # Silent peak (5.0) > active peak (4.0), so unmasked picks early, while
    # the -6.0 silence penalty drives early down below blank (-1.0 < 0.0).
    logits[2:6, 5] = 5.0
    logits[2:6, 6] = 5.0
    logits[25:29, 5] = 4.0
    logits[25:29, 6] = 4.0
    lp = torch.log_softmax(logits, dim=-1)
    # Mark frames 0..15 silent
    silence = np.zeros(T, dtype=bool)
    silence[:15] = True

    posts_masked = align_global_words(
        lp, [[5, 6]], blank_id=0, star_id=28, silence_frame_mask=silence
    )
    posts_unmasked = align_global_words(
        lp, [[5, 6]], blank_id=0, star_id=28, silence_frame_mask=None
    )
    assert len(posts_masked) == 1
    assert posts_masked[0].marginal_mass > 0.0
    # Unmasked takes the stronger silent early peak; masked is pushed out to active window
    assert posts_unmasked[0].start_frame < 15
    assert posts_masked[0].start_frame >= 15


def test_mms_fa_star_ctc_silence_mask_actually_applies(monkeypatch):
    from src.align import mms_fa

    fake_dict = {"-": 0, "a": 1, "b": 2, "*": 28}
    monkeypatch.setattr(mms_fa, "get_mms_fa", lambda device=None: (None, fake_dict, 28, 0))

    T, V = 40, 29
    lp = torch.full((T, V), -6.0, dtype=torch.float32)
    lp[:, 0] = -0.05
    lp[:, 28] = -2.0
    # Silent early peak stronger than active late peak
    lp[3:6, 1] = -0.05
    lp[3:6, 0] = -6.0
    lp[28:31, 1] = -1.5
    lp[28:31, 0] = -1.5

    silence = np.zeros(T, dtype=bool)
    silence[:15] = True

    unmasked = align_words_star_ctc(lp, ["a"], ["a"], [False], 0.0, 0.02, silence_frame_mask=None)
    masked = align_words_star_ctc(lp, ["a"], ["a"], [False], 0.0, 0.02, silence_frame_mask=silence)
    assert unmasked[0]["_frame0"] < 15
    assert masked[0]["_frame0"] >= 15


# ---------------------------------------------------------------------------
# P0-4: FFmpeg drawtext escaping
# ---------------------------------------------------------------------------


def test_escape_ffmpeg_drawtext_escapes_special_chars():
    raw = r"DJ's: 100% [mix]\live"
    esc = _escape_ffmpeg_drawtext(raw)
    assert "\\\\" in esc
    assert "\\'" in esc
    assert "\\:" in esc
    assert "\\%" in esc
    assert "\\[" in esc
    assert "\\]" in esc


# ---------------------------------------------------------------------------
# P0-5: Sync editor preserves parentheses on ad-libs + parses \kf / \ko
# ---------------------------------------------------------------------------


def test_sync_editor_preserves_parentheses_and_parses_kf_ko(tmp_path: Path):
    editor = tmp_path / "lyrics_sync_editor.txt"
    editor.write_text(
        "# SECTION 2: HUMAN-READABLE EASY-TO-FIX EDITOR\n"
        "Line  1: [00:10.00 -> 00:12.00]  (Gracias, (40cs) gracias) (50cs)\n"
        "Line  2: [00:13.00 -> 00:14.50]  (Yeah) word(35cs) end\n",
        encoding="utf-8",
    )
    entries = import_sync_editor_to_entries(editor)
    assert len(entries) == 2
    assert [w.text for w in entries[0].words] == ["(Gracias,", "gracias)"]
    assert [w.duration_cs for w in entries[0].words] == [40, 50]
    assert [w.text for w in entries[1].words] == ["(Yeah)", "word", "end"]
    assert entries[1].words[1].duration_cs == 35

    ass = tmp_path / "test.ass"
    ass.write_text(
        "[Events]\n"
        "Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\\an5\\pos(540,1200)}{\\kf50}Hello {\\ko40}(yeah)\n",
        encoding="utf-8",
    )
    parsed = parse_ass_to_easy_lyrics(ass)
    assert len(parsed) == 1
    assert [w["word"] for w in parsed[0]["words"]] == ["Hello", "(yeah)"]
    assert [w["duration_cs"] for w in parsed[0]["words"]] == [50, 40]


# ---------------------------------------------------------------------------
# P1-1: Calibrated stem reference across sparse, normal, and dense tracks
# ---------------------------------------------------------------------------


def test_calibrated_stem_reference_stabilizes_sparse_and_dense():
    # PaoPao-like mid-duty-cycle (p50 ~ 0.029, p90 = 0.10 -> exact p50)
    mid_sig = np.concatenate([
        np.full(int(10 * SR), 0.01, dtype=np.float32),
        np.full(int(10 * SR), 0.029, dtype=np.float32),
        np.full(int(10 * SR), 0.10, dtype=np.float32),
    ])
    ref_mid = compute_calibrated_stem_reference(mid_sig, SR)
    assert ref_mid is not None and abs(ref_mid - 0.029) < 1e-4

    # Sparse EDM (p50 ~ 0.005, p90 = 0.10 -> clamped up to 0.25 * p90 = 0.025)
    sparse_sig = np.concatenate([
        np.full(int(20 * SR), 0.005, dtype=np.float32),
        np.full(int(10 * SR), 0.10, dtype=np.float32),
    ])
    ref_sparse = compute_calibrated_stem_reference(sparse_sig, SR)
    assert ref_sparse is not None and abs(ref_sparse - 0.025) < 1e-4

    # Dense vocal/mid-side (p50 ~ 0.08, p90 = 0.10 -> clamped down to 0.45 * p90 = 0.045)
    dense_sig = np.concatenate([
        np.full(int(20 * SR), 0.08, dtype=np.float32),
        np.full(int(10 * SR), 0.10, dtype=np.float32),
    ])
    ref_dense = compute_calibrated_stem_reference(dense_sig, SR)
    assert ref_dense is not None and abs(ref_dense - 0.045) < 1e-4


# ---------------------------------------------------------------------------
# P1-3: occurrence.py edge cases + echo_model filtering
# ---------------------------------------------------------------------------


def test_occurrence_line0_adlib_and_bracketed_adlib_and_tight_gap():
    words = [
        _w("[Yeah]", 5.0, 6.0, 0),
        _w("Verso", 10.0, 14.0, 1),
        _w("(Oh)", 14.01, 14.51, 2),
        _w("Dos", 14.03, 18.0, 3),  # tight gap ns - pe = 0.02s
    ]
    lines = [
        {"text": "[Yeah]", "start_sec": 5.0, "end_sec": 6.0},
        {"text": "Verso", "start_sec": 10.0, "end_sec": 14.0},
        {"text": "(Oh)", "start_sec": 14.01, "end_sec": 14.51},
        {"text": "Dos", "start_sec": 14.03, "end_sec": 18.0},
    ]
    # Strong orphan backing at 7.0-8.0 for line 0 [Yeah]
    lead = _sig([(10.0, 18.0)], total=30.0, amp=0.05)
    back = _sig([(7.0, 8.0)], total=30.0, amp=0.04)
    res = align_occurrences(words, lines, lead, SR, 0.01, back, SR, 0.01)
    assert 0 in res["filled"]
    assert abs(lines[0]["start_sec"] - 7.0) <= 0.3
    assert lines[0]["start_sec"] < lines[0]["end_sec"]
    # Tight gap must never invert or crash
    for ln in lines:
        assert float(ln["start_sec"]) <= float(ln["end_sec"])


def test_occurrence_echo_model_rejects_echo_tail_in_orphan_search():
    words = [
        _w("A", 10.0, 14.0, 0),
        _w("(Echo)", 14.05, 15.05, 1),
        _w("B", 40.0, 44.0, 2),
    ]
    lines = [
        {"text": "A", "start_sec": 10.0, "end_sec": 14.0},
        {"text": "(Echo)", "start_sec": 14.05, "end_sec": 15.05},
        {"text": "B", "start_sec": 40.0, "end_sec": 44.0},
    ]
    # Primary vocal at 10-14 (5.0x lead), echo-tail candidate at 15.5-16.5 (lead 1.0x < 1.6x,
    # gap 1.5s <= 2.0s; past flush window so orphan mode must evaluate and reject it as echo_tail).
    # Real orphan ad-lib at 28.0-29.0 (lead 0.1x, well past primary, back 3.0x).
    lead = _sig([(10.0, 14.0), (40.0, 44.0)], total=60.0, amp=0.05)
    lead[int(15.5 * SR) : int(16.5 * SR)] = 0.010  # sub-floor tail
    back = _sig([], total=60.0)
    back[int(15.5 * SR) : int(16.5 * SR)] = 0.045  # louder echo tail (4.5x)
    back[int(28.0 * SR) : int(29.0 * SR)] = 0.030  # true orphan (3.0x)
    res = align_occurrences(words, lines, lead, SR, 0.01, back, SR, 0.01)
    assert res["filled"] == [1]
    assert res["detail"][1]["mode"] == "orphan"
    assert 27.9 <= res["detail"][1]["new"][0] <= 28.1


def test_occurrence_voided_adlib_does_not_poison_placed_end():
    words = [
        _w("A", 10.0, 14.0, 0),
        _w("(Ghost)", 35.0, 36.0, 1),  # base wrongly placed past next anchor
        _w("B", 20.0, 24.0, 2),
    ]
    lines = [
        {"text": "A", "start_sec": 10.0, "end_sec": 14.0},
        {"text": "(Ghost)", "start_sec": 35.0, "end_sec": 36.0},
        {"text": "B", "start_sec": 20.0, "end_sec": 24.0},
    ]
    lead = _sig([(10.0, 14.0), (20.0, 24.0)], total=60.0)
    back = _sig([], total=60.0)
    res = align_occurrences(words, lines, lead, SR, 0.01, back, SR, 0.01)
    assert res["voided"] == [1]


def test_occurrence_anchor_search_never_jumps_past_next_kept_anchor():
    # li0 kept at 10-14, li1 dead at 15-17, li2 kept at 20-24; strongest lead
    # in song is at 50-54 (past li2). li1 must NOT jump to 50-54 over li2!
    words = [
        _w("A", 10.0, 14.0, 0),
        _w("Dead", 15.0, 17.0, 1),
        _w("B", 20.0, 24.0, 2),
    ]
    lines = [
        {"text": "A", "start_sec": 10.0, "end_sec": 14.0},
        {"text": "Dead", "start_sec": 15.0, "end_sec": 17.0},
        {"text": "B", "start_sec": 20.0, "end_sec": 24.0},
    ]
    lead = _sig([(10.0, 14.0), (20.0, 24.0), (50.0, 54.0)], total=80.0, amp=0.05)
    back = _sig([], total=80.0)
    res = align_occurrences(words, lines, lead, SR, 0.01, back, SR, 0.01)
    assert res["kept"] == [0, 2]
    assert 1 not in res["moved"]
    assert 1 in res["voided"]
    assert res["repair_clamps"] == []


# ---------------------------------------------------------------------------
# P1-5: Consensus tight_agree effective posterior passes validate_manifest
# ---------------------------------------------------------------------------


def test_consensus_tight_agree_passes_manifest_floor_validation():
    base = [
        {
            "word": "test",
            "start_sec": 1.0,
            "end_sec": 1.3,
            "posterior": 0.1,
            "null_llr": 0.1,
            "confidence": 0.1,
            "is_cemented": False,
            "line_index": 0,
            "is_parenthetical": False,
        }
    ]
    model_outputs = {
        "mms_fa": [
            {
                "start_sec": 1.0,
                "end_sec": 1.3,
                "posterior": 0.20,
                "null_llr": 0.2,
                "confidence": 0.5,
                "vocal_vad_ratio": 0.9,
            }
        ],
        "echora_fixed": [
            {
                "start_sec": 1.02,
                "end_sec": 1.32,
                "posterior": 0.88,
                "null_llr": 2.0,
                "confidence": 0.90,
                "vocal_vad_ratio": 0.9,
            }
        ],
    }
    merged = merge_model_candidates(
        base, model_outputs, policy=ConsensusPolicy(word_target=0.85)
    )
    assert merged[0]["is_cemented"] is True
    assert merged[0]["posterior"] == pytest.approx(0.88, abs=1e-4)
    manifest = {
        "engine": ENGINE_V5,
        "total_words": 1,
        "total_input_lines": 1,
        "total_duration_sec": 5.0,
        "cemented_words_ge_95_count": 1,
        "uncemented_words_count": 0,
        "words": merged,
        "lines": [{"index": 1, "start_sec": 1.0, "end_sec": 1.32, "text": "test"}],
    }
    errs = validate_manifest(manifest, word_target=0.85)
    assert errs == []


# ---------------------------------------------------------------------------
# P1-7: IntegrityVerifier passes valid short tracks
# ---------------------------------------------------------------------------


def test_integrity_verifier_passes_valid_short_track():
    v = IntegrityVerifier(word_target=0.95)
    sr = 16000
    sig = np.zeros(sr * 6, dtype=np.float32)
    sig[int(1.0 * sr) : int(1.5 * sr)] = 0.2
    sig[int(1.6 * sr) : int(2.2 * sr)] = 0.2
    sig[int(2.5 * sr) : int(2.9 * sr)] = 0.2
    sig[int(3.1 * sr) : int(3.8 * sr)] = 0.2
    words = [
        {"word": "one", "start_sec": 1.0, "end_sec": 1.5, "confidence": 0.96, "is_cemented": True},
        {"word": "two", "start_sec": 1.6, "end_sec": 2.2, "confidence": 0.97, "is_cemented": True},
        {"word": "three", "start_sec": 2.5, "end_sec": 2.9, "confidence": 0.95, "is_cemented": True},
        {"word": "four", "start_sec": 3.1, "end_sec": 3.8, "confidence": 0.98, "is_cemented": True},
    ]
    windows = [
        {"index": 1, "start_sec": 1.0, "end_sec": 2.2, "text": "one two"},
        {"index": 2, "start_sec": 2.5, "end_sec": 3.8, "text": "three four"},
    ]
    res = v.anti_fabrication_gate(words, 6.0, sig, sr, windows, "dummy")
    assert res["checks"]["gap_entropy"]["pass"] is True
    assert res["checks"]["line_31_region"]["pass"] is True
    assert res["checks"]["line_33_region"]["pass"] is True
    assert res["overall_pass"] is True


# ---------------------------------------------------------------------------
# P1-9: hardware.resolve_active_profile updates stem_device on TW_STEM_MODEL override
# ---------------------------------------------------------------------------


def test_resolve_active_profile_updates_stem_device_on_model_override(monkeypatch):
    fake_profile = hardware.ComputeProfile(
        profile_id="intel_arc_dml",
        compute_mode="gpu",
        display_name="Intel Arc GPU",
        gpu_vendor="intel",
        gpu_name="Arc Pro B70",
        cpu_name="Ryzen",
        os_label="Windows",
        stem_mode="fast",
        stem_model=hardware.STEM_MODEL_FAST,
        stem_device="dml",
        align_device="cpu",
        whisper_device="cpu",
        whisper_compute_type="int8",
        onnx_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
        video_codec="h264_qsv",
        bs_roformer_on_gpu=False,
    )
    monkeypatch.delenv("TW_COMPUTE_MODE", raising=False)
    monkeypatch.setattr(hardware, "load_compute_profile", lambda path=None: fake_profile)
    monkeypatch.setenv("TW_STEM_MODEL", hardware.STEM_MODEL_HQ)
    prof = hardware.resolve_active_profile()
    assert prof.stem_mode == "hq"
    assert prof.stem_device == "cpu"

    monkeypatch.setenv("TW_STEM_MODEL", hardware.STEM_MODEL_FAST)
    prof2 = hardware.resolve_active_profile()
    assert prof2.stem_mode == "fast"
    assert prof2.stem_device == "dml"


# ---------------------------------------------------------------------------
# P1-10: vocal_exporter checks source_audio_size
# ---------------------------------------------------------------------------


def test_vocal_exporter_detects_size_change_with_same_filename(tmp_path: Path, monkeypatch):
    proj = tmp_path / "Song"
    proj.mkdir()
    audio = proj / "track.mp3"
    audio.write_bytes(b"new-audio-content-longer")

    stems_dir = proj / ".data" / "stems"
    stems_dir.mkdir(parents=True)
    (stems_dir / "acapella_full.wav").write_bytes(b"old-stem")
    (stems_dir / "backend_info.json").write_text(
        json.dumps(
            {
                "stem_separation_backend": "bs_roformer_cpu",
                "source_audio_name": "track.mp3",
                "source_audio_size": 1,
            }
        ),
        encoding="utf-8",
    )

    rebuilt = {"called": False}

    class _FakeEngine:
        def _build_stems(self, mp3_path, stems_dir):
            rebuilt["called"] = True

    import src.align.pipeline as align_pipe

    monkeypatch.setattr(align_pipe, "UniversalEngine", _FakeEngine)
    export_vocal_stems(proj, audio_path=audio, export_mp3=False, log_fn=lambda _: None)
    assert rebuilt["called"] is True


# ---------------------------------------------------------------------------
# P1-8: cli.py --occurrence-align sets env var; sys.executable safe check
# ---------------------------------------------------------------------------


def test_cli_exports_occurrence_align_flag():
    src_text = Path(cli.__file__).read_text(encoding="utf-8")
    assert "--occurrence-align" in src_text
    assert 'os.environ["TW_OCCURRENCE_ALIGN"] = "1"' in src_text
    assert "if not is_legacy_v1:" in src_text
    assert sys.executable


def test_max_quality_defaults_whisper_large_v3_and_hq_stems():
    from src.align_v2.pipeline import V5AlignmentEngine
    from src.version import create_alignment_engine

    eng = create_alignment_engine("auto", whisper_size="large-v3")
    assert isinstance(eng, V5AlignmentEngine)
    assert eng.whisper_size == "large-v3"
    assert eng.stem_mode == "hq"
    assert cli_interactive.DEFAULT_CONFIG["whisper_model"] == "large-v3"
    assert cli_interactive.DEFAULT_CONFIG["crf"] == 18
