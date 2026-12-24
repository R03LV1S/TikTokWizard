"""R19 void gates — the 2:57->3:42 audit (maintainer ear-test on render v7).

v7 rendered THREE captions into a void where the maintainer hears no sung
words ("Después dicen" ends 2:56.5; next sung line is 3:42):
  - line 56 (0-based 55) "(Gracias, gracias)" @176.51 — P2 Pass C causal
    slot; lead stem 0.61x song median (reverb off "dicen", not a vocal);
  - line 57 (0-based 56) "A mi pai..." @192.66 — QA suspect + structural
    mismatch flagged by the engine's own correction pass, proposal recorded,
    NOT applied, rendered anyway (lead 1.05x);
  - line 58 (0-based 57) "(Gracias, gracias)" @198.76 — P4 snapped the real
    3:42 chorus ad-lib there from 222.04 on MASK evidence alone (the Otsu
    mask reads backing bleed as "vocal" — proven in r19_p1_diagnosis; the
    target's lead RMS is 1.47x vs 1.90-2.03x for ear-confirmed ad-libs).
Meanwhile the real 3:42 chorus (lead 1.65x) lost its captions.

Fixes under test (2026-12-22/23):
  F1: P4 snap targets require sung-level LEAD energy (P4_MIN_LEAD_RATIO);
      no evidence -> no snap, fail-loud. Mask-only snapping is banned.
  F2: P2 Pass B dip-snap respects the same [min_late, max_shift] band as
      Pass A — an out-of-band dip target is a re-assignment, not an onset
      fix (the -23.3s class).
  F3: QA-flagged lines (ungrounded / structural mismatch) whose window sits
      below sung-level lead energy get render=False: honest void — kept in
      the manifest and lyrics_synced (vocabulary invariant), never rendered
      as a caption where no vocal is grounded. Timing is never moved.
"""

from __future__ import annotations

import numpy as np

from src.align_v2.correct import RENDER_MIN_LEAD_RATIO, apply_qa_corrections
from src.align_v2.placement import (
    P4_MIN_LEAD_RATIO,
    snap_late_lines,
    snap_repeat_lines,
)

SR = 16000


def _sig(loud_spans, total=130.0, loud=0.5, quiet=0.001):
    """Synthetic lead-stem signal: ``loud`` amplitude inside the spans."""
    n = int(total * SR)
    s = np.full(n, quiet, dtype=np.float32)
    for a, b in loud_spans:
        s[int(a * SR):int(b * SR)] = loud
    return s


def _w(text, st, en, li):
    return {
        "word": text,
        "start_sec": st,
        "end_sec": en,
        "duration_cs": max(3, int(round((en - st) * 100))),
        "line_index": li,
        "confidence": 0.5,
    }


def ln(text, st, en):
    return {"text": text, "start_sec": st, "end_sec": en}


def _mask(spans, total=130.0, spf=0.1):
    n = int(total / spf) + 2
    m = [False] * n
    for a, b in spans:
        for i in range(int(a / spf), min(int(b / spf), n)):
            m[i] = True
    return m


def _adlib_fixture():
    """li3 = repeat-like ad-lib at the echo occurrence (109.4-112.76); cue
    line li2 ends 85.1; free mask run 85.2-89.0 adjacent to the cue end —
    the exact P4 snap-candidate shape (PaoPao line-32 fixture, miniaturized).
    """
    return [
        _w("(Gracias,", 60.0, 60.4, 0),
        _w("gracias)", 60.6, 61.0, 0),
        _w("(Gracias)", 65.0, 65.4, 1),
        _w("A", 81.8, 82.0, 2),
        _w("mi", 82.05, 82.23, 2),
        _w("pai", 82.3, 82.52, 2),
        _w("por", 82.55, 82.82, 2),
        _w("enseñarme", 82.84, 83.92, 2),
        _w("de", 83.93, 84.02, 2),
        _w("distancia", 84.6, 85.1, 2),
        _w("(Gracias)", 109.4, 109.82, 3),
        _w("Gracias", 112.58, 112.76, 3),
        _w("Nunca", 117.9, 118.2, 4),
        _w("he", 118.27, 118.4, 4),
        _w("sido", 118.45, 118.7, 4),
    ]


_MASK_SPANS = [
    (60.0, 61.2),
    (65.0, 65.6),
    (81.8, 85.1),
    (85.2, 89.0),
    (109.4, 112.8),
    (117.9, 119.5),
]


def _p4(words, **kw):
    kw.setdefault("spf", 0.1)
    return snap_repeat_lines(words, _mask(_MASK_SPANS), **kw)


# ---------------------------------------------------------------------------
# F1: P4 snap-target lead-energy gate
# ---------------------------------------------------------------------------


def test_f1_loud_lead_target_snaps():
    words = _adlib_fixture()
    res = _p4(words, lead_sig=_sig([(85.2, 89.0)]), lead_sr=SR, lead_median_rms=0.01)
    assert res["snapped"] == [3]
    lw = sorted((x for x in words if x["line_index"] == 3), key=lambda x: x["start_sec"])
    assert abs(lw[0]["start_sec"] - 85.2) < 0.011


def test_f1_quiet_lead_target_rejected_fail_loud():
    # The PaoPao 3:18 class: the mask shows a free vocal run, but the LEAD
    # stem is quiet there (backing bleed). Mask-only evidence must NOT snap.
    words = _adlib_fixture()
    res = _p4(words, lead_sig=_sig([]), lead_sr=SR, lead_median_rms=0.01)
    assert res["snapped"] == []
    assert 3 in res["rejected"]
    rj = res["rejected"][3]
    assert rj["ratio"] < P4_MIN_LEAD_RATIO
    assert rj["lead_rms"] < rj["required"]
    lw = [x for x in words if x["line_index"] == 3]
    assert any(abs(x["start_sec"] - 109.4) < 1e-9 for x in lw)  # untouched


def test_f1_no_lead_evidence_means_no_snap():
    # lead_sig=None -> the gate cannot verify -> no snap, explicit status.
    words = _adlib_fixture()
    res = _p4(words)
    assert res["snapped"] == []
    assert res["lead_gate"] == "unavailable"


def test_f1_floor_separates_the_measured_classes():
    # Measured on PaoPao (void probe 2026-12-22): ear-confirmed ad-lib runs
    # sit at 1.90-2.03x the song-wide lead median; the void target that
    # swallowed the real 3:42 chorus ad-lib measured 1.47x. The floor sits
    # in the measured gap and errs conservative (reject, never guess).
    words = _adlib_fixture()
    res = _p4(
        words, lead_sig=_sig([(85.2, 89.0)], loud=0.019), lead_sr=SR, lead_median_rms=0.01
    )
    assert res["snapped"] == [3]  # 1.9x >= floor
    words = _adlib_fixture()
    res = _p4(
        words, lead_sig=_sig([(85.2, 89.0)], loud=0.0147), lead_sr=SR, lead_median_rms=0.01
    )
    assert res["snapped"] == []  # 1.47x < floor
    assert 3 in res["rejected"]


# ---------------------------------------------------------------------------
# F2: P2 Pass B shift band
# ---------------------------------------------------------------------------


def _dip_pair(line_start=50.0):
    return [
        _w("(Gracias)", 40.0, 40.4, 0),
        _w("(Gracias)", 46.0, 46.4, 1),
        _w("(Gracias,", line_start, line_start + 0.4, 2),
        _w("gracias)", line_start + 0.6, line_start + 1.0, 2),
    ]


def test_f2_dip_target_beyond_band_is_not_an_onset_fix():
    # PaoPao class: line at 222.04, prev ends 198.72 -> dip target 23.3s
    # away. Long jumps across breaks are where echo-hunts live (Pass A's
    # documented rationale); Pass B must respect the same band.
    words = _dip_pair(50.0)
    sig = _sig([(46.45, 47.05)], total=60.0)
    res = snap_late_lines(words, asr_words=[], acapella_sig=sig, sr=SR)
    assert res["shifted"] == []
    lw = sorted((x for x in words if x["line_index"] == 2), key=lambda x: x["start_sec"])
    assert abs(lw[0]["start_sec"] - 50.0) < 1e-9


def test_f2_dip_within_band_still_snaps():
    # The 5:28 gracias class (shift ~1.3s) must keep working.
    words = _dip_pair(47.0)
    sig = _sig([(46.45, 47.05)], total=60.0)
    res = snap_late_lines(words, asr_words=[], acapella_sig=sig, sr=SR)
    assert 2 in res["shifted"]
    lw = sorted((x for x in words if x["line_index"] == 2), key=lambda x: x["start_sec"])
    assert abs(lw[0]["start_sec"] - 46.45) < 0.011


# ---------------------------------------------------------------------------
# F3: render suppression for flagged lines below the sung-level floor
# ---------------------------------------------------------------------------


def _qa_ungrounded():
    return {
        "qa": {"asr_available": True},
        "line_qa": [
            {"suspect": True, "reasons": ["asr_no_vocal_heard"], "island": (176.51, 177.71)},
        ],
    }


def _adlib_line():
    words = [
        _w("(Gracias,", 176.51, 177.11, 0),
        _w("gracias)", 177.13, 177.71, 0),
    ]
    lines = [{"text": "(Gracias, gracias)", "start_sec": 176.51, "end_sec": 177.71}]
    return words, lines


def test_f3_ungrounded_below_floor_suppresses_render():
    words, lines = _adlib_line()
    res = apply_qa_corrections(
        words, lines, _qa_ungrounded(), None, line_lead_ratio={0: 0.61}
    )
    assert res["suppressed_lines"] == [0]
    assert lines[0]["render"] is False
    assert all(w["render"] is False for w in words)
    assert any(c["type"] == "suppress_ungrounded_render" for c in res["corrections"])
    assert res["suppression_evaluated"] is True


def test_f3_ungrounded_above_floor_still_renders():
    # Idx32 "(Gracias) Gracias" @85.20: ungrounded flag BUT lead 2.03x —
    # maintainer-ear-confirmed real ad-lib. Suppression must NOT eat it.
    words, lines = _adlib_line()
    res = apply_qa_corrections(
        words, lines, _qa_ungrounded(), None, line_lead_ratio={0: 2.03}
    )
    assert res["suppressed_lines"] == []
    assert "render" not in lines[0]
    assert res["suppression_evaluated"] is True


def test_f3_no_lead_evidence_means_no_suppression():
    words, lines = _adlib_line()
    res = apply_qa_corrections(words, lines, _qa_ungrounded(), None, line_lead_ratio=None)
    assert res["suppressed_lines"] == []
    assert "render" not in lines[0]
    assert res["suppression_evaluated"] is False


def test_f3_structural_mismatch_below_floor_suppresses_render():
    # "A mi pai..." @192.66: QA suspect + island deviates from peers; the
    # engine's own proposal was recorded but the line rendered into the void.
    words = [
        _w("A", 192.66, 192.8, 0),
        _w("mi", 192.85, 193.0, 0),
        _w("pai", 193.05, 193.3, 0),
    ]
    lines = [{"text": "A mi pai por enseñarme de sustancias"}]
    qa = {
        "qa": {"asr_available": True},
        "line_qa": [
            {"suspect": True, "reasons": [], "island": (192.66, 198.72)},
            {"suspect": False, "reasons": [], "island": (61.09, 64.78)},
            {"suspect": False, "reasons": [], "island": (61.09, 64.78)},
        ],
    }

    class _ST:
        is_repeat = True
        occurrence_index = 1

    class _SM:
        def struct(self, i):
            return _ST()

        def peers(self, i):
            return [1, 2]

    res = apply_qa_corrections(words, lines, qa, _SM(), line_lead_ratio={0: 1.05})
    assert res["structural_mismatches"] == [0]
    assert res["suppressed_lines"] == [0]
    assert lines[0]["render"] is False
    assert all(w["render"] is False for w in words)


def test_f3_floor_is_measured_not_arbitrary():
    # Documented measurements (void probe 2026-12-22): void-caption slots
    # 0.61x / 0.97x / 1.05x / 1.09x lead median; ear-confirmed real ad-lib
    # 2.03x; sung lines >= 1.43x. The floor must sit in that gap.
    assert 1.09 < RENDER_MIN_LEAD_RATIO < 1.43


# ---------------------------------------------------------------------------
# F3 two-channel exemption (F-E, 2026-12-23): a REAL backing-layer ad-lib
# must not be suppressed by the lead-only floor. Measured on PaoPao: real
# orphan backing ad-libs 2.6-3.2x backing median; the echo-tail FAKE seat
# measured 2.87x backing BUT sits 0.05s after the previous line's end
# (causal-contiguous reverb); the void FAKE seat measured 1.80x. The
# exemption requires strong backing AND an orphan position (gap > 1.0s)
# AND the parenthetical ad-lib class AND never a structural mismatch.
# ---------------------------------------------------------------------------


def _qa_two_lines():
    return {
        "qa": {"asr_available": True},
        "line_qa": [
            {"suspect": False, "reasons": [], "island": (370.0, 373.3)},
            {"suspect": True, "reasons": ["asr_no_vocal_heard"], "island": (389.2, 390.1)},
        ],
    }


def _adlib_after_cue():
    words = [
        _w("algo", 370.76, 372.0, 0),
        _w("resto", 372.0, 373.30, 0),
        _w("(Gracias,", 389.28, 389.66, 1),
        _w("gracias)", 389.66, 390.04, 1),
    ]
    lines = [
        ln("algo resto", 370.76, 373.30),
        ln("(Gracias, gracias)", 389.28, 390.04),
    ]
    return words, lines


def test_f3_backing_exempt_rescues_orphan_adlib():
    # li 89 class: lead 0.97x (below floor) BUT back 3.06x, 15.98s after the
    # previous line end -> real backing vocal, must RENDER.
    words, lines = _adlib_after_cue()
    res = apply_qa_corrections(
        words,
        lines,
        _qa_two_lines(),
        None,
        line_lead_ratio={1: 0.97},
        line_back_ratio={1: 3.06},
    )
    assert res["suppressed_lines"] == []
    assert "render" not in lines[1]
    assert any(c["type"] == "suppress_exempt_backing" for c in res["corrections"])


def test_f3_backing_does_not_rescue_causal_echo_seat():
    # li 55 class: back 2.87x BUT the seat is 0.05s after the previous end
    # (Pass-C causal slot = contiguous reverb off the previous line) -> the
    # exemption must NOT resurrect the void caption.
    words = [
        _w("dicen", 175.0, 176.46, 0),
        _w("(Gracias,", 176.51, 177.11, 1),
        _w("gracias)", 177.11, 177.71, 1),
    ]
    lines = [
        ln("después dicen", 173.14, 176.46),
        ln("(Gracias, gracias)", 176.51, 177.71),
    ]
    qa = {
        "qa": {"asr_available": True},
        "line_qa": [
            {"suspect": False, "reasons": [], "island": (173.14, 176.46)},
            {"suspect": True, "reasons": ["asr_no_vocal_heard"], "island": (176.51, 177.71)},
        ],
    }
    res = apply_qa_corrections(
        words, lines, qa, None, line_lead_ratio={1: 0.61}, line_back_ratio={1: 2.87}
    )
    assert res["suppressed_lines"] == [1]
    assert lines[1]["render"] is False


def test_f3_backing_below_threshold_still_suppressed():
    # li 59@256.71 class: back 1.80x < 2.5x -> void seat stays suppressed.
    words, lines = _adlib_after_cue()
    res = apply_qa_corrections(
        words,
        lines,
        _qa_two_lines(),
        None,
        line_lead_ratio={1: 1.09},
        line_back_ratio={1: 1.80},
    )
    assert res["suppressed_lines"] == [1]
    assert lines[1]["render"] is False


def test_f3_structural_mismatch_never_exempt():
    # A mismatch-flagged line is a WRONG-ISLAND flag, not an ungrounded one:
    # strong backing must not rescue it into rendering at the wrong place.
    words, lines = _adlib_after_cue()
    lines[1]["text"] = "(Gracias, gracias)"
    qa = {
        "qa": {"asr_available": True},
        "line_qa": [
            {"suspect": False, "reasons": [], "island": (370.0, 373.3)},
            {"suspect": True, "reasons": [], "island": (389.28, 390.04)},
            {"suspect": False, "reasons": [], "island": (222.04, 225.70)},
            {"suspect": False, "reasons": [], "island": (222.04, 225.70)},
        ],
    }

    class _ST:
        is_repeat = True
        occurrence_index = 1

    class _SM:
        def struct(self, i):
            return _ST() if i == 1 else None

        def peers(self, i):
            return [2, 3]

    res = apply_qa_corrections(
        words,
        lines,
        qa,
        _SM(),
        line_lead_ratio={1: 0.97},
        line_back_ratio={1: 3.06},
    )
    assert res["structural_mismatches"] == [1]
    assert res["suppressed_lines"] == [1]
    assert lines[1]["render"] is False
