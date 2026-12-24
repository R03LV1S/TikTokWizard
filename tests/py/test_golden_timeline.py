"""R20 Phase 1 golden harness: the maintainer ear-map as EXECUTABLE TRUTH.

Every engine change must reproduce the ear-verified PaoPao timeline. The
fixture (tests/golden/timeline/paopao_v10/) pins:
  * 13 maintainer-verified retimed placements (tol 0.06s - they are table
    values, not ear approximations) with text-match + index guards;
  * 4 ear-confirmed-correct windows (tol 1.0s - ear approximations);
  * the categorical void ("no words sung until 3:42"): no rendered caption
    may intersect 176.5-222.0s;
  * invariants: 425 words / 95 lines / monotonic / zero unexpected
    suppressions (v10 renders every line);
  * retime provenance: the manifest's maintainer_retime log must match the
    ear-map exactly (applied set, zero rejections).

Point TW_TIMELINE_MANIFEST at any future run's manifest for this song to
check it against the same ear-map (Phase-3 acceptance criterion: the
auto-occurrence aligner must reproduce this WITHOUT the retime table -
that test will live with the aligner; this harness is the per-song contract).

Design: docs/designs/r20-occurrence-safe-alignment.md (P6: golden fixtures
are the regression contract; F-F: whack-a-mole under green gates is banned).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

GOLDEN_DIR = Path(__file__).resolve().parent / "golden" / "timeline" / "paopao_v10"
MANIFEST_PATH = Path(os.environ.get("TW_TIMELINE_MANIFEST", str(GOLDEN_DIR / "alignment_manifest.json")))
EAR_MAP_PATH = GOLDEN_DIR / "ear_map.json"


def _norm(t) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(t or "").lower())


@pytest.fixture(scope="module")
def manifest() -> dict:
    assert MANIFEST_PATH.exists(), f"manifest not found: {MANIFEST_PATH}"
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def ear_map() -> dict:
    return json.loads(EAR_MAP_PATH.read_text(encoding="utf-8"))


def test_song_identity_guard(manifest, ear_map):
    """A foreign song's manifest must never be checked against this ear-map."""
    assert manifest.get("audio_size_bytes") == ear_map["song"]["audio_size_bytes"], (
        "song identity mismatch - wrong manifest for this ear-map"
    )


def test_retimed_verified_windows(manifest, ear_map):
    lines = manifest["lines"]
    for e in ear_map["retimed_verified"]:
        li = e["line_index"]
        assert _norm(lines[li]["text"]) == _norm(e["match_text"]), (
            f"li {li}: text drift {lines[li]['text']!r} != ear-map {e['match_text']!r}"
        )
        assert abs(float(lines[li]["start_sec"]) - e["start_sec"]) <= e["tol_sec"], (
            f"li {li}: start {lines[li]['start_sec']} != ear {e['start_sec']}"
        )
        assert abs(float(lines[li]["end_sec"]) - e["end_sec"]) <= e["tol_sec"], (
            f"li {li}: end {lines[li]['end_sec']} != ear {e['end_sec']}"
        )
        assert lines[li].get("render", True) is not False, (
            f"li {li}: ear-verified line is suppressed - honest-void regression"
        )


def test_confirmed_correct_windows(manifest, ear_map):
    lines = manifest["lines"]
    for e in ear_map["confirmed_correct"]:
        li = e["line_index"]
        assert _norm(lines[li]["text"]) == _norm(e["match_text"]), (
            f"li {li}: text drift {lines[li]['text']!r} != ear-map {e['match_text']!r}"
        )
        assert abs(float(lines[li]["start_sec"]) - e["ear_start_sec"]) <= e["tol_sec"], (
            f"li {li}: onset {lines[li]['start_sec']} != ear {e['ear_start_sec']}"
        )
        if e.get("ear_end_sec") is not None:
            assert abs(float(lines[li]["end_sec"]) - e["ear_end_sec"]) <= e["tol_sec"], (
                f"li {li}: end {lines[li]['end_sec']} != ear {e['ear_end_sec']}"
            )


def test_void_windows_have_no_rendered_captions(manifest, ear_map):
    lines = manifest["lines"]
    for v in ear_map["voids"]:
        a, b = v["start_sec"], v["end_sec"]
        for i, ln in enumerate(lines):
            if ln.get("render", True) is False:
                continue
            s, e = float(ln["start_sec"]), float(ln["end_sec"])
            assert not (s < b - 1e-6 and e > a + 1e-6), (
                f"li {i} ({ln['text']!r}) renders inside ear-confirmed void "
                f"{a}-{b}s ({v['label']})"
            )


def test_invariants(manifest, ear_map):
    inv = ear_map["invariants"]
    assert len(manifest["words"]) == inv["total_words"]
    assert len(manifest["lines"]) == inv["total_lines"]
    lines = manifest["lines"]
    assert all(
        float(lines[i]["end_sec"]) <= float(lines[i + 1]["start_sec"]) + 1e-9
        for i in range(len(lines) - 1)
    ), "line monotonicity violated"
    sup = [i for i, ln in enumerate(lines) if ln.get("render") is False]
    assert sup == inv["render_false_lines"], (
        f"unexpected suppression set {sup} != ear-map {inv['render_false_lines']}"
    )


def test_retime_provenance_matches_ear_map(manifest, ear_map):
    rt = manifest.get("maintainer_retime") or {}
    assert sorted(rt.get("applied") or []) == sorted(
        e["line_index"] for e in ear_map["retimed_verified"]
    ), "manifest retime applied-set diverges from the ear-map"
    assert rt.get("rejected") == [], "retime table has rejected entries"


def test_negative_control_detects_wrong_occurrence(tmp_path):
    """The harness must FAIL a wrong-occurrence manifest.

    Gates that pass no matter what are the disease this harness exists to
    end (F-C/F-F: confidently-wrong alignments shipped under green gates for
    9 renders). Undo one verified placement (li 56 back to its 3:12.66 void
    seat) in a tampered copy and require the checker to reject it.
    """
    import copy
    import subprocess
    import sys

    bad = copy.deepcopy(
        json.loads((GOLDEN_DIR / "alignment_manifest.json").read_text(encoding="utf-8"))
    )
    bad["lines"][56]["start_sec"] = 192.66
    bad["lines"][56]["end_sec"] = 198.72
    p = tmp_path / "bad_manifest.json"
    p.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")

    env = dict(os.environ, TW_TIMELINE_MANIFEST=str(p))
    r = subprocess.run(
        [
            sys.executable, "-m", "pytest", str(Path(__file__).resolve()),
            "-q", "-x", "--no-header", "-p", "no:cacheprovider",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(Path(__file__).resolve().parents[2]),
    )
    assert r.returncode != 0, (
        "negative control FAILED: harness accepted a wrong-occurrence manifest"
    )
