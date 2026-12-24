"""R5 golden-fixture byte-identity tests for ASS writer consolidation.

Design authority: docs/designs/r5-ass-writer-consolidation.md §4.4.

Rules (anti-reward-hacking):
  - Fixtures in tests/golden/ were captured ONCE from pre-swap code and are
    LOCKED (scratch-volume snapshot, see TASK_LEDGER). This test regenerates
    output into a temp dir with the CURRENT code and compares bytes. If a
    refactor changes output, this test FAILS — do NOT regenerate fixtures to
    make it pass.
  - Comparison is in binary mode (read_bytes) so git eol translation can never
    mask or fake a difference; .gitattributes marks tests/golden/*.ass binary.

Canonical runner (repo root):
    DO NOT TOUCH\\venv\\Scripts\\python.exe -m pytest tests/ -q
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_GOLDEN_DIR = _REPO_ROOT / "tests" / "golden"
_GENERATOR = _REPO_ROOT / "scripts" / "generate_ass_golden.py"

# conftest.py already bootstrapped sys.path; re-assert for direct runs.
_DNT = _REPO_ROOT / "workers" / "py" / "engine"
for _p in (str(_DNT), str(_DNT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_generator():
    spec = importlib.util.spec_from_file_location("generate_ass_golden", _GENERATOR)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_gen = _load_generator()
_GOLDEN_FILES = sorted(_GOLDEN_DIR.glob("ass_w*.ass"))

if not _GOLDEN_FILES:  # pragma: no cover - guards against accidentally lost fixtures
    pytest.skip("no golden fixtures present", allow_module_level=True)


@pytest.mark.parametrize(
    "golden", _GOLDEN_FILES, ids=[p.name for p in _GOLDEN_FILES]
)
def test_golden_byte_identity(tmp_path: Path, golden: Path) -> None:
    """Current writer output must be byte-identical to the locked golden file."""
    regenerated = _gen.capture_all(tmp_path)
    name = golden.name
    assert name in regenerated, f"case for golden {name} missing from generator matrix"
    got = regenerated[name].read_bytes()
    want = golden.read_bytes()
    if got != want:
        # Show the first differing line to make diagnosis cheap.
        gl = got.decode("utf-8", "replace").splitlines()
        wl = want.decode("utf-8", "replace").splitlines()
        diff = next(
            (
                (i, g, w)
                for i, (g, w) in enumerate(zip(gl, wl, strict=False))
                if g != w
            ),
            None,
        )
        detail = (
            f"first diff at line {diff[0]}:\n  got : {diff[1]!r}\n  want: {diff[2]!r}"
            if diff
            else f"line count differs: got {len(gl)} vs want {len(wl)}"
        )
        pytest.fail(
            f"BYTE DIVERGENCE in {name} — writer output changed. "
            "Golden fixtures are LOCKED (anti-reward-hacking); fix the writer, "
            f"do not regenerate. {detail}"
        )


def test_golden_set_complete(tmp_path: Path) -> None:
    """No golden file may be orphaned and no generator case may be untracked."""
    regenerated = _gen.capture_all(tmp_path)
    golden_names = {p.name for p in _GOLDEN_FILES}
    got_names = set(regenerated)
    assert got_names == golden_names, (
        f"fixture set drift: only-in-golden={sorted(golden_names - got_names)}, "
        f"only-in-generator={sorted(got_names - golden_names)}"
    )


def test_w3_fixtures_are_crlf_no_eof_newline() -> None:
    """W3 batch writer pins: CRLF line endings + NO trailing newline at EOF.

    Verified empirically 2026-12-18 (design §1, RESOLVED UNKNOWNs). This test
    is the standing proof that Phase 1 leaves W3 byte-untouched AND that any
    future Phase 2 'unification' must consciously re-pin these two properties.
    """
    w3_files = [p for p in _GOLDEN_FILES if p.name.startswith("ass_w3_")]
    assert w3_files, "W3 fixtures missing"
    for p in w3_files:
        data = p.read_bytes()
        assert b"\r\n" in data, f"{p.name}: expected CRLF endings"
        assert not data.endswith(b"\n"), f"{p.name}: unexpected trailing newline"
        # every LF must be part of a CRLF pair
        lf_positions = [i for i, b in enumerate(data) if b == 0x0A]
        for i in lf_positions:
            assert i > 0 and data[i - 1] == 0x0D, f"{p.name}: bare LF at byte {i}"


def test_w1_w2_fixtures_are_lf_with_eof_newline() -> None:
    """W1/W2 pin: LF endings + trailing newline at EOF."""
    for prefix in ("ass_w1_", "ass_w2_"):
        for p in (q for q in _GOLDEN_FILES if q.name.startswith(prefix)):
            data = p.read_bytes()
            assert b"\r" not in data, f"{p.name}: unexpected CR (must be LF-only)"
            assert data.endswith(b"\n"), f"{p.name}: missing trailing newline"