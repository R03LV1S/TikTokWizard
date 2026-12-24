"""R11 (audit H4) acceptance tests: import-tower deletion + _dyn_ loader fix.

Audit-specified acceptance (docs/designs/code-quality-audit-2026-12-18.md row R11):
  - resolve_engine_class("v1"/"v2"/"auto") resolves correctly under both import
    styles after the tower deletion; explicit v1 raises; explicit v2 NEVER
    returns v1.
  - The _dyn_ synthetic-load path (non-default search_root) works for engines
    with their own package-relative imports — the real align_v2 was VERIFIED
    BROKEN on this path before R11 (probe: "attempted relative import with no
    known parent package" at pipeline.py `from .schema import`).

Grounding evidence: Temp\\opencode\\audit\\r11_probes.py (P1 broken _dyn_ load,
P2 no production search_root callers, P3 zero bare-style consumers).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DNT = _REPO_ROOT / "workers" / "py" / "engine"
_SRC = _DNT / "src"

from src.version import (  # noqa: E402
    _load_pipeline_classes,
    drain_engine_warnings,
    resolve_engine_class,
)

V5_ENGINE_ID = "greenfield_v5_dual_ctc_consensus"


def test_auto_resolves_to_v5_never_quarantined_v1():
    drain_engine_warnings()
    cls = resolve_engine_class("auto")
    assert cls.ENGINE_ID == V5_ENGINE_ID


def test_explicit_v2_resolves_to_v5():
    cls = resolve_engine_class("v2")
    assert cls.ENGINE_ID == V5_ENGINE_ID


def test_explicit_v1_still_raises_quarantine():
    with pytest.raises(ValueError, match="QUARANTINED"):
        resolve_engine_class("v1")


def test_tower_is_gone_from_align_v2_pipeline():
    """The 3-tier try/except import tower must be deleted (single style)."""
    text = (_SRC / "align_v2" / "pipeline.py").read_text(encoding="utf-8")
    head = text[:3000]
    assert "except Exception:" not in head.split("from .schema")[0], (
        "import tower re-appeared in align_v2/pipeline.py head"
    )
    assert "from align.integrity_verifier" not in text, (
        "bare-style tier re-appeared in align_v2/pipeline.py"
    )


def test_src_style_import_of_engine_module():
    """Style 1: import as part of the src package (production path)."""
    from src.align_v2 import pipeline as p_src

    assert hasattr(p_src, "IntegrityVerifier")
    assert hasattr(p_src, "write_ass")


def test_bare_style_import_of_engine_module_subprocess():
    """Style 2: bare `align_v2.pipeline` (src/ import root) in a clean process.

    Production topology puts DO NOT TOUCH on sys.path (run.bat bootstrap /
    conftest), so the engine's `from src.*` platform imports resolve; the bare
    root only changes THIS module's own identity, exactly as before R11.
    """
    code = (
        "import sys; "
        f"sys.path.insert(0, r'{_DNT}'); "
        f"sys.path.insert(1, r'{_SRC}'); "
        "import align_v2.pipeline as p; "
        "assert hasattr(p, 'IntegrityVerifier'); "
        "assert hasattr(p, 'write_ass'); "
        "print('BARE_OK')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert res.returncode == 0, f"bare-style import failed:\n{res.stderr[-2000:]}"
    assert "BARE_OK" in res.stdout


def test_dyn_loader_loads_real_align_v2_with_package_relative_imports(tmp_path):
    """THE R11 regression test: non-default search_root -> _dyn_ branch -> the
    REAL align_v2 (whose pipeline.py uses `from .schema import ...`) must load.

    Pre-R11 this returned [] with a swallowed ImportError (probe P1).
    """
    drain_engine_warnings()
    classes = _load_pipeline_classes(_SRC / "align_v2", tmp_path)
    warns = drain_engine_warnings()
    assert not warns, f"_dyn_ load of real align_v2 must be clean, got: {warns}"
    ids = {getattr(c, "ENGINE_ID", "") for c in classes}
    assert V5_ENGINE_ID in ids, f"v5 class missing from _dyn_ load: {ids}"


def test_dyn_loader_warning_still_names_broken_package(tmp_path):
    """Fail-loud preservation (R6/R7): broken engines still warn, name intact."""
    pkg = tmp_path / "align_broken_r11"
    pkg.mkdir()
    (pkg / "pipeline.py").write_text(
        "raise ImportError('simulated')\n", encoding="utf-8"
    )
    drain_engine_warnings()
    from src.version import discover_alignment_engines

    engines = discover_alignment_engines(search_root=tmp_path)
    warns = drain_engine_warnings()
    assert engines == []
    assert any("align_broken_r11" in w for w in warns), warns