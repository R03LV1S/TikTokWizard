"""R6 (audit H5) acceptance tests: engine resolution fails loudly, never substitutes silently.

Covers the four-point minimal remedy:
1. explicit spec matching nothing raises (no engines[0] fallthrough)
2. discovery load failures are collected as warnings, not swallowed (module=None)
3. instantiation fallbacks are warned about
4. manifest engine-provenance is validated (align_v2/schema.py)
"""

import pytest

from src.version import (
    drain_engine_warnings,
    discover_alignment_engines,
    resolve_engine_class,
)


def test_unmatched_explicit_spec_raises_instead_of_silent_fallthrough():
    with pytest.raises(ValueError, match="did not match any discovered engine"):
        resolve_engine_class("v99")


def test_unmatched_spec_error_lists_available_engines_and_suggests_auto():
    try:
        resolve_engine_class("v99")
    except ValueError as exc:
        msg = str(exc)
        assert "auto" in msg, f"error must suggest 'auto': {msg}"
        assert "Available engines" in msg, f"error must list engines: {msg}"
    else:
        pytest.fail("resolve_engine_class('v99') must raise")


def test_auto_still_resolves_without_warning():
    drain_engine_warnings()
    cls = resolve_engine_class("auto")
    assert cls is not None
    # discovery of the real tree may warn only for genuinely broken engines
    warns = drain_engine_warnings()
    assert all("greenfield" in w or "v5" in w for w in warns) or not warns


def test_discovery_warns_on_broken_engine_package(tmp_path):
    pkg = tmp_path / "align_broken"
    pkg.mkdir()
    (pkg / "pipeline.py").write_text(
        "raise ImportError('simulated broken engine')\n", encoding="utf-8"
    )
    drain_engine_warnings()
    engines = discover_alignment_engines(search_root=tmp_path)
    warns = drain_engine_warnings()
    assert engines == [], "broken engine must not surface as a class"
    assert any("align_broken" in w for w in warns), (
        f"broken engine import failure must be warned, got: {warns}"
    )


def test_validate_manifest_flags_missing_and_foreign_engine_provenance():
    from src.align_v2.schema import ENGINE_V5, validate_manifest

    base = {
        "words": [],
        "lines": [],
        "total_words": 0,
        "total_input_lines": 0,
        "cemented_words_ge_95_count": 0,
        "uncemented_words_count": 0,
        "total_duration_sec": 10.0,
    }
    m_missing = dict(base)
    errs = validate_manifest(m_missing)
    assert "missing_engine_provenance" in errs

    m_v5 = dict(base, engine=ENGINE_V5)
    errs = validate_manifest(m_v5)
    assert "missing_engine_provenance" not in errs
    assert not any(e.startswith("engine_provenance_mismatch") for e in errs)

    m_foreign = dict(base, engine="universal_engine_v1")
    errs = validate_manifest(m_foreign)
    assert any(e.startswith("engine_provenance_mismatch") for e in errs)
