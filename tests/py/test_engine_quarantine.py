"""Acceptance tests for Decision 0: legacy v1 engine quarantine (2026-12-18).

Guards from the revised audit plan (H5 / R6 / R11 acceptance criteria):
- discovery never surfaces the quarantined v1 engine class
- an explicit v1 request raises a clear, actionable error instead of silently
  falling through to another engine
- auto / v2 specs resolve to the modern Greenfield v5 engine
"""

import pytest

from src.version import (
    QUARANTINED_ENGINE_IDS,
    discover_alignment_engines,
    resolve_engine_class,
)


def test_v1_engine_id_is_in_quarantine_set():
    assert "universal_engine_v1" in QUARANTINED_ENGINE_IDS


def test_discovery_excludes_v1_but_still_finds_modern_engine():
    engines = discover_alignment_engines()
    assert engines, "discovery must still find at least one engine"
    ids = {str(getattr(c, "ENGINE_ID", "")) for c in engines}
    assert "universal_engine_v1" not in ids


@pytest.mark.parametrize("spec", ["v1", "1", "1.0", "legacy", "universal_engine_v1"])
def test_explicit_v1_request_raises_with_clear_message(spec):
    with pytest.raises(ValueError, match="QUARANTINED"):
        resolve_engine_class(spec)


@pytest.mark.parametrize("spec", ["auto", "v2"])
def test_auto_and_v2_resolve_to_modern_engine(spec):
    cls = resolve_engine_class(spec)
    eid = str(getattr(cls, "ENGINE_ID", ""))
    module = str(getattr(cls, "__module__", ""))
    assert eid != "universal_engine_v1"
    assert "align_v2" in module or "v5" in eid.lower(), (
        f"expected Greenfield v5 engine, got {eid} from {module}"
    )
