"""Narration feature smoke tests (coverage gap discovered 2026-12-18).

The narration studio (F5-TTS + MMS-FA backends) had ZERO test coverage and
was absent from the import smoke — a recurrence risk the R15 workstream
exists to prevent. These tests pin the module's public surface and the
backend-availability contract WITHOUT requiring model weights or GPU:
the checkers report structured status for installed/absent backends alike,
so the suite stays green on any machine (CI included).

Deliberately NOT covered here (needs weights/GPU — manual/dogfood scope):
actual synthesis via F5-TTS or MMS-FA chunked streaming.
"""

from __future__ import annotations

import inspect

import pytest

g = pytest.importorskip("src.narration.generator", reason="narration module not importable")

EXPECTED_CHECKERS = (
    "check_f5_tts_available",
    "check_mms_fa_available",
    "check_narration_backend",
    "check_narration_backends",
    "detect_persian_script",
)


def test_public_surface_present() -> None:
    for name in EXPECTED_CHECKERS:
        assert callable(getattr(g, name, None)), f"missing public checker: {name}"


def test_checker_signatures_stable() -> None:
    assert list(inspect.signature(g.check_f5_tts_available).parameters) == []
    assert list(inspect.signature(g.check_mms_fa_available).parameters) == []
    sig = inspect.signature(g.check_narration_backends)
    params = list(sig.parameters)
    assert params and params[0] == "app_root", f"unexpected signature: {sig}"


def test_backend_report_structure() -> None:
    """Both backends always reported, with a stable per-backend contract."""
    report = g.check_narration_backends()
    assert isinstance(report, dict)
    assert set(report) >= {"f5_tts", "mms_fa"}, f"missing backend keys: {report.keys()}"
    for key, info in report.items():
        assert isinstance(info, dict), key
        for field in ("available", "mode", "detail", "label"):
            assert field in info, f"{key} missing field {field}: {info}"
        assert isinstance(info["available"], bool)
        assert isinstance(info["mode"], str) and info["mode"]


def test_single_backend_tuple_contract() -> None:
    ok, mode, detail = g.check_narration_backend()
    assert isinstance(ok, bool)
    assert isinstance(mode, str)
    assert isinstance(detail, str)


def test_persian_detection() -> None:
    # The detector requires >=20 Persian-range chars and a >=0.4 Persian
    # ratio of alpha chars — short mixed strings deliberately stay False.
    long_fa = "سلام دنیای پر از رنگ و نور، این یک متن آزمایشی بلند فارسی است"
    assert g.detect_persian_script(long_fa) is True
    assert g.detect_persian_script("Hello world 123") is False
    assert g.detect_persian_script("") is False
    assert g.detect_persian_script("سلام") is False  # below the 20-char threshold