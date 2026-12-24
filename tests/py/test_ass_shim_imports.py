"""R5 acceptance: the engine ASS shim must load in ALL consumer import modes.

Design authority: docs/designs/r5-ass-writer-consolidation.md §4.2 (A2 bare-tier
landmine) — subtitles/ass_writer.py now imports pipeline.ass_core through a
3-tier tower because its consumers load it four different ways:

  1. package-relative   `src.subtitles.ass_writer` (normal app/test path)
  2. bare package       `subtitles.ass_writer` (align_v2 tier-3 import style)
  3. synthetic _dyn_    version.py loads engines via spec_from_file_location
                        with dotless module names (no package context ->
                        relative tier fails, must fall through)
  4. bare core tier     `pipeline.ass_core` with `src` unimportable
                        (last tower resort)

Each test force-executes the shim file fresh so sys.modules caches cannot mask
a broken tier.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DNT = _REPO_ROOT / "workers" / "py" / "engine"
_SRC = _DNT / "src"
_SHIM = _SRC / "subtitles" / "ass_writer.py"

for _p in (str(_DNT), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_SAMPLE_DIALOGUE = [
    {"line_index": 0, "word": "Hola", "start_sec": 1.0, "end_sec": 1.4},
    {"line_index": 0, "word": "mundo", "start_sec": 1.5, "end_sec": 1.9},
]


def _fresh_exec(module_name: str):
    """Execute the shim file under a fresh module object with the given name."""
    spec = importlib.util.spec_from_file_location(module_name, _SHIM)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mode1_package_relative_import() -> None:
    from src.subtitles.ass_writer import write_ass, format_ass_time  # noqa: F401

    assert callable(write_ass)


def test_mode2_bare_package_import(tmp_path: Path) -> None:
    mod = _fresh_exec("subtitles.ass_writer_bare_probe")
    out = tmp_path / "k.ass"
    mod.write_ass(_SAMPLE_DIALOGUE, out)
    assert out.read_bytes().startswith(b"[Script Info]")


def test_mode3_synthetic_dyn_load(tmp_path: Path) -> None:
    """Dotless synthetic name (version.py _dyn_ pattern): relative tier must fail
    and fall through to the src.-qualified tier."""
    mod = _fresh_exec("_r5_fake_dyn_loader")
    assert mod.format_ass_time(1.5) == "0:00:01.50"
    out = tmp_path / "k.ass"
    mod.write_ass(_SAMPLE_DIALOGUE, out)
    data = out.read_bytes()
    assert b"Dialogue: 0,0:00:01.00," in data
    assert b"\r" not in data  # LF endings preserved


def test_mode4_bare_core_tier(tmp_path: Path) -> None:
    """Last resort: `src` unimportable + DO NOT TOUCH off sys.path -> bare
    `pipeline.ass_core` must resolve (src/ on sys.path)."""
    saved_path = list(sys.path)
    saved_mods = {
        k: sys.modules.pop(k)
        for k in list(sys.modules)
        if k == "src" or k.startswith(("src.", "subtitles", "pipeline", "align", "align_v2"))
    }
    try:
        sys.path[:] = [p for p in sys.path if p != str(_DNT)]
        assert str(_SRC) in sys.path
        mod = _fresh_exec("_r5_fake_bare_tier")
        out = tmp_path / "k.ass"
        mod.write_ass(_SAMPLE_DIALOGUE, out)
        assert out.read_bytes().startswith(b"[Script Info]")
    finally:
        sys.path[:] = saved_path
        sys.modules.update(saved_mods)


def test_shim_public_surface_preserved() -> None:
    """subtitles/__init__ re-exports + test-suite import paths must survive."""
    from src.subtitles import format_ass_time as fmt_pkg, write_ass as wa_pkg
    from src.subtitles.ass_writer import (  # noqa: F401
        apply_text_casing,
        format_ass_time,
        write_ass,
    )
    from src.pipeline.ass_writer import apply_text_casing as cas_w2  # noqa: F401

    assert callable(fmt_pkg) and callable(wa_pkg)
    # shared core is single-sourced: both modules resolve the same function
    from src.pipeline.ass_core import apply_text_casing as cas_core

    assert cas_w2 is cas_core