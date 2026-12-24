#!/usr/bin/env python3
"""
TikTok Wizard — Dynamic Version & Engine Introspection Engine (SSOT)

Provides universal, self-calibrating version resolution and engine telemetry:
1. Dynamically detects git release tags/commits without hardcoded string drift.
2. Self-introspects active alignment engine classes (V5, V8, etc.) to extract
   engine version, name, and architecture dynamically.
3. Automatically adapts banners, manifests, and companion metadata to the
   live runtime environment with zero manual user intervention.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import subprocess
import sys
import types
from pathlib import Path
from typing import Any
from collections.abc import Sequence

APP_NAME: str = "TikTok Wizard"
CANONICAL_APP_VERSION: str = "1.0.0"
CANONICAL_APP_VERSION_SHORT: str = "1.0"

# Decision 0 (2026-12-18, maintainer decision): the legacy v1 engine is
# QUARANTINED. Its modules (src/align/) remain importable because align_v2
# shares them, but it is excluded from engine discovery and explicit v1
# requests raise instead of silently falling through to another engine (H5).
QUARANTINED_ENGINE_IDS: frozenset = frozenset({"universal_engine_v1"})

# R6 (audit H5): discovery/instantiation failures are collected here instead of
# being swallowed. CLIs drain via drain_engine_warnings() and surface them through
# their existing log callbacks (Decision: no `logging` module mid-refactor).
_ENGINE_WARNINGS: list[str] = []


def _warn(msg: str) -> None:
    _ENGINE_WARNINGS.append(msg)


def drain_engine_warnings() -> list[str]:
    """Pop and return all accumulated engine warnings (CLI log hookup)."""
    out = list(_ENGINE_WARNINGS)
    _ENGINE_WARNINGS.clear()
    return out


_EXTRA_REGISTERED_ENGINES: list[type[Any]] = []


def get_git_tag_or_hash(repo_dir: Path | None = None) -> str | None:
    """
    Query the active git tag or commit hash dynamically.
    Returns version string (without leading 'v') or None if git is unavailable.
    """
    try:
        root = repo_dir or Path(__file__).resolve().parent.parent.parent
        res = subprocess.run(
            ["git", "describe", "--tags", "--always"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=2,
        )
        if res.returncode == 0 and res.stdout.strip():
            raw = res.stdout.strip()
            clean = raw.lstrip("v")
            if "-" in clean:
                return clean.split("-")[0]
            return clean
    except Exception:
        pass
    return None


def _parse_ver_tuple(v: str) -> tuple[int, ...]:
    try:
        parts = [int(p) for p in str(v).strip().lstrip("v").split(".") if p.isdigit()]
        return tuple(parts) if parts else (0,)
    except Exception:
        return (0,)


def get_app_version() -> str:
    """
    Resolve the active TikTok Wizard application version dynamically.
    Uses the newer of the live git repository release tag and CANONICAL_APP_VERSION_SHORT.
    """
    git_v = get_git_tag_or_hash()
    if git_v and git_v.replace(".", "").isdigit():
        if _parse_ver_tuple(git_v) >= _parse_ver_tuple(CANONICAL_APP_VERSION_SHORT):
            return git_v
    return CANONICAL_APP_VERSION_SHORT


def register_alignment_engine(engine_cls: type[Any]) -> None:
    """Register an external alignment engine class for dynamic auto-discovery."""
    if engine_cls not in _EXTRA_REGISTERED_ENGINES:
        _EXTRA_REGISTERED_ENGINES.append(engine_cls)


def _is_engine_class(obj: Any) -> bool:
    return (
        inspect.isclass(obj)
        and hasattr(obj, "ENGINE_ID")
        and hasattr(obj, "VERSION")
        and callable(getattr(obj, "run", None))
    )


def _load_pipeline_classes(pkg_dir: Path, src_root: Path) -> list[type[Any]]:
    """Load alignment engine classes from `<pkg_dir>/pipeline.py` safely."""
    pipeline_py = pkg_dir / "pipeline.py"
    if not pipeline_py.is_file():
        return []
    module = None
    default_src = Path(__file__).resolve().parent
    if src_root.resolve() == default_src.resolve():
        mod_name = f"src.{pkg_dir.name}.pipeline"
        try:
            module = importlib.import_module(mod_name)
        except Exception as _exc:
            _warn(
                f"engine discovery: import of {mod_name} failed: "
                f"{type(_exc).__name__}: {_exc}"
            )
            module = None
    else:
        # R11 (audit H4): PACKAGE-AWARE synthetic load. The former dotless
        # `_dyn_<pkg>_<hash>` name broke ANY engine whose pipeline.py uses its
        # own package-relative imports (`from .schema import ...`) — verified
        # broken for the real align_v2 on 2026-12-18 (probe r11_probes.py P1:
        # "attempted relative import with no known parent package"). Fix:
        # register synthetic parent packages (root -> engine pkg) with proper
        # __path__ so relative imports resolve exactly as in a real tree.
        # Platform imports (src.*) still bind to the canonical src tree, so
        # shared modules (align/, subtitles/, sync/) stay single-instance.
        try:
            root_name = f"_dynroot_{abs(hash(str(src_root.resolve())))}"
            pkg_name = f"{root_name}.{pkg_dir.name}"
            mod_name = f"{pkg_name}.pipeline"

            def _ensure_pkg(name: str, path: Path) -> None:
                if name not in sys.modules:
                    pkg = types.ModuleType(name)
                    pkg.__path__ = [str(path)]
                    sys.modules[name] = pkg

            _ensure_pkg(root_name, src_root)
            _ensure_pkg(pkg_name, pkg_dir)
            # Engine platform imports (src.*) need DO NOT TOUCH on sys.path.
            dnt = str(Path(__file__).resolve().parent.parent)
            if dnt not in sys.path:
                sys.path.insert(0, dnt)

            spec = importlib.util.spec_from_file_location(mod_name, str(pipeline_py))
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = module
                spec.loader.exec_module(module)
            else:
                module = None
        except Exception as _exc:
            _warn(
                f"engine discovery: import of {pkg_dir.name} failed: "
                f"{type(_exc).__name__}: {_exc}"
            )
            module = None

    if module is None:
        return []

    found: list[type[Any]] = []
    for _, obj in inspect.getmembers(module, _is_engine_class):
        if obj not in found:
            found.append(obj)
    return found


def discover_alignment_engines(
    search_root: Path | None = None,
    extra_classes: Sequence[type[Any]] | None = None,
) -> list[type[Any]]:
    """
    Auto-discover all available alignment engine classes (`src/align*` packages)
    sorted descending by semantic VERSION so newly dropped engines (e.g. align_v8)
    become active automatically with zero static code edits.
    """
    src_root = (
        Path(search_root)
        if search_root is not None
        else Path(__file__).resolve().parent
    )
    discovered: list[type[Any]] = []

    if extra_classes:
        for cls in extra_classes:
            if _is_engine_class(cls) and cls not in discovered:
                discovered.append(cls)

    for cls in _EXTRA_REGISTERED_ENGINES:
        if search_root is None and _is_engine_class(cls) and cls not in discovered:
            discovered.append(cls)

    if src_root.is_dir():
        for pkg in sorted(src_root.iterdir(), key=lambda p: p.name.lower()):
            if pkg.is_dir() and pkg.name.startswith("align"):
                for cls in _load_pipeline_classes(pkg, src_root):
                    if cls not in discovered:
                        discovered.append(cls)

    # Decision 0 quarantine filter: legacy v1 engine classes never surface
    # through discovery, so no caller can select them silently or explicitly.
    discovered = [
        c
        for c in discovered
        if str(getattr(c, "ENGINE_ID", "")) not in QUARANTINED_ENGINE_IDS
    ]

    # Sort descending by semantic VERSION, preferring non-legacy over v1 on ties
    discovered.sort(
        key=lambda c: (
            _parse_ver_tuple(str(getattr(c, "VERSION", "0"))),
            0 if getattr(c, "ENGINE_ID", "") == "universal_engine_v1" else 1,
            getattr(c, "__name__", ""),
        ),
        reverse=True,
    )
    return discovered


def resolve_engine_class(
    engine_spec: str | None = None,
    search_root: Path | None = None,
    extra_classes: Sequence[type[Any]] | None = None,
) -> type[Any]:
    """
    Resolve an alignment engine class dynamically from `engine_spec` ('auto', 'v8', 'v5', 'v2', 'v1', ENGINE_ID).
    """
    engines = discover_alignment_engines(
        search_root=search_root, extra_classes=extra_classes
    )
    if not engines:
        raise RuntimeError("No alignment engines discovered.")

    spec = (engine_spec or "auto").strip().lower()
    if spec in ("auto", "latest", "default"):
        return engines[0]

    # Decision 0 quarantine guard: explicit v1 requests must fail loudly instead
    # of silently falling through to a different engine (H5 silent-substitution).
    if spec in ("v1", "1", "1.0", "legacy", "universal_engine_v1"):
        raise ValueError(
            "Engine v1 (src/align/, 'Universal Engine v1.0 (Whisper Guided)') is "
            "QUARANTINED per Decision 0 (2026-12-18, maintainer decision). Its "
            "modules stay importable because align_v2 shares them, but it is no "
            "longer discoverable as an alignment engine. Use --engine v2 (or auto) "
            "for the Greenfield v5 engine."
        )

    # R11: the former "legacy alias v2 -> v1" block below the quarantine raise
    # was DEAD CODE (its spec set is fully covered by the raise above — Decision
    # 0 made explicit v1 unresolvable by design). Removed 2026-12-18.

    if spec in ("v2", "align_v2"):
        for cls in engines:
            if (
                ".align_v2." in getattr(cls, "__module__", "")
                or "v5" in str(getattr(cls, "ENGINE_ID", "")).lower()
            ):
                return cls

    spec_num = spec.lstrip("v")
    for cls in engines:
        eid = str(getattr(cls, "ENGINE_ID", "")).lower()
        ver = str(getattr(cls, "VERSION", "")).lower()
        cname = getattr(cls, "__name__", "").lower()
        if (
            spec == eid
            or spec == cname
            or ver == spec_num
            or ver.startswith(f"{spec_num}.")
        ):
            return cls

    # R6 (H5): an explicit spec that matches nothing must fail loudly instead
    # of silently resolving to the highest engine. 'auto' returned above.
    available = ", ".join(
        sorted(
            {
                str(getattr(c, "ENGINE_ID", "") or getattr(c, "__name__", "?"))
                for c in engines
            }
        )
    )
    raise ValueError(
        f"Engine spec '{engine_spec}' did not match any discovered engine. "
        f"Available engines: {available}. Use 'auto' for the highest-version engine."
    )


def _instantiate_with_signature(cls: type[Any], kwargs: dict[str, Any]) -> Any:
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_var_kw:
        return cls(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params and k != "self"}
    return cls(**filtered)


def create_alignment_engine(
    engine_spec: str | None = None,
    search_root: Path | None = None,
    extra_classes: Sequence[type[Any]] | None = None,
    **kwargs: Any,
) -> Any:
    """
    Instantiate the requested or highest-version discovered alignment engine dynamically,
    inspecting constructor signature for forward compatibility and falling back gracefully.
    """
    engines = discover_alignment_engines(
        search_root=search_root, extra_classes=extra_classes
    )
    primary = resolve_engine_class(
        engine_spec=engine_spec, search_root=search_root, extra_classes=extra_classes
    )

    spec_low = (engine_spec or "auto").strip().lower()
    ordered = [primary]
    if spec_low in ("auto", "latest", "default"):
        for cls in engines:
            if cls not in ordered:
                ordered.append(cls)

    last_exc: Exception | None = None
    for cls in ordered:
        try:
            return _instantiate_with_signature(cls, kwargs)
        except Exception as exc:
            _warn(
                f"engine instantiation fallback: "
                f"{getattr(cls, '__name__', cls)} "
                f"({getattr(cls, 'ENGINE_ID', '?')}) failed: "
                f"{type(exc).__name__}: {exc}"
            )
            last_exc = exc
            continue
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Failed to instantiate any alignment engine.")


def get_engine_info(engine_instance: object | None = None) -> tuple[str, str, str]:
    """
    Introspect the active alignment engine dynamically (either a live instance or
    the highest-version auto-discovered engine class).

    Returns:
        (engine_name, engine_version, engine_display_name)
    """
    target: Any = engine_instance
    if target is None:
        try:
            target = resolve_engine_class("auto")
        except Exception as _exc:
            # R7 (H3): feed the silent-fallback banner path a visible warning.
            _warn(f"engine info: auto-resolution failed: {type(_exc).__name__}: {_exc}")
            target = None

    if target is not None:
        eng_name = getattr(target, "NAME", getattr(target, "name", "Alignment Engine"))
        eng_ver = str(
            getattr(target, "VERSION", getattr(target, "version", get_app_version()))
        )
        eng_disp = getattr(
            target,
            "DISPLAY_NAME",
            getattr(target, "display_name", f"{eng_name} v{eng_ver}"),
        )
        return str(eng_name), str(eng_ver), str(eng_disp)

    # Schema fallback if discovery had no importable engine
    try:
        from src.align_v2.schema import ENGINE_VERSION

        eng_name = "Greenfield Universal Engine"
        eng_ver = str(ENGINE_VERSION)
        eng_disp = f"Greenfield Universal Engine v{eng_ver} (Dual-Model CTC Consensus)"
        return eng_name, eng_ver, eng_disp
    except Exception as _exc:
        # R7 (H3): schema-fallback import failure is now visible.
        _warn(f"engine info: schema fallback import failed: {type(_exc).__name__}: {_exc}")
        app_v = get_app_version()
        return (
            "Greenfield Universal Engine",
            app_v,
            f"Greenfield Universal Engine v{app_v}",
        )


def get_app_header(engine_instance: object | None = None) -> str:
    """
    Generate unified CLI top banner header dynamically.
    """
    app_v = get_app_version()
    _, _, eng_disp = get_engine_info(engine_instance)
    return f"{APP_NAME} v{app_v} ({eng_disp})"
