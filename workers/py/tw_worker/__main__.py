"""NDJSON stdio worker: `python -m tw_worker`. stdout = frames only; diagnostics -> stderr."""

from __future__ import annotations

import json
import platform
import sys
from collections.abc import Callable

from . import PROTOCOL

MAX_FRAME_BYTES = 8 * 1024 * 1024


def _caps(_: dict) -> dict:
    caps = {"os": platform.system().lower(), "python": platform.python_version(), "backends": ["cpu"]}
    try:
        import torch  # noqa: PLC0415

        caps["torch"] = torch.__version__
        if torch.cuda.is_available():
            caps["backends"].insert(0, "cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            caps["backends"].insert(0, "mps")
    except Exception as exc:  # fail-loud: report, never hide
        caps["torch_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import onnxruntime as ort  # noqa: PLC0415

        if "DmlExecutionProvider" in ort.get_available_providers():
            caps["backends"].insert(0, "directml")
    except Exception as exc:
        caps["onnxruntime_error"] = f"{type(exc).__name__}: {exc}"
    return caps


HANDLERS: dict[str, Callable[[dict], dict]] = {
    "ping": lambda p: {"pong": True, "echo": p},
    "capabilities": _caps,
}


def handle(line: str) -> dict:
    cid = "unknown"
    try:
        if len(line) > MAX_FRAME_BYTES:
            raise ValueError("frame too large")
        req = json.loads(line)
        cid = str(req.get("correlation_id", "unknown"))
        if req.get("protocol") != PROTOCOL:
            raise ValueError(f"protocol mismatch: {req.get('protocol')!r}")
        fn = HANDLERS.get(req.get("method", ""))
        if fn is None:
            raise KeyError(f"unknown method {req.get('method')!r}")
        return {"protocol": PROTOCOL, "correlation_id": cid, "kind": "response",
                "method": req["method"], "payload": fn(req.get("payload") or {})}
    except Exception as exc:
        return {"protocol": PROTOCOL, "correlation_id": cid, "kind": "error",
                "method": "error", "payload": {"type": type(exc).__name__, "message": str(exc)}}


def main() -> int:
    for line in sys.stdin:
        if line.strip():
            sys.stdout.write(json.dumps(handle(line), separators=(",", ":")) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
