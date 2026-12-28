"""Runtime device selection for Narration Studio (GPU first unless CPU diff is negligible)."""
from __future__ import annotations


def select_tts_device(backend: str, compute_pref: str = "auto") -> str:
    """Return optimal compute device for a TTS backend.

    - os_sapi / os_say / espeak_ng / piper: CPU (sub-200ms on Ryzen; zero VRAM contention).
    - kokoro / f5_tts / mms_tts: Prefer GPU (XPU -> CUDA -> MPS) unless user forces CPU.
    """
    if backend in ("os_sapi", "os_say", "espeak_ng", "piper"):
        return "cpu"
    if (compute_pref or "auto").lower() == "cpu":
        return "cpu"
    try:
        import torch  # noqa: PLC0415

        if getattr(torch, "xpu", None) and torch.xpu.is_available():
            return "xpu"
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"
