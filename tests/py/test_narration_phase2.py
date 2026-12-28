"""Phase 2 verification: isolated TTS backends, GPU-first device routing, Piper discovery, and clean VRAM unload."""
from __future__ import annotations

from pathlib import Path

from tw_worker.narration.service import NarrationService
from tw_worker.narration.tts.backend_kokoro import is_kokoro_available, list_kokoro_voices
from tw_worker.narration.tts.backend_neural import is_f5_available, is_mms_available, list_mms_voices
from tw_worker.narration.tts.backend_piper import discover_piper_voices, is_piper_available
from tw_worker.narration.tts.device import select_tts_device


def test_gpu_first_device_routing():
    # Lightweight / OS engines stay on CPU (negligible GPU gain, 0 VRAM contention)
    assert select_tts_device("os_sapi", "auto") == "cpu"
    assert select_tts_device("piper", "auto") == "cpu"
    # Heavy neural engines honor force-CPU
    assert select_tts_device("kokoro", "cpu") == "cpu"
    assert select_tts_device("f5_tts", "cpu") == "cpu"
    assert select_tts_device("mms_tts", "cpu") == "cpu"
    # In auto mode on Intel Arc Pro B70 host, neural engines route to xpu
    import torch

    if getattr(torch, "xpu", None) and torch.xpu.is_available():
        assert select_tts_device("kokoro", "auto") == "xpu"
        assert select_tts_device("f5_tts", "auto") == "xpu"
        assert select_tts_device("mms_tts", "auto") == "xpu"


def test_phase2_backends_installed_in_isolated_env():
    assert is_piper_available() is True
    assert is_kokoro_available() is True
    assert is_f5_available() is True
    assert is_mms_available() is True
    assert len(list_kokoro_voices()) >= 6
    assert len(list_mms_voices()) >= 1


def test_piper_model_discovery_and_unload(tmp_path: Path):
    svc = NarrationService(root_dir=tmp_path / "nar")
    pdir = svc.models_dir / "piper"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "en_US-lessac-medium.onnx").write_bytes(b"fake")
    (pdir / "en_US-lessac-medium.onnx.json").write_text("{}", encoding="utf-8")

    found = discover_piper_voices(pdir)
    assert len(found) == 1 and found[0]["voice_id"] == "piper:en_us_lessac_medium"

    res = svc.list_voices()
    assert res["backends"]["kokoro"]["available"] is True
    assert res["backends"]["f5_tts"]["available"] is True
    assert res["backends"]["piper"]["device"] == "cpu"
    assert any(v["voice_id"] == "piper:en_us_lessac_medium" for v in res["voices"])

    assert svc.unload_models() == {"unloaded": []}
    svc.store.close()
