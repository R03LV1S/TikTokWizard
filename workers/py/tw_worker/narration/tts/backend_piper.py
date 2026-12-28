"""Piper ONNX offline neural TTS adapter (CPU — negligible GPU gain, ~80-250ms/sentence, 0 VRAM)."""
from __future__ import annotations

import importlib.util
import wave
from pathlib import Path
from typing import Any


def is_piper_available() -> bool:
    return importlib.util.find_spec("piper_tts") is not None or importlib.util.find_spec("piper") is not None


def discover_piper_voices(models_dir: Path) -> list[dict[str, Any]]:
    """Discover locally downloaded Piper *.onnx voice models under narration/models/piper/."""
    voices: list[dict[str, Any]] = []
    if not models_dir.is_dir():
        return voices
    for onnx in sorted(models_dir.rglob("*.onnx")):
        cfg = onnx.with_suffix(onnx.suffix + ".json")
        if not cfg.is_file():
            continue
        stem = onnx.stem
        lang = stem.split("_")[0].split("-")[0].lower() if ("_" in stem or "-" in stem) else "en"
        slug = "".join(c if c.isalnum() else "_" for c in stem.lower()).strip("_")[:48]
        voices.append({
            "schema_version": 1,
            "voice_id": f"piper:{slug}",
            "display_name": f"Piper · {stem}",
            "backend": "piper",
            "kind": "neural_builtin",
            "languages": [lang],
            "model_id": str(onnx),
            "sample_rate": 22050,
            "ref_audio_path": None,
            "ref_audio_sha256": None,
            "ref_duration_sec": None,
            "ref_text": "",
            "trim_start_sec": 0.0,
            "trim_end_sec": None,
            "preview_wav_path": None,
            "consent_attested": True,
        })
    return voices


class PiperBackend:
    """Lazy-cached Piper ONNX voice runner."""

    def __init__(self) -> None:
        self._loaded_path: str | None = None
        self._voice: Any = None

    def load(self, onnx_path: str) -> Any:
        if self._voice is not None and self._loaded_path == onnx_path:
            return self._voice
        try:
            from piper_tts import PiperVoice  # noqa: PLC0415
        except ImportError:
            from piper import PiperVoice  # noqa: PLC0415

        self._voice = PiperVoice.load(onnx_path)
        self._loaded_path = onnx_path
        return self._voice

    def synthesize(self, text: str, out_wav: Path, onnx_path: str) -> None:
        voice = self.load(onnx_path)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            if hasattr(voice, "synthesize_wav"):
                voice.synthesize_wav(text, wf)
            else:
                voice.synthesize(text, wf)

    def unload(self) -> bool:
        had = self._voice is not None
        self._voice = None
        self._loaded_path = None
        return had
