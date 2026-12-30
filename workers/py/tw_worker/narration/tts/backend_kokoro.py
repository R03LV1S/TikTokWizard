"""Kokoro-82M neural multi-voice TTS adapter (GPU-first: Intel Arc XPU -> CUDA -> MPS -> CPU)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .device import select_tts_device

KOKORO_PRESETS: tuple[tuple[str, str, str], ...] = (
    ("af_heart", "Kokoro · Heart (US F)", "en"),
    ("af_bella", "Kokoro · Bella (US F)", "en"),
    ("am_michael", "Kokoro · Michael (US M)", "en"),
    ("am_fenrir", "Kokoro · Fenrir (US M)", "en"),
    ("bf_emma", "Kokoro · Emma (UK F)", "en"),
    ("bm_george", "Kokoro · George (UK M)", "en"),
    ("ef_dora", "Kokoro · Dora (ES F)", "es"),
    ("em_alex", "Kokoro · Alex (ES M)", "es"),
)

_LANG_CODE_MAP = {
    "en": "a", "es": "e", "fr": "f", "hi": "h", "it": "i", "ja": "j", "pt": "p", "zh": "z",
}


def is_kokoro_available() -> bool:
    return importlib.util.find_spec("kokoro") is not None


def list_kokoro_voices() -> list[dict[str, Any]]:
    if not is_kokoro_available():
        return []
    out: list[dict[str, Any]] = []
    for preset_id, label, lang in KOKORO_PRESETS:
        out.append({
            "schema_version": 1,
            "voice_id": f"kokoro:{preset_id}",
            "display_name": label,
            "backend": "kokoro",
            "kind": "neural_builtin",
            "languages": [lang],
            "model_id": preset_id,
            "sample_rate": 24000,
            "ref_audio_path": None,
            "ref_audio_sha256": None,
            "ref_duration_sec": None,
            "ref_text": "",
            "trim_start_sec": 0.0,
            "trim_end_sec": None,
            "preview_wav_path": None,
            "consent_attested": True,
        })
    return out


class KokoroBackend:
    """Lazy-loaded Kokoro pipeline pinned to best GPU device (XPU/CUDA/MPS) with clean unload."""

    def __init__(self) -> None:
        self._pipelines: dict[str, Any] = {}
        self.device: str = "cpu"

    def _get_pipeline(self, lang: str, compute_pref: str = "auto") -> Any:
        code = "b" if lang == "en-gb" else _LANG_CODE_MAP.get(lang.split("-")[0].lower(), "a")
        if code in self._pipelines:
            return self._pipelines[code]
        from kokoro import KPipeline  # noqa: PLC0415

        self.device = select_tts_device("kokoro", compute_pref)
        try:
            pipe = KPipeline(lang_code=code, device=self.device, repo_id="hexgrad/Kokoro-82M")
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                raise
            # Try CPU fallback if GPU init failed; raise RuntimeError (never SystemExit!)
            # so a blocked spaCy model download cannot kill the persistent worker.
            try:
                self.device = "cpu"
                pipe = KPipeline(lang_code=code, device="cpu", repo_id="hexgrad/Kokoro-82M")
            except BaseException as exc2:
                if isinstance(exc2, KeyboardInterrupt):
                    raise
                raise RuntimeError(f"Kokoro pipeline init failed (check offline cache/spacy model): {exc2}") from None
        self._pipelines[code] = pipe
        return pipe

    def synthesize(self, text: str, out_wav: Path, voice_preset: str, lang: str = "en", compute_pref: str = "auto") -> str:
        # British voices use lang_code='b'
        eff_lang = "en-gb" if voice_preset.startswith(("bf_", "bm_")) else lang
        pipe = self._get_pipeline(eff_lang, compute_pref)
        chunks: list[np.ndarray] = []
        for _gs, _ps, audio in pipe(text, voice=voice_preset, speed=1.0):
            if audio is None:
                continue
            arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
            arr = np.asarray(arr, dtype=np.float32).reshape(-1)
            if arr.size:
                chunks.append(arr)
        if not chunks:
            raise RuntimeError(f"Kokoro produced empty audio for preset {voice_preset}")
        full = np.concatenate(chunks)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_wav), full, 24000, subtype="PCM_16")
        return self.device

    def unload(self) -> bool:
        had = bool(self._pipelines)
        self._pipelines.clear()
        try:
            import torch  # noqa: PLC0415

            if getattr(torch, "xpu", None) and torch.xpu.is_available():
                torch.xpu.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return had
