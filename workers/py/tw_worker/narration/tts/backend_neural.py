"""F5-TTS voice-cloning & MMS-TTS multilingual adapters (GPU-first: XPU -> CUDA -> MPS -> CPU)."""
from __future__ import annotations

import importlib.util
import wave
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .device import select_tts_device


def is_f5_available() -> bool:
    return importlib.util.find_spec("f5_tts") is not None


def is_mms_available() -> bool:
    return importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("torch") is not None


def list_mms_voices() -> list[dict[str, Any]]:
    if not is_mms_available():
        return []
    return [{
        "schema_version": 1,
        "voice_id": "mms_tts:fas",
        "display_name": "MMS Neural · Persian (FA)",
        "backend": "mms_tts",
        "kind": "neural_builtin",
        "languages": ["fa"],
        "model_id": "facebook/mms-tts-fas",
        "sample_rate": 16000,
        "ref_audio_path": None,
        "ref_audio_sha256": None,
        "ref_duration_sec": None,
        "ref_text": "",
        "trim_start_sec": 0.0,
        "trim_end_sec": None,
        "preview_wav_path": None,
        "consent_attested": True,
    }]


class F5Backend:
    """Lazy-loaded F5-TTS voice cloner pinned to GPU (XPU/CUDA/MPS) with clean VRAM unload."""

    def __init__(self) -> None:
        self._model: Any = None
        self.device: str = "cpu"

    def _get_model(self, compute_pref: str = "auto") -> Any:
        if self._model is not None:
            return self._model
        from f5_tts.api import F5TTS  # noqa: PLC0415

        self.device = select_tts_device("f5_tts", compute_pref)
        try:
            self._model = F5TTS(device=self.device)
        except Exception:
            self.device = "cpu"
            self._model = F5TTS(device="cpu")
        return self._model

    def synthesize(self, text: str, out_wav: Path, ref_audio_path: str, ref_text: str = "", compute_pref: str = "auto") -> str:
        ref_p = Path(ref_audio_path)
        if not ref_p.is_file():
            raise FileNotFoundError(f"Reference voice sample missing: {ref_p}")
        tts = self._get_model(compute_pref)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        try:
            tts.infer(ref_file=str(ref_p), ref_text=ref_text or "", gen_text=text, file_wave=str(out_wav))
        except TypeError:
            res = tts.infer(ref_file=str(ref_p), ref_text=ref_text or "", gen_text=text)
            if isinstance(res, tuple) and len(res) >= 2:
                sf.write(str(out_wav), np.asarray(res[0], dtype=np.float32), int(res[1]), subtype="PCM_16")
            else:
                raise
        if not out_wav.is_file() or out_wav.stat().st_size == 0:
            raise RuntimeError("F5-TTS produced empty audio output.")
        return self.device

    def unload(self) -> bool:
        had = self._model is not None
        self._model = None
        try:
            import torch  # noqa: PLC0415

            if getattr(torch, "xpu", None) and torch.xpu.is_available():
                torch.xpu.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return had


class MmsTtsBackend:
    """Lazy-loaded Meta MMS VITS TTS runner (Persian fas + extensible model_id) on GPU/CPU."""

    def __init__(self) -> None:
        self._models: dict[str, tuple[Any, Any]] = {}
        self.device: str = "cpu"

    def _get(self, model_id: str, compute_pref: str = "auto") -> tuple[Any, Any]:
        if model_id in self._models:
            return self._models[model_id]
        import torch  # noqa: PLC0415
        from transformers import AutoTokenizer, VitsModel  # noqa: PLC0415

        self.device = select_tts_device("mms_tts", compute_pref)
        tok = AutoTokenizer.from_pretrained(model_id)
        try:
            model = VitsModel.from_pretrained(model_id).to(self.device)
        except Exception:
            self.device = "cpu"
            model = VitsModel.from_pretrained(model_id).to("cpu")
        self._models[model_id] = (model, tok)
        return model, tok

    def synthesize(self, text: str, out_wav: Path, model_id: str = "facebook/mms-tts-fas", compute_pref: str = "auto") -> str:
        import torch  # noqa: PLC0415

        model, tok = self._get(model_id, compute_pref)
        inputs = tok(text, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            wav = model(**inputs).waveform.squeeze().detach().cpu().numpy()
        wav = np.clip(np.asarray(wav, dtype=np.float32).reshape(-1), -1.0, 1.0)
        wav_i16 = (wav * 32767.0).astype(np.int16)
        sr = int(getattr(getattr(model, "config", None), "sampling_rate", 16000) or 16000)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(wav_i16.tobytes())
        return self.device

    def unload(self) -> bool:
        had = bool(self._models)
        self._models.clear()
        try:
            import torch  # noqa: PLC0415

            if getattr(torch, "xpu", None) and torch.xpu.is_available():
                torch.xpu.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return had
