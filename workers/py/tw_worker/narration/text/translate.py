"""Offline neural translation adapter (NLLB-200-distilled-600M, GPU-first XPU/CUDA/MPS/CPU)."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

from .normalize import normalize_for_speech
from .segment import split_sentences_with_offsets

NLLB_MODEL_ID = "facebook/nllb-200-distilled-600M"
TRANSLATOR_REV = "nllb-200-600m-v1"

LANG_MAP: dict[str, tuple[str, str]] = {
    "en": ("English", "eng_Latn"),
    "es": ("Spanish", "spa_Latn"),
    "fr": ("French", "fra_Latn"),
    "de": ("German", "deu_Latn"),
    "it": ("Italian", "ita_Latn"),
    "pt": ("Portuguese", "por_Latn"),
    "nl": ("Dutch", "nld_Latn"),
    "ru": ("Russian", "rus_Cyrl"),
    "fa": ("Persian", "pes_Arab"),
    "ar": ("Arabic", "arb_Arab"),
    "hi": ("Hindi", "hin_Deva"),
    "zh": ("Chinese (Simplified)", "zho_Hans"),
    "ja": ("Japanese", "jpn_Jpan"),
    "ko": ("Korean", "kor_Hang"),
    "tr": ("Turkish", "tur_Latn"),
    "pl": ("Polish", "pol_Latn"),
}


def is_translator_available() -> bool:
    return (
        importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("sentencepiece") is not None
    )


def list_languages() -> list[dict[str, str]]:
    return [{"code": code, "name": label, "nllb_code": nllb} for code, (label, nllb) in LANG_MAP.items()]


def _pick_device(compute_pref: str = "auto") -> str:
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


class TranslationCache:
    """Per-document, per-target-language JSON paragraph cache keyed by para_sha256."""

    def __init__(self, doc_dir: Path, target_lang: str) -> None:
        self.path = doc_dir / "translations" / f"{target_lang.lower()}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, Any] = {}
        if self.path.is_file():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = loaded
            except Exception:
                self._data = {}

    def get(self, para_sha256: str) -> dict[str, Any] | None:
        entry = self._data.get(para_sha256)
        return entry if isinstance(entry, dict) else None

    def put(self, para_sha256: str, translated_text: str, sentences: list[dict[str, Any]]) -> None:
        self._data[para_sha256] = {
            "model_rev": TRANSLATOR_REV,
            "translated_text": translated_text,
            "sentences": sentences,
        }

    def flush(self) -> None:
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)


class NllbTranslator:
    """Lazy-loaded offline NLLB-200-distilled-600M translator with clean VRAM unload."""

    def __init__(self, model_id: str = NLLB_MODEL_ID) -> None:
        self.model_id = model_id
        self._model: Any = None
        self._tok: Any = None
        self.device: str = "cpu"

    def _load(self, compute_pref: str = "auto") -> tuple[Any, Any]:
        if self._model is not None and self._tok is not None:
            return self._model, self._tok
        import torch  # noqa: PLC0415
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: PLC0415

        self.device = _pick_device(compute_pref)
        tok = AutoTokenizer.from_pretrained(self.model_id)
        dtype = torch.float16 if self.device in ("xpu", "cuda") else torch.float32
        try:
            model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id, torch_dtype=dtype).to(self.device)
        except Exception:
            self.device = "cpu"
            model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id, torch_dtype=torch.float32).to("cpu")
        model.eval()
        self._model, self._tok = model, tok
        return model, tok

    def translate_text(self, text: str, src_lang: str, target_lang: str, compute_pref: str = "auto") -> str:
        s_clean = (text or "").strip()
        if not s_clean:
            return ""
        src_entry = LANG_MAP.get(src_lang.split("-")[0].lower(), LANG_MAP["en"])
        tgt_entry = LANG_MAP.get(target_lang.split("-")[0].lower())
        if not tgt_entry:
            raise ValueError(f"Unsupported target language: {target_lang}")
        if src_entry[1] == tgt_entry[1]:
            return s_clean

        import torch  # noqa: PLC0415

        model, tok = self._load(compute_pref)
        tok.src_lang = src_entry[1]
        enc = tok(s_clean, return_tensors="pt", truncation=True, max_length=512)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        forced_bos = tok.convert_tokens_to_ids(tgt_entry[1])
        with torch.no_grad():
            out_ids = model.generate(**enc, forced_bos_token_id=forced_bos, max_new_tokens=512)
        decoded = tok.batch_decode(out_ids, skip_special_tokens=True)[0].strip()
        return decoded

    def translate_paragraph_to_sentences(self, raw_text: str, src_lang: str, target_lang: str, compute_pref: str = "auto") -> tuple[str, list[dict[str, Any]]]:
        tx = self.translate_text(raw_text, src_lang, target_lang, compute_pref)
        sents = split_sentences_with_offsets(tx)
        if not sents and tx:
            sents = [{"sentence_index": 0, "raw_text": tx, "spoken_text": normalize_for_speech(tx), "char_start": 0, "char_end": len(tx)}]
        return tx, sents

    def unload(self) -> bool:
        had = self._model is not None
        self._model = None
        self._tok = None
        try:
            import torch  # noqa: PLC0415

            if getattr(torch, "xpu", None) and torch.xpu.is_available():
                torch.xpu.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return had
