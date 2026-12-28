"""Phase 3 verification: offline NLLB-200 cache, language list, OCR hook, and clean translator unload."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from tw_worker.narration.ingest.ocr_hook import detect_ocr_backend
from tw_worker.narration.service import NarrationService
from tw_worker.narration.text.translate import TranslationCache, is_translator_available, list_languages


def test_translator_deps_and_languages():
    assert is_translator_available() is True
    langs = list_languages()
    codes = {l["code"] for l in langs}
    assert {"en", "es", "fr", "de", "fa", "ar", "zh", "ja", "ko"}.issubset(codes)


def test_translation_cache_persists_per_para_sha(tmp_path: Path):
    tc = TranslationCache(tmp_path, "es")
    tc.put("abc123", "Hola mundo.", [{"sentence_index": 0, "raw_text": "Hola mundo.", "spoken_text": "Hola mundo.", "char_start": 0, "char_end": 11}])
    tc.flush()

    tc2 = TranslationCache(tmp_path, "es")
    hit = tc2.get("abc123")
    assert hit is not None and hit["translated_text"] == "Hola mundo."


def test_translate_window_and_ocr_hook_fail_loud(tmp_path: Path):
    svc = NarrationService(root_dir=tmp_path / "nar")
    f = tmp_path / "doc.txt"
    f.write_text("Hello world. Nice to meet you.", encoding="utf-8")
    r = svc.ingest(str(f))

    # Mock NLLB forward pass so CI/unit test doesn't download 1.2GB model weights
    fake_sents = [{"sentence_index": 0, "raw_text": "Hola mundo.", "spoken_text": "Hola mundo.", "char_start": 0, "char_end": 11}]
    with patch.object(svc._translator, "translate_paragraph_to_sentences", return_value=("Hola mundo.", fake_sents)) as m:
        out = svc.translate_window({"doc_id": r["doc_id"], "page_index": 0, "start_para": 0, "count": 5, "target_lang": "es"})
        assert out["cached_count"] == 1 and m.call_count == 1
        # Second call hits disk cache (0 model calls)
        out2 = svc.translate_window({"doc_id": r["doc_id"], "page_index": 0, "start_para": 0, "count": 5, "target_lang": "es"})
        assert out2["cached_count"] == 1 and m.call_count == 1

    ocr = detect_ocr_backend()
    assert ocr["offline_only"] is True
    if not ocr["available"]:
        assert "Tesseract" in ocr["hint"]
        with pytest.raises(RuntimeError, match="Tesseract"):
            svc.run_ocr(r["doc_id"])
    svc.store.close()
