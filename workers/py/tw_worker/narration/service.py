"""Narration Studio orchestrator: ingestion, cache LRU, watermark prefetch, gen_id cancel, voice registry, export."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from .ingest.ocr_hook import detect_ocr_backend, ocr_pdf_pages
from .ingest.registry import ingest_document
from .store import NarrationStore
from .text.normalize import NORM_RULES_VERSION
from .text.segment import split_sentences_with_offsets
from .text.translate import (
    TRANSLATOR_REV,
    NllbTranslator,
    TranslationCache,
    is_translator_available,
    list_languages,
)
from .tts.audio_post import build_speed_filter, polish_sentence_wav, trim_and_validate_voice_sample
from .tts.backend_kokoro import KokoroBackend, is_kokoro_available, list_kokoro_voices
from .tts.backend_neural import F5Backend, MmsTtsBackend, is_f5_available, is_mms_available, list_mms_voices
from .tts.backend_os import list_os_voices, synthesize_os_tts
from .tts.backend_piper import PiperBackend, discover_piper_voices, is_piper_available
from .tts.device import select_tts_device

EventSink = Callable[[str, dict[str, Any]], None]


def default_narration_root() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home())
    elif os.uname().sysname == "Darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    return base / "TikTokWizard" / "narration"


def compute_chunk_cache_key(
    doc_id: str,
    page_index: int,
    paragraph_index: int,
    sentence_index: int,
    target_lang: str,
    translator_model_rev: str,
    norm_rules_version: str,
    voice_id: str,
    backend: str,
    model_rev: str,
    synth_params_hash: str = "0",
) -> str:
    """Deterministic SHA-256 key. EXCLUDES live playback speed and pause timings (INV-NAR-12)."""
    canonical = json.dumps({
        "backend": backend,
        "doc_id": doc_id,
        "model_rev": model_rev,
        "norm_rules_version": norm_rules_version,
        "page_index": int(page_index),
        "paragraph_index": int(paragraph_index),
        "sentence_index": int(sentence_index),
        "synth_params_hash": synth_params_hash,
        "target_lang": target_lang,
        "translator_model_rev": translator_model_rev,
        "voice_id": voice_id,
    }, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _flatten_sentences(doc_ir: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for pg in doc_ir.get("pages") or []:
        pi = int(pg["page_index"])
        for para in pg.get("paragraphs") or []:
            if not para.get("speak_default", True):
                continue
            pai = int(para["paragraph_index"])
            p_sha = str(para.get("para_sha256") or "")
            sents = para.get("sentences") or []
            for s in sents:
                out.append({
                    "page_index": pi,
                    "paragraph_index": pai,
                    "sentence_index": int(s["sentence_index"]),
                    "para_sha256": p_sha,
                    "raw_text": str(s["raw_text"]),
                    "spoken_text": str(s["spoken_text"]),
                    "is_paragraph_end": int(s["sentence_index"]) == len(sents) - 1,
                })
    return out


class NarrationService:
    def __init__(self, root_dir: Path | None = None, event_sink: EventSink | None = None, max_cache_mb: int = 2048) -> None:
        self.root = Path(root_dir) if root_dir else default_narration_root()
        self.docs_dir = self.root / "docs"
        self.voices_dir = self.root / "voices"
        self.models_dir = self.root / "models"
        self.cache_dir = self.root / "cache" / "audio"
        self.exports_dir = self.root / "exports"
        for d in (self.docs_dir, self.voices_dir, self.models_dir / "piper", self.cache_dir, self.exports_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.store = NarrationStore(self.root)
        self.event_sink = event_sink
        self.max_cache_bytes = max(64, int(max_cache_mb)) * 1024 * 1024
        self._lock = threading.Lock()
        self._current_gen_id = 0
        self._piper = PiperBackend()
        self._kokoro = KokoroBackend()
        self._f5 = F5Backend()
        self._mms = MmsTtsBackend()
        self._translator = NllbTranslator()
        self._compute_pref = "auto"
        self._sync_system_voices()

    def _emit(self, method: str, payload: dict[str, Any]) -> None:
        if self.event_sink:
            self.event_sink(method, payload)

    def _sync_system_voices(self) -> None:
        for v in list_os_voices():
            self.store.register_voice(v)
        for v in list_kokoro_voices():
            self.store.register_voice(v)
        for v in list_mms_voices():
            self.store.register_voice(v)
        for v in discover_piper_voices(self.models_dir / "piper"):
            self.store.register_voice(v)

    def _default_voice_id(self) -> str:
        vs = self.store.list_voices()
        return vs[0]["voice_id"] if vs else "os_sapi:default"

    def _find_voice(self, voice_id: str | None) -> dict[str, Any]:
        vs = self.store.list_voices()
        if voice_id:
            for v in vs:
                if v["voice_id"] == voice_id:
                    return v
        return vs[0] if vs else {"voice_id": "os_sapi:default", "backend": "os_sapi", "model_id": None}

    def _doc_slug(self, doc_id: str) -> str:
        return doc_id.replace(":", "")[:24]

    def _load_doc_ir(self, doc_id: str) -> dict[str, Any]:
        meta = self.store.get_document(doc_id)
        if not meta:
            raise FileNotFoundError(f"Unknown document id: {doc_id}")
        ir_path = Path(meta["ir_path"])
        if not ir_path.is_file():
            raise FileNotFoundError(f"Document IR missing: {ir_path}")
        return json.loads(ir_path.read_text(encoding="utf-8"))

    # -- Public RPCs ---------------------------------------------------------
    def ingest(self, path: str, options: dict[str, Any] | None = None) -> dict[str, Any]:
        self._emit("narration.progress", {"phase": "ingest", "pct": 10, "message": "Parsing document..."})
        doc_ir = ingest_document(Path(path), options=options, snapshot_dir=self.docs_dir)
        slug = self._doc_slug(doc_ir["doc_id"])
        ir_dir = self.docs_dir / slug
        ir_dir.mkdir(parents=True, exist_ok=True)
        ir_path = ir_dir / "doc.ir.json"
        tmp = ir_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc_ir, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, ir_path)
        self.store.upsert_document(doc_ir, ir_path, self._default_voice_id())
        self._emit("narration.progress", {"phase": "ingest", "pct": 100, "message": "Document ready."})
        return {
            "doc_id": doc_ir["doc_id"],
            "title": doc_ir["title"],
            "doc_ir_path": str(ir_path),
            "stats": doc_ir["stats"],
            "status": doc_ir["status"],
            "warnings": doc_ir["warnings"],
            "detected_lang": doc_ir["detected_lang"],
            "session": self.store.get_session(doc_ir["doc_id"]),
        }

    def list_library(self) -> dict[str, Any]:
        return {"documents": self.store.list_documents()}

    def get_doc(self, doc_id: str) -> dict[str, Any]:
        doc_ir = self._load_doc_ir(doc_id)
        return {"doc": doc_ir, "session": self.store.get_session(doc_id)}

    def delete_doc(self, doc_id: str) -> dict[str, Any]:
        meta = self.store.get_document(doc_id)
        removed = self.store.delete_document(doc_id)
        if meta:
            slug = self._doc_slug(doc_id)
            ddir = self.docs_dir / slug
            if ddir.is_dir():
                shutil.rmtree(ddir, ignore_errors=True)
        return {"removed": removed}

    def save_session(self, doc_id: str, session_patch: dict[str, Any]) -> dict[str, Any]:
        return {"session": self.store.save_session(doc_id, session_patch)}

    def add_bookmark(self, payload: dict[str, Any]) -> dict[str, Any]:
        bm = self.store.add_bookmark(
            doc_id=payload["doc_id"],
            label=str(payload.get("label") or ""),
            page_index=int(payload.get("page_index", 0)),
            paragraph_index=int(payload.get("paragraph_index", 0)),
            sentence_index=int(payload.get("sentence_index", 0)),
            para_sha256=str(payload.get("para_sha256") or ""),
            raw_preview=str(payload.get("raw_preview") or ""),
        )
        return {"bookmark": bm}

    def delete_bookmark(self, bookmark_id: str) -> dict[str, Any]:
        return {"removed": self.store.delete_bookmark(bookmark_id)}

    def reanchor_bookmarks(self, old_doc_id: str, new_doc_id: str) -> dict[str, Any]:
        new_ir = self._load_doc_ir(new_doc_id)
        return {"results": self.store.reanchor_bookmarks(old_doc_id, new_ir)}

    def list_voices(self, lang: str | None = None) -> dict[str, Any]:
        # Re-scan local Piper models in case user dropped a new .onnx voice in models/piper/
        for v in discover_piper_voices(self.models_dir / "piper"):
            self.store.register_voice(v)
        voices = self.store.list_voices()
        if lang:
            l_low = lang.lower()
            voices = [v for v in voices if l_low in [x.lower() for x in v.get("languages", [])] or v.get("kind") == "cloned_local"]
        return {
            "voices": voices,
            "backends": {
                "os_sapi": {"available": os.name == "nt", "device": "cpu", "phase": 1},
                "piper": {"available": is_piper_available(), "device": "cpu", "phase": 2},
                "kokoro": {"available": is_kokoro_available(), "device": select_tts_device("kokoro", self._compute_pref), "phase": 2},
                "f5_tts": {"available": is_f5_available(), "device": select_tts_device("f5_tts", self._compute_pref), "phase": 2},
                "mms_tts": {"available": is_mms_available(), "device": select_tts_device("mms_tts", self._compute_pref), "phase": 2},
                "nllb_200": {"available": is_translator_available(), "device": select_tts_device("mms_tts", self._compute_pref), "phase": 3},
                "ocr": detect_ocr_backend(),
            },
        }

    def register_voice(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not payload.get("consent_attested"):
            raise ValueError("Voice cloning requires explicit consent_attested=true.")
        src = Path(payload["ref_audio_path"])
        if not src.is_file():
            raise FileNotFoundError(f"Reference voice sample not found: {src}")
        display_name = str(payload.get("display_name") or "").strip()
        if not display_name:
            raise ValueError("display_name is required.")
        vid_slug = "".join(c if c.isalnum() else "_" for c in display_name.lower()).strip("_")[:32] or "custom"
        voice_id = f"clone:{vid_slug}_{uuid.uuid4().hex[:6]}"
        vdir = self.voices_dir / voice_id.replace(":", "_")
        ref_dst = vdir / "ref.wav"
        dur, sr = trim_and_validate_voice_sample(
            src, ref_dst,
            trim_start=float(payload.get("trim_start_sec") or 0.0),
            trim_end=float(payload["trim_end_sec"]) if payload.get("trim_end_sec") is not None else None,
        )
        ref_sha = hashlib.sha256(ref_dst.read_bytes()).hexdigest()
        profile = {
            "schema_version": 1,
            "voice_id": voice_id,
            "display_name": display_name,
            "backend": str(payload.get("backend") or "f5_tts"),
            "kind": "cloned_local",
            "languages": list(payload.get("languages") or ["en"]),
            "model_id": None,
            "sample_rate": sr,
            "ref_audio_path": str(ref_dst),
            "ref_audio_sha256": ref_sha,
            "ref_duration_sec": dur,
            "ref_text": str(payload.get("ref_text") or "")[:500],
            "trim_start_sec": 0.0,
            "trim_end_sec": dur,
            "preview_wav_path": str(ref_dst),
            "consent_attested": True,
        }
        (vdir / "voice.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
        self.store.register_voice(profile)
        return {"voice": profile}

    def delete_voice(self, voice_id: str) -> dict[str, Any]:
        removed = self.store.delete_voice(voice_id)
        vdir = self.voices_dir / voice_id.replace(":", "_")
        if vdir.is_dir():
            shutil.rmtree(vdir, ignore_errors=True)
        return {"removed": removed}

    def _evict_cache_lru(self) -> None:
        wavs = sorted(self.cache_dir.glob("*.wav"), key=lambda p: p.stat().st_atime)
        total = sum(p.stat().st_size for p in wavs)
        for p in wavs:
            if total <= self.max_cache_bytes:
                break
            sz = p.stat().st_size
            try:
                p.unlink(missing_ok=True)
                p.with_suffix(".timing.json").unlink(missing_ok=True)
                total -= sz
            except OSError:
                continue

    def list_languages(self) -> dict[str, Any]:
        return {
            "languages": list_languages(),
            "translator_available": is_translator_available(),
            "model_rev": TRANSLATOR_REV,
            "ocr": detect_ocr_backend(),
        }

    def translate_window(self, payload: dict[str, Any]) -> dict[str, Any]:
        doc_id = str(payload["doc_id"])
        page_index = int(payload.get("page_index", 0))
        start_para = int(payload.get("start_para", 0))
        count = max(1, min(40, int(payload.get("count", 8))))
        target_lang = str(payload["target_lang"]).lower()
        doc_ir = self._load_doc_ir(doc_id)
        src_lang = str(doc_ir.get("detected_lang") or "en").lower()
        doc_dir = self.docs_dir / self._doc_slug(doc_id)
        tcache = TranslationCache(doc_dir, target_lang)

        pages = doc_ir.get("pages") or []
        if page_index < 0 or page_index >= len(pages):
            return {"cached_count": 0, "target_lang": target_lang, "entries": {}}

        paras = pages[page_index].get("paragraphs") or []
        slice_paras = [p for p in paras if int(p["paragraph_index"]) >= start_para][:count]
        entries: dict[str, Any] = {}
        dirty = False
        for i, p in enumerate(slice_paras):
            sha = str(p.get("para_sha256") or "")
            cached = tcache.get(sha)
            if cached is None:
                self._emit("narration.progress", {
                    "phase": "translate",
                    "pct": int(10 + 85 * (i + 1) / max(1, len(slice_paras))),
                    "message": f"Translating paragraph {i + 1}/{len(slice_paras)} -> {target_lang.upper()}",
                })
                tx, sents = self._translator.translate_paragraph_to_sentences(
                    str(p.get("raw_text") or ""), src_lang, target_lang, self._compute_pref
                )
                tcache.put(sha, tx, sents)
                cached = tcache.get(sha)
                dirty = True
            entries[sha] = cached
            self._emit("narration.translation_ready", {
                "doc_id": doc_id,
                "page_index": page_index,
                "paragraph_index": int(p["paragraph_index"]),
                "para_sha256": sha,
                "target_lang": target_lang,
                "translated_text": cached["translated_text"],
                "sentences": cached["sentences"],
            })
        if dirty:
            tcache.flush()
        return {"cached_count": len(entries), "target_lang": target_lang, "entries": entries, "model_rev": TRANSLATOR_REV}

    def run_ocr(self, doc_id: str) -> dict[str, Any]:
        doc_ir = self._load_doc_ir(doc_id)
        snap = doc_ir.get("source", {}).get("snapshot_path")
        if not snap or not Path(snap).is_file():
            raise FileNotFoundError("Source PDF snapshot not found for OCR.")
        self._emit("narration.progress", {"phase": "ingest", "pct": 15, "message": "Running offline local OCR..."})
        raw_pages = ocr_pdf_pages(Path(snap))
        out_pages: list[dict[str, Any]] = []
        total_paras = total_sents = total_words = 0
        for pi, pg in enumerate(raw_pages):
            out_paras: list[dict[str, Any]] = []
            for rp in pg.get("paragraphs") or []:
                rt = str(rp.get("raw_text") or "").strip()
                if not rt:
                    continue
                sents = split_sentences_with_offsets(rt)
                if not sents:
                    continue
                out_paras.append({
                    "paragraph_index": len(out_paras),
                    "kind": "body",
                    "para_sha256": hashlib.sha256(rt.encode("utf-8")).hexdigest(),
                    "raw_text": rt,
                    "speak_default": True,
                    "sentences": sents,
                })
                total_paras += 1
                total_sents += len(sents)
                total_words += len(rt.split())
            out_pages.append({"page_index": pi, "label": pg["label"], "section_title": None, "paragraphs": out_paras})
        doc_ir["pages"] = out_pages
        doc_ir["status"] = "ready" if total_sents > 0 else "needs_ocr"
        doc_ir["stats"] = {
            "page_count": len(out_pages),
            "paragraph_count": total_paras,
            "sentence_count": total_sents,
            "word_count": total_words,
            "est_duration_sec": round(total_words / 2.6, 1),
        }
        ir_path = self.docs_dir / self._doc_slug(doc_id) / "doc.ir.json"
        tmp = ir_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc_ir, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, ir_path)
        self.store.upsert_document(doc_ir, ir_path, self._default_voice_id())
        self._emit("narration.progress", {"phase": "ingest", "pct": 100, "message": "OCR complete."})
        return {"doc": doc_ir, "session": self.store.get_session(doc_id)}

    def _synth_one(self, doc_id: str, item: dict[str, Any], voice: dict[str, Any], target_lang: str, norm_ver: str, translator_rev: str = "none") -> dict[str, Any]:
        backend = str(voice.get("backend") or "os_sapi")
        model_rev = str(voice.get("model_id") or "sys")
        key = compute_chunk_cache_key(
            doc_id=doc_id,
            page_index=item["page_index"],
            paragraph_index=item["paragraph_index"],
            sentence_index=item["sentence_index"],
            target_lang=target_lang,
            translator_model_rev=translator_rev,
            norm_rules_version=norm_ver,
            voice_id=voice["voice_id"],
            backend=backend,
            model_rev=model_rev,
        )
        wav_path = self.cache_dir / f"{key}.wav"
        timing_path = self.cache_dir / f"{key}.timing.json"
        if wav_path.is_file() and timing_path.is_file() and wav_path.stat().st_size > 100:
            meta = json.loads(timing_path.read_text(encoding="utf-8"))
            return {
                "doc_id": doc_id,
                "page_index": item["page_index"],
                "paragraph_index": item["paragraph_index"],
                "sentence_index": item["sentence_index"],
                "is_paragraph_end": item["is_paragraph_end"],
                "wav_path": str(wav_path),
                "timing_path": str(timing_path),
                "sentence_duration_ms": int(meta.get("sentence_duration_ms", 0)),
                "word_timings": meta.get("word_timings"),
                "cache_hit": True,
                "backend": backend,
            }

        used_backend = backend
        used_device = "cpu"
        fallback_note = None
        word_timings: list[dict[str, Any]] | None = None
        tmp_wav = self.cache_dir / f"{key}.raw.wav"

        if backend == "kokoro" and is_kokoro_available():
            used_device = self._kokoro.synthesize(item["spoken_text"], tmp_wav, voice_preset=str(voice.get("model_id") or "af_heart"), lang=target_lang, compute_pref=self._compute_pref)
        elif backend == "f5_tts" and is_f5_available() and voice.get("ref_audio_path"):
            used_device = self._f5.synthesize(item["spoken_text"], tmp_wav, ref_audio_path=str(voice["ref_audio_path"]), ref_text=str(voice.get("ref_text") or ""), compute_pref=self._compute_pref)
        elif backend == "mms_tts" and is_mms_available():
            used_device = self._mms.synthesize(item["spoken_text"], tmp_wav, model_id=str(voice.get("model_id") or "facebook/mms-tts-fas"), compute_pref=self._compute_pref)
        elif backend == "piper" and is_piper_available() and voice.get("model_id"):
            self._piper.synthesize(item["spoken_text"], tmp_wav, onnx_path=str(voice["model_id"]))
            used_device = "cpu"
        elif backend in ("os_sapi", "os_say", "espeak_ng"):
            word_timings = synthesize_os_tts(item["spoken_text"], tmp_wav, voice_model=voice.get("model_id"))
            used_device = "cpu"
        else:
            used_backend = "os_sapi" if os.name == "nt" else ("os_say" if shutil.which("say") else "espeak_ng")
            fallback_note = f"{backend} unavailable; used {used_backend}"
            word_timings = synthesize_os_tts(item["spoken_text"], tmp_wav, voice_model=None)
            used_device = "cpu"

        dur_ms = polish_sentence_wav(tmp_wav, fade_ms=8.0, target_db=-18.0)
        os.replace(tmp_wav, wav_path)
        meta = {
            "sentence_duration_ms": dur_ms,
            "word_timings": word_timings,
            "backend": used_backend,
            "device": used_device,
            "fallback": fallback_note,
            "norm_rules_version": norm_ver,
        }
        tmp_t = timing_path.with_suffix(".json.tmp")
        tmp_t.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(tmp_t, timing_path)
        self._evict_cache_lru()
        return {
            "doc_id": doc_id,
            "page_index": item["page_index"],
            "paragraph_index": item["paragraph_index"],
            "sentence_index": item["sentence_index"],
            "is_paragraph_end": item["is_paragraph_end"],
            "wav_path": str(wav_path),
            "timing_path": str(timing_path),
            "sentence_duration_ms": dur_ms,
            "word_timings": word_timings,
            "cache_hit": False,
            "backend": used_backend,
            "device": used_device,
        }

    def synthesize_window(self, payload: dict[str, Any]) -> dict[str, Any]:
        gen_id = int(payload.get("gen_id", 1))
        doc_id = str(payload["doc_id"])
        cursor = payload.get("cursor") or {}
        low_wm = max(1, min(6, int(payload.get("low_watermark", 2))))
        high_wm = max(low_wm, min(16, int(payload.get("high_watermark", 6))))
        target_lang = str(payload.get("target_lang") or "en")
        norm_ver = str(payload.get("norm_rules_version") or NORM_RULES_VERSION)
        voice = self._find_voice(payload.get("voice_id"))

        with self._lock:
            self._current_gen_id = gen_id

        doc_ir = self._load_doc_ir(doc_id)
        flat = _flatten_sentences(doc_ir)
        if not flat:
            return {"queued": 0, "gen_id": gen_id, "chunks": []}

        # Locate starting sentence index
        t_pg = int(cursor.get("page_index", 0))
        t_pa = int(cursor.get("paragraph_index", 0))
        t_se = int(cursor.get("sentence_index", 0))
        start_idx = 0
        for idx, it in enumerate(flat):
            if (it["page_index"], it["paragraph_index"], it["sentence_index"]) >= (t_pg, t_pa, t_se):
                start_idx = idx
                break

        window = flat[start_idx : start_idx + high_wm]
        src_lang = str(doc_ir.get("detected_lang") or "en").lower()
        translate_on = bool(payload.get("translate_on", False)) and target_lang.lower() != src_lang
        t_rev = "none"
        tcache = None
        if translate_on and is_translator_available():
            tcache = TranslationCache(self.docs_dir / self._doc_slug(doc_id), target_lang)
            t_rev = TRANSLATOR_REV

        chunks: list[dict[str, Any]] = []
        dirty_cache = False
        for idx, item in enumerate(window):
            with self._lock:
                if self._current_gen_id != gen_id:
                    # Stale generation dropped cleanly after draining active sentence
                    break
            try:
                eff_item = dict(item)
                if tcache is not None:
                    sha = item["para_sha256"]
                    ent = tcache.get(sha)
                    if ent is None:
                        pg = doc_ir["pages"][item["page_index"]]
                        orig_p = next((pp for pp in pg["paragraphs"] if pp["paragraph_index"] == item["paragraph_index"]), None)
                        if orig_p:
                            tx, sents = self._translator.translate_paragraph_to_sentences(orig_p["raw_text"], src_lang, target_lang, self._compute_pref)
                            tcache.put(sha, tx, sents)
                            ent = tcache.get(sha)
                            dirty_cache = True
                    if ent and ent.get("sentences"):
                        si = min(item["sentence_index"], len(ent["sentences"]) - 1)
                        eff_item["spoken_text"] = ent["sentences"][si]["spoken_text"]
                res = self._synth_one(doc_id, eff_item, voice, target_lang, norm_ver, translator_rev=t_rev)
                res["gen_id"] = gen_id
                chunks.append(res)
                self._emit("narration.chunk_ready", res)
            except Exception as exc:
                self._emit("narration.chunk_error", {
                    "gen_id": gen_id,
                    "cursor": {
                        "page_index": item["page_index"],
                        "paragraph_index": item["paragraph_index"],
                        "sentence_index": item["sentence_index"],
                    },
                    "code": type(exc).__name__,
                    "message": str(exc),
                })
                if idx >= low_wm:
                    break
        if dirty_cache and tcache is not None:
            tcache.flush()
        return {"queued": len(chunks), "gen_id": gen_id, "chunks": chunks}

    def cancel(self, gen_id: int | None = None) -> dict[str, Any]:
        with self._lock:
            self._current_gen_id += 1
        return {"cancelled": True, "drained_active": True, "active_gen_id": self._current_gen_id}

    def unload_models(self) -> dict[str, Any]:
        unloaded: list[str] = []
        if self._piper.unload():
            unloaded.append("piper")
        if self._kokoro.unload():
            unloaded.append("kokoro")
        if self._f5.unload():
            unloaded.append("f5_tts")
        if self._mms.unload():
            unloaded.append("mms_tts")
        if self._translator.unload():
            unloaded.append("nllb_200")
        return {"unloaded": unloaded}

    def reset(self, scope: str, confirmed: bool = False) -> dict[str, Any]:
        if scope == "purge_cache":
            count = 0
            for p in list(self.cache_dir.glob("*")):
                try:
                    p.unlink(missing_ok=True)
                    count += 1
                except OSError:
                    continue
            return {"scope": scope, "removed_count": count}
        if scope == "reset_sessions":
            if not confirmed:
                raise ValueError("reset_sessions requires confirmed=true")
            return {"scope": scope, "removed_count": self.store.reset_sessions()}
        if scope == "factory_wipe_voices":
            if not confirmed:
                raise ValueError("factory_wipe_voices requires confirmed=true")
            count = self.store.wipe_custom_voices()
            for child in list(self.voices_dir.iterdir()):
                shutil.rmtree(child, ignore_errors=True)
            return {"scope": scope, "removed_count": count}
        raise ValueError(f"Unknown reset scope: {scope!r}")

    def preview_voice(self, voice_id: str | None = None, text: str | None = None) -> dict[str, Any]:
        """Synthesize a short one-shot voice preview without touching document bookmarks."""
        voice = self._find_voice(voice_id)
        sample_text = (text or "Hello! This is a preview of your selected narration voice.").strip()[:200]
        backend = str(voice.get("backend") or "os_sapi")
        slug = "".join(c if c.isalnum() else "_" for c in voice["voice_id"])[:48]
        out_wav = self.cache_dir / f"preview_{slug}.wav"
        tmp_wav = self.cache_dir / f"preview_{slug}.raw.wav"
        used_backend = backend
        used_device = "cpu"
        target_lang = str((voice.get("languages") or ["en"])[0])

        if backend == "kokoro" and is_kokoro_available():
            used_device = self._kokoro.synthesize(sample_text, tmp_wav, voice_preset=str(voice.get("model_id") or "af_heart"), lang=target_lang, compute_pref=self._compute_pref)
        elif backend == "f5_tts" and is_f5_available() and voice.get("ref_audio_path"):
            used_device = self._f5.synthesize(sample_text, tmp_wav, ref_audio_path=str(voice["ref_audio_path"]), ref_text=str(voice.get("ref_text") or ""), compute_pref=self._compute_pref)
        elif backend == "mms_tts" and is_mms_available():
            used_device = self._mms.synthesize(sample_text, tmp_wav, model_id=str(voice.get("model_id") or "facebook/mms-tts-fas"), compute_pref=self._compute_pref)
        elif backend == "piper" and is_piper_available() and voice.get("model_id"):
            self._piper.synthesize(sample_text, tmp_wav, onnx_path=str(voice["model_id"]))
        elif backend in ("os_sapi", "os_say", "espeak_ng"):
            synthesize_os_tts(sample_text, tmp_wav, voice_model=voice.get("model_id"))
        else:
            used_backend = "os_sapi" if os.name == "nt" else ("os_say" if shutil.which("say") else "espeak_ng")
            synthesize_os_tts(sample_text, tmp_wav, voice_model=None)

        dur_ms = polish_sentence_wav(tmp_wav, fade_ms=8.0, target_db=-18.0)
        os.replace(tmp_wav, out_wav)
        return {
            "voice_id": voice["voice_id"],
            "wav_path": str(out_wav),
            "duration_ms": dur_ms,
            "backend": used_backend,
            "device": used_device,
        }

    def export_audio(self, payload: dict[str, Any]) -> dict[str, Any]:
        doc_id = str(payload["doc_id"])
        fmt = str(payload.get("format") or "mp3").lower()
        if fmt not in ("wav", "mp3", "m4b"):
            raise ValueError(f"Unsupported export format: {fmt}")
        speed = max(0.5, min(3.0, float(payload.get("speed", 1.0))))
        sent_pause = max(0, int(payload.get("sentence_pause_ms", 180)))
        para_pause = max(0, int(payload.get("paragraph_pause_ms", 550)))
        voice = self._find_voice(payload.get("voice_id"))
        target_lang = str(payload.get("target_lang") or "en")

        doc_ir = self._load_doc_ir(doc_id)
        flat = _flatten_sentences(doc_ir)
        if not flat:
            raise ValueError("Document has no speakable sentences.")

        slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in (doc_ir.get("title") or "book"))[:48]
        out_path = Path(payload["output_path"]) if payload.get("output_path") else (self.exports_dir / f"{slug}_{time.strftime('%Y%m%d_%H%M%S')}.{fmt}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_bin = shutil.which("ffmpeg") or "ffmpeg"
        page_labels = {int(pg["page_index"]): str(pg.get("section_title") or pg.get("label") or f"Page {int(pg['page_index']) + 1}") for pg in (doc_ir.get("pages") or [])}

        with tempfile.TemporaryDirectory(prefix="tw_nar_exp_") as td:
            raw_wav = Path(td) / "merged.wav"
            parts: list[np.ndarray] = []
            sr_ref: int | None = None
            chapters: list[tuple[str, int, int]] = []
            cur_samples = 0
            cur_pg: int | None = None
            cur_pg_start_ms = 0

            for i, item in enumerate(flat):
                self._emit("narration.progress", {"phase": "export", "pct": int(10 + 75 * (i + 1) / len(flat)), "message": f"Synthesizing {i + 1}/{len(flat)}"})
                res = self._synth_one(doc_id, item, voice, target_lang, doc_ir.get("norm_rules_version", NORM_RULES_VERSION))
                d, sr = sf.read(res["wav_path"], dtype="float32", always_2d=True)
                if sr_ref is None:
                    sr_ref = sr
                if d.shape[1] > 1:
                    d = d.mean(axis=1, keepdims=True)
                pg_i = int(item["page_index"])
                if cur_pg is None:
                    cur_pg = pg_i
                    cur_pg_start_ms = 0
                elif pg_i != cur_pg:
                    end_ms = int(round((cur_samples / float(sr_ref)) * 1000.0 / speed))
                    chapters.append((page_labels.get(cur_pg, f"Page {cur_pg + 1}"), cur_pg_start_ms, max(cur_pg_start_ms + 1, end_ms)))
                    cur_pg = pg_i
                    cur_pg_start_ms = end_ms
                parts.append(d)
                cur_samples += len(d)
                if i < len(flat) - 1:
                    pm = para_pause if item["is_paragraph_end"] else sent_pause
                    if pm > 0:
                        sil = np.zeros((int(sr_ref * pm / 1000.0), 1), dtype=np.float32)
                        parts.append(sil)
                        cur_samples += len(sil)

            if cur_pg is not None and sr_ref:
                total_ms = int(round((cur_samples / float(sr_ref)) * 1000.0 / speed))
                chapters.append((page_labels.get(cur_pg, f"Page {cur_pg + 1}"), cur_pg_start_ms, max(cur_pg_start_ms + 1, total_ms)))

            merged = np.concatenate(parts, axis=0)
            sf.write(str(raw_wav), merged, sr_ref or 22050, subtype="PCM_16")

            spd_filter, filter_name = build_speed_filter(speed, ffmpeg_bin)
            af_parts = [p for p in (spd_filter, "loudnorm=I=-18:TP=-1.5:LRA=11") if p]
            cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "warning", "-i", str(raw_wav)]

            if fmt == "m4b" and chapters:
                ffmeta = Path(td) / "chapters.ffmeta"
                lines = [
                    ";FFMETADATA1",
                    f"title={str(doc_ir.get('title') or 'Narration').replace(chr(10), ' ')}",
                ]
                if doc_ir.get("author"):
                    lines.append(f"artist={str(doc_ir['author']).replace(chr(10), ' ')}")
                for ch_title, st_ms, en_ms in chapters:
                    safe_t = ch_title.replace("=", "\\=").replace(";", "\\;").replace("#", "\\#").replace("\n", " ")
                    lines.extend(["[CHAPTER]", "TIMEBASE=1/1000", f"START={st_ms}", f"END={en_ms}", f"title={safe_t}"])
                ffmeta.write_text("\n".join(lines) + "\n", encoding="utf-8")
                cmd += ["-i", str(ffmeta), "-map_metadata", "1"]

            if af_parts:
                cmd += ["-af", ",".join(af_parts)]
            if fmt == "mp3":
                cmd += ["-c:a", "libmp3lame", "-b:a", "192k"]
            elif fmt == "m4b":
                cmd += ["-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart"]
            cmd.append(str(out_path))
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            info = sf.info(str(raw_wav))
            dur_sec = round((info.frames / info.samplerate) / speed, 2)
        self._emit("narration.progress", {"phase": "export", "pct": 100, "message": "Export complete."})
        return {"output_path": str(out_path), "duration_sec": dur_sec, "chapters": len(chapters), "format": fmt, "speed_filter": filter_name}

    def export_clip_project(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Bridge Narration Studio -> Sync Editor / Render Studio.

        Merges the active paragraph or full page into a single WAV + alignment_manifest.json
        using exact cached WAV durations (and real SAPI word_timings when available).
        """
        doc_id = str(payload["doc_id"])
        scope = str(payload.get("scope") or "paragraph").lower()
        pg_idx = int(payload.get("page_index", 0))
        para_idx = int(payload.get("paragraph_index", 0))
        sent_pause = max(0, int(payload.get("sentence_pause_ms", 180)))
        para_pause = max(0, int(payload.get("paragraph_pause_ms", 550)))
        voice = self._find_voice(payload.get("voice_id"))
        target_lang = str(payload.get("target_lang") or "en")
        translate_on = bool(payload.get("translate_on", False))

        doc_ir = self._load_doc_ir(doc_id)
        src_lang = str(doc_ir.get("detected_lang") or "en").lower()
        flat = _flatten_sentences(doc_ir)
        if scope == "page":
            selected = [it for it in flat if it["page_index"] == pg_idx]
        else:
            selected = [it for it in flat if it["page_index"] == pg_idx and it["paragraph_index"] == para_idx]
        if not selected:
            raise ValueError(f"No speakable sentences found for {scope} at page {pg_idx + 1}.")

        tcache = None
        t_rev = "none"
        if translate_on and target_lang.lower() != src_lang and is_translator_available():
            tcache = TranslationCache(self.docs_dir / self._doc_slug(doc_id), target_lang)
            t_rev = TRANSLATOR_REV

        slug = f"nar_{self._doc_slug(doc_id)[:12]}_p{pg_idx}_a{para_idx if scope != 'page' else 'all'}"
        proj_dir = self.root.parent / "projects" / slug
        out_dir = proj_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        wav_out = proj_dir / f"{slug}.wav"
        manifest_out = out_dir / "alignment_manifest.json"
        ass_out = out_dir / "karaoke.ass"

        parts: list[np.ndarray] = []
        sr_ref: int | None = None
        cur_sec = 0.0
        lines: list[dict[str, Any]] = []
        all_words: list[dict[str, Any]] = []
        dirty_tx = False

        for i, item in enumerate(selected):
            eff_item = dict(item)
            display_text = item["raw_text"]
            if tcache is not None:
                sha = item["para_sha256"]
                ent = tcache.get(sha)
                if ent is None:
                    pg = doc_ir["pages"][item["page_index"]]
                    orig_p = next((pp for pp in pg["paragraphs"] if pp["paragraph_index"] == item["paragraph_index"]), None)
                    if orig_p:
                        tx, sents = self._translator.translate_paragraph_to_sentences(orig_p["raw_text"], src_lang, target_lang, self._compute_pref)
                        tcache.put(sha, tx, sents)
                        ent = tcache.get(sha)
                        dirty_tx = True
                if ent and ent.get("sentences"):
                    si = min(item["sentence_index"], len(ent["sentences"]) - 1)
                    eff_item["spoken_text"] = ent["sentences"][si]["spoken_text"]
                    display_text = ent["sentences"][si]["raw_text"]

            res = self._synth_one(doc_id, eff_item, voice, target_lang, doc_ir.get("norm_rules_version", NORM_RULES_VERSION), translator_rev=t_rev)
            d, sr = sf.read(res["wav_path"], dtype="float32", always_2d=True)
            if sr_ref is None:
                sr_ref = sr
            if d.shape[1] > 1:
                d = d.mean(axis=1, keepdims=True)
            dur = len(d) / float(sr_ref)
            s_start = round(cur_sec, 3)
            s_end = round(cur_sec + dur, 3)

            # Build word timings: use real backend word_timings if present, else proportional char-weight split
            raw_wt = res.get("word_timings")
            tokens = display_text.split() or [display_text]
            line_words: list[dict[str, Any]] = []
            if raw_wt and len(raw_wt) == len(tokens):
                for tok, wt in zip(tokens, raw_wt, strict=True):
                    ws = round(s_start + float(wt.get("start_ms", 0)) / 1000.0, 3)
                    we = round(min(s_end, max(ws + 0.04, s_start + float(wt.get("end_ms", 120)) / 1000.0)), 3)
                    entry = {"text": tok, "word": tok, "start_sec": ws, "end_sec": we, "line_index": i}
                    line_words.append(entry)
                    all_words.append(entry)
            else:
                weights = [max(1, len(tok)) for tok in tokens]
                wsum = float(sum(weights))
                tcur = s_start
                for tok, wgt in zip(tokens, weights, strict=True):
                    wdur = dur * (wgt / wsum)
                    ws = round(tcur, 3)
                    tcur += wdur
                    we = round(min(s_end, max(ws + 0.03, tcur)), 3)
                    entry = {"text": tok, "word": tok, "start_sec": ws, "end_sec": we, "line_index": i}
                    line_words.append(entry)
                    all_words.append(entry)

            lines.append({
                "text": display_text,
                "start_sec": s_start,
                "end_sec": s_end,
                "words": line_words,
            })
            parts.append(d)
            cur_sec += dur
            if i < len(selected) - 1:
                pm = para_pause if item["is_paragraph_end"] else sent_pause
                if pm > 0:
                    sil = np.zeros((int(sr_ref * pm / 1000.0), 1), dtype=np.float32)
                    parts.append(sil)
                    cur_sec += len(sil) / float(sr_ref)

        if dirty_tx and tcache is not None:
            tcache.flush()

        merged = np.concatenate(parts, axis=0)
        sf.write(str(wav_out), merged, sr_ref or 22050, subtype="PCM_16")
        manifest = {
            "source": "narration_studio",
            "doc_id": doc_id,
            "title": doc_ir.get("title") or "Narration Clip",
            "scope": scope,
            "duration_sec": round(cur_sec, 3),
            "lines": lines,
            "words": all_words,
        }
        tmp_m = manifest_out.with_suffix(".json.tmp")
        tmp_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_m, manifest_out)
        return {
            "project_dir": str(proj_dir),
            "audio_path": str(wav_out),
            "manifest_path": str(manifest_out),
            "ass_path": str(ass_out),
            "title": doc_ir.get("title") or "Narration Clip",
            "duration_sec": round(cur_sec, 3),
            "lines": lines,
            "words": all_words,
            "word_count": len(all_words),
            "profile": "speech",
        }
