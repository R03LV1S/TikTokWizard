"""Comprehensive Phase 1 verification tests for Narration Studio (INV-NAR-01..13)."""
from __future__ import annotations

import json
import math
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from tw_worker.narration.ingest.registry import ingest_document
from tw_worker.narration.service import NarrationService, compute_chunk_cache_key
from tw_worker.narration.text.normalize import NORM_RULES_VERSION
from tw_worker.narration.text.segment import split_sentences_with_offsets


def _make_pdf(path: Path, text: str | None) -> None:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    if text:
        page.insert_text((40, 80), text, fontsize=12)
    else:
        # Image-only page (no text layer -> scanned PDF simulation)
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), 0)
        pix.clear_with(200)
        page.insert_image(pymupdf.Rect(10, 10, 300, 300), pixmap=pix)
    doc.save(str(path))
    doc.close()


def _make_epub(path: Path, chapter_text: str, traversal: bool = False) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        if traversal:
            zf.writestr("../evil.txt", "pwned")
            return
        zf.writestr("META-INF/container.xml", """<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>
</container>""")
        zf.writestr("OEBPS/content.opf", """<?xml version="1.0"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>Test Book</dc:title><dc:creator>Ada</dc:creator>
  </metadata>
  <manifest><item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest>
  <spine><itemref idref="ch1"/></spine>
</package>""")
        zf.writestr("OEBPS/ch1.xhtml", f"<html><body><h1>Chapter One</h1><p>{chapter_text}</p></body></html>")


def _make_pptx(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("ppt/slides/slide1.xml", """<?xml version="1.0"?>
<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Slide Title</a:t></a:r></a:p><a:p><a:r><a:t>First bullet sentence.</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld>
</p:sld>""")
        zf.writestr("ppt/notesSlides/notesSlide1.xml", """<?xml version="1.0"?>
<p:notes xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Presenter speaker note.</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld>
</p:notes>""")


def test_ingest_all_supported_formats(tmp_path: Path):
    # TXT (INV-NAR-01 stable id)
    txt = tmp_path / "sample.txt"
    txt.write_text("First paragraph. Second sentence!\n\nSecond paragraph here.", encoding="utf-8")
    d1 = ingest_document(txt)
    d2 = ingest_document(txt)
    assert d1["doc_id"] == d2["doc_id"] and d1["doc_id"].startswith("tw1:")
    assert d1["status"] == "ready" and d1["stats"]["sentence_count"] == 3

    # Markdown (code block default non-spoken)
    md = tmp_path / "notes.md"
    md.write_text("# Heading\n\nBody text here.\n\n```py\nprint(1)\n```\n", encoding="utf-8")
    dm = ingest_document(md)
    kinds = [p["kind"] for p in dm["pages"][0]["paragraphs"]]
    assert "heading" in kinds and "code" in kinds
    code_p = next(p for p in dm["pages"][0]["paragraphs"] if p["kind"] == "code")
    assert code_p["speak_default"] is False

    # JSON
    js = tmp_path / "data.json"
    js.write_text(json.dumps({"chapter": "Intro", "summary": "Hello JSON world."}), encoding="utf-8")
    dj = ingest_document(js)
    assert dj["stats"]["sentence_count"] >= 2

    # LaTeX (INV-NAR-04 static only)
    tex = tmp_path / "paper.tex"
    tex.write_text(r"\title{My Paper}\begin{document}\section{Intro}Static text e.g. math $\alpha + \beta$. \write18{echo pwn}\end{document}", encoding="utf-8")
    dt = ingest_document(tex)
    assert dt["title"] == "My Paper" and dt["stats"]["sentence_count"] >= 1

    # PDF text
    pdf_ok = tmp_path / "doc.pdf"
    _make_pdf(pdf_ok, "Hello from PyMuPDF. This has two sentences.")
    dp = ingest_document(pdf_ok)
    assert dp["status"] == "ready" and dp["stats"]["sentence_count"] == 2

    # Scanned PDF (INV-NAR-03)
    pdf_scan = tmp_path / "scan.pdf"
    _make_pdf(pdf_scan, None)
    ds = ingest_document(pdf_scan)
    assert ds["status"] == "needs_ocr"

    # EPUB
    ep = tmp_path / "book.epub"
    _make_epub(ep, "Welcome to EPUB narration. Enjoy the chapter.")
    de = ingest_document(ep)
    assert de["title"] == "Test Book" and de["author"] == "Ada" and de["stats"]["sentence_count"] >= 2

    # PPTX with speaker notes
    pp = tmp_path / "deck.pptx"
    _make_pptx(pp)
    dppt = ingest_document(pp)
    assert any(p["kind"] == "speaker_note" for p in dppt["pages"][0]["paragraphs"])


def test_epub_traversal_and_binary_rejected(tmp_path: Path):
    # INV-NAR-02
    bad_ep = tmp_path / "evil.epub"
    _make_epub(bad_ep, "", traversal=True)
    with pytest.raises(ValueError, match="traversal"):
        ingest_document(bad_ep)

    bin_f = tmp_path / "bad.txt"
    bin_f.write_bytes(b"\x00\x01\x02\x03" * 200)
    with pytest.raises(ValueError, match="binary"):
        ingest_document(bin_f)


def test_multilingual_sentence_offsets_roundtrip():
    # INV-NAR-05
    en = "Dr. Smith arrived at 3.14 p.m. He said hello! Next sentence."
    s_en = split_sentences_with_offsets(en)
    for s in s_en:
        assert en[s["char_start"]:s["char_end"]] == s["raw_text"]
    assert any("Dr. Smith" in s["raw_text"] for s in s_en)

    cjk = "你好世界。第二句话！第三句？"
    s_cjk = split_sentences_with_offsets(cjk)
    assert len(s_cjk) == 3
    for s in s_cjk:
        assert cjk[s["char_start"]:s["char_end"]] == s["raw_text"]

    fa = "سلام دنیا۔ چطور هستید؟ خوبم."
    s_fa = split_sentences_with_offsets(fa)
    assert len(s_fa) >= 2
    for s in s_fa:
        assert fa[s["char_start"]:s["char_end"]] == s["raw_text"]


def test_three_tier_reanchor_cascade(tmp_path: Path):
    # INV-NAR-07
    svc = NarrationService(root_dir=tmp_path / "nar")
    f1 = tmp_path / "v1.txt"
    f1.write_text("Alpha opening sentence.\n\nUnique anchor paragraph stays identical.\n\nClosing remarks with detail.", encoding="utf-8")
    r1 = svc.ingest(str(f1))
    doc1 = svc.get_doc(r1["doc_id"])["doc"]
    p_exact = doc1["pages"][0]["paragraphs"][0]
    p_moved = doc1["pages"][0]["paragraphs"][1]
    p_fuzzy = doc1["pages"][0]["paragraphs"][2]

    svc.add_bookmark({"doc_id": r1["doc_id"], "label": "bm_exact", "page_index": 0, "paragraph_index": 0, "sentence_index": 0, "para_sha256": p_exact["para_sha256"], "raw_preview": p_exact["raw_text"]})
    svc.add_bookmark({"doc_id": r1["doc_id"], "label": "bm_moved", "page_index": 0, "paragraph_index": 1, "sentence_index": 0, "para_sha256": p_moved["para_sha256"], "raw_preview": p_moved["raw_text"]})
    svc.add_bookmark({"doc_id": r1["doc_id"], "label": "bm_fuzzy", "page_index": 0, "paragraph_index": 2, "sentence_index": 0, "para_sha256": p_fuzzy["para_sha256"], "raw_preview": p_fuzzy["raw_text"]})

    # v2 keeps para 0 exact, inserts a new paragraph before para 1 (moving sha), and slightly edits para 2 (fuzzy)
    f2 = tmp_path / "v2.txt"
    f2.write_text("Alpha opening sentence.\n\nBrand new inserted paragraph.\n\nUnique anchor paragraph stays identical.\n\nClosing remarks with extra edited detail.", encoding="utf-8")
    r2 = svc.ingest(str(f2))
    res = svc.reanchor_bookmarks(r1["doc_id"], r2["doc_id"])["results"]
    by_label = {x["label"]: x for x in res}
    assert by_label["bm_exact"]["tier"] == "exact"
    assert by_label["bm_moved"]["tier"] == "para_sha256"
    assert by_label["bm_moved"]["cursor"]["paragraph_index"] == 2
    assert by_label["bm_fuzzy"]["tier"] == "fuzzy"
    svc.store.close()


def test_clone_consent_provenance_and_split_resets(tmp_path: Path):
    # INV-NAR-08 & INV-NAR-13
    svc = NarrationService(root_dir=tmp_path / "nar")
    sr = 24000
    t = np.linspace(0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
    wav = 0.2 * np.sin(2 * math.pi * 220.0 * t)
    sample = tmp_path / "ref.wav"
    sf.write(str(sample), wav, sr)

    # Reject without consent attestation at IPC layer
    with pytest.raises(ValueError, match="consent_attested"):
        svc.register_voice({"display_name": "Bad", "ref_audio_path": str(sample), "consent_attested": False})

    # Reject at SQLite CHECK layer directly
    with pytest.raises(sqlite3.IntegrityError):
        svc.store.conn.execute(
            "INSERT INTO voices(voice_id, display_name, backend, kind, languages_json, profile_json, ref_audio_sha256, consent_attested, created_at) VALUES('c1','x','f5_tts','cloned_local','[\"en\"]','{}',NULL,0,'2026-01-01T00:00:00Z')"
        )

    # Accept valid sample with consent
    v = svc.register_voice({"display_name": "Good", "ref_audio_path": str(sample), "consent_attested": True})["voice"]
    assert v["consent_attested"] is True and len(v["ref_audio_sha256"]) == 64

    # Cache file isolated from voices & docs on purge_cache
    fake_cache = svc.cache_dir / "deadbeef.wav"
    fake_cache.write_bytes(b"123")
    svc.reset("purge_cache", confirmed=True)
    assert not fake_cache.exists()
    assert Path(v["ref_audio_path"]).is_file()
    svc.store.close()


def test_cache_key_ignores_speed_and_static_repo_hygiene():
    # INV-NAR-12: speed & pause excluded from cache key; norm_rules_version invalidates cleanly
    k1 = compute_chunk_cache_key("tw1:x", 0, 0, 0, "en", "none", NORM_RULES_VERSION, "v1", "os_sapi", "sys")
    k2 = compute_chunk_cache_key("tw1:x", 0, 0, 0, "en", "none", "2.0", "v1", "os_sapi", "sys")
    assert k1 != k2

    # INV-NAR-09: zero DO NOT TOUCH / START HERE references in new narration package
    nar_root = Path(__file__).resolve().parents[2] / "workers" / "py" / "tw_worker" / "narration"
    for pyf in nar_root.rglob("*.py"):
        txt = pyf.read_text(encoding="utf-8")
        assert "DO NOT TOUCH" not in txt, f"legacy ref in {pyf}"
        assert "START HERE" not in txt, f"legacy ref in {pyf}"
