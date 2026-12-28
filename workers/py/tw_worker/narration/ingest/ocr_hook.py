"""Optional offline local OCR adapter slot (tw.plugin/1 compatible; zero forced OCR deps)."""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def detect_ocr_backend() -> dict[str, Any]:
    if shutil.which("tesseract"):
        return {"available": True, "backend": "tesseract", "offline_only": True}
    if importlib.util.find_spec("rapidocr_onnxruntime") is not None:
        return {"available": True, "backend": "rapidocr", "offline_only": True}
    return {
        "available": False,
        "backend": None,
        "offline_only": True,
        "hint": "Install Tesseract OCR (`winget install UB-Mannheim.TesseractOCR` / `brew install tesseract`) or `rapidocr-onnxruntime` in .venv-narration for offline scanned-PDF OCR.",
    }


def ocr_pdf_pages(pdf_path: Path, max_pages: int = 200) -> list[dict[str, Any]]:
    """Run local offline OCR over a scanned PDF using Tesseract or RapidOCR."""
    info = detect_ocr_backend()
    if not info["available"]:
        raise RuntimeError(info["hint"])

    import pymupdf  # noqa: PLC0415

    doc = pymupdf.open(str(pdf_path))
    pages: list[dict[str, Any]] = []
    try:
        total = min(len(doc), max_pages)
        with tempfile.TemporaryDirectory(prefix="tw_ocr_") as td:
            for pi in range(total):
                pix = doc[pi].get_pixmap(dpi=220)
                img_path = Path(td) / f"page_{pi:04d}.png"
                pix.save(str(img_path))
                if info["backend"] == "tesseract":
                    r = subprocess.run(
                        ["tesseract", str(img_path), "stdout", "--psm", "3"],
                        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
                    )
                    text = (r.stdout or "").strip()
                else:
                    from rapidocr_onnxruntime import RapidOCR  # noqa: PLC0415

                    engine = RapidOCR()
                    res, _ = engine(str(img_path))
                    text = "\n".join(line[1] for line in (res or []) if len(line) >= 2).strip()
                paras = [{"kind": "body", "raw_text": p.strip(), "speak_default": True} for p in text.split("\n\n") if p.strip()]
                pages.append({
                    "page_index": pi,
                    "label": f"Page {pi + 1}",
                    "section_title": None,
                    "paragraphs": paras,
                })
    finally:
        doc.close()
    return pages
