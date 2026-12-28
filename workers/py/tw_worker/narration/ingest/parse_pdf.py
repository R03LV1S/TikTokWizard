"""PDF parser using PyMuPDF (import pymupdf) with scanned-PDF needs_ocr detection."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pymupdf


def parse_pdf(path: Path, raw: bytes, options: dict[str, Any]) -> dict[str, Any]:
    max_pages = int(options.get("max_pdf_pages", 2000))
    warnings: list[str] = []
    doc = pymupdf.open(stream=raw, filetype="pdf")
    try:
        if doc.is_encrypted:
            raise ValueError("PDF is password-protected/encrypted. Please unlock it first.")
        meta = doc.metadata or {}
        total = min(len(doc), max_pages)
        if len(doc) > max_pages:
            warnings.append(f"PDF truncated at {max_pages} of {len(doc)} pages.")

        pages: list[dict[str, Any]] = []
        total_chars = 0
        image_pages = 0

        for pi in range(total):
            page = doc[pi]
            # Sort=True preserves multi-column reading order cleanly.
            blocks_raw = page.get_text("blocks", sort=True)
            paras: list[dict[str, Any]] = []
            page_chars = 0
            for blk in blocks_raw:
                # blk = (x0, y0, x1, y1, text, block_no, block_type)
                if len(blk) >= 7 and blk[6] != 0:
                    continue
                txt = str(blk[4] or "").strip()
                if not txt:
                    continue
                # Join soft wrapped lines while preserving hyphenation cleanup in normalizer
                txt = re.sub(r"(?<!-)\n(?!\n)", " ", txt)
                txt = re.sub(r"[ \t]+", " ", txt).strip()
                if not txt:
                    continue
                page_chars += len(txt)
                paras.append({"kind": "body", "raw_text": txt, "speak_default": True})
            total_chars += page_chars
            if page_chars < 20 and page.get_images():
                image_pages += 1
            pages.append({
                "page_index": pi,
                "label": f"Page {pi + 1}",
                "section_title": None,
                "paragraphs": paras,
            })

        # Scanned PDF detection: mostly images and almost no extractable text (INV-NAR-03)
        status = "ready"
        if total > 0 and total_chars < max(40, total * 15) and image_pages >= max(1, total // 2):
            status = "needs_ocr"
            warnings.append("This PDF appears to be scanned images with no embedded text layer. OCR is required (planned in Phase 3).")
        elif total_chars == 0:
            status = "needs_ocr"
            warnings.append("No extractable text found in PDF.")

        return {
            "title": (meta.get("title") or "").strip() or path.stem,
            "author": (meta.get("author") or "").strip() or None,
            "encoding": "pdf",
            "pages": pages or [{"page_index": 0, "label": "Page 1", "section_title": None, "paragraphs": []}],
            "warnings": warnings,
            "status": status,
        }
    finally:
        doc.close()
