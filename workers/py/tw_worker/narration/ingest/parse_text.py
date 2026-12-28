"""Plain text, CSV, YAML, and fallback text decoding with binary rejection."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def decode_text_bytes(raw: bytes) -> tuple[str, str]:
    """Decode bytes safely; reject likely binary files (NUL byte ratio > 2%)."""
    if not raw:
        return "", "utf-8"
    sample = raw[:65536]
    # Allow UTF-16 BOMs which legitimately contain NUL bytes.
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace").lstrip("\ufeff"), "utf-16"
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="replace"), "utf-8-sig"
    nul_ratio = sample.count(b"\x00") / max(1, len(sample))
    if nul_ratio > 0.02:
        raise ValueError("File appears to be binary (not readable text).")
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8-lossy"


def paginate_blocks(blocks: list[dict[str, Any]], words_per_page: int = 400) -> list[dict[str, Any]]:
    """Group non-paged paragraph blocks into comfortable reader pseudo-pages."""
    if not blocks:
        return [{"page_index": 0, "label": "Page 1", "section_title": None, "paragraphs": []}]
    pages: list[dict[str, Any]] = []
    cur_paras: list[dict[str, Any]] = []
    cur_words = 0
    cur_section: str | None = None
    page_section: str | None = None

    for blk in blocks:
        text = str(blk.get("raw_text") or "").strip()
        if not text:
            continue
        kind = str(blk.get("kind") or "body")
        if kind == "heading":
            if cur_paras and cur_words >= max(80, words_per_page // 3):
                pages.append({
                    "page_index": len(pages),
                    "label": f"Page {len(pages) + 1}",
                    "section_title": page_section,
                    "paragraphs": cur_paras,
                })
                cur_paras = []
                cur_words = 0
            cur_section = text[:120]
            page_section = cur_section
        elif page_section is None:
            page_section = cur_section
        cur_paras.append({
            "kind": kind,
            "raw_text": text,
            "speak_default": bool(blk.get("speak_default", kind != "code")),
        })
        cur_words += len(text.split())
        if cur_words >= words_per_page:
            pages.append({
                "page_index": len(pages),
                "label": f"Page {len(pages) + 1}",
                "section_title": page_section,
                "paragraphs": cur_paras,
            })
            cur_paras = []
            cur_words = 0
            page_section = cur_section

    if cur_paras:
        pages.append({
            "page_index": len(pages),
            "label": f"Page {len(pages) + 1}",
            "section_title": page_section,
            "paragraphs": cur_paras,
        })
    return pages


def parse_text(path: Path, raw: bytes, options: dict[str, Any]) -> dict[str, Any]:
    text, encoding = decode_text_bytes(raw)
    paras = [p.strip() for p in re.split(r"\r?\n\s*\r?\n+", text) if p.strip()]
    if not paras and text.strip():
        paras = [text.strip()]
    blocks = [{"kind": "body", "raw_text": p, "speak_default": True} for p in paras]
    return {
        "title": path.stem,
        "author": None,
        "encoding": encoding,
        "pages": paginate_blocks(blocks),
        "warnings": [],
        "status": "ready",
    }
