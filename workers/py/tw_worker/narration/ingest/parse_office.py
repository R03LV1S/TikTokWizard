"""PPTX, DOCX, and HTML parsers using hardened ZIP + defusedxml (zero Office macros executed)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from defusedxml import ElementTree as DET

from .parse_epub import MAX_ZIP_ENTRIES, _local_tag, html_to_blocks, open_safe_zip
from .parse_text import decode_text_bytes, paginate_blocks


def _slide_num(name: str) -> int:
    m = re.search(r"(\d+)\.xml$", name)
    return int(m.group(1)) if m else 0


def parse_pptx(path: Path, raw: bytes, options: dict[str, Any]) -> dict[str, Any]:
    read_notes = bool(options.get("read_speaker_notes", True))
    max_mb = int(options.get("max_zip_uncompressed_mb", 250))
    max_entries = int(options.get("max_zip_entries", MAX_ZIP_ENTRIES))
    pages: list[dict[str, Any]] = []

    with open_safe_zip(raw, max_entries=max_entries, max_bytes=max_mb * 1024 * 1024) as zf:
        slides = sorted(
            [n for n in zf.namelist() if re.match(r"^ppt/slides/slide\d+\.xml$", n)],
            key=_slide_num,
        )
        names = set(zf.namelist())
        for idx, sname in enumerate(slides):
            snum = _slide_num(sname)
            root = DET.fromstring(zf.read(sname))
            paras: list[dict[str, Any]] = []
            for p_el in root.iter():
                if _local_tag(p_el.tag) == "p":
                    texts = [t.text for t in p_el.iter() if _local_tag(t.tag) == "t" and t.text]
                    line = "".join(texts).strip()
                    if line:
                        kind = "heading" if not paras else "body"
                        paras.append({"kind": kind, "raw_text": line, "speak_default": True})
            note_name = f"ppt/notesSlides/notesSlide{snum}.xml"
            if read_notes and note_name in names:
                nroot = DET.fromstring(zf.read(note_name))
                for p_el in nroot.iter():
                    if _local_tag(p_el.tag) == "p":
                        texts = [t.text for t in p_el.iter() if _local_tag(t.tag) == "t" and t.text]
                        line = "".join(texts).strip()
                        if line and not line.isdigit():
                            paras.append({"kind": "speaker_note", "raw_text": line, "speak_default": True})
            sec = next((b["raw_text"][:100] for b in paras if b["kind"] == "heading"), None)
            pages.append({
                "page_index": idx,
                "label": f"Slide {idx + 1}",
                "section_title": sec,
                "paragraphs": paras,
            })

    return {
        "title": path.stem,
        "author": None,
        "encoding": "pptx",
        "pages": pages or [{"page_index": 0, "label": "Slide 1", "section_title": None, "paragraphs": []}],
        "warnings": [],
        "status": "ready" if pages else "partial",
    }


def parse_docx(path: Path, raw: bytes, options: dict[str, Any]) -> dict[str, Any]:
    max_mb = int(options.get("max_zip_uncompressed_mb", 250))
    max_entries = int(options.get("max_zip_entries", MAX_ZIP_ENTRIES))
    blocks: list[dict[str, Any]] = []

    with open_safe_zip(raw, max_entries=max_entries, max_bytes=max_mb * 1024 * 1024) as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("Invalid DOCX: missing word/document.xml")
        root = DET.fromstring(zf.read("word/document.xml"))
        for p_el in root.iter():
            if _local_tag(p_el.tag) == "p":
                texts = [t.text for t in p_el.iter() if _local_tag(t.tag) == "t" and t.text]
                line = "".join(texts).strip()
                if not line:
                    continue
                is_heading = False
                for st in p_el.iter():
                    if _local_tag(st.tag) == "pstyle":
                        val = next((v for k, v in st.attrib.items() if k.endswith("val")), "")
                        if "heading" in val.lower() or "title" in val.lower():
                            is_heading = True
                            break
                blocks.append({"kind": "heading" if is_heading else "body", "raw_text": line, "speak_default": True})

    return {
        "title": path.stem,
        "author": None,
        "encoding": "docx",
        "pages": paginate_blocks(blocks),
        "warnings": [],
        "status": "ready" if blocks else "partial",
    }


def parse_html(path: Path, raw: bytes, options: dict[str, Any]) -> dict[str, Any]:
    text, encoding = decode_text_bytes(raw)
    read_code = bool(options.get("read_code_blocks", False))
    blocks = html_to_blocks(text, read_code=read_code)
    title = next((b["raw_text"][:120] for b in blocks if b["kind"] == "heading"), path.stem)
    return {
        "title": title,
        "author": None,
        "encoding": encoding,
        "pages": paginate_blocks(blocks),
        "warnings": [],
        "status": "ready" if blocks else "partial",
    }
