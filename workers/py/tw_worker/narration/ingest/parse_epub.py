"""Hardened ZIP + defusedxml helpers and EPUB parser (INV-NAR-02)."""
from __future__ import annotations

import io
import posixpath
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from defusedxml import ElementTree as DET

MAX_ZIP_ENTRIES = 5000
MAX_ZIP_UNCOMPRESSED_BYTES = 250 * 1024 * 1024


class _HTMLBlockExtractor(HTMLParser):
    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "nav", "head"})
    _BLOCK_TAGS = frozenset({"p", "div", "li", "blockquote", "pre", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "br"})

    def __init__(self, read_code: bool = False) -> None:
        super().__init__(convert_charrefs=True)
        self.read_code = read_code
        self._skip_depth = 0
        self._cur_kind = "body"
        self._buf: list[str] = []
        self.blocks: list[dict[str, Any]] = []

    def _flush(self) -> None:
        txt = " ".join("".join(self._buf).split()).strip()
        self._buf = []
        if txt:
            self.blocks.append({
                "kind": self._cur_kind,
                "raw_text": txt,
                "speak_default": self.read_code if self._cur_kind == "code" else True,
            })

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if t in self._BLOCK_TAGS:
            self._flush()
            if t in ("h1", "h2", "h3", "h4", "h5", "h6"):
                self._cur_kind = "heading"
            elif t == "li":
                self._cur_kind = "list_item"
            elif t == "blockquote":
                self._cur_kind = "quote"
            elif t == "pre":
                self._cur_kind = "code"
            else:
                self._cur_kind = "body"

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if t in self._BLOCK_TAGS:
            self._flush()
            self._cur_kind = "body"

    def handle_data(self, data: str) -> None:
        if not self._skip_depth and data:
            self._buf.append(data)

    def finish(self) -> list[dict[str, Any]]:
        self._flush()
        return self.blocks


def html_to_blocks(html_text: str, read_code: bool = False) -> list[dict[str, Any]]:
    parser = _HTMLBlockExtractor(read_code=read_code)
    parser.feed(html_text)
    parser.close()
    return parser.finish()


def open_safe_zip(raw: bytes, max_entries: int = MAX_ZIP_ENTRIES, max_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES) -> zipfile.ZipFile:
    zf = zipfile.ZipFile(io.BytesIO(raw), "r")
    infos = zf.infolist()
    if len(infos) > max_entries:
        zf.close()
        raise ValueError(f"Archive has too many entries ({len(infos)} > {max_entries}).")
    total_size = 0
    for info in infos:
        name = info.filename.replace("\\", "/")
        if name.startswith("/") or ".." in name.split("/"):
            zf.close()
            raise ValueError(f"Unsafe path traversal entry in archive: {info.filename}")
        total_size += max(0, int(info.file_size))
        if total_size > max_bytes:
            zf.close()
            raise ValueError("Archive exceeds uncompressed size safety limit (possible zip bomb).")
    return zf


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def parse_epub(path: Path, raw: bytes, options: dict[str, Any]) -> dict[str, Any]:
    read_code = bool(options.get("read_code_blocks", False))
    max_mb = int(options.get("max_zip_uncompressed_mb", 250))
    max_entries = int(options.get("max_zip_entries", MAX_ZIP_ENTRIES))
    pages: list[dict[str, Any]] = []
    warnings: list[str] = []
    title = path.stem
    author: str | None = None

    with open_safe_zip(raw, max_entries=max_entries, max_bytes=max_mb * 1024 * 1024) as zf:
        names = set(zf.namelist())
        if "META-INF/container.xml" not in names:
            raise ValueError("Invalid EPUB: missing META-INF/container.xml")
        c_root = DET.fromstring(zf.read("META-INF/container.xml"))
        opf_path = None
        for el in c_root.iter():
            if _local_tag(el.tag) == "rootfile" and el.attrib.get("full-path"):
                opf_path = el.attrib["full-path"]
                break
        if not opf_path or opf_path not in names:
            raise ValueError("Invalid EPUB: OPF package document not found")

        opf_dir = posixpath.dirname(opf_path)
        opf_root = DET.fromstring(zf.read(opf_path))
        manifest: dict[str, str] = {}
        spine_ids: list[str] = []
        for el in opf_root.iter():
            lt = _local_tag(el.tag)
            if lt == "title" and el.text and el.text.strip():
                title = el.text.strip()
            elif lt == "creator" and el.text and el.text.strip() and author is None:
                author = el.text.strip()
            elif lt == "item" and el.attrib.get("id") and el.attrib.get("href"):
                manifest[el.attrib["id"]] = posixpath.normpath(posixpath.join(opf_dir, el.attrib["href"]))
            elif lt == "itemref" and el.attrib.get("idref"):
                spine_ids.append(el.attrib["idref"])

        for idx, idref in enumerate(spine_ids):
            href = manifest.get(idref)
            if not href or href not in names:
                continue
            try:
                html_text = zf.read(href).decode("utf-8", errors="replace")
            except Exception as exc:
                warnings.append(f"Skipped unreadable chapter {href}: {exc}")
                continue
            blks = html_to_blocks(html_text, read_code=read_code)
            if not blks:
                continue
            sec = next((b["raw_text"][:120] for b in blks if b["kind"] == "heading"), None)
            pages.append({
                "page_index": len(pages),
                "label": sec or f"Chapter {len(pages) + 1}",
                "section_title": sec,
                "paragraphs": blks,
            })

    return {
        "title": title,
        "author": author,
        "encoding": "epub",
        "pages": pages or [{"page_index": 0, "label": "Page 1", "section_title": None, "paragraphs": []}],
        "warnings": warnings,
        "status": "ready" if pages else "partial",
    }
