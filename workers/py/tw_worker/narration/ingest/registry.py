"""Document ingestion router producing immutable, schema-valid NarrationDoc IR."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..text.normalize import NORM_RULES_VERSION, detect_language
from ..text.segment import split_sentences_with_offsets
from .parse_epub import parse_epub
from .parse_json import parse_json
from .parse_latex import parse_latex
from .parse_markdown import parse_markdown
from .parse_office import parse_docx, parse_html, parse_pptx
from .parse_pdf import parse_pdf
from .parse_text import parse_text

EXT_FORMAT_MAP: dict[str, str] = {
    ".txt": "txt", ".log": "txt", ".text": "txt", ".rst": "txt",
    ".md": "md", ".markdown": "md",
    ".json": "json", ".jsonl": "jsonl", ".ndjson": "jsonl",
    ".tex": "latex", ".latex": "latex",
    ".pdf": "pdf",
    ".epub": "epub",
    ".pptx": "pptx", ".ppt": "ppt",
    ".docx": "docx",
    ".html": "html", ".htm": "html", ".xhtml": "html",
    ".csv": "csv", ".yaml": "yaml", ".yml": "yaml", ".xml": "xml",
}

PARSERS = {
    "txt": parse_text, "csv": parse_text, "yaml": parse_text, "xml": parse_text, "unknown_text": parse_text,
    "md": parse_markdown,
    "json": parse_json, "jsonl": parse_json,
    "latex": parse_latex,
    "pdf": parse_pdf,
    "epub": parse_epub,
    "pptx": parse_pptx,
    "docx": parse_docx,
    "html": parse_html,
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def sniff_format(path: Path, raw: bytes) -> str:
    ext = path.suffix.lower()
    if raw[:5] == b"%PDF-":
        return "pdf"
    if ext in EXT_FORMAT_MAP:
        return EXT_FORMAT_MAP[ext]
    return "unknown_text"


def ingest_document(src_path: Path, options: dict[str, Any] | None = None, snapshot_dir: Path | None = None) -> dict[str, Any]:
    """Read, validate, parse, segment, and snapshot any supported document into NarrationDoc v1."""
    opts = dict(options or {})
    max_file_mb = int(opts.get("max_file_mb", 100))
    path = Path(src_path)
    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")
    size = path.stat().st_size
    if size > max_file_mb * 1024 * 1024:
        raise ValueError(f"Document exceeds {max_file_mb} MB limit ({size / 1e6:.1f} MB).")

    raw = path.read_bytes()
    file_sha = _sha256_bytes(raw)
    fmt = sniff_format(path, raw)
    warnings: list[str] = []

    if fmt == "ppt":
        soffice = shutil.which("soffice") or shutil.which("libreoffice")
        if not soffice:
            raise ValueError("Legacy binary .ppt requires LibreOffice (soffice) installed, or save as .pptx first.")
        with tempfile.TemporaryDirectory(prefix="tw_ppt_") as td:
            subprocess.run([soffice, "--headless", "--convert-to", "pptx", "--outdir", td, str(path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            converted = Path(td) / (path.stem + ".pptx")
            if not converted.is_file():
                raise ValueError("Failed to convert legacy .ppt to .pptx.")
            parsed = parse_pptx(path, converted.read_bytes(), opts)
            warnings.append("Converted legacy .ppt to .pptx via LibreOffice.")
    else:
        parser = PARSERS.get(fmt, parse_text)
        parsed = parser(path, raw, opts)

    warnings.extend(parsed.get("warnings") or [])

    # Sentence-segment every paragraph with exact char offsets & immutable para_sha256
    doc_pages: list[dict[str, Any]] = []
    total_paras = 0
    total_sents = 0
    total_words = 0
    sample_text_parts: list[str] = []

    for pi, pg in enumerate(parsed.get("pages") or []):
        out_paras: list[dict[str, Any]] = []
        for raw_p in (pg.get("paragraphs") or []):
            rtxt = str(raw_p.get("raw_text") or "").strip()
            if not rtxt:
                continue
            sents = split_sentences_with_offsets(rtxt)
            if not sents:
                continue
            p_sha = _sha256_text(rtxt)
            out_paras.append({
                "paragraph_index": len(out_paras),
                "kind": str(raw_p.get("kind") or "body"),
                "para_sha256": p_sha,
                "raw_text": rtxt,
                "speak_default": bool(raw_p.get("speak_default", True)),
                "sentences": sents,
            })
            total_paras += 1
            total_sents += len(sents)
            total_words += len(rtxt.split())
            if len(sample_text_parts) < 25:
                sample_text_parts.append(rtxt)
        doc_pages.append({
            "page_index": pi,
            "label": str(pg.get("label") or f"Page {pi + 1}"),
            "section_title": pg.get("section_title"),
            "paragraphs": out_paras,
        })

    if not doc_pages:
        doc_pages = [{"page_index": 0, "label": "Page 1", "section_title": None, "paragraphs": []}]

    # Canonical content id matching Rust tw-core tw1:<sha256> convention
    doc_id = f"tw1:{_sha256_text(f'narration:{file_sha}:{NORM_RULES_VERSION}')}"
    detected_lang = detect_language("\n".join(sample_text_parts))

    snapshot_path: str | None = None
    if snapshot_dir is not None:
        slug = doc_id.replace(":", "")[:24]
        ddir = Path(snapshot_dir) / slug
        ddir.mkdir(parents=True, exist_ok=True)
        snap = ddir / f"source{path.suffix.lower() or '.txt'}"
        if not snap.exists():
            snap.write_bytes(raw)
        snapshot_path = str(snap)

    return {
        "schema_version": 1,
        "doc_id": doc_id,
        "norm_rules_version": NORM_RULES_VERSION,
        "title": str(parsed.get("title") or path.stem),
        "author": parsed.get("author"),
        "detected_lang": detected_lang,
        "status": str(parsed.get("status") or "ready"),
        "warnings": warnings,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {
            "filename": path.name,
            "original_path": str(path),
            "snapshot_path": snapshot_path,
            "format": fmt,
            "sha256": file_sha,
            "size_bytes": size,
            "encoding": str(parsed.get("encoding") or "utf-8"),
        },
        "stats": {
            "page_count": len(doc_pages),
            "paragraph_count": total_paras,
            "sentence_count": total_sents,
            "word_count": total_words,
            "est_duration_sec": round(total_words / 2.6, 1),  # ~156 WPM speech baseline
        },
        "pages": doc_pages,
    }
