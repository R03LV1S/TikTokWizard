"""Markdown parser using already-installed markdown-it-py AST tokens."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from markdown_it import MarkdownIt

from .parse_text import decode_text_bytes, paginate_blocks


def parse_markdown(path: Path, raw: bytes, options: dict[str, Any]) -> dict[str, Any]:
    text, encoding = decode_text_bytes(raw)
    read_code = bool(options.get("read_code_blocks", False))
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    tokens = md.parse(text)

    blocks: list[dict[str, Any]] = []
    title: str | None = None
    in_heading = False
    in_quote = False
    in_list = False
    in_table = False
    table_cells: list[str] = []

    for tok in tokens:
        t = tok.type
        if t == "heading_open":
            in_heading = True
        elif t == "heading_close":
            in_heading = False
        elif t == "blockquote_open":
            in_quote = True
        elif t == "blockquote_close":
            in_quote = False
        elif t in ("bullet_list_open", "ordered_list_open"):
            in_list = True
        elif t in ("bullet_list_close", "ordered_list_close"):
            in_list = False
        elif t == "table_open":
            in_table = True
            table_cells = []
        elif t == "table_close":
            in_table = False
            if table_cells:
                blocks.append({
                    "kind": "table",
                    "raw_text": ". ".join(table_cells),
                    "speak_default": bool(options.get("read_tables", True)),
                })
        elif t in ("fence", "code_block"):
            code = tok.content.strip()
            if code:
                blocks.append({"kind": "code", "raw_text": code, "speak_default": read_code})
        elif t == "inline" and tok.content.strip():
            # Render clean inline plain text from child tokens
            parts: list[str] = []
            for ch in (tok.children or []):
                if ch.type in ("text", "code_inline"):
                    parts.append(ch.content)
                elif ch.type in ("softbreak", "hardbreak"):
                    parts.append(" ")
            content = "".join(parts).strip() or tok.content.strip()
            if in_table:
                table_cells.append(content)
            elif in_heading:
                if title is None:
                    title = content
                blocks.append({"kind": "heading", "raw_text": content, "speak_default": True})
            elif in_quote:
                blocks.append({"kind": "quote", "raw_text": content, "speak_default": True})
            elif in_list:
                blocks.append({"kind": "list_item", "raw_text": content, "speak_default": True})
            else:
                blocks.append({"kind": "body", "raw_text": content, "speak_default": True})

    return {
        "title": title or path.stem,
        "author": None,
        "encoding": encoding,
        "pages": paginate_blocks(blocks),
        "warnings": [],
        "status": "ready",
    }
