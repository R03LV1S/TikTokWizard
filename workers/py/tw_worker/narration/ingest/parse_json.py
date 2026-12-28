"""JSON & JSONL linearizer producing readable narration sections."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .parse_text import decode_text_bytes, paginate_blocks

_HEX_HASH_RE = re.compile(r"^[0-9a-fA-F]{24,}$")
_HUMAN_KEYS = ("title", "name", "heading", "summary", "text", "body", "content", "description", "message", "note")


def _walk_json(obj: Any, prefix: str, blocks: list[dict[str, Any]], depth: int = 0) -> None:
    if depth > 12:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            label = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, str):
                s = v.strip()
                if not s or _HEX_HASH_RE.match(s):
                    continue
                is_head = str(k).lower() in ("title", "heading", "chapter", "section", "name")
                if is_head:
                    blocks.append({"kind": "heading", "raw_text": s, "speak_default": True})
                elif str(k).lower() in _HUMAN_KEYS:
                    blocks.append({"kind": "body", "raw_text": s, "speak_default": True})
                else:
                    blocks.append({"kind": "body", "raw_text": f"{k}: {s}", "speak_default": True})
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                blocks.append({"kind": "list_item", "raw_text": f"{k} is {v}.", "speak_default": True})
            elif isinstance(v, (dict, list)):
                if isinstance(v, dict) and v and not prefix:
                    blocks.append({"kind": "heading", "raw_text": str(k).replace("_", " ").title(), "speak_default": True})
                _walk_json(v, label, blocks, depth + 1)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, str):
                if item.strip():
                    blocks.append({"kind": "list_item", "raw_text": item.strip(), "speak_default": True})
            else:
                _walk_json(item, f"{prefix}[{idx + 1}]", blocks, depth + 1)


def parse_json(path: Path, raw: bytes, options: dict[str, Any]) -> dict[str, Any]:
    text, encoding = decode_text_bytes(raw)
    blocks: list[dict[str, Any]] = []
    warnings: list[str] = []
    if path.suffix.lower() == ".jsonl":
        for li, line in enumerate(text.splitlines(), 1):
            ls = line.strip()
            if not ls:
                continue
            try:
                obj = json.loads(ls)
            except json.JSONDecodeError as exc:
                warnings.append(f"Skipped invalid JSONL line {li}: {exc.msg}")
                continue
            _walk_json(obj, "", blocks)
    else:
        obj = json.loads(text)
        _walk_json(obj, "", blocks)

    return {
        "title": path.stem,
        "author": None,
        "encoding": encoding,
        "pages": paginate_blocks(blocks),
        "warnings": warnings,
        "status": "ready" if blocks else "partial",
    }
