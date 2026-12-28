"""Static LaTeX parser using pylatexenc (ZERO shell/pdflatex execution)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pylatexenc.latex2text import LatexNodes2Text

from .parse_text import decode_text_bytes, paginate_blocks

_TITLE_RE = re.compile(r"\\title\{([^}]*)\}")
_AUTHOR_RE = re.compile(r"\\author\{([^}]*)\}")
_HEADING_RE = re.compile(r"\\(?:part|chapter|section|subsection|subsubsection)\*?\{([^}]*)\}")
_DOC_BODY_RE = re.compile(r"\\begin\{document\}(.*?)\\end\{document\}", re.S)
_COMMENT_RE = re.compile(r"(?<!\\)%.*$", re.M)


def parse_latex(path: Path, raw: bytes, options: dict[str, Any]) -> dict[str, Any]:
    text, encoding = decode_text_bytes(raw)
    text = _COMMENT_RE.sub("", text)
    m_title = _TITLE_RE.search(text)
    m_auth = _AUTHOR_RE.search(text)
    m_body = _DOC_BODY_RE.search(text)
    body = m_body.group(1) if m_body else text

    conv = LatexNodes2Text()
    blocks: list[dict[str, Any]] = []
    pos = 0
    for mh in _HEADING_RE.finditer(body):
        pre = body[pos : mh.start()].strip()
        if pre:
            for chunk in re.split(r"\r?\n\s*\r?\n+", pre):
                plain = conv.latex_to_text(chunk).strip()
                if plain:
                    blocks.append({"kind": "body", "raw_text": plain, "speak_default": True})
        h_txt = conv.latex_to_text(mh.group(1)).strip()
        if h_txt:
            blocks.append({"kind": "heading", "raw_text": h_txt, "speak_default": True})
        pos = mh.end()
    tail = body[pos:].strip()
    if tail:
        for chunk in re.split(r"\r?\n\s*\r?\n+", tail):
            plain = conv.latex_to_text(chunk).strip()
            if plain:
                blocks.append({"kind": "body", "raw_text": plain, "speak_default": True})

    title = conv.latex_to_text(m_title.group(1)).strip() if m_title else path.stem
    author = conv.latex_to_text(m_auth.group(1)).strip() if m_auth else None
    return {
        "title": title or path.stem,
        "author": author or None,
        "encoding": encoding,
        "pages": paginate_blocks(blocks),
        "warnings": [],
        "status": "ready" if blocks else "partial",
    }
