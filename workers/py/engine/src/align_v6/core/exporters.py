"""Exporters for ``tw_v3`` alignment manifests and player lyrics.

Every writer uses explicit ``encoding="utf-8"`` with ``newline="\\n"`` and
``ensure_ascii=False`` so Spanish surface text (``¿Qué``, ``mí``,
``tacha'``, ``borré``, ``acostumbré``…) is never escaped or mangled.

Outputs
-------
* ``alignment_manifest.json`` - full machine-readable manifest (schema v1)
* ``karaoke.ass``             - Advanced SubStation Alpha, 1:1 lyric lines,
                                word-level ``\\k`` karaoke on anchored lines,
                                gray italic style for decoupled lines
* ``lyrics_synced.lrc``       - standard LRC timestamps
* ``lyrics_synced.txt``       - human-readable line + word dump
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from .schema import AlignmentManifest, LineAlignment, WordAlignment

UTF8 = "utf-8"
CPS_READING_RATE = 17.0  # characters per second for karaoke hold time


# ---------------------------------------------------------------------------
# Time formatting
# ---------------------------------------------------------------------------

def format_lrc_time(cs: int) -> str:
    cs = max(0, int(cs))
    minutes = cs // 6000
    seconds = (cs % 6000) / 100.0
    return f"[{minutes:02d}:{seconds:05.2f}]"


def format_ass_time(cs: int) -> str:
    cs = max(0, int(cs))
    hours = cs // 360000
    minutes = (cs % 360000) // 6000
    seconds = (cs % 6000) // 100
    centis = cs % 100
    return f"{hours}:{minutes:02d}:{seconds:02d}.{centis:02d}"


def format_clock(cs: int) -> str:
    """``mm:ss.cc`` for the human-readable synced text file."""
    cs = max(0, int(cs))
    minutes = cs // 6000
    seconds = cs % 6000
    return f"{minutes:02d}:{seconds // 100:02d}.{seconds % 100:02d}"


def _write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding=UTF8, newline="\n") as fh:
        fh.write(text)
    return path


# ---------------------------------------------------------------------------
# Manifest JSON
# ---------------------------------------------------------------------------

def export_alignment_manifest(manifest: AlignmentManifest, out_dir: str | os.PathLike[str]) -> Path:
    out = Path(out_dir)
    payload = manifest.to_dict()
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    return _write_text(out / "alignment_manifest.json", text + "\n")


# ---------------------------------------------------------------------------
# Karaoke ASS
# ---------------------------------------------------------------------------

_ASS_HEADER = """[Script Info]
Title: {title}
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: None

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,64,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,60,60,60,1
Style: Decoupled,Arial,64,&H00808080,&H00808080,&H00000000,&H80000000,0,-1,0,0,100,100,0,0,1,2,1,2,60,60,60,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _strip_ctrl(text: str) -> str:
    return "".join(ch for ch in str(text) if ch >= " " or ch == "\t")


def _ass_escape(text: str) -> str:
    # Lyrics never contain override blocks; neutralise braces & control chars.
    return (
        _strip_ctrl(str(text).replace("\r\n", "\n"))
        .replace("\\", "/")
        .replace("{", "(")
        .replace("}", ")")
        .replace("\n", "\\N")
    )


def _karaoke_event_text(line: LineAlignment) -> str:
    if not line.words:
        return _ass_escape(line.text)
    parts: list[str] = []
    cursor = int(line.start_cs)
    words = line.words
    for i, w in enumerate(words):
        gap = int(w.start_cs) - cursor
        if gap > 0:
            parts.append(f"{{\\k{gap}}} ")
        if i + 1 < len(words):
            dur = int(words[i + 1].start_cs) - int(w.start_cs)
        else:
            dur = int(line.end_cs) - int(w.start_cs)
        dur = max(1, dur)
        parts.append(f"{{\\k{dur}}}{_ass_escape(w.word)} ")
        cursor = int(w.start_cs) + dur
    return "".join(parts).rstrip()


def _display_end_cs(line: LineAlignment, next_start_cs: int | None) -> int:
    text_len = max(1, len(line.text))
    min_hold = int(math.ceil(100.0 * text_len / CPS_READING_RATE))
    disp = max(int(line.end_cs), int(line.start_cs) + min_hold)
    disp = max(disp, int(line.start_cs) + 1)
    if next_start_cs is not None and next_start_cs > line.start_cs:
        disp = min(disp, int(next_start_cs))
    return max(disp, int(line.start_cs) + 1)


def export_karaoke_ass(
    manifest: AlignmentManifest,
    out_dir: str | os.PathLike[str],
    title: str | None = None,
) -> Path:
    out = Path(out_dir)
    title_text = title or manifest.project or "tw_v3 karaoke"
    lines_out = [_ASS_HEADER.format(title=title_text.replace("\n", " "))]
    lines = manifest.lines
    for i, line in enumerate(lines):
        next_start = lines[i + 1].start_cs if i + 1 < len(lines) else None
        disp_end = _display_end_cs(line, next_start)
        style = "Default" if line.status == "anchored" else "Decoupled"
        if line.status == "anchored" and line.words:
            text = _karaoke_event_text(line)
        else:
            text = _ass_escape(line.text)
        lines_out.append(
            f"Dialogue: 0,{format_ass_time(line.start_cs)},{format_ass_time(disp_end)},"
            f"{style},,0,0,0,,{text}"
        )
    return _write_text(out / "karaoke.ass", "\n".join(lines_out) + "\n")


# ---------------------------------------------------------------------------
# LRC
# ---------------------------------------------------------------------------

def export_lrc(manifest: AlignmentManifest, out_dir: str | os.PathLike[str]) -> Path:
    out = Path(out_dir)
    header = [
        f"[ti:{_strip_ctrl(manifest.project or 'tw_v3')}]",
        f"[re:{_strip_ctrl(manifest.engine)} {_strip_ctrl(manifest.engine_version)}]",
        "[by:tw_v3 standalone clean-room aligner]",
    ]
    body = []
    for line in sorted(manifest.lines, key=lambda ln: (ln.start_cs, ln.number)):
        body.append(f"{format_lrc_time(line.start_cs)}{line.text}")
    return _write_text(out / "lyrics_synced.lrc", "\n".join(header + body) + "\n")


# ---------------------------------------------------------------------------
# Human-readable synced text
# ---------------------------------------------------------------------------

def export_synced_text(manifest: AlignmentManifest, out_dir: str | os.PathLike[str]) -> Path:
    out = Path(out_dir)
    parts: list[str] = [
        f"# {manifest.project or 'tw_v3'} — {manifest.engine} {manifest.engine_version}",
        f"# duration={manifest.duration_sec:.2f}s lines={manifest.total_input_lines} "
        f"words={manifest.total_words} asr_words={manifest.asr_words}",
        "",
    ]
    for line in manifest.lines:
        parts.append(
            f"[{format_clock(line.start_cs)} - {format_clock(line.end_cs)}] "
            f"{line.text}  ({line.status}, conf={line.confidence:.2f})"
        )
        if line.status == "anchored":
            for w in line.words:
                parts.append(
                    f"    {format_clock(w.start_cs)}-{format_clock(w.end_cs)} "
                    f"({w.duration_sec:.2f}s) {w.word}  conf={w.confidence:.2f}"
                    + (f"  root_cause={w.root_cause}" if w.root_cause else "")
                )
        else:
            reason = line.root_cause or line.anchor_source or "decoupled"
            parts.append(f"    [decoupled placeholder: {reason}]")
        parts.append("")
    return _write_text(out / "lyrics_synced.txt", "\n".join(parts) + "\n")


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------

def export_all(manifest: AlignmentManifest, out_dir: str | os.PathLike[str]) -> dict[str, str]:
    out = Path(out_dir)
    paths = {
        "manifest": export_alignment_manifest(manifest, out),
        "karaoke_ass": export_karaoke_ass(manifest, out),
        "lrc": export_lrc(manifest, out),
        "synced_text": export_synced_text(manifest, out),
    }
    return {k: str(v) for k, v in paths.items()}
