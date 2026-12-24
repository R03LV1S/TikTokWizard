"""ASS karaoke subtitle writer for pipeline output (v4.1).

Generates valid SubStation Alpha v4.00+ (`karaoke.ass`) files with:
  - Strict 1:1 line count (N lyric lines -> N `Dialogue:` events, zero merging).
  - Exact centisecond timestamp conversion (`H:MM:SS.cc`) from either seconds
    (`start_sec`/`end_sec`) or milliseconds (`start_ms`/`end_ms`).
  - Per-word `{\\k<XXcs>}` karaoke tags and explicit `{\\k<gap_cs>}` inter-word
    breath pauses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from collections.abc import Sequence

# R5 consolidation (docs/designs/r5-ass-writer-consolidation.md rev 2.1):
# format primitives now live in pipeline/ass_core.py, shared with the CLI
# render writer. This module keeps its W1-specific header/style/\k/hold
# semantics (deliberate fork, pinned by tests/golden/ass_w1_*.ass fixtures).
#
# Import tower — the shim must load in ALL consumer contexts:
#   1. package-relative (src.subtitles.ass_writer inside the src package)
#   2. src.-qualified (bare `subtitles.ass_writer` with DO NOT TOUCH on sys.path)
#   3. bare (src/ on sys.path, e.g. the align_v2 tier-3 import style)
# Mirrors the align_v2/pipeline.py tower so version.py's synthetic _dyn_ loads
# (dotless module names -> relative imports fail) still resolve.
try:
    from ..pipeline.ass_core import (
        LEAD_OUT_SEC,
        apply_text_casing,
        ass_timestamp as format_ass_time,
        readable_char_count,
        required_reading_sec,
        write_ass_file,
    )
except ImportError:
    try:
        from src.pipeline.ass_core import (
            LEAD_OUT_SEC,
            apply_text_casing,
            ass_timestamp as format_ass_time,
            readable_char_count,
            required_reading_sec,
            write_ass_file,
        )
    except ImportError:
        from pipeline.ass_core import (
            LEAD_OUT_SEC,
            apply_text_casing,
            ass_timestamp as format_ass_time,
            readable_char_count,
            required_reading_sec,
            write_ass_file,
        )

__all__ = [
    "format_ass_time",
    "apply_text_casing",
    "write_ass",
]


def _extract_start_end_sec(item: dict[str, Any]) -> tuple[float, float]:
    """Extract (start_sec, end_sec) from a dict supporting either *_sec or *_ms keys."""
    if "start_sec" in item or "end_sec" in item:
        st = float(item.get("start_sec", 0.0))
        en = float(item.get("end_sec", st + 0.20))
    else:
        st = float(item.get("start_ms", 0.0)) / 1000.0
        en = float(item.get("end_ms", st * 1000.0 + 200.0)) / 1000.0
    return max(0.0, st), max(st + 0.03, en)


# apply_text_casing: imported from pipeline.ass_core above (identical logic,
# now single-sourced — R5 H1 drift class).


def _build_karaoke_text_from_words(
    lwords: Sequence[dict[str, Any]], line_start: float, casing_mode: str = "as_is"
) -> str:
    parts: list[str] = []
    prev_end = line_start
    for i, w in enumerate(lwords):
        w_st, w_en = _extract_start_end_sec(w)
        gap_cs = int(round((w_st - prev_end) * 100.0))
        dur_cs = int(w.get("duration_cs") or max(3, int(round((w_en - w_st) * 100.0))))
        w_txt = apply_text_casing(str(w.get("word", w.get("text", ""))).strip(), casing_mode)
        if i == 0:
            if gap_cs >= 3:
                parts.append(f"{{\\k{gap_cs}}}{{\\k{max(3, dur_cs)}}}{w_txt}")
            else:
                parts.append(f"{{\\k{max(3, dur_cs)}}}{w_txt}")
        elif gap_cs >= 3:
            # Inter-word silence pause: pause tag on space character, then word tag
            parts.append(f"{{\\k{gap_cs}}} {{\\k{max(3, dur_cs)}}}{w_txt}")
        else:
            parts.append(f" {{\\k{max(3, dur_cs)}}}{w_txt}")
        prev_end = w_en
    return "".join(parts)


def write_ass(
    dialogues: Sequence[dict[str, Any]],
    output_path: str | Path,
    title: str = "TikTok Wizard Karaoke",
    video_width: int = 1080,
    video_height: int = 1920,
    style_name: str = "Default",
    casing_mode: str = "as_is",
) -> None:
    """Write a 1:1 unmerged ASS subtitle file with karaoke events.

    Supports:
      1. Line-level dialogue dicts (`{"start_ms": ..., "end_ms": ..., "text": ...}`
         or `{"start_sec": ..., "end_sec": ..., "words": [...]}`).
      2. Flat word-level dicts carrying `line_index` (automatically grouped by
         `line_index` into 1:1 `Dialogue:` lines).
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Check if caller passed flat word dicts with `line_index` and no pre-rendered `text`
    is_flat_word_list = (
        bool(dialogues)
        and any("line_index" in d for d in dialogues)
        and all("text" not in d and "words" not in d for d in dialogues)
    )

    dialogue_rows: list[str] = []

    if is_flat_word_list:
        grouped: dict[int, list[dict[str, Any]]] = {}
        for w in dialogues:
            li = int(w.get("line_index", 0))
            grouped.setdefault(li, []).append(w)

        sorted_keys = sorted(grouped.keys())
        for idx, li in enumerate(sorted_keys):
            lwords = grouped[li]
            if not lwords:
                continue
            st_sec, _ = _extract_start_end_sec(lwords[0])
            _, en_sec = _extract_start_end_sec(lwords[-1])
            en_sec = max(st_sec + 0.05, en_sec)

            # Post-line readability hold (CPS constants single-sourced in pipeline.ass_core), strictly clamped <= next_st - 0.04s
            line_str = " ".join([str(w.get("text", w.get("word", ""))) for w in lwords])
            required_reading = required_reading_sec(readable_char_count(line_str))
            target_en = max(en_sec + LEAD_OUT_SEC, st_sec + required_reading)
            if idx + 1 < len(sorted_keys):
                next_lwords = grouped[sorted_keys[idx + 1]]
                next_st, _ = _extract_start_end_sec(next_lwords[0]) if next_lwords else (en_sec + 1.0, 0.0)
                max_allowed_en = next_st - 0.04
                if max_allowed_en > st_sec + 0.10:
                    en_sec = min(target_en, max_allowed_en)
                else:
                    en_sec = max(st_sec + 0.10, max_allowed_en)
            else:
                en_sec = target_en

            k_text = _build_karaoke_text_from_words(lwords, st_sec, casing_mode=casing_mode)
            dialogue_rows.append(
                f"Dialogue: 0,{format_ass_time(st_sec)},{format_ass_time(en_sec)},"
                f"{style_name},,0,0,0,,{k_text}"
            )
    else:
        for idx, dialog in enumerate(dialogues):
            st_sec, en_sec = _extract_start_end_sec(dialog)
            if (
                "words" in dialog
                and isinstance(dialog["words"], list)
                and dialog["words"]
            ):
                lwords = dialog["words"]
                w0_st, _ = _extract_start_end_sec(lwords[0])
                _, wn_en = _extract_start_end_sec(lwords[-1])
                st_sec = min(st_sec, w0_st) if st_sec > 0 else w0_st
                en_sec = max(en_sec, wn_en, st_sec + 0.05)
                text_payload = _build_karaoke_text_from_words(lwords, st_sec, casing_mode=casing_mode)
            else:
                raw_text = apply_text_casing(str(dialog.get("text", dialog.get("word", ""))), casing_mode)
                if "{\\k" in raw_text:
                    text_payload = raw_text
                else:
                    dur_cs = max(3, int(round((en_sec - st_sec) * 100.0)))
                    text_payload = f"{{\\k{dur_cs}}}{raw_text}" if raw_text else ""

            # Post-line readability hold (CPS constants single-sourced in pipeline.ass_core), strictly clamped <= next_st - 0.04s
            if "words" in dialog and isinstance(dialog["words"], list) and dialog["words"]:
                line_str = " ".join([str(w.get("text", w.get("word", ""))) for w in dialog["words"]])
            else:
                line_str = str(dialog.get("text", dialog.get("word", "")))
            required_reading = required_reading_sec(readable_char_count(line_str))
            target_en = max(en_sec + LEAD_OUT_SEC, st_sec + required_reading)
            if idx + 1 < len(dialogues):
                next_st, _ = _extract_start_end_sec(dialogues[idx + 1])
                max_allowed_en = next_st - 0.04
                if max_allowed_en > st_sec + 0.10:
                    en_sec = min(target_en, max_allowed_en)
                else:
                    en_sec = max(st_sec + 0.10, max_allowed_en)
            else:
                en_sec = target_en

            dialogue_rows.append(
                f"Dialogue: 0,{format_ass_time(st_sec)},{format_ass_time(en_sec)},"
                f"{style_name},,0,0,0,,{text_payload}"
            )

    header = [
        "[Script Info]",
        f"Title: {title}",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        f"PlayResX: {int(video_width)}",
        f"PlayResY: {int(video_height)}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Default,Arimo,68,&H0000FFFF,&H00FFFFFF,&H00000000,&H64000000,"
        "-1,0,0,0,100,100,0,0,1,3,0,2,40,40,180,1",
        "Style: Karaoke,Arimo,68,&H0000FFFF,&H00FFFFFF,&H00000000,&H64000000,"
        "-1,0,0,0,100,100,0,0,1,3,0,2,40,40,180,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    write_ass_file(out_path, header + dialogue_rows)
