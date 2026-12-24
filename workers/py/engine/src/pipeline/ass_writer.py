#!/usr/bin/env python3
"""
ShotCut TikTok Automator — ASS Karaoke Writer (v4.2)

Supports multiple dynamic karaoke display styles:
1. "word_highlight" (Default): Single line with real-time per-word wipe.
2. "word_pop": Active highlighted word dynamically scales up (+30% size pop effect).
3. "underline": Active highlighted word receives distinct dynamic underline accent.
4. "clean_static": Clean readable subtitle line without active karaoke wipe.
"""

from __future__ import annotations

from pathlib import Path

from .ass_core import (
    LEAD_OUT_SEC,
    apply_text_casing,
    ass_timestamp,
    readable_char_count,
    required_reading_sec,
    write_ass_file,
)
from .schema import KaraokeEntry

# R5 consolidation: ass_timestamp / apply_text_casing / readability-hold
# constants now live in pipeline/ass_core.py (shared with the engine writer
# shim in subtitles/ass_writer.py). The names are re-exported here so all
# existing import paths (tests, cli, cli_interactive) keep working unchanged.
__all__ = [
    "ass_timestamp",
    "apply_text_casing",
    "write_ass_karaoke",
]


def _resolve_font(lyrics_cfg: dict, config_karaoke: dict) -> str:
    """Return the font family name for use in the ASS style."""
    if lyrics_cfg and "font" in lyrics_cfg:
        f = str(lyrics_cfg["font"])
        f_clean = f.lower().replace("-", " ").replace("_", " ").strip()
        if "archivo narrow" in f_clean or "arial narrow" in f_clean:
            return "Archivo Narrow"
        if "anton" in f_clean or "impact" in f_clean:
            return "Anton"
        if "inter" in f_clean or "segoe" in f_clean:
            return "Inter"
        if "cabin" in f_clean or "trebuchet" in f_clean:
            return "Cabin"
        if "arimo" in f_clean or "arial" in f_clean:
            return "Arimo"
        if "fraunces" in f_clean:
            return "Fraunces"
        if "chango" in f_clean:
            return "Chango"
        return f
    return str(config_karaoke.get("font", "Chango"))


def write_ass_karaoke(
    entries: list[KaraokeEntry],
    ass_path: Path,
    config: dict,
    effect_cfg: dict,
    video_width: int,
    video_height: int,
    defaults_dir: Path | None = None,
    time_offset: float = 0.0,
    end_time_limit: float | None = None,
) -> None:
    """Generate a rich ASS karaoke subtitle file with multiple configurable animation styles."""
    config_k = config.get("karaoke", {}) if isinstance(config, dict) else {}
    fx_lyrics = effect_cfg.get("lyrics", {}) if isinstance(effect_cfg, dict) else {}

    font = _resolve_font(fx_lyrics, config_k)
    font_size = int(fx_lyrics.get("font_size", config_k.get("font_size", 72)))
    highlight_color = fx_lyrics.get(
        "highlight_color", config_k.get("highlight_color", "&H0000FFFF&")
    )
    base_color = fx_lyrics.get("base_color", config_k.get("base_color", "&H00FFFFFF&"))
    outline_color = fx_lyrics.get(
        "outline_color", config_k.get("outline_color", "&H00000000&")
    )
    outline_width = int(
        fx_lyrics.get("outline_width", config_k.get("outline_width", 5))
    )
    shadow = bool(fx_lyrics.get("shadow", config_k.get("shadow", True)))
    shadow_depth = int(fx_lyrics.get("shadow_depth", config_k.get("shadow_depth", 3)))
    pos_y_pct = float(
        fx_lyrics.get("position_y_percent", config_k.get("position_y_percent", 65))
    )
    border_style = int(fx_lyrics.get("border_style", 1))
    back_color = (
        fx_lyrics.get("box_color", "&H80000000&")
        if border_style == 3
        else "&H00000000&"
    )
    spacing = int(fx_lyrics.get("spacing", 0))
    bold = -1 if fx_lyrics.get("bold", True) else 0
    casing_mode = str(
        fx_lyrics.get("casing")
        or fx_lyrics.get("text_casing")
        or ("all_caps" if fx_lyrics.get("uppercase") else "as_is")
    ).lower().strip()
    karaoke_style = str(fx_lyrics.get("karaoke_style", "word_highlight"))

    shadow_val = shadow_depth if shadow else 0

    lines: list[str] = [
        "[Script Info]",
        "Title: TikTok Karaoke",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.601",
        f"PlayResX: {video_width}",
        f"PlayResY: {video_height}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        (
            f"Style: Default,{font},{font_size},{highlight_color},{base_color},"
            f"{outline_color},{back_color},{bold},0,0,0,100,100,{spacing},0,{border_style},{outline_width},{shadow_val},5,40,40,40,1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    x_px = int(video_width) // 2
    y_px = int(float(video_height) * pos_y_pct / 100.0)

    valid_entries = [e for e in entries if e.words]

    for idx, entry in enumerate(valid_entries):
        e_start = float(entry.start) - float(time_offset)
        e_end = float(entry.end) - float(time_offset)

        if end_time_limit is not None and e_start >= float(end_time_limit):
            continue
        if e_end <= 0.0:
            continue

        clipped_start = max(0.0, e_start)
        clipped_end = (
            min(float(end_time_limit), e_end) if end_time_limit is not None else e_end
        )
        # Perceptual lead-out & adaptive CPS (Characters-Per-Second) readability hold:
        # 14.5 chars/sec reading velocity, floor 0.90s, ceiling 3.50s, clamped to zero overlap
        line_str = " ".join([w.text for w in entry.words]) if hasattr(entry, "words") and entry.words else getattr(entry, "raw_text", "")
        required_reading = required_reading_sec(readable_char_count(line_str))
        lead_out = LEAD_OUT_SEC
        next_start = (
            float(valid_entries[idx + 1].start) - float(time_offset)
            if idx + 1 < len(valid_entries)
            else (float(end_time_limit) if end_time_limit is not None else clipped_end + lead_out)
        )
        target_end = max(clipped_end + lead_out, clipped_start + required_reading)
        max_allowed = next_start - 0.04
        if max_allowed > clipped_start + 0.10:
            clipped_end = min(target_end, max_allowed)
        else:
            clipped_end = max(clipped_start + 0.10, max_allowed)
        if clipped_end <= clipped_start:
            clipped_end = clipped_start + 0.05

        line_start_cs = int(round(clipped_start * 100.0))
        cursor_cs = line_start_cs

        # Format line text based on chosen karaoke_style (cumulative integer cs, no drift)
        if karaoke_style == "clean_static":
            sentence_words = [apply_text_casing(kw.text, casing_mode) for kw in entry.words]
            line_text = " ".join(sentence_words)
        else:
            text_parts: list[str] = []
            for i, kw in enumerate(entry.words):
                w_st_cs = max(cursor_cs, int(round((float(kw.start) - float(time_offset)) * 100.0)))
                w_en_cs = max(w_st_cs + 1, int(round((float(kw.end) - float(time_offset)) * 100.0)))
                gap_cs = w_st_cs - cursor_cs
                if i > 0:
                    text_parts.append(f" {{\\k{gap_cs}}}" if gap_cs >= 1 else " ")
                elif gap_cs >= 1:
                    text_parts.append(f"{{\\k{gap_cs}}}")
                dur_cs = max(1, w_en_cs - w_st_cs)
                w_text = apply_text_casing(kw.text, casing_mode).strip()
                if karaoke_style == "word_pop":
                    rel_start_ms = (w_st_cs - line_start_cs) * 10
                    rel_mid_ms = rel_start_ms + (dur_cs * 10) // 2
                    rel_end_ms = rel_start_ms + dur_cs * 10
                    tag = f"{{\\k{dur_cs}\\t({rel_start_ms},{rel_mid_ms},\\fscx130\\fscy130)\\t({rel_mid_ms},{rel_end_ms},\\fscx100\\fscy100)}}"
                    text_parts.append(f"{tag}{w_text}")
                elif karaoke_style == "underline":
                    text_parts.append(f"{{\\k{dur_cs}\\u1}}{w_text}{{\\u0}}")
                else:
                    text_parts.append(f"{{\\k{dur_cs}}}{w_text}")
                cursor_cs = w_en_cs
            line_text = "".join(text_parts)

        pos_tag = f"{{\\an5\\pos({x_px},{y_px})}}"
        lines.append(
            f"Dialogue: 0,{ass_timestamp(clipped_start)},{ass_timestamp(clipped_end)},"
            f"Default,,0,0,0,,{pos_tag}{line_text}"
        )

    write_ass_file(Path(ass_path), lines)
