#!/usr/bin/env python3
"""R5 golden-fixture generator for ASS writer consolidation (design: docs/designs/r5-ass-writer-consolidation.md).

Captures CURRENT (pre-swap) byte-exact output of all three ASS writers over a
fixed case matrix into tests/golden/. Rules (anti-reward-hacking):
  - Fixtures are captured ONCE from pre-change code, then LOCKED (scratch-
    volume snapshot, path recorded in TASK_LEDGER). Never regenerate post-
    swap; the snapshot test compares against these bytes in binary mode.
  - Case data is deterministic; no timestamps, no randomness, no clock reads.

Usage (from repo root):
  DO NOT TOUCH\\venv\\Scripts\\python.exe scripts\\generate_ass_golden.py

The capture functions are also imported by tests/test_ass_golden.py, which
regenerates into a temp dir and byte-compares against tests/golden/.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DNT = _REPO_ROOT / "workers" / "py" / "engine"
_SRC = _DNT / "src"
for _p in (str(_DNT), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

GOLDEN_DIR = _REPO_ROOT / "tests" / "golden"


# ---------------------------------------------------------------------------
# W1: engine writer — src.subtitles.ass_writer.write_ass (dict contract)
# ---------------------------------------------------------------------------

def _w1_cases() -> dict[str, dict]:
    """case name -> kwargs for write_ass (dialogues first positional)."""
    from src.subtitles.ass_writer import write_ass  # noqa: F401 (import check)

    flat_a = [
        {"line_index": 0, "word": "Hola", "start_sec": 1.00, "end_sec": 1.42, "duration_cs": 42},
        {"line_index": 0, "word": "mundo", "start_sec": 1.50, "end_sec": 1.95, "duration_cs": 45},
        {"line_index": 1, "word": "Adiós", "start_sec": 2.50, "end_sec": 2.90, "duration_cs": 40},
    ]
    return {
        # (a) flat word list w/ line_index
        "a_flat_basic": {"dialogues": flat_a},
        # (b) flat list, mixed presence of line_index (missing -> group 0)
        "b_flat_mixed_index": {
            "dialogues": [
                {"line_index": 1, "word": "Segundo", "start_sec": 3.0, "end_sec": 3.4},
                {"word": "Primero", "start_sec": 2.0, "end_sec": 2.4},
            ]
        },
        # (c) line dicts with words
        "c_linedicts_words": {
            "dialogues": [
                {
                    "start_sec": 0.5, "end_sec": 1.8,
                    "words": [
                        {"word": "Era", "start_sec": 0.5, "end_sec": 0.9},
                        {"word": "una", "start_sec": 1.0, "end_sec": 1.3},
                        {"word": "vez", "start_sec": 1.4, "end_sec": 1.8},
                    ],
                },
                {
                    "start_sec": 2.2, "end_sec": 3.0,
                    "words": [
                        {"word": "léjana", "start_sec": 2.2, "end_sec": 2.6},
                        {"word": "tierra", "start_sec": 2.7, "end_sec": 3.0},
                    ],
                },
            ]
        },
        # (d) line dicts, text-only
        "d_linedicts_text": {
            "dialogues": [
                {"start_sec": 0.5, "end_sec": 2.0, "text": "Texto simple"},
                {"start_sec": 2.5, "end_sec": 4.0, "text": "Segunda línea"},
            ]
        },
        # (e) line dict with EMPTY words list -> text branch fallback
        "e_empty_words": {
            "dialogues": [
                {"start_sec": 0.5, "end_sec": 1.5, "words": [], "text": "Respaldo"},
            ]
        },
        # (f) MIXED dict: line_index + text together -> NOT flat (line-dict path)
        "f_mixed_index_text": {
            "dialogues": [
                {"line_index": 0, "start_sec": 0.5, "end_sec": 1.5, "text": "Mixto uno"},
                {"line_index": 1, "start_sec": 2.0, "end_sec": 3.0, "text": "Mixto dos"},
            ]
        },
        # (g) *_ms keys everywhere
        "g_ms_keys": {
            "dialogues": [
                {
                    "start_ms": 500, "end_ms": 1800,
                    "words": [
                        {"word": "Millis", "start_ms": 500, "end_ms": 900},
                        {"word": "egundos", "start_ms": 1000, "end_ms": 1800},
                    ],
                },
            ]
        },
        # (h) both *_sec and *_ms -> _sec wins; missing end_sec -> st+0.20 default
        "h_sec_wins_and_default_end": {
            "dialogues": [
                {
                    "start_sec": 1.0, "end_sec": 1.5,
                    "start_ms": 9999, "end_ms": 9999,
                    "words": [
                        {"word": "Gana", "start_sec": 1.0, "end_sec": 1.2},
                        {"word": "Segundos", "start_sec": 1.3},  # end defaults st+0.20
                    ],
                },
            ]
        },
        # (i) casing modes
        "i_casing_upper": {"dialogues": [
            {"start_sec": 0.5, "end_sec": 1.5, "text": "hola mundo"},
        ], "casing_mode": "upper"},
        "i_casing_title": {"dialogues": [
            {"start_sec": 0.5, "end_sec": 1.5, "text": "hola mundo"},
        ], "casing_mode": "title"},
        # (j) pre-rendered {\k passthrough quirk (as_is passes through;
        #     upper turns {\k into {\K -> check fails -> fresh tag prepended)
        "j_prerendered_k_as_is": {"dialogues": [
            {"start_sec": 0.5, "end_sec": 1.5, "text": "{\\k50}Ya renderizado"},
        ]},
        "j_prerendered_k_upper": {"dialogues": [
            {"start_sec": 0.5, "end_sec": 1.5, "text": "{\\k50}Ya renderizado"},
        ], "casing_mode": "upper"},
        # (k) explicit duration_cs inconsistent with start/end -> used as-is (no floor)
        "k_duration_cs_inconsistent": {
            "dialogues": [
                {
                    "start_sec": 1.0, "end_sec": 1.3,
                    "words": [
                        {"word": "Incoherente", "start_sec": 1.0, "end_sec": 1.3, "duration_cs": 999},
                    ],
                },
            ]
        },
        # (l) flat words carrying duration_cs
        "l_flat_duration_cs": {
            "dialogues": [
                {"line_index": 0, "word": "Uno", "start_sec": 1.0, "end_sec": 1.3, "duration_cs": 30},
                {"line_index": 0, "word": "Dos", "start_sec": 1.4, "end_sec": 1.7, "duration_cs": 0},  # 0 -> falsy -> computed
            ]
        },
        # (m) empty dialogue list -> header only
        "m_empty_dialogues": {"dialogues": []},
        # (n) single line -> last-line hold: en+0.25 (=3.25) BEATS the 0.90s
        #     reading floor (st+0.90=2.90) -> W1 emits UNCLAMPED 3.25.
        #     Paired with w2_final_witness (identical timing) -> W2 emits 3.21.
        #     This pair is the byte-level witness of the last-line divergence.
        "n_single_line_hold": {
            "dialogues": [
                {"start_sec": 2.0, "end_sec": 3.0, "text": "Última"},
            ]
        },
        # (o) long line -> CPS ceiling 3.50s
        "o_long_line_ceiling": {
            "dialogues": [
                {"start_sec": 0.5, "end_sec": 1.0,
                 "text": "una " * 60},
            ]
        },
        # (p) rapid words: gaps <3cs (no pause tag) and exactly 3cs (pause tag)
        "p_rapid_and_exact_gaps": {
            "dialogues": [
                {
                    "start_sec": 1.0, "end_sec": 2.0,
                    "words": [
                        {"word": "Rápido", "start_sec": 1.00, "end_sec": 1.10},
                        {"word": "uno", "start_sec": 1.12, "end_sec": 1.20},   # gap 2cs -> no pause
                        {"word": "dos", "start_sec": 1.25, "end_sec": 1.33},   # gap 5cs -> pause
                        {"word": "tres", "start_sec": 1.38, "end_sec": 1.46},  # gap 5cs -> pause
                    ],
                },
            ]
        },
        # (q) zero readable chars (punctuation only) -> 1.20s default hold
        "q_zero_chars_hold": {
            "dialogues": [
                {"start_sec": 1.0, "end_sec": 1.2, "text": "...!!"},
            ]
        },
        # (r) non-default title / style_name / dims
        "r_custom_params": {
            "dialogues": [
                {"start_sec": 0.5, "end_sec": 1.5, "text": "Personalizado"},
            ],
            "title": "Custom Title Case",
            "style_name": "MyStyle",
            "video_width": 720,
            "video_height": 1280,
        },
        # (s) Unicode / Spanish byte-exact (INV-VERIFY-01)
        "s_unicode_spanish": {
            "dialogues": [
                {"start_sec": 0.5, "end_sec": 1.5, "text": "¡Ay, carca, carca! ¿Qué pasa?"},
                {"start_sec": 2.0, "end_sec": 3.0,
                 "words": [
                     {"word": "ñandú", "start_sec": 2.0, "end_sec": 2.4},
                     {"word": "colibrí", "start_sec": 2.5, "end_sec": 2.9},
                 ]},
            ]
        },
    }


# ---------------------------------------------------------------------------
# W2: CLI render writer — src.pipeline.ass_writer.write_ass_karaoke
# ---------------------------------------------------------------------------

def _w2_entries(spec: list[tuple[str, float, float]]) -> list:
    """spec: list of (line_text, line_start, line_end) -> words split on spaces."""
    from src.pipeline.schema import KaraokeEntry, KaraokeWord

    entries = []
    for li, (text, st, en) in enumerate(spec):
        words_raw = text.split(" ")
        n = max(1, len(words_raw))
        span = (en - st) / n
        kwords = []
        for i, wt in enumerate(words_raw):
            ws = st + i * span
            we = ws + span
            kwords.append(KaraokeWord(
                text=wt,
                duration_cs=max(1, int(round((we - ws) * 100))),
                start=round(ws, 3),
                end=round(we, 3),
            ))
        entries.append(KaraokeEntry(
            line_index=li, words=kwords, start=st, end=en, raw_text=text,
        ))
    return entries


def _w2_cases() -> dict[str, dict]:
    basic_spec = [
        ("Hola mundo cruel", 1.00, 2.20),
        ("Segunda linea aqui", 2.50, 3.60),
        ("Tres cuatro cinco", 4.00, 4.90),
    ]
    basic = _w2_entries(basic_spec)
    return {
        # (t) each karaoke_style with a fixed representative effect_cfg
        "t_style_word_highlight": {"entries": basic, "effect_cfg": {}},
        "t_style_word_pop": {
            "entries": basic,
            "effect_cfg": {"lyrics": {"karaoke_style": "word_pop"}},
        },
        "t_style_underline": {
            "entries": basic,
            "effect_cfg": {"lyrics": {"karaoke_style": "underline"}},
        },
        "t_style_clean_static": {
            "entries": basic,
            "effect_cfg": {"lyrics": {"karaoke_style": "clean_static"}},
        },
        # (u) time_offset edge (segment render)
        "u_time_offset": {
            "entries": basic,
            "time_offset": 1.5,
        },
        # (v) end_time_limit edge (entries beyond limit dropped/clipped)
        "v_end_time_limit": {
            "entries": basic,
            "end_time_limit": 3.0,
        },
        # (v2) effect-driven styling sample (font chain, colors, border box, casing)
        "v2_effect_driven": {
            "entries": basic,
            "config": {"karaoke": {"font": "Chango", "font_size": 64}},
            "effect_cfg": {"lyrics": {
                "font": "Archivo Narrow Bold",
                "font_size": 90,
                "highlight_color": "&H00FF8000&",
                "base_color": "&H000000FF&",
                "outline_color": "&H00FFFFFF&",
                "outline_width": 7,
                "shadow": False,
                "shadow_depth": 5,
                "position_y_percent": 70,
                "border_style": 3,
                "box_color": "&H80202020&",
                "spacing": 2,
                "bold": False,
                "casing": "title",
            }},
        },
        # (w) Unicode + last-line hold divergence witness (single line)
        "w_unicode_lastline": {
            "entries": _w2_entries([("¡Ay, carca, carca! ¿Qué pasa?", 2.0, 2.5)]),
        },
        # (w2) last-line divergence witness PAIRED with w1 n_single_line_hold:
        #      identical timing (2.0->3.0, short text); W2 self-clamps to 3.21
        #      (next_start = clipped_end + lead_out = 3.25; max_allowed = 3.21)
        #      where W1 emits unclamped 3.25.
        "w2_final_witness": {
            "entries": _w2_entries([("Última", 2.0, 3.0)]),
        },
        # (x) empty entries -> header only
        "x_empty_entries": {"entries": []},
    }


# ---------------------------------------------------------------------------
# W3: batch writer — src.automate.write_ass_karaoke (untouched in Phase 1)
# ---------------------------------------------------------------------------

def _w3_cases() -> dict[str, dict]:
    return {
        # representative batch input: multi-line, defaults
        "x_batch_basic": {
            "word_entries": [
                {"line": 0, "start": 1.0, "end": 1.4, "word": "Hola"},
                {"line": 0, "start": 1.5, "end": 1.9, "word": "mundo"},
                {"line": 1, "start": 2.5, "end": 2.9, "word": "Adiós"},
                {"line": 1, "start": 3.0, "end": 3.4, "word": "todos"},
            ],
            "config": {},
            "effect_cfg": {},
        },
        # run-splitting (gap > 0.4s) + overlap guard (line 2 starts before line 1 ends)
        "x2_batch_runs_overlap": {
            "word_entries": [
                {"line": 0, "start": 1.0, "end": 1.4, "word": "Uno"},
                {"line": 0, "start": 2.0, "end": 2.4, "word": "dos"},   # gap 0.6 -> new run
                {"line": 1, "start": 2.2, "end": 2.6, "word": "Tres"},  # overlaps run 2 start
                {"line": 1, "start": 4.5, "end": 4.9, "word": "cuatro"},
            ],
            "config": {},
            "effect_cfg": {},
        },
        # unicode + single short word (dur floor 1cs witness)
        "x3_batch_unicode_floor": {
            "word_entries": [
                {"line": 0, "start": 1.0, "end": 1.42, "word": "ñandú"},
                {"line": 1, "start": 2.0, "end": 2.005, "word": "x"},  # 0.5cs -> floor 1
            ],
            "config": {"karaoke": {"font": "Arial Black", "font_size": 80}},
            "effect_cfg": {},
        },
    }


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------

def capture_all(out_dir: Path | None = None) -> dict[str, Path]:
    """Run all three writers over the case matrix; write golden files.

    Returns {golden_filename: path}. Existing files are overwritten ONLY when
    out_dir is the canonical tests/golden and the file does not yet exist...
    (the CLI enforces no-clobber by default; --force overwrites).
    """
    from src.subtitles.ass_writer import write_ass
    from src.pipeline.ass_writer import write_ass_karaoke as w2_write
    from src.automate import write_ass_karaoke as w3_write

    out_dir = Path(out_dir) if out_dir else GOLDEN_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for name, kwargs in _w1_cases().items():
        p = out_dir / f"ass_w1_{name}.ass"
        write_ass(kwargs.pop("dialogues"), p, **kwargs)
        written[p.name] = p

    for name, kwargs in _w2_cases().items():
        p = out_dir / f"ass_w2_{name}.ass"
        w2_write(
            kwargs.pop("entries"), p,
            kwargs.pop("config", {}), kwargs.pop("effect_cfg", {}),
            1080, 1920, None,
            **kwargs,
        )
        written[p.name] = p

    for name, kwargs in _w3_cases().items():
        p = out_dir / f"ass_w3_{name}.ass"
        w3_write(
            kwargs.pop("word_entries"), p,
            kwargs.pop("config", {}), kwargs.pop("effect_cfg", {}),
            1080, 1920,
        )
        written[p.name] = p

    return written


def main(argv: list[str]) -> int:
    force = "--force" in argv
    out_dir = GOLDEN_DIR
    if GOLDEN_DIR.exists() and any(GOLDEN_DIR.glob("*.ass")) and not force:
        print(f"REFUSING: {GOLDEN_DIR} already contains fixtures.")
        print("Anti-reward-hacking rule: golden fixtures are captured ONCE from")
        print("pre-swap code and locked. Use --force ONLY pre-swap (e.g. to add")
        print("a newly designed case before implementation begins).")
        return 2
    written = capture_all(out_dir)
    print(f"Wrote {len(written)} golden fixtures to {out_dir}")
    for name in sorted(written):
        size = written[name].stat().st_size
        print(f"  {name}  ({size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))