"""Command line entry point for the standalone ``tw_v3`` aligner.

Usage
-----
::

    python -m tw_v3.cli --audio song.mp3 --lyrics "de nota en nota.txt" --out runs/out

    # reuse cached separator stems read-only (never re-runs BS-Roformer)
    python -m tw_v3.cli --audio song.mp3 --lyrics lyrics.txt --out runs/out --stems-dir stems/

The command prints a compact console summary and exits with status ``0`` only when
the built-in QA gates pass (strict monotonicity, UTF-8 surface identity, zero
legacy V2/V5/V6 imports, confidence bounds and the decoupled confidence cap).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .pipeline import PipelineConfig, run_pipeline
from .schema import ENGINE, ENGINE_VERSION, SCHEMA_VERSION

CHECK_KEYS = (
    "strict_monotonic",
    "utf8_surface_identity",
    "zero_v5_imports",
    "decoupled_confidence_cap",
    "confidence_bounds",
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tw_v3",
        description="Clean-room audio alignment engine (Whisper ASR + MMS_FA star-CTC).",
    )
    p.add_argument("--audio", required=True, help="Original mix audio file (mp3/wav/flac/...).")
    p.add_argument("--lyrics", required=True, help="UTF-8 plain-text lyric sheet, one line per row.")
    p.add_argument("--out", required=True, help="Output directory for manifest + exports.")
    p.add_argument("--stems-dir", default=None, help="Directory with cached stems (reused read-only).")
    p.add_argument("--project", default="", help="Project label written into the manifest (default: audio stem).")

    g = p.add_argument_group("ASR")
    g.add_argument("--asr-model", default="large-v3", help="faster-whisper model (default: large-v3).")
    g.add_argument("--asr-device", default="cpu", choices=["cpu", "cuda", "auto"])
    g.add_argument("--asr-compute-type", default="int8", help="faster-whisper compute type (default: int8).")
    g.add_argument("--cpu-threads", type=int, default=0, help="Whisper CPU threads (0 = library default).")

    g = p.add_argument_group("Alignment")
    g.add_argument("--target-lufs", type=float, default=-16.0)
    g.add_argument("--context-sec", type=float, default=1.5, help="MMS_FA convolutional context padding.")
    g.add_argument("--repeat-context-sec", type=float, default=0.35, help="Context for lines with repeated words.")
    g.add_argument("--pad-sec", type=float, default=0.15, help="Phrase window padding around ASR bounds.")
    g.add_argument("--snap-max-sec", type=float, default=0.030, help="Max onset micro-snap shift.")
    g.add_argument("--escape-min-margin", type=float, default=-2.6, help="Length-matched null margin (per lexical symbol) below which a line is decoupled.")
    g.add_argument("--escape-min-posterior", type=float, default=0.25, help="Lexical-frame path posterior below which a line is decoupled.")
    g.add_argument("--escape-min-lex-margin", type=float, default=-3.05, help="Lexical-frame log-prob margin below which a line is decoupled.")
    g.add_argument("--escape-max-violation", type=float, default=0.85, help="Mean articulatory duration violation above which a line is decoupled.")
    g.add_argument("--preferred-stream", default="original_mix_vocal_band")
    g.add_argument("--tau-song", type=float, default=None, help="Override median sec/syllable (default: self-calibrated).")

    p.add_argument("--no-export", action="store_true", help="Do not write manifest/ASS/LRC/text exports.")
    p.add_argument("--audit-only", action="store_true", help="Only run the zero-legacy-import audit and exit.")
    p.add_argument("--quiet", action="store_true", help="Suppress progress logging.")
    return p


def _print_report(manifest, verbose: bool) -> None:
    lines = manifest.lines
    cs = manifest.confidence_summary or {}
    print("")
    print(f"tw_v3 {manifest.engine_version} | {manifest.project} | {manifest.duration_sec:.2f}s")
    print(f"lines: {len(lines)} (anchored {manifest.anchored_lines}, decoupled {manifest.decoupled_lines})")
    print(f"words: {manifest.total_words} (anchored {manifest.anchored_words}, decoupled {manifest.decoupled_words})")
    print(f"asr_words: {manifest.asr_words}")
    print(
        "confidence (heuristic, uncalibrated): "
        f"min={cs.get('min')} median={cs.get('median')} mean={cs.get('mean')} max={cs.get('max')} "
        f">=0.70: {cs.get('ge_070')}/{cs.get('n')} ({cs.get('ge_070_pct')}%)"
    )
    if verbose:
        print("")
        print("line  range            status     conf   text")
        for ln in lines:
            print(
                f"L{ln.index:02d}   {ln.start_sec:6.2f}-{ln.end_sec:6.2f}  {ln.status:10s} {ln.confidence:5.2f}  {ln.text}"
            )
    print("")
    print("checks:")
    for key in CHECK_KEYS:
        item = (manifest.checks or {}).get(key, {})
        flag = "PASS" if item.get("ok") else "FAIL"
        print(f"  [{flag}] {key}")
    if manifest.corrections:
        c = manifest.corrections
        print("")
        print(
            "corrections: "
            f"snapped={c.get('snapped_words')} rebalanced={c.get('rebalance_adjustments')} "
            f"repeat_eq={c.get('repeat_equalizations')} montonic_repairs={c.get('monotonic_repairs')} "
            f"length_repairs={c.get('length_repairs')} placeholders={c.get('decoupled_placeholders')}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Force UTF-8 standard streams so Spanish text survives on any console.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass
    os.environ.setdefault("PYTHONUTF8", "1")

    if args.audit_only:
        from .pipeline import audit_zero_v5_imports

        res = audit_zero_v5_imports()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["ok"] else 2

    log = None if args.quiet else (lambda s: print(s, flush=True))
    cfg = PipelineConfig(
        audio_path=args.audio,
        lyrics_path=args.lyrics,
        out_dir=args.out,
        stems_dir=args.stems_dir,
        project=args.project,
        asr_model=args.asr_model,
        asr_device=args.asr_device,
        asr_compute_type=args.asr_compute_type,
        asr_cpu_threads=args.cpu_threads,
        target_lufs=args.target_lufs,
        context_sec=args.context_sec,
        repeat_context_sec=args.repeat_context_sec,
        pad_sec=args.pad_sec,
        snap_max_sec=args.snap_max_sec,
        escape_min_margin=args.escape_min_margin,
        escape_min_posterior=args.escape_min_posterior,
        escape_min_lex_margin=args.escape_min_lex_margin,
        escape_max_violation=args.escape_max_violation,
        preferred_stream=args.preferred_stream,
        tau_song=args.tau_song,
        export=not args.no_export,
        log=log,
    )
    manifest = run_pipeline(cfg)
    _print_report(manifest, verbose=not args.quiet and sys.stdout.isatty())
    failed = [
        k
        for k in CHECK_KEYS
        if not (manifest.checks or {}).get(k, {}).get("ok", False)
    ]
    if failed:
        print(f"\nFAILED QA gates: {', '.join(failed)}", file=sys.stderr)
        return 2
    if not args.no_export:
        print(f"\nexports in: {Path(args.out).resolve()}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
