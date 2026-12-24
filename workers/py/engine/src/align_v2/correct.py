#!/usr/bin/env python3
"""TikTok Wizard — R19 QA-driven correction pass (flag + audit layer).

Consumes the QA verdict (qa.compute_qa) + the structural map
(structure.detect_repeated_structure) and turns them into an auditable
correction record. This is the layer that makes the engine SELF-AWARE of its
own misalignment instead of relying on hand-written per-error heuristics.

Design contract (per the R19 architecture review — SHIP-WITH-CHANGES):
  * QA is the sole detection authority. This pass reads qa_result; it does not
    re-derive energy/ASR signals on the side.
  * The safe verbs are FLAG and PROPOSE, never blind reassignment. A wrong
    island reassignment that misfires on a correctly-placed line is a
    catastrophic desync, so structural mismatches are recorded as proposals
    for audit; auto-application is a future, gated increment.
  * `ungrounded` ad-libs (a parenthetical the ASR could not hear over vocal
    energy — a buried/absent backing ad-lib) are NOT fabricated into a vocal.
    Their causal-slot placement is already applied upstream (P2 Pass C); this
    pass records the honest `ungrounded` flag so the manifest carries the
    truth. Flags are internal/manifest-level — never rendered marks (the
    maintainer rejected on-screen marks: "fix the timestamps, not mark them").
  * HONEST VOID (F3, 2026-12-22/23 audit): a flag is not enough — the caption
    itself must not lie on screen. A flagged line (ungrounded OR structural
    mismatch) whose window sits below sung-level LEAD energy gets
    `render=False` on the line and its words: kept in the manifest and in
    lyrics_synced (vocabulary invariant), never rendered as a caption where
    no vocal is grounded. The lead-ratio evidence is computed by the caller
    (the pipeline owns the stems); without it, nothing is suppressed and the
    caller fail-louds. Timing is STILL never moved — suppression is a render
    decision, not a placement one.

Pure and side-effect-light: mutates only the passed word/line dicts (adding
`ungrounded` / `structural_mismatch` / `proposed_correction` / `render`) and
returns an audit log. The caller re-runs QA afterwards so the manifest
reflects final state.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

# F3 floor (measured, PaoPao void probe 2026-12-22): void-caption slots sat
# at 0.61x / 0.97x / 1.05x / 1.09x the song-wide lead-stem median frame RMS;
# the ear-confirmed real ad-lib at 85.2s measured 2.03x and sung lines >=
# 1.43x. The floor sits in that measured gap and applies ONLY to lines QA
# already flagged — an unflagged line is never suppressed by this constant.
RENDER_MIN_LEAD_RATIO = 1.3

# F-E two-channel exemption (measured, PaoPao 2026-12-23): ad-libs live in
# the BACKING layer (stem separation strips them from lead; lead-only ASR
# cannot ground them). A lead-floor suppression must not eat a real backing
# ad-lib. Exemption requires ALL of: ungrounded (never structural-mismatch)
# + parenthetical ad-lib class + backing ratio >= BACK_EXEMPT_RATIO + orphan
# position (onset > BACK_EXEMPT_MIN_GAP_SEC past the previous line's end —
# contiguous seats are Pass-C causal slots holding reverb off the previous
# line). Measured: real orphan backing ad-libs 2.6-3.2x (li 55@222 2.73x,
# li 57@229 2.64x, li 59@268 2.90x, li 67@297 3.14x, li 89@389 3.06x);
# the echo-tail FAKE seat measured 2.87x backing BUT sat 0.05s after the
# previous line end (causal-contiguous); the void FAKE seat measured 1.80x.
# Gap threshold sits in the measured gap (0.05 vs 1.2+). Single-song
# measurements — the >= 2-song rule (docs/designs/r20) applies before any
# generality claim.
BACK_EXEMPT_RATIO = 2.5
BACK_EXEMPT_MIN_GAP_SEC = 1.0


def _line_is_parenthetical(
    line: dict[str, Any] | None, line_words: list[dict[str, Any]]
) -> bool:
    if line:
        txt = str(line.get("text", "")).strip()
        if txt.startswith("(") and txt.endswith(")"):
            return True
    return any(bool(w.get("is_parenthetical")) for w in line_words)


def _median_island(islands: list[tuple[float, float]]) -> tuple[float, float]:
    """Median island by start time — the structural norm for a repeated line."""
    ordered = sorted(islands, key=lambda ab: (ab[0], ab[1]))
    return ordered[len(ordered) // 2]


def apply_qa_corrections(
    words: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    qa_result: dict[str, Any] | None,
    structure_map: Any | None = None,
    line_lead_ratio: dict[int, float] | None = None,
    line_back_ratio: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Turn the QA verdict + structural map into an auditable correction record.

    ``words``/``lines`` are mutated in place (adding honest flags only — never
    moving timings). ``qa_result`` is qa.compute_qa's return; ``structure_map``
    is structure.detect_repeated_structure's output; ``line_lead_ratio`` maps
    0-based line index -> window RMS / song-wide lead median (the F3 evidence;
    None disables suppression, the caller fail-louds). Returns
    ``{"corrections": [...], "ungrounded_lines": [...], "structural_mismatches": [...],
    "suppressed_lines": [...], "suppression_evaluated": bool}``.
    """
    corrections: list[dict[str, Any]] = []
    ungrounded_lines: list[int] = []
    structural_mismatches: list[int] = []
    suppressed_lines: list[int] = []

    if not qa_result:
        return {
            "corrections": corrections,
            "ungrounded_lines": ungrounded_lines,
            "structural_mismatches": structural_mismatches,
            "suppressed_lines": suppressed_lines,
            "suppression_evaluated": False,
        }

    line_qa: list[dict[str, Any]] = qa_result.get("line_qa", []) or []
    qa_block: dict[str, Any] = qa_result.get("qa", {}) or {}
    asr_ran = bool(qa_block.get("asr_available")) and not qa_block.get("asr_skip_reason")

    words_by_line: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for w in words:
        words_by_line[int(w.get("line_index", 0))].append(w)

    # ---- 1. ungrounded ad-libs: ASR heard no words over an ad-lib slot -------
    # QA's Check A emits `asr_no_vocal_heard` exactly for this: zero ASR words
    # in the window, but vocal energy present, and the line is parenthetical.
    # That is a buried/absent backing ad-lib — flag it honest, do not fabricate.
    if asr_ran:
        for i, lq in enumerate(line_qa):
            if i >= len(lines):
                break
            if not lq.get("suspect"):
                continue
            if "asr_no_vocal_heard" not in (lq.get("reasons") or []):
                continue
            lw = words_by_line.get(i, [])
            if not _line_is_parenthetical(lines[i], lw):
                continue
            for w in lw:
                w["ungrounded"] = True
            lines[i]["ungrounded"] = True
            ungrounded_lines.append(i)
            corrections.append(
                {
                    "line_index": i,
                    "type": "ungrounded_adlib",
                    "action": "flag_only",
                    "detail": "no ASR words over an ad-lib slot with vocal energy; "
                    "causal placement retained, no vocal fabricated",
                }
            )

    # ---- 2. structural mismatches: a grounded REPEATED line whose island -----
    # deviates from its structural peers (the echo-misassignment class). FLAG +
    # PROPOSE only — auto-reassignment is a future gated increment.
    if structure_map is not None:
        for i, lq in enumerate(line_qa):
            if i >= len(lines):
                break
            st = structure_map.struct(i)
            if st is None or not st.is_repeat or st.occurrence_index == 0:
                continue
            if not lq.get("suspect") or lines[i].get("ungrounded"):
                continue
            my_island = lq.get("island")
            if my_island is None:
                continue
            peer_islands = [
                line_qa[p]["island"]
                for p in structure_map.peers(i)
                if 0 <= p < len(line_qa) and line_qa[p].get("island")
            ]
            if not peer_islands:
                continue
            median = _median_island(peer_islands)
            # Same island (within tolerance) -> consistent with peers, leave it.
            if abs(median[0] - my_island[0]) < 1e-6 and abs(median[1] - my_island[1]) < 1e-6:
                continue
            lines[i]["structural_mismatch"] = True
            lines[i]["proposed_correction"] = {
                "target_island": [median[0], median[1]],
                "peer_islands": [[a, b] for a, b in sorted(peer_islands)],
                "current_island": [my_island[0], my_island[1]],
                "gate": "flag_and_propose_only",
            }
            structural_mismatches.append(i)
            corrections.append(
                {
                    "line_index": i,
                    "type": "structural_mismatch",
                    "action": "flag_and_propose",
                    "target_island": [median[0], median[1]],
                    "detail": "repeated line's island deviates from structural peers; "
                    "proposal recorded, not auto-applied",
                }
            )

    # ---- 3. honest void: suppress RENDERING of flagged lines that sit -----
    # below sung-level lead energy. A manifest flag nobody sees is not an
    # honest caption: v7 rendered "(Gracias, gracias)" at 2:56.51 (lead 0.61x,
    # reverb off "dicen") and "A mi pai..." at 3:12.66 (lead 1.05x, mismatch
    # proposal recorded, not applied) into a void where the maintainer hears
    # no sung words until 3:42. The line stays in the manifest + lyrics_synced
    # (vocabulary invariant); it simply never reaches the screen. Lines ABOVE
    # the floor keep rendering — the ear-confirmed ad-lib at 85.2s is
    # ungrounded-flagged too, but its lead measures 2.03x (real backing vocal
    # the lead-only ASR cannot hear). No ratio evidence -> no suppression
    # (fail-loud is the caller's job; see pipeline wiring).
    flagged = sorted(set(ungrounded_lines) | set(structural_mismatches))
    suppression_evaluated = bool(line_lead_ratio)
    if flagged and line_lead_ratio:
        for i in flagged:
            ratio = line_lead_ratio.get(i)
            if ratio is None or ratio >= RENDER_MIN_LEAD_RATIO:
                continue
            # F-E two-channel exemption: a real backing-layer ad-lib at an
            # orphan position renders despite a weak lead. Contiguous seats
            # (Pass-C causal slots = echo tails), structural mismatches, and
            # weak-backing void seats stay suppressed. See constants above
            # for the measured gap the thresholds sit in.
            if (
                i in set(ungrounded_lines)
                and i not in set(structural_mismatches)
                and i > 0
                and line_back_ratio
                and _line_is_parenthetical(lines[i], words_by_line.get(i, []))
            ):
                br = line_back_ratio.get(i)
                gap = float(lines[i].get("start_sec", 0.0)) - float(
                    lines[i - 1].get("end_sec", 0.0)
                )
                if (
                    br is not None
                    and br >= BACK_EXEMPT_RATIO
                    and gap > BACK_EXEMPT_MIN_GAP_SEC
                ):
                    corrections.append(
                        {
                            "line_index": i,
                            "type": "suppress_exempt_backing",
                            "action": "render_kept",
                            "lead_ratio": round(float(ratio), 3),
                            "back_ratio": round(float(br), 3),
                            "prev_gap_sec": round(gap, 3),
                            "detail": "lead-floor suppression EXEMPTED: strong "
                            "orphan backing evidence (real backing-layer ad-lib, "
                            "F-E two-channel model); not a contiguous echo tail",
                        }
                    )
                    continue
            lw = words_by_line.get(i, [])
            lines[i]["render"] = False
            for w in lw:
                w["render"] = False
            suppressed_lines.append(i)
            corrections.append(
                {
                    "line_index": i,
                    "type": "suppress_ungrounded_render",
                    "action": "suppress_render",
                    "lead_ratio": round(float(ratio), 3),
                    "floor": RENDER_MIN_LEAD_RATIO,
                    "detail": "QA-flagged line sits below sung-level lead energy; "
                    "honest void — kept in manifest/lyrics, never rendered "
                    "(no caption where no vocal is grounded); timing unmoved",
                }
            )

    return {
        "corrections": corrections,
        "ungrounded_lines": ungrounded_lines,
        "structural_mismatches": structural_mismatches,
        "suppressed_lines": suppressed_lines,
        "suppression_evaluated": suppression_evaluated,
    }
