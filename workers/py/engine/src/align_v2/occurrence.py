#!/usr/bin/env python3
"""TikTok Wizard — R20 Phase 3: anchor-first occurrence alignment.

The class fix for repeated material (docs/designs/r20-occurrence-safe-
alignment.md, F-A/F-B): the greedy causal/energy heuristics (P2/P4) and the
naive global DP (baseline experiment 2026-12-23: 10/17 ear-map onsets) both
fail the same way — they have no concept of WHICH LINE owns a repeated
region, so chorus-internal slots scramble and monotonicity cascades amplify
one early misassignment.

Algorithm (every threshold measured on PaoPao 2026-12-22/23; provisional
until the >= 2-song rule; all actions fail-loud logged):

  Pass 1a KEEP: an anchor line (non-parenthetical) whose base position
    already carries sung-level lead evidence (>= RENDER_MIN_LEAD_RATIO)
    stays put and marks its span occupied.
  Pass 1b SEARCH: the remaining anchors, in lyric order, search the window
    (prev anchor end, prev anchor end + OCC_LOOKAHEAD_SEC] for the argmax
    of the base-duration lead mean (EXCLUDING occupied spans — anchors
    cannot steal each other's regions), then snap BACK to the rise foot
    (walk while the 1.0s window clears the sung-level floor; capped 3.0s
    lookback, never crossing the window floor or an occupied span).
    Measured 2026-12-23: a single-window first-rise fires on the SUSTAINED
    echo layer (192.25: 1.35-1.61x across consecutive windows) and on
    strong ad-lib regions (370.5: 3.38x); the window-mean argmax locates
    the true plateau (225.75: 1.6x vs 1.0x at the echo seat) but lands on
    plateau centers/tails (li 58: 234.68 vs the 233.25 rise). argmax
    locates, the snap finds the onset. No candidate >= floor -> HONEST
    VOID (acceptance criterion #3 extended to anchors: an ungroundable
    line never renders as a confident caption). The moved line is re-timed
    to its vocal extent: 0.25s-window forward walk (foot-skip across the
    sub-floor ramp), capped [0.5x, 2x] base duration, by the next anchor's
    base seat, and by occupied starts; words remap linearly.
  Pass 2 FILL: parenthetical ad-libs (<= P4_MAX_WORDS) fill the causal gap
    between the previous placed line and the next anchor:
      flush  mode (onset within OCC_ORPHAN_GAP_SEC of the previous end):
        REQUIRES the previous line to be an ANCHOR (a block-flush seat
        rides against a SUNG line — 85.20 after "A mi pai...distancia",
        229.48 after "A mi pai"; a seat after another ad-lib is that
        ad-lib's echo tail — li 89 @374.5 class). Legal when the candidate
        carries lead >= OCC_FLUSH_LEAD_FLOOR (real flush ad-libs 1.01x/
        2.03x measured; contiguous echo tails 0.61-0.77x); scored by
        backing evidence. Lead-only legality: a backing floor here wrongly
        voided the tiny real "(Hello?)" ad-lib.
      orphan mode (onset > OCC_ORPHAN_GAP_SEC past the previous end):
        legal when backing evidence >= OCC_ORPHAN_BACK_FLOOR (F-E: ad-libs
        live in the backing layer; fake void seat 1.80x, real orphans
        2.64-3.17x); scored and extent-timed on the backing channel.
        Block-adjacency prior (decoy class): when the NEXT anchor is a
        repeated line (structure map supplied), legal orphans ending within
        OCC_BLOCK_ADJ_SEC of it win over stronger non-adjacent decoys
        (measured: the near-tied 192-198 echo layer outscores the true
        222.04 seat on pure RMS); INERT for unique next anchors.
    Flush wins when legal (block-internal adjacency). Spans may REACH the
    next anchor (contiguous chorus blocks are flush geometry, true gaps
    0.02s) but never cross it. No legal candidate in either mode ->
    HONEST VOID: base timing kept, render=False, ungrounded=True.
  Final: monotonicity repair (clamp + fail-loud log; should be unreachable
    by construction) and per-line provenance records (mode/old/new/ratios).

Golden validation (2026-12-23, NO retime table, offline on the no-table
manifest): 15/17 ear-map onsets within +/-1.5s (baseline: 8/17 no-table,
10/17 naive global DP). Remaining misses: li 55 (near-tied decoy — the
192-198 echo layer's backing ~2.9x outscores the true 222.04 seat's 2.73x;
separating near-ties needs repetition-offset/block priors = research) and
li 94 (weak-evidence anchor: no >= 1.3x candidate anywhere in its window;
the ear seat 429-433 measures lead 0.65x — honest void is the correct
degradation and the retime table remains the carrier for it).

Wiring status: NOT yet in the pipeline — the R20 design doc's acceptance
(full golden reproduction WITHOUT the table + >= 2 songs) is not met;
PaoPao's product path stays retime-table-driven.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .correct import RENDER_MIN_LEAD_RATIO  # sung-level floor (measured, 1.3x)
from .echo_model import classify_run
from .placement import P4_MAX_WORDS

# --- provisional constants (measured on PaoPao 2026-12-22/23; >= 2-song rule
# applies before any generality claim; all fail-loud logged per action) ---
OCC_LOOKAHEAD_SEC = 90.0    # PaoPao max true anchor gap 45.6s + 2x margin
OCC_GRID_SEC = 0.25         # onset scan grid
OCC_FLUSH_LEAD_FLOOR = 0.8  # fake echo tail 0.61x vs real flush ad-lib 1.01x
OCC_ORPHAN_GAP_SEC = 1.0    # contiguous 0.05s vs orphan >= 1.2s (measured)
OCC_ORPHAN_BACK_FLOOR = 2.5  # F-E: fake void seat 1.80x vs real orphans 2.64x+
OCC_MIN_EXTENT_FLOOR_SEC = 0.5
# Block-adjacency prior bound (R20 decoy class, 2026-12-23): block-initial
# ad-libs sit flush against their block's sung anchor - measured true gaps
# 0.01-0.65s (PaoPao chorus blocks: li 21->22 0.01s, li 55->56 0.06s ear-
# verified, li 57->58 0.02s, li 59->60 0.65s, li 61->62 0.05s) + headroom
# for Pass-C base_dur underestimation (li 55: 1.2s seat vs 3.66s true span).
# The near-tied echo-layer decoy (li 55) sat 28.3s from its anchor - ~7x
# margin. Prior is INERT when the next anchor is unique text (li 89 "A mi
# pai" prayer: standalone orphan, true seat ~10s from its anchor - pure
# evidence must win there). Provisional single-song measurement; the >=
# 2-song rule (R20 design doc) applies before any generality claim.
OCC_BLOCK_ADJ_SEC = 4.0


def compute_calibrated_stem_reference(sig: np.ndarray, sr: int) -> float | None:
    """Duty-cycle calibrated 0.5s-hop frame RMS reference for stem ratios.

    Raw median (p50) collapses toward noise on sparse EDM tracks (p50/p90 ~ 0.09)
    and climbs near peak vocal loudness on dense/mid-side tracks (p50/p90 ~ 0.75),
    breaking relative floors like 1.3x. Clamping p50 into [0.25, 0.45] * p90
    keeps mid-duty-cycle tracks (e.g. PaoPao p50/p90 ~ 0.29) exact while
    stabilizing sparse and dense songs.
    """
    if sig is None or sr <= 0:
        return None
    arr = np.asarray(sig, dtype=np.float32).reshape(-1)
    hop = max(1, int(sr) // 2)
    nfr = (len(arr) // hop) * hop
    if not nfr:
        return None
    frames = np.sqrt((arr[:nfr].reshape(-1, hop).astype(np.float64) ** 2).mean(axis=1))
    p50 = float(np.median(frames))
    p90 = float(np.percentile(frames, 90))
    if p90 > 0.0:
        return float(np.clip(p50, 0.25 * p90, 0.45 * p90))
    return p50


def _is_parenthetical(text: str) -> bool:
    t = str(text or "").strip()
    return (t.startswith("(") and t.endswith(")")) or (
        t.startswith("[") and t.endswith("]")
    )


def _span_rms_ratio(sig: np.ndarray, sr: int, med: float, t0: float, t1: float) -> float:
    """RMS of [t0,t1) / song-wide median (0.0 when empty)."""
    if med <= 0.0 or t1 <= t0:
        return 0.0
    i0 = max(0, int(t0 * sr))
    i1 = min(len(sig), int(t1 * sr))
    if i1 <= i0:
        return 0.0
    seg = sig[i0:i1]
    return float(np.sqrt((seg.astype(np.float64) ** 2).mean())) / float(med)


def _remap_words(g: list[dict[str, Any]], old_s: float, old_e: float,
                 new_s: float, new_e: float) -> None:
    """Linear proportional remap of a line's words into [new_s, new_e]."""
    old_span = old_e - old_s
    new_span = new_e - new_s
    scale = (new_span / old_span) if old_span > 1e-9 else 1.0
    for w in g:
        ws, we = float(w["start_sec"]), float(w["end_sec"])
        nws = new_s + (ws - old_s) * scale
        nwe = new_s + (we - old_s) * scale
        w["start_sec"] = round(nws, 4)
        w["end_sec"] = round(nwe, 4)
        w["duration_cs"] = max(3, int(round((nwe - nws) * 100)))


def align_occurrences(
    words: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    lead_sig: np.ndarray,
    lead_sr: int,
    lead_median_rms: float,
    back_sig: np.ndarray,
    back_sr: int,
    back_median_rms: float,
    log=None,
    structure_map: Any = None,
) -> dict[str, Any]:
    """Anchor-first occurrence alignment. Mutates ``words``/``lines`` in
    place; returns {"kept", "moved", "filled", "voided", "detail",
    "repair_clamps"}. ``lines`` entries need text/start_sec/end_sec; word
    dicts need line_index/start_sec/end_sec."""
    result: dict[str, Any] = {
        "kept": [], "moved": [], "filled": [], "voided": [],
        "detail": {}, "repair_clamps": [],
    }
    if not words or not lines:
        return result

    n = len(lines)
    by_line: dict[int, list[dict[str, Any]]] = {}
    for w in words:
        by_line.setdefault(int(w.get("line_index", 0)), []).append(w)

    def line_words(i: int) -> list[dict[str, Any]]:
        return sorted(by_line.get(i, []), key=lambda x: float(x["start_sec"]))

    def span_of(i: int) -> tuple[float, float] | None:
        g = line_words(i)
        if not g:
            return None
        return float(g[0]["start_sec"]), float(g[-1]["end_sec"])

    texts = [str(l.get("text", "")) for l in lines]
    nwords = [len(str(t).split()) for t in texts]
    is_adlib = []
    for i, (t, nw) in enumerate(zip(texts, nwords, strict=True)):
        stripped = str(t).strip()
        g = by_line.get(i, [])
        all_words_paren = bool(g) and all(bool(wd.get("is_parenthetical")) for wd in g)
        paren_like = _is_parenthetical(stripped) or (
            all_words_paren and stripped.startswith(("(", "["))
        )
        is_adlib.append(paren_like and nw <= P4_MAX_WORDS)
    is_anchor = [not a for a in is_adlib]

    song_len = len(lead_sig) / lead_sr
    grid = OCC_GRID_SEC

    def lead_r(t0: float, t1: float) -> float:
        return _span_rms_ratio(lead_sig, lead_sr, lead_median_rms, t0, t1)

    def back_r(t0: float, t1: float) -> float:
        return _span_rms_ratio(back_sig, back_sr, back_median_rms, t0, t1)

    # ---- Pass 1a: KEEP grounded anchors; mark occupied ------------------
    occupied: list[tuple[float, float]] = []
    placed_end: dict[int, float] = {}  # anchor index -> placed end
    spans: dict[int, tuple[float, float]] = {}
    for i in range(n):
        if not is_anchor[i]:
            continue
        sp = span_of(i)
        if sp is None:
            continue
        spans[i] = sp
        r = lead_r(sp[0], sp[1])
        if r >= RENDER_MIN_LEAD_RATIO:
            result["kept"].append(i)
            occupied.append(sp)
            placed_end[i] = sp[1]
            result["detail"][i] = {
                "mode": "keep", "old": [round(sp[0], 4), round(sp[1], 4)],
                "lead_ratio": round(r, 3),
            }

    def overlaps_occupied(t0: float, t1: float) -> bool:
        return any(t0 < oe - 1e-9 and t1 > os_ + 1e-9 for os_, oe in occupied)

    # ---- Pass 1b: SEARCH ungrounded anchors, in lyric order -------------
    anchor_order = [i for i in range(n) if is_anchor[i] and i not in result["kept"]]
    for i in anchor_order:
        sp = spans.get(i)
        if sp is None:
            continue
        base_dur = sp[1] - sp[0]
        prev_anchor_end = 0.0
        for j in range(i - 1, -1, -1):
            if j in placed_end:
                prev_anchor_end = placed_end[j]
                break
        lo = prev_anchor_end
        # Never search past the next KEPT anchor's start — jumping over an
        # already-grounded later anchor guarantees a monotonicity cascade.
        next_kept_start: float | None = None
        for j in range(i + 1, n):
            if j in result["kept"] and j in spans:
                next_kept_start = spans[j][0]
                break
        hi = min(lo + OCC_LOOKAHEAD_SEC, song_len)
        if next_kept_start is not None:
            hi = min(hi, next_kept_start)
        # v3 onset: argmax of the base-duration lead mean (plateau locator),
        # then RISE-EDGE SNAP - walk back to the foot of the rise (stop at the
        # first grid point whose 1.0s window drops below the sung-level floor,
        # lookback capped 3.0s). Measured 2026-12-23: a single-window
        # first-rise fires on the SUSTAINED echo layer (PaoPao 192.25:
        # 1.35-1.61x across consecutive windows - not a transient) and on
        # strong ad-lib regions (370.5: 3.38x); the window-mean argmax picks
        # the true plateau (225.75: 1.6x mean vs 1.0x at the echo seat) but
        # lands on plateau centers/tails (li 58: 234.68 vs the 233.25 rise).
        # argmax locates, the snap finds the onset.
        best_t, best_score = None, -1.0
        t = np.ceil(lo / grid) * grid
        while t + base_dur <= hi + 1e-9:
            if not overlaps_occupied(t, t + base_dur):
                s = lead_r(t, t + base_dur)
                if s > best_score and s >= RENDER_MIN_LEAD_RATIO:
                    echo_cls = classify_run(
                        lead_sig, lead_sr, lead_median_rms,
                        back_sig, back_sr, back_median_rms,
                        float(t), float(t + base_dur),
                    )["class"]
                    if echo_cls != "echo_tail":
                        best_t, best_score = float(t), s
            t += grid
        if best_t is not None:
            # the snap may never cross the causal window floor (prev anchor
            # end) or step into an occupied span - the foot belongs to THIS
            # line's vocal, not the previous line's (unit test: li 1 snapping
            # back into li 0's kept span).
            snap_limit = max(lo, best_t - 3.0)
            while (
                best_t - grid >= snap_limit
                and not overlaps_occupied(best_t - grid, best_t - grid + 1.0)
                and lead_r(best_t - grid, best_t - grid + 1.0) >= RENDER_MIN_LEAD_RATIO
            ):
                best_t -= grid
            best_score = lead_r(best_t, best_t + base_dur)
        if best_t is None or best_score < RENDER_MIN_LEAD_RATIO:
            # no sung-level rise in the window -> HONEST VOID (acceptance
            # criterion #3 extended to anchors 2026-12-23): a line the engine
            # cannot ground anywhere in its causal window never renders as a
            # confident caption; manifest + lyrics keep every word.
            g = line_words(i)
            lines[i]["render"] = False
            lines[i]["ungrounded"] = True
            for wd in g:
                wd["render"] = False
                wd["ungrounded"] = True
            result["voided"].append(i)
            result["detail"][i] = {
                "mode": "void_unresolved",
                "old": [round(sp[0], 4), round(sp[1], 4)],
            }
            if log:
                log(f"[v5] WARNING: occurrence UNRESOLVED for line {i + 1} "
                    f"(window {lo:.2f}-{hi:.2f}, best lead mean "
                    f"{best_score:.2f}x < {RENDER_MIN_LEAD_RATIO}x); "
                    f"HONEST VOID (render=False, lyrics kept).")
            continue
        # vocal extent retime from the snapped onset: 0.25s windows (v2's
        # 0.5s windows overran block boundaries by ~0.17s and cascade-voided
        # the next line's flush seat), with a foot-skip that crosses the
        # sub-floor ramp between the snapped onset and the vocal body.
        ext_floor = RENDER_MIN_LEAD_RATIO
        probe = best_t
        skip_until = best_t + 2.0
        while probe < skip_until and probe < song_len:
            if lead_r(probe, probe + grid) >= ext_floor:
                break
            probe += grid
        extent_end = probe
        while probe + grid <= best_t + 2.0 * base_dur and probe < song_len:
            if lead_r(probe, probe + grid) >= ext_floor:
                extent_end = probe + grid
                probe += grid
            else:
                break
        extent = max(extent_end - best_t, OCC_MIN_EXTENT_FLOOR_SEC)
        extent = max(0.5 * base_dur, min(extent, 2.0 * base_dur))
        new_end = min(best_t + extent, hi)
        # v2: cap the extent by the NEXT anchor's base seat - block members
        # never overlap, and the base seat is the only prior knowledge of the
        # block's shape (PaoPao li 56's extent overran into li 57's true seat
        # and cascade-voided it).
        for j in range(i + 1, n):
            if is_anchor[j]:
                spj = span_of(j)
                if spj is not None and spj[0] > best_t + OCC_MIN_EXTENT_FLOOR_SEC:
                    new_end = min(new_end, spj[0] - 0.05)
                    break
        for occ in occupied:
            if occ[0] >= best_t - 1e-9 and occ[0] < new_end:
                new_end = min(new_end, occ[0] - 0.05)
        new_end = max(new_end, best_t + OCC_MIN_EXTENT_FLOOR_SEC)
        g = line_words(i)
        old_s, old_e = sp
        _remap_words(g, old_s, old_e, best_t, new_end)
        spans[i] = (best_t, new_end)
        occupied.append((best_t, new_end))
        placed_end[i] = new_end
        # a grounded relocation lifts a prior honest-void suppression (the
        # reason for suppression - sub-floor seat - no longer applies; the
        # QA/corrections re-run re-verifies after wiring)
        if lines[i].get("render", True) is False:
            lines[i]["render"] = True
            for wd in g:
                wd["render"] = True
        result["moved"].append(i)
        result["detail"][i] = {
            "mode": "anchor_moved", "old": [round(old_s, 4), round(old_e, 4)],
            "new": [round(best_t, 4), round(new_end, 4)],
            "lead_ratio": round(best_score, 3), "extent_sec": round(extent, 3),
        }
        if log:
            log(f"[v5] occurrence: anchor line {i + 1} "
                f"[{old_s:.2f},{old_e:.2f}] -> [{best_t:.2f},{new_end:.2f}] "
                f"(lead {best_score:.2f}x, extent {extent:.2f}s)")

    # ---- Pass 2: FILL ad-libs into causal gaps, in lyric order ----------
    # timeline: previous placed end per lyric position (anchors placed,
    # adlibs filled in order)
    def prev_end_for(i: int) -> float:
        # nearest preceding line with a final span (anchor placed or adlib
        # already filled/voided with base kept)
        for j in range(i - 1, -1, -1):
            if j in placed_end:
                return placed_end[j]
            if j in spans:  # adlib voided/kept-base: use its (base) span end
                return spans[j][1]
            if is_anchor[j] and span_of(j) is not None:
                return span_of(j)[1]
        return 0.0

    def next_anchor_index(i: int) -> int | None:
        for j in range(i + 1, n):
            if is_anchor[j]:
                return j
        return None

    def next_anchor_start(i: int) -> float:
        j = next_anchor_index(i)
        if j is not None:
            sp = spans.get(j)
            if sp is not None:
                return sp[0]
        return min(song_len, prev_end_for(i) + OCC_LOOKAHEAD_SEC)

    for i in range(n):
        if not is_adlib[i]:
            continue
        sp = span_of(i)
        if sp is None:
            continue
        base_dur = sp[1] - sp[0]
        pe = prev_end_for(i)
        ns = next_anchor_start(i)
        g = line_words(i)

        best: tuple[float, str, float] | None = None  # (onset, mode, score)
        # flush mode (v2): candidates = grid onsets within (pe, pe+1.0] capped
        # by ns - base_dur, PLUS the exact pe onset -- grid quantization must
        # not veto a 0.05s-wide block-flush window (PaoPao's first-chorus
        # "(Gracias)" at 64.80 was grid-voided in v1). Legality: lead >=
        # flush floor AND backing >= orphan floor (unified F-E: ad-libs live
        # in the backing layer; a flush seat WITHOUT backing evidence is the
        # previous line's echo tail, not a new ad-lib).
        flush_lo = pe
        # v3: flush candidates are NOT capped by ns - base_dur - contiguous
        # chorus blocks are flush geometry (true gaps 0.02s); capping by the
        # next anchor's start starved li 57's seat. The span cap below
        # (end <= ns) + the monotonicity repair handle the fits.
        # v3-final: flush mode REQUIRES the previous line to be an ANCHOR.
        # A block-flush seat rides against a SUNG line (85.20 after
        # "A mi pai...distancia"; 229.48 after "A mi pai"); a seat after
        # another AD-LIB is that ad-lib's echo tail (PaoPao li 89 @374.5:
        # lead ~0.8x + back 2.6x tail passed the v3 floors and stole the
        # true 386-390 orphan seat). Legality stays LEAD-ONLY (>= 0.8x):
        # the 85.20 ad-lib is lead-dominant, and a backing floor here
        # wrongly voided the tiny real "(Hello?)" ad-lib (back < 2.5x,
        # ASR+ear-verified at 34.36). Backing floors belong to ORPHAN mode
        # (F-E), not to flush seats.
        prev_is_anchor = i > 0 and is_anchor[i - 1]
        if prev_is_anchor and flush_lo <= ns - 0.05:
            flush_hi = min(pe + OCC_ORPHAN_GAP_SEC, ns - 0.05)
            flush_cands: list[float] = []
            t = np.ceil(flush_lo / grid) * grid
            while t <= flush_hi + 1e-9:
                flush_cands.append(float(t))
                t += grid
            if float(flush_lo) not in flush_cands:
                flush_cands.insert(0, float(flush_lo))
            for t in flush_cands:
                if lead_r(t, t + base_dur) >= OCC_FLUSH_LEAD_FLOOR:
                    s = back_r(t, t + base_dur)
                    if best is None or s > best[2]:
                        best = (float(t), "flush", s)
        # orphan mode
        orph_lo = pe + OCC_ORPHAN_GAP_SEC
        orph_hi = ns - base_dur
        # Block-adjacency prior (R20 decoy class): when the NEXT anchor is a
        # repeated line (block member), a block-initial ad-lib sits flush
        # against its anchor - re-rank legal orphans toward block-adjacent
        # candidates. Pure RMS cannot separate the near-tied echo decoy
        # (li 55: the 192-198 echo layer measures back ~2.9x vs the true
        # 222.04 seat's 2.73x). INERT when the next anchor is unique text
        # (li 89 "A mi pai" prayer: standalone orphan - pure evidence must
        # win there) or when no structure map is supplied.
        prior_active = False
        if structure_map is not None:
            nxt_idx = next_anchor_index(i)
            if nxt_idx is not None:
                st = structure_map.struct(nxt_idx)
                prior_active = st is not None and bool(st.is_repeat)
        best_adj: tuple[float, str, float] | None = None
        t = np.ceil(orph_lo / grid) * grid
        while t <= orph_hi + 1e-9:
            s = back_r(t, t + base_dur)
            if s >= OCC_ORPHAN_BACK_FLOOR:
                echo_cls = classify_run(
                    lead_sig, lead_sr, lead_median_rms,
                    back_sig, back_sr, back_median_rms,
                    float(t), float(t + base_dur),
                )["class"]
                if echo_cls != "echo_tail":
                    # flush wins ties; orphan replaces only an earlier orphan
                    if best is None or (best[1] == "orphan" and s > best[2]):
                        best = (float(t), "orphan", s)
                    if prior_active and (ns - (t + base_dur)) <= OCC_BLOCK_ADJ_SEC:
                        if best_adj is None or s > best_adj[2]:
                            best_adj = (float(t), "orphan", s)
            t += grid
        if best_adj is not None and (best is None or best[1] == "orphan"):
            best = best_adj  # prior: block-adjacent legal candidate wins

        if best is None:
            # HONEST VOID: base timing kept, never rendered
            lines[i]["render"] = False
            lines[i]["ungrounded"] = True
            for w in g:
                w["render"] = False
                w["ungrounded"] = True
            result["voided"].append(i)
            result["detail"][i] = {
                "mode": "void", "old": [round(sp[0], 4), round(sp[1], 4)],
                "reason": "no flush-legal (lead >= %.1fx) or orphan-legal "
                          "(back >= %.1fx) candidate in gap (%.2f, %.2f)"
                          % (OCC_FLUSH_LEAD_FLOOR, OCC_ORPHAN_BACK_FLOOR, pe, ns),
            }
            if log:
                log(f"[v5] occurrence: ad-lib line {i + 1} HONEST VOID "
                    f"(gap {pe:.2f}-{ns:.2f}, no legal evidence)")
            placed_end[i] = min(max(pe, sp[1]), ns)
            continue

        onset, mode, score = best
        if onset >= ns - 0.03:
            onset = max(pe, ns - 0.05)
        # ad-lib extent rides the BACKING channel (the ad-lib layer, F-E) in
        # both modes; flush legality was the lead-channel discriminator.
        # v3: the span may REACH the next anchor (contiguous blocks) but
        # never cross it.
        extent_cap = max(ns - onset, 0.5 * base_dur)
        extent = base_dur
        probe = onset
        while probe + 0.5 <= onset + max(extent_cap, base_dur) and probe < song_len:
            if back_r(probe, probe + 0.5) >= OCC_ORPHAN_BACK_FLOOR:
                extent = probe + 0.5 - onset
                probe += grid
            else:
                break
        extent = max(0.5 * base_dur, min(extent, extent_cap))
        new_end = max(onset + 0.05, min(onset + extent, ns))
        old_s, old_e = sp
        _remap_words(g, old_s, old_e, onset, new_end)
        spans[i] = (onset, new_end)
        placed_end[i] = new_end
        lines[i]["render"] = True
        lines[i].pop("ungrounded", None)
        for w in g:
            w["render"] = True
            w.pop("ungrounded", None)
        result["filled"].append(i)
        result["detail"][i] = {
            "mode": mode, "old": [round(old_s, 4), round(old_e, 4)],
            "new": [round(onset, 4), round(new_end, 4)],
            "score_ratio": round(score, 3),
        }
        if log:
            log(f"[v5] occurrence: ad-lib line {i + 1} [{old_s:.2f},{old_e:.2f}]"
                f" -> [{onset:.2f},{new_end:.2f}] ({mode}, {score:.2f}x)")

    # ---- final: monotonicity repair (fail-loud; unreachable by design) ---
    if span_of(0) is not None:
        lines[0]["start_sec"] = round(span_of(0)[0], 4)
        lines[0]["end_sec"] = round(span_of(0)[1], 4)
    for i in range(1, n):
        sp_prev = span_of(i - 1)
        sp_cur = span_of(i)
        if sp_prev is None or sp_cur is None:
            continue
        if sp_cur[0] < sp_prev[1] - 1e-9:
            delta = sp_prev[1] - sp_cur[0]
            g = line_words(i)
            for w in g:
                w["start_sec"] = round(float(w["start_sec"]) + delta, 4)
                w["end_sec"] = round(float(w["end_sec"]) + delta, 4)
            sp = span_of(i)
            spans[i] = sp
            placed_end[i] = sp[1]
            lines[i]["start_sec"] = round(sp[0], 4)
            lines[i]["end_sec"] = round(sp[1], 4)
            result["repair_clamps"].append(i)
            if log:
                log(f"[v5] WARNING: occurrence monotonicity repair clamped "
                    f"line {i + 1} by {delta:.3f}s (should be unreachable).")
        lines[i]["start_sec"] = round(span_of(i)[0], 4)
        lines[i]["end_sec"] = round(span_of(i)[1], 4)

    return result
