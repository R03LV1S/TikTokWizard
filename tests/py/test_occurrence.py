"""R20 Phase 3: anchor-first occurrence alignment (align_v2/occurrence.py).

Synthetic-signal unit tests. Every threshold mirrors a MEASURED gap from the
PaoPao forensics (2026-12-22/23): sung floor 1.3x (void 1.09x vs real 1.43x+),
flush-legality lead floor 0.8x (fake echo tail 0.61x vs real flush ad-lib
1.01x), orphan gap 1.0s (contiguous 0.05s vs orphan >= 1.2s), orphan backing
floor 2.5x (fake void seat 1.80x vs real orphans 2.64-3.17x). The golden
ear-map validation lives in the R20 design doc + validation script; these
tests pin the mechanism contracts.
"""

from __future__ import annotations

import numpy as np

from src.align_v2.occurrence import (
    OCC_LOOKAHEAD_SEC,
    align_occurrences,
)

SR = 16000
MED = 0.01  # explicit song-median basis: amp 0.05 = 5.0x, 0.001 = 0.1x


def sig(spans, total=120.0, amp=0.05, base=0.001):
    s = np.full(int(total * SR), base, dtype=np.float32)
    for a, b in spans:
        s[int(a * SR):int(b * SR)] = amp
    return s


def w(text, st, en, li):
    return {
        "word": text,
        "start_sec": st,
        "end_sec": en,
        "duration_cs": max(3, int(round((en - st) * 100))),
        "line_index": li,
        "confidence": 0.9,
    }


def ln(text, st, en, **extra):
    d = {"text": text, "start_sec": st, "end_sec": en}
    d.update(extra)
    return d


def spans_of(words):
    out = {}
    for x in words:
        li = int(x["line_index"])
        s, e = float(x["start_sec"]), float(x["end_sec"])
        lo, hi = out.get(li, (s, e))
        out[li] = (min(lo, s), max(hi, e))
    return out


def run(words, lines, lead_spans, back_spans, total=120.0, log=None):
    return align_occurrences(
        words,
        lines,
        sig(lead_spans, total=total),
        SR,
        MED,
        sig(back_spans, total=total),
        SR,
        MED,
        log=log,
    )


# ---------------------------------------------------------------------------


def test_grounded_anchor_is_kept_untouched():
    words = [w("Verso", 10.0, 12.0, 0), w("uno", 12.0, 14.0, 0)]
    lines = [ln("Verso uno", 10.0, 14.0)]
    res = run(words, lines, [(10.0, 14.0)], [])
    assert res["kept"] == [0]
    assert spans_of(words)[0] == (10.0, 14.0)


def test_dead_anchor_moves_to_strong_region_and_retimes_extent():
    # base seat dead (0.1x), strong lead at 70-75; extent retime trims to it
    words = [
        w("Verso", 10.0, 12.0, 0),
        w("uno", 12.0, 14.0, 0),
        w("Coro", 60.0, 62.0, 1),
        w("repetido", 62.0, 64.0, 1),
        w("Verso", 80.0, 82.0, 2),
        w("dos", 82.0, 84.0, 2),
    ]
    lines = [
        ln("Verso uno", 10.0, 14.0),
        ln("Coro repetido", 60.0, 64.0),
        ln("Verso dos", 80.0, 84.0),
    ]
    res = run(words, lines, [(10.0, 14.0), (70.0, 75.0), (80.0, 84.0)], [])
    assert res["kept"] == [0, 2]
    assert 1 in res["moved"]
    s, e = spans_of(words)[1]
    # v3 onset = rise FOOT: the snapped plateau's leading edge (the 1.0s
    # window at the foot still averages >= floor over the ramp)
    assert 68.9 <= s <= 70.3, f"expected the 70.0 rise foot, got {s}"
    assert e <= 75.5 + 1e-6  # extent trims the inflated base duration
    assert s >= 14.0  # causal


def test_searched_anchor_cannot_steal_occupied_region():
    # li1 base dead; the strongest lead in its window is li2's KEPT region
    # (80-84) - occupancy exclusion must send li1 to the next-best (70-75).
    words = [
        w("A", 10.0, 14.0, 0),
        w("B", 60.0, 64.0, 1),
        w("C", 80.0, 84.0, 2),
    ]
    lines = [ln("A", 10.0, 14.0), ln("B", 60.0, 64.0), ln("C", 80.0, 84.0)]
    run(words, lines, [(10.0, 14.0), (70.0, 75.0), (80.0, 84.0)], [])
    s, e = spans_of(words)[1]
    assert e <= 80.0 - 0.04  # never overlaps the kept region
    assert 68.9 <= s <= 70.3  # the 70.0 rise foot, not the kept plateau


def test_flush_seat_rejected_when_lead_below_floor_orphan_wins():
    # The 2:56.51 class: contiguous seat with lead 0.6x (echo tail) is NOT
    # flush-legal; a strong orphan backing seat 40s later fills instead.
    words = [
        w("Cierre", 100.0, 101.5, 0),
        w("de", 101.5, 102.25, 0),
        w("frase", 102.25, 103.0, 0),
        w("(Gracias,", 103.05, 103.65, 1),
        w("gracias)", 103.65, 104.25, 1),
        w("Siguiente", 160.0, 162.0, 2),
        w("verso", 162.0, 164.0, 2),
    ]
    lines = [
        ln("Cierre de frase", 100.0, 103.0),
        ln("(Gracias, gracias)", 103.05, 104.25, render=False, ungrounded=True),
        ln("Siguiente verso", 160.0, 164.0),
    ]
    # lead: contiguous seat weak (0.006 = 0.6x), strong regions elsewhere
    lead = sig([(100.0, 103.0), (160.0, 164.0)], total=200.0)
    lead[int(103.05 * SR):int(104.25 * SR)] = 0.006
    # backing: strong orphan at 140-143 only
    back = sig([(140.0, 143.0)], total=200.0)
    res = align_occurrences(
        words, lines, lead, SR, MED, back, SR, MED
    )
    assert res["filled"] == [1]
    d = res["detail"][1]
    assert d["mode"] == "orphan"
    assert 139.5 <= d["new"][0] <= 140.6
    assert lines[1]["render"] is True  # suppression lifted by verified fill


def test_flush_adlib_wins_when_lead_legal():
    # The 85.20 class: contiguous seat with strong lead (1.2x >= 0.8 floor)
    # is flush-legal and wins over a far stronger orphan backing seat.
    words = [
        w("Cierre", 100.0, 101.5, 0),
        w("frase", 101.5, 103.0, 0),
        w("(Gracias)", 103.05, 104.25, 1),
        w("Siguiente", 160.0, 162.0, 2),
        w("verso", 162.0, 164.0, 2),
    ]
    lines = [
        ln("Cierre frase", 100.0, 103.0),
        ln("(Gracias)", 103.05, 104.25),
        ln("Siguiente verso", 160.0, 164.0),
    ]
    lead = sig([(100.0, 104.5), (160.0, 164.0)], total=200.0, amp=0.05)
    lead[int(103.05 * SR):int(104.5 * SR)] = 0.012  # 1.2x >= 0.8 floor
    # flush legality is LEAD-ONLY (the 85.20 class is lead-dominant); the
    # 140-143 decoy (5.0x backing) is the stronger orphan but flush wins.
    back = sig([(140.0, 143.0)], total=200.0)
    res = align_occurrences(words, lines, lead, SR, MED, back, SR, MED)
    assert res["filled"] == [1]
    assert res["detail"][1]["mode"] == "flush"
    assert res["detail"][1]["new"][0] < 105.0


def test_unresolvable_adlib_is_honest_void():
    # No flush-legal lead and no orphan-legal backing anywhere in the gap:
    # base timing kept, render=False, ungrounded=True - never fabricated.
    words = [
        w("Cierre", 100.0, 101.5, 0),
        w("frase", 101.5, 103.0, 0),
        w("(Gracias)", 103.05, 104.25, 1),
        w("Siguiente", 160.0, 162.0, 2),
        w("verso", 162.0, 164.0, 2),
    ]
    lines = [
        ln("Cierre frase", 100.0, 103.0),
        ln("(Gracias)", 103.05, 104.25),
        ln("Siguiente verso", 160.0, 164.0),
    ]
    res = run(words, lines, [(100.0, 103.0), (160.0, 164.0)], [], total=200.0)
    assert res["voided"] == [1]
    assert lines[1]["render"] is False
    assert lines[1]["ungrounded"] is True
    assert spans_of(words)[1] == (103.05, 104.25)  # base kept, unmoved


def test_full_run_is_monotonic_and_words_preserved():
    # base order monotonic by construction (the engine guarantees it);
    # a flush-legal ad-lib fills between two kept anchors; word order and
    # counts survive the remap; no repair clamps needed.
    words = [
        w("A", 10.0, 12.0, 0),
        w("(Gracias,", 14.05, 14.65, 1),
        w("gracias)", 14.65, 15.25, 1),
        w("B", 20.0, 22.0, 2),
        w("C", 22.0, 24.0, 2),
    ]
    lines = [
        ln("A", 10.0, 14.0 - 2.0),  # 10.0-12.0
        ln("(Gracias, gracias)", 14.05, 15.25),
        ln("B C", 20.0, 24.0),
    ]
    lines[0]["end_sec"] = 12.0
    # lead: anchors grounded + flush seat legal (1.2x >= 0.8 floor)
    lead = sig([(10.0, 16.0), (20.0, 24.0)], total=60.0)
    res = align_occurrences(
        words, lines, lead, SR, MED, sig([], total=60.0), SR, MED
    )
    assert res["repair_clamps"] == []
    sp = spans_of(words)
    order = sorted(sp)
    for a, b in zip(order, order[1:], strict=False):
        assert sp[a][1] <= sp[b][0] + 1e-6, f"monotonicity violated {a}->{b}"
    assert len(words) == 5
    g = sorted((x for x in words if x["line_index"] == 2), key=lambda x: x["start_sec"])
    assert [x["word"] for x in g] == ["B", "C"]  # order preserved under remap


def _prior_fixture(repeat_next: bool):
    """li1 ad-lib between kept anchor li0 and anchor li2; stronger decoy at
    20-23 (3.0x back), weaker block-adjacent seat at 36-37.2 (2.6x, ends
    2.8s before li2 @40). repeat_next=True makes li2's text a repeated unit
    (li3 carries the same text) -> the adjacency prior activates."""
    words = [
        w("Verso", 10.0, 14.0, 0),
        w("(Gracias,", 14.05, 14.65, 1),
        w("gracias)", 14.65, 15.25, 1),
        w("Coro", 40.0, 42.0, 2),
        w("A", 42.0, 44.0, 2),
    ]
    lines = [
        ln("Verso", 10.0, 14.0),
        ln("(Gracias, gracias)", 14.05, 15.25),
        ln("Coro A", 40.0, 44.0),
    ]
    if repeat_next:
        words += [w("Coro", 90.0, 92.0, 3), w("A", 92.0, 94.0, 3)]
        lines.append(ln("Coro A", 90.0, 94.0))
    lead = sig([(10.0, 14.0), (40.0, 44.0), (90.0, 94.0)], total=120.0)
    back = sig([(20.0, 23.0), (36.0, 37.2)], total=120.0, amp=0.03)
    back[int(36.0 * SR):int(37.2 * SR)] = 0.026  # 2.6x seat (weaker, adjacent)
    # the map is ALWAYS passed: the unique variant differs by is_repeat
    # False (next anchor's text is unique), not by a missing map.
    from src.align_v2.structure import detect_repeated_structure
    sm = detect_repeated_structure(lines)
    res = align_occurrences(words, lines, lead, SR, MED, back, SR, MED, structure_map=sm)
    return res, lines


def test_block_adjacency_prior_prefers_block_seat_over_stronger_decoy():
    # R20 decoy class (PaoPao li 55): the near-tied echo decoy outscores the
    # true seat on pure RMS; the block-adjacency prior (next anchor is a
    # repeated line) re-ranks legal orphans toward the block-adjacent seat.
    res, lines = _prior_fixture(repeat_next=True)
    d = res["detail"][1]
    assert d["mode"] == "orphan"
    assert 35.9 <= d["new"][0] <= 36.1, f"expected the adjacent seat 36.0, got {d}"


def test_unique_next_anchor_prior_inert_pure_argmax():
    # Same acoustics, next anchor UNIQUE -> prior inert: the stronger decoy
    # wins on pure evidence (PaoPao li 89 "A mi pai" prayer class).
    res, lines = _prior_fixture(repeat_next=False)
    d = res["detail"][1]
    assert d["mode"] == "orphan"
    assert 19.9 <= d["new"][0] <= 20.1, f"expected the stronger decoy 20.0, got {d}"


def test_prior_inactive_without_structure_map():
    # Repeated structure present in the lyrics but NO structure map supplied
    # -> prior inert (backward compatibility for callers without one).
    words = [
        w("Verso", 10.0, 14.0, 0),
        w("(Gracias,", 14.05, 14.65, 1),
        w("gracias)", 14.65, 15.25, 1),
        w("Coro", 40.0, 42.0, 2),
        w("A", 42.0, 44.0, 2),
        w("Coro", 90.0, 92.0, 3),
        w("A", 92.0, 94.0, 3),
    ]
    lines = [
        ln("Verso", 10.0, 14.0),
        ln("(Gracias, gracias)", 14.05, 15.25),
        ln("Coro A", 40.0, 44.0),
        ln("Coro A", 90.0, 94.0),
    ]
    lead = sig([(10.0, 14.0), (40.0, 44.0), (90.0, 94.0)], total=120.0)
    back = sig([(20.0, 23.0), (36.0, 37.2)], total=120.0, amp=0.03)
    back[int(36.0 * SR):int(37.2 * SR)] = 0.026
    res = align_occurrences(words, lines, lead, SR, MED, back, SR, MED)
    d = res["detail"][1]
    assert 19.9 <= d["new"][0] <= 20.1, f"prior must be inert without map, got {d}"


def test_lookahead_window_bounds_search():
    # A strong region BEYOND prev_end + lookahead must not be reached.
    words = [w("A", 10.0, 14.0, 0), w("B", 20.0, 24.0, 1)]
    lines = [ln("A", 10.0, 14.0), ln("B", 20.0, 24.0)]
    far = 14.0 + OCC_LOOKAHEAD_SEC + 30.0  # beyond the window
    res = run(words, lines, [(10.0, 14.0), (far, far + 5.0)], [], total=200.0)
    # base (dead, 0.1x) vs nothing legal in-window -> unresolved HONEST VOID
    assert 1 not in res["moved"]
    assert 1 in res["voided"]
    assert lines[1]["render"] is False
    assert lines[1]["ungrounded"] is True
    assert spans_of(words)[1] == (20.0, 24.0)  # base kept, unmoved


def test_onset_snaps_to_rise_foot_not_plateau_mean():
    # v3 onset rule: the window-mean argmax locates the plateau, then the
    # rise-edge snap walks back to the foot of the rise. A pure argmax would
    # land on the louder plateau later (PaoPao li 58: 234.68 vs the 233.25
    # rise); a pure first-rise fires on sustained echo layers (192.25 class).
    words = [w("A", 10.0, 14.0, 0), w("B", 60.0, 63.0, 1)]
    lines = [ln("A", 10.0, 14.0), ln("B", 60.0, 63.0)]
    lead = sig([(10.0, 14.0)], total=120.0)
    lead[int(70.0 * SR):int(73.0 * SR)] = 0.03  # 3.0x rise at 70 (contiguous)
    lead[int(73.0 * SR):int(80.0 * SR)] = 0.06  # 6.0x plateau at 73-80
    res = align_occurrences(words, lines, lead, SR, MED, sig([], total=120.0), SR, MED)
    assert 1 in res["moved"]
    s, _e = spans_of(words)[1]
    assert 68.9 <= s <= 70.3, f"expected the rise foot (~70), got {s} (plateau?)"


def test_flush_seat_after_adlib_prev_is_rejected_orphan_wins():
    # v3-final (PaoPao li 88->89 geometry): a flush seat after ANOTHER
    # AD-LIB is that ad-lib's echo tail, not a block-flush seat. Flush is
    # disabled (prev not an anchor); the line takes its ORPHAN seat instead.
    words = [
        w("Cierre", 100.0, 101.5, 0),
        w("frase", 101.5, 103.0, 0),
        w("(Gracias,", 103.05, 103.65, 1),   # ad-lib #1: orphan seat 140-143
        w("gracias)", 103.65, 104.25, 1),
        w("(Otro,", 145.0, 145.6, 2),        # ad-lib #2: true orphan 150-153
        w("adlib)", 145.6, 146.2, 2),
        w("Siguiente", 160.0, 162.0, 3),
        w("verso", 162.0, 164.0, 3),
    ]
    lines = [
        ln("Cierre frase", 100.0, 103.0),
        ln("(Gracias, gracias)", 103.05, 104.25),
        ln("(Otro adlib)", 145.0, 146.2),
        ln("Siguiente verso", 160.0, 164.0),
    ]
    lead = sig([(100.0, 103.0), (160.0, 164.0)], total=200.0)
    back = sig([(140.0, 143.0), (150.0, 153.0)], total=200.0)
    # echo tail right after ad-lib #1's orphan fill (~143.25): lead+back
    # strong enough to pass BOTH v3 floors - the exact li 89 decoy.
    lead[int(143.3 * SR):int(144.0 * SR)] = 0.05
    back[int(143.3 * SR):int(144.0 * SR)] = 0.05
    res = align_occurrences(words, lines, lead, SR, MED, back, SR, MED)
    d1, d2 = res["detail"][1], res["detail"][2]
    assert d1["mode"] == "orphan" and 139.5 <= d1["new"][0] <= 140.6
    # ad-lib #2's prev is an AD-LIB -> flush disabled; it must NOT take the
    # 143.3 tail; it fills its true orphan seat at 150.
    assert d2["mode"] == "orphan", f"expected orphan, got {d2}"
    assert 149.5 <= d2["new"][0] <= 150.6, f"tail decoy taken: {d2}"
