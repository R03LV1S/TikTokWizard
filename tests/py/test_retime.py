"""R19 maintainer-verified retime (2026-12-23): the ear-test map is the
content authority for repeated-chorus occurrence placement.

The v8 ear-test produced a verified ground-truth timeline for PaoPao's
chorus/tail regions (12 placements). The engine's confidence (0.81-0.95
word-identity agreement) cannot see occurrence ambiguity — the same word
confidently placed at the wrong repetition of a x15-repeated ad-lib. This
layer applies maintainer-verified line retimes as a GATED, auditable batch:

  * song identity guard (audio size) — a table for another song never applies;
  * per-entry text match — index drift fails loud, never retimes the wrong line;
  * batch monotonicity — final spans must be strictly causal across ALL lines;
    a violating entry is rejected (fail-loud), the batch is never half-applied;
  * retimed lines are UNSUPPRESSED (render=True) with provenance: the engine
    enforces structural invariants; the maintainer owns content/timing truth;
  * word remap is linear (proportional): order, relative offsets, and karaoke
    feel preserved; durations recomputed.

Evidence: maintainer ear-test of r5_paopao_v8 render + lead/backing stem RMS
probe (both logged per entry in the manifest correction record).
"""

from __future__ import annotations

from src.align_v2.retime import apply_maintainer_retimes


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


def table(entries, size=10084134):
    return {
        "schema": "tw.maintainer_timing.v1",
        "song": {"audio_file": "PaoPao - Grax (Trance Remix).mp3", "audio_size_bytes": size},
        "source": "test",
        "entries": entries,
    }


def ent(i, text, s, e, **extra):
    d = {"line_index": i, "match_text": text, "start_sec": s, "end_sec": e}
    d.update(extra)
    return d


def base():
    """3-line fixture: li0 0-10, li1 20-24, li2 30-34."""
    words = [
        w("a", 0.0, 5.0, 0),
        w("b", 5.0, 10.0, 0),
        w("(Gracias,", 20.0, 22.0, 1),
        w("gracias)", 22.0, 24.0, 1),
        w("c", 30.0, 34.0, 2),
    ]
    lines = [ln("a b", 0.0, 10.0), ln("(Gracias, gracias)", 20.0, 24.0), ln("c", 30.0, 34.0)]
    return words, lines


def span(words, li):
    g = sorted((x for x in words if x["line_index"] == li), key=lambda x: x["start_sec"])
    return float(g[0]["start_sec"]), float(g[-1]["end_sec"])


# ---------------------------------------------------------------------------


def test_onset_shift_only_preserves_duration_and_words():
    words, lines = base()
    res = apply_maintainer_retimes(
        words, lines, table([ent(1, "(Gracias, gracias)", 12.0, 16.0)]),
        audio_size_bytes=10084134,
    )
    assert res["applied"] == [1]
    assert span(words, 1) == (12.0, 16.0)
    g = sorted((x for x in words if x["line_index"] == 1), key=lambda x: x["start_sec"])
    assert abs(g[0]["start_sec"] - 12.0) < 1e-6
    assert abs((g[0]["end_sec"] - g[0]["start_sec"]) - 2.0) < 1e-6  # duration preserved
    assert abs(g[1]["start_sec"] - 14.0) < 1e-6
    # other lines untouched
    assert span(words, 0) == (0.0, 10.0)
    assert span(words, 2) == (30.0, 34.0)


def test_compression_remaps_words_proportionally():
    words, lines = base()
    # 20-24 (4.0s) -> 12-14 (2.0s): scale 0.5, words remap 12-13 / 13-14
    res = apply_maintainer_retimes(
        words, lines, table([ent(1, "(Gracias, gracias)", 12.0, 14.0)]),
        audio_size_bytes=10084134,
    )
    assert res["applied"] == [1]
    assert span(words, 1) == (12.0, 14.0)
    g = sorted((x for x in words if x["line_index"] == 1), key=lambda x: x["start_sec"])
    assert abs(g[0]["end_sec"] - 13.0) < 1e-6
    assert abs(g[1]["start_sec"] - 13.0) < 1e-6
    assert abs(g[1]["end_sec"] - 14.0) < 1e-6
    assert g[0]["end_sec"] <= g[1]["start_sec"] + 1e-6  # intra-line monotone


def test_text_mismatch_rejects_entry_fail_loud():
    words, lines = base()
    before = [(x["start_sec"], x["end_sec"]) for x in words]
    res = apply_maintainer_retimes(
        words, lines, table([ent(1, "(Hello?)", 12.0, 16.0)]),
        audio_size_bytes=10084134,
    )
    assert res["applied"] == []
    assert len(res["rejected"]) == 1
    assert res["rejected"][0]["reason"] == "text_mismatch"
    assert before == [(x["start_sec"], x["end_sec"]) for x in words]


def test_monotonicity_violation_rejects_batch_entry():
    words, lines = base()
    # li1 retimed to 8-12 overlaps li0 (ends 10) -> must be rejected
    res = apply_maintainer_retimes(
        words, lines, table([ent(1, "(Gracias, gracias)", 8.0, 12.0)]),
        audio_size_bytes=10084134,
    )
    assert res["applied"] == []
    assert res["rejected"][0]["reason"] == "monotonicity"
    assert span(words, 1) == (20.0, 24.0)  # untouched


def test_end_past_next_line_rejected():
    words, lines = base()
    # li1 -> 28-31 runs past li2's start (30)
    res = apply_maintainer_retimes(
        words, lines, table([ent(1, "(Gracias, gracias)", 28.0, 31.0)]),
        audio_size_bytes=10084134,
    )
    assert res["applied"] == []
    assert res["rejected"][0]["reason"] == "monotonicity"


def test_song_identity_mismatch_skips_whole_table():
    words, lines = base()
    res = apply_maintainer_retimes(
        words, lines, table([ent(1, "(Gracias, gracias)", 12.0, 16.0)], size=999),
        audio_size_bytes=10084134,
    )
    assert res["applied"] == []
    assert res["skipped_reason"] and "identity" in res["skipped_reason"]
    assert span(words, 1) == (20.0, 24.0)


def test_retime_unsuppresses_and_records_provenance():
    words, lines = base()
    lines[1]["render"] = False
    for x in words:
        if x["line_index"] == 1:
            x["render"] = False
    res = apply_maintainer_retimes(
        words,
        lines,
        table([ent(1, "(Gracias,gracias)", 12.0, 16.0,
                   probe={"back_rms_ratio": 2.73},
                   note="ear-verified chorus ad-lib")]),
        audio_size_bytes=10084134,
    )
    assert res["applied"] == [1]
    assert lines[1]["render"] is True
    assert all(x["render"] is True for x in words if x["line_index"] == 1)
    c = res["corrections"][0]
    assert c["type"] == "maintainer_verified_retime"
    assert c["old"] == [20.0, 24.0]
    assert c["new"] == [12.0, 16.0]
    assert c["suppression_overridden"] is True
    assert c["probe"] == {"back_rms_ratio": 2.73}


def test_no_table_is_noop():
    words, lines = base()
    for tbl in (None, {}, {"entries": []}):
        res = apply_maintainer_retimes(words, lines, tbl, audio_size_bytes=10084134)
        assert res["applied"] == []
    assert span(words, 1) == (20.0, 24.0)


def test_batch_two_entries_both_apply_with_monotonic_pair():
    words, lines = base()
    # li1 -> 12-16 AND li2 -> 20-24: pairwise causal, both apply
    res = apply_maintainer_retimes(
        words,
        lines,
        table([ent(1, "(Gracias, gracias)", 12.0, 16.0), ent(2, "c", 20.0, 24.0)]),
        audio_size_bytes=10084134,
    )
    assert sorted(res["applied"]) == [1, 2]
    assert span(words, 1) == (12.0, 16.0)
    assert span(words, 2) == (20.0, 24.0)


def test_index_out_of_range_rejected():
    words, lines = base()
    res = apply_maintainer_retimes(
        words, lines, table([ent(9, "(Gracias, gracias)", 12.0, 16.0)]),
        audio_size_bytes=10084134,
    )
    assert res["applied"] == []
    assert res["rejected"][0]["reason"] == "index_out_of_range"
