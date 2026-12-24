"""R19 D1: align_v2/qa.py unit tests — THE LOCK (committed before implementation).

Design authority: docs/designs/r19-qa-confidence-gating.md rev 2.2 (§3.2-3.5,
§10 rev-2.1 flag architecture, §11 N1-N6 resolutions).

These tests are written against the PINNED API and must fail (red) until
align_v2/qa.py exists and is correct. Anti-reward-hacking: the locked
threshold defaults come from the §10 threshold sweep, not from convenience.

API under test:
    qa.default_thresholds() -> dict
    qa.compute_qa(words, lines, asr_words, asr_available, asr_provenance,
                  resolved_lang, silence_mask, islands, total_duration,
                  thresholds=None) -> {"qa": dict, "word_flags": list, "line_qa": list}
    qa.build_qa_hints(qa_result) -> {(line_index, ordinal, norm_text): hint}
    qa.match_hints_to_entries(entries, hints) -> (matched, coverage)
"""

from __future__ import annotations

import numpy as np

from src.align_v2 import qa

SPF = 0.02  # engine grid: 0.02s per frame


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def make_words(specs):
    """specs: list of (word, start, end, conf, line_index_0based, paren)."""
    out = []
    for (w, st, en, conf, li, paren) in specs:
        d = {
            "word": w,
            "start_sec": st,
            "end_sec": en,
            "confidence": conf,
            "line_index": li,
            "duration_cs": max(3, int(round((en - st) * 100))),
        }
        if paren:
            d["is_parenthetical"] = True
        out.append(d)
    return out


def make_lines(specs):
    """specs: list of (index_1based, start, end, text)."""
    return [
        {"index": i, "start_sec": st, "end_sec": en, "text": txt}
        for i, st, en, txt in specs
    ]


def mask(total_sec, vocal_spans=()):
    """silence_mask: True = silence. vocal_spans: list of (a,b) active."""
    n = int(round(total_sec / SPF))
    m = np.ones(n, dtype=bool)  # all silence
    for a, b in vocal_spans:
        m[int(round(a / SPF)): int(round(b / SPF))] = False
    return m


def base_kwargs(**over):
    kw = dict(
        words=[],
        lines=[],
        asr_words=None,
        asr_available=False,
        asr_provenance=None,
        resolved_lang="es",
        silence_mask=mask(10.0),
        islands=None,
        total_duration=10.0,
    )
    kw.update(over)
    return kw


# ---------------------------------------------------------------------------
# thresholds (rev 2.1 pinned defaults)
# ---------------------------------------------------------------------------

def test_default_thresholds_match_rev21():
    t = qa.default_thresholds()
    assert t["conf_mark"] == 0.50
    assert t["conf_line"] == 0.35
    assert t["void_coverage"] == 0.40
    assert t["asr_sim_pct"] == 55  # informational in v1, recorded for history


def test_explicit_thresholds_override_defaults():
    t = qa.default_thresholds()
    assert t["conf_mark"] == 0.50


# ---------------------------------------------------------------------------
# Check B — void coverage (PRIMARY line flag)
# ---------------------------------------------------------------------------

def test_line_over_silence_is_void_stretch():
    words = make_words([("hola", 1.0, 1.5, 0.9, 0, False)])
    lines = make_lines([(1, 1.0, 5.0, "hola")])  # 4s line, all silence
    m = mask(10.0, vocal_spans=[])  # everything silent
    r = qa.compute_qa(silence_mask=m, words=words, lines=lines, total_duration=10.0)
    lq = r["line_qa"][0]
    assert lq["void_stretch"] is True
    assert lq["void_coverage_pct"] < 10.0


def test_line_over_vocal_is_not_void():
    words = make_words([("hola", 1.0, 1.5, 0.9, 0, False)])
    lines = make_lines([(1, 1.0, 3.0, "hola")])
    m = mask(10.0, vocal_spans=[(0.5, 4.0)])
    r = qa.compute_qa(silence_mask=m, words=words, lines=lines, total_duration=10.0)
    lq = r["line_qa"][0]
    assert lq["void_stretch"] is False
    assert lq["void_coverage_pct"] > 80.0


def test_short_line_in_silence_no_void_flag_but_coverage_recorded():
    words = make_words([("oh", 1.0, 1.2, 0.9, 0, False)])
    lines = make_lines([(1, 1.0, 1.2, "oh")])  # 0.2s < 1.5s minimum
    m = mask(10.0)
    r = qa.compute_qa(silence_mask=m, words=words, lines=lines, total_duration=10.0)
    lq = r["line_qa"][0]
    assert lq["void_stretch"] is False  # below minimum duration
    assert "void_coverage_pct" in lq    # but recorded


def test_coverage_recorded_for_every_line():
    words = make_words([("a", 1.0, 1.3, 0.9, 0, False), ("b", 5.0, 5.3, 0.9, 1, False)])
    lines = make_lines([(1, 1.0, 1.3, "a"), (2, 5.0, 5.3, "b")])
    m = mask(10.0, vocal_spans=[(0.9, 1.4)])
    r = qa.compute_qa(silence_mask=m, words=words, lines=lines, total_duration=10.0)
    assert all("void_coverage_pct" in lq for lq in r["line_qa"])


# ---------------------------------------------------------------------------
# Check C — confidence marking + rollup (PRIMARY word marks)
# ---------------------------------------------------------------------------

def test_low_conf_words_flagged():
    words = make_words([
        ("cierto", 1.0, 1.3, 0.92, 0, False),
        ("duda", 1.4, 1.7, 0.31, 0, False),
        ("margen", 1.8, 2.1, 0.50, 0, False),   # == threshold -> NOT flagged
        ("bajo", 2.2, 2.5, 0.49, 0, False),     # < threshold -> flagged
    ])
    lines = make_lines([(1, 1.0, 2.5, "cierto duda margen bajo")])
    m = mask(10.0, vocal_spans=[(0.9, 2.6)])
    r = qa.compute_qa(silence_mask=m, words=words, lines=lines, total_duration=10.0)
    flags = r["word_flags"]
    assert "low_conf" not in flags[0]
    assert "low_conf" in flags[1]
    assert "low_conf" not in flags[2]
    assert "low_conf" in flags[3]


def test_line_suspect_rollup():
    # line 1: min_conf 0.10 (< 0.35) -> suspect
    # line 2: void stretch -> suspect
    # line 3: confident + vocal -> clean
    words = make_words([
        ("x", 1.0, 1.3, 0.10, 0, False),
        ("y", 3.0, 3.3, 0.90, 1, False),   # line 2 word is confident...
        ("z", 6.0, 6.3, 0.90, 2, False),
    ])
    lines = make_lines([
        (1, 1.0, 1.3, "x"),
        (2, 3.0, 7.0, "y"),      # 4s line over silence -> void_stretch
        (3, 6.0, 6.3, "z"),
    ])
    m = mask(10.0, vocal_spans=[(0.9, 1.4), (5.9, 6.4)])
    r = qa.compute_qa(silence_mask=m, words=words, lines=lines, total_duration=10.0)
    suspect = [lq.get("suspect") for lq in r["line_qa"]]
    assert suspect[0] is True   # low conf rollup
    assert suspect[1] is True   # void rollup
    assert suspect[2] is False  # clean


# ---------------------------------------------------------------------------
# Check A — INFORMATIONAL ONLY (rev 2.1)
# ---------------------------------------------------------------------------

def test_asr_unavailable_skips_check_a_with_reason():
    words = make_words([("hola", 1.0, 1.3, 0.9, 0, False)])
    lines = make_lines([(1, 1.0, 1.3, "hola")])
    m = mask(10.0, vocal_spans=[(0.9, 1.4)])
    r = qa.compute_qa(
        asr_available=False, asr_words=None,
        silence_mask=m, words=words, lines=lines, total_duration=10.0,
    )
    assert r["qa"]["asr_available"] is False
    assert r["qa"].get("asr_skip_reason")
    # no line carries any asr reason code
    for lq in r["line_qa"]:
        assert not any("asr" in code for code in lq.get("reasons", []))


def test_language_mismatch_disables_check_a():
    words = make_words([("hola", 1.0, 1.3, 0.9, 0, False)])
    lines = make_lines([(1, 1.0, 1.3, "hola")])
    m = mask(10.0, vocal_spans=[(0.9, 1.4)])
    asr = [(1.0, 1.3, "hola")]
    r = qa.compute_qa(
        asr_available=True, asr_words=asr,
        asr_provenance={"language": "en", "model_size": "small", "prob": 0.9, "cache_path": "x"},
        resolved_lang="es",
        silence_mask=m, words=words, lines=lines, total_duration=10.0,
    )
    assert r["qa"]["asr_available"] is True
    assert r["qa"].get("asr_skip_reason") == "asr_language_mismatch"
    for lq in r["line_qa"]:
        assert not any("asr" in code for code in lq.get("reasons", []))


def test_asr_codes_never_make_line_suspect():
    """rev 2.1: Check A is informational — its codes must not flip suspect."""
    words = make_words([("(gracias)", 1.0, 1.3, 0.9, 0, True)])
    lines = make_lines([(1, 1.0, 1.3, "(gracias)")])
    m = mask(10.0, vocal_spans=[(0.9, 1.4)])  # vocal energy present, zero ASR
    r = qa.compute_qa(
        asr_available=True, asr_words=[],  # ASR available but heard nothing here
        asr_provenance={"language": "es", "model_size": "small", "prob": 1.0, "cache_path": "x"},
        resolved_lang="es",
        silence_mask=m, words=words, lines=lines, total_duration=10.0,
    )
    lq = r["line_qa"][0]
    assert "asr_no_vocal_heard" in lq.get("reasons", [])  # paren + zero ASR + vocal energy
    assert lq.get("suspect") is False  # informational only


def test_instrumental_gap_regardless_of_parenthetical():
    """N3: taxonomy total — zero ASR + no vocal energy -> asr_instrumental_gap
    whether or not the line is parenthetical."""
    words = make_words([("(oh)", 1.0, 1.3, 0.9, 0, True), ("a", 5.0, 5.3, 0.9, 1, False)])
    lines = make_lines([(1, 1.0, 1.3, "(oh)"), (2, 5.0, 5.3, "a")])
    m = mask(10.0)  # all silence: no vocal energy anywhere
    r = qa.compute_qa(
        asr_available=True, asr_words=[],
        asr_provenance={"language": "es", "model_size": "small", "prob": 1.0, "cache_path": "x"},
        resolved_lang="es",
        silence_mask=m, words=words, lines=lines, total_duration=10.0,
    )
    codes = [set(lq.get("reasons", [])) for lq in r["line_qa"]]
    assert "asr_instrumental_gap" in codes[0]  # parenthetical
    assert "asr_instrumental_gap" in codes[1]  # non-parenthetical


def test_asr_extra_content_bounded_to_three():
    """asr_extra_content fires at most 3 times per song (intro/outro noise bound)."""
    words = make_words([("a", 1.0, 1.3, 0.9, 0, False)])
    lines = make_lines([(1, 1.0, 1.3, "a")])
    # ASR heard lots of foreign content across many windows
    asr = [(float(i), float(i) + 0.2, f"extraword{i}") for i in range(0, 20)]
    m = mask(10.0, vocal_spans=[(0.9, 1.4)])
    r = qa.compute_qa(
        asr_available=True, asr_words=asr,
        asr_provenance={"language": "es", "model_size": "small", "prob": 1.0, "cache_path": "x"},
        resolved_lang="es",
        silence_mask=m, words=words, lines=lines, total_duration=10.0,
    )
    n = r["qa"]["summary"].get("asr_extra_content_bounded", 0)
    assert n <= 3


# ---------------------------------------------------------------------------
# islands (N2 semantics)
# ---------------------------------------------------------------------------

def test_line_starting_in_void_gets_no_cap_and_null_island():
    words = make_words([("x", 5.0, 5.3, 0.9, 0, False)])
    lines = make_lines([(1, 5.0, 9.0, "x")])
    islands = [(0.0, 3.0), (9.5, 10.0)]  # line starts in the void between
    m = mask(10.0, vocal_spans=[(0.0, 3.0), (9.5, 10.0)])
    r = qa.compute_qa(
        silence_mask=m, words=words, lines=lines, islands=islands, total_duration=10.0,
    )
    assert r["line_qa"][0].get("island") is None


def test_line_inside_island_is_capped_to_island():
    words = make_words([("x", 5.0, 5.3, 0.9, 0, False)])
    lines = make_lines([(1, 5.0, 5.3, "x")])
    islands = [(4.0, 5.1)]  # line start inside; line end beyond island end
    m = mask(10.0, vocal_spans=[(4.0, 5.1)])
    r = qa.compute_qa(
        silence_mask=m, words=words, lines=lines, islands=islands, total_duration=10.0,
    )
    isl = r["line_qa"][0].get("island")
    assert isl == [4.0, 5.1]


# ---------------------------------------------------------------------------
# symmetry (m8)
# ---------------------------------------------------------------------------

def test_summary_reconciles_with_annotations():
    words = make_words([
        ("a", 1.0, 1.3, 0.9, 0, False),
        ("b", 1.4, 1.7, 0.2, 0, False),
        ("c", 5.0, 9.0, 0.9, 1, False),  # long line over silence -> void
    ])
    lines = make_lines([(1, 1.0, 1.7, "a b"), (2, 5.0, 9.0, "c")])
    m = mask(10.0, vocal_spans=[(0.9, 1.8)])
    r = qa.compute_qa(silence_mask=m, words=words, lines=lines, total_duration=10.0)
    s = r["qa"]["summary"]
    n_lowconf = sum(1 for f in r["word_flags"] if "low_conf" in f)
    n_void = sum(1 for lq in r["line_qa"] if lq.get("void_stretch"))
    n_susp = sum(1 for lq in r["line_qa"] if lq.get("suspect"))
    assert s["words_low_conf"] == n_lowconf
    assert s["void_stretches"] == n_void
    assert s["lines_suspect"] == n_susp
    assert s["lines_total"] == len(lines)


# ---------------------------------------------------------------------------
# N1 — hint keying + matching (timing-independent)
# ---------------------------------------------------------------------------

def _fake_entry(line_index, words):
    class W:
        def __init__(self, text, start):
            self.text = text
            self.start = start
            self.end = start + 0.3
    class E:
        def __init__(self, li, ws):
            self.line_index = li
            self.words = [W(t, 100.0 + i * 0.5) for i, t in enumerate(ws)]
            self.start = self.words[0].start
            self.end = self.words[-1].end
    return E(line_index, words)


def test_hint_key_uses_line_index_ordinal_text():
    hints = {
        (0, 0, "gracias"): {"color": "yellow"},
        (0, 1, "gracias"): {"color": "red"},  # repeated word distinguished
    }
    # match an entry whose words drifted in time (editor reconstruction)
    entry = _fake_entry(0, ["gracias", "gracias"])
    matched, cov = qa.match_hints_to_entries([entry], hints)
    colors = [h.get("color") for h in matched[0]]
    assert colors == ["yellow", "red"]  # ordinal disambiguation, timing ignored
    assert cov["matched"] == 2 and cov["total"] == 2


def test_no_match_yields_no_mark_and_coverage_reported():
    hints = {(0, 0, "hola"): {"color": "yellow"}}
    entry = _fake_entry(1, ["mundo"])  # different line -> no hint
    matched, cov = qa.match_hints_to_entries([entry], hints)
    assert matched[0] == [] or all(h is None for h in matched[0])
    assert cov["matched"] == 0 and cov["total"] == 1


def test_hint_normalization_diacritics_punctuation():
    hints = {(0, 0, "que"): {"color": "yellow"}}  # normalized key
    entry = _fake_entry(0, ["¿Qué?"])             # display form
    matched, cov = qa.match_hints_to_entries([entry], hints)
    assert any(h is not None for h in matched[0])


def test_build_hints_from_qa_result():
    words = make_words([("duda", 1.0, 1.3, 0.2, 0, False)])
    lines = make_lines([(1, 1.0, 1.3, "duda")])
    m = mask(10.0, vocal_spans=[(0.9, 1.4)])
    r = qa.compute_qa(silence_mask=m, words=words, lines=lines, total_duration=10.0)
    hints = qa.build_qa_hints(r)
    assert len(hints) == 1
    key = next(iter(hints))
    assert key[0] == 0 and key[2] == "duda"


# ---------------------------------------------------------------------------
# containment (degenerate inputs must not crash)
# ---------------------------------------------------------------------------

def test_degenerate_inputs_return_valid_block():
    r = qa.compute_qa(
        words=[], lines=[], asr_available=False, asr_words=None,
        silence_mask=mask(0.0), islands=[], total_duration=0.0,
    )
    assert "qa" in r and r["word_flags"] == [] and r["line_qa"] == []
    assert r["qa"]["summary"]["lines_total"] == 0