"""R20 Phase 2: echo/tail classification (align_v2/echo_model.py).

Synthetic unit tests for the geometry-based classifier. The measured
signature (PaoPao forensics 2026-12-22/23): vocal_event = lead >= 1.6x
(the F1 snap floor, reused); echo_tail = lead sub-floor + a primary vocal
ended <= 1.0s before the run; everything else = unclassified (floors
handle it - e.g. PaoPao 198.76, which is NOT an echo under any honest
definition: lead 1.37-1.47x, 22s after the previous vocal end). The real
stem acceptance cases (85.20 / 198.76 / 417-425 / espejo tail) are
validated in the golden validation script, not here.
"""

from __future__ import annotations

import numpy as np

from src.align_v2.echo_model import classify_run

SR = 16000
MED = 0.01  # amp 0.05 = 5.0x, amp 0.016 = 1.6x, amp 0.005 = 0.5x


def sig(spans, total=60.0, amp=0.05, base=0.001):
    s = np.full(int(total * SR), base, dtype=np.float32)
    for a, b in spans:
        s[int(a * SR):int(b * SR)] = amp
    return s


def run(words=None, **kw):
    lead = kw["lead"]
    back = kw.get("back", sig([]))
    return classify_run(lead, SR, MED, back, SR, MED, kw["t0"], kw["t1"])


def test_strong_lead_run_is_vocal_event():
    lead = sig([(10.0, 14.0), (20.0, 23.5)], amp=0.05)  # 5.0x
    back = sig([(20.0, 23.5)], amp=0.03)
    r = run(lead=lead, back=back, t0=20.0, t1=23.5)
    assert r["class"] == "vocal_event"
    assert r["lead_r"] >= 1.6


def test_flush_adlib_after_vocal_is_vocal_not_echo():
    # PaoPao 85.20 class: starts 0.04s after the previous vocal ends but
    # carries lead 2.03x - a NEW vocal event, never an echo.
    lead = sig([(10.0, 14.0)], amp=0.05)          # primary ends 14.0
    lead[int(14.04 * SR):int(17.4 * SR)] = 0.0203  # 2.03x ad-lib, flush
    back = sig([(14.04, 17.4)], amp=0.035)
    r = run(lead=lead, back=back, t0=14.04, t1=17.4)
    assert r["class"] == "vocal_event"


def test_subfloor_run_trailing_a_vocal_is_echo_tail():
    # PaoPao 417-425 / espejo class: lead falls sub-floor immediately
    # after a vocal, backing carries the tail.
    lead = sig([(10.0, 14.0)], amp=0.05)           # primary 10-14 (5.0x)
    back = sig([(10.0, 17.0)], amp=0.03)           # backing swells through the tail
    r = run(lead=lead, back=back, t0=14.1, t1=17.0)  # lead 0.1x from 14.04 on
    assert r["class"] == "echo_tail"
    assert r["primary_gap_sec"] is not None and r["primary_gap_sec"] <= 1.0


def test_subfloor_run_with_no_primary_nearby_is_unclassified():
    # PaoPao 198.76 class: mid-void material, 22s after the previous vocal.
    lead = sig([(10.0, 12.0)], amp=0.05)           # primary long gone
    lead[int(34.0 * SR):int(37.6 * SR)] = 0.014    # 1.4x void-region blob
    back = sig([(34.0, 37.6)], amp=0.023)
    r = run(lead=lead, back=back, t0=34.0, t1=37.6)
    assert r["class"] == "unclassified"
    assert r["primary_end"] is None


def test_vocal_ended_beyond_contiguous_window_is_unclassified():
    lead = sig([(10.0, 14.0)], amp=0.05)
    lead[int(19.0 * SR):int(22.0 * SR)] = 0.012    # 1.2x, 5s after primary
    back = sig([(19.0, 22.0)], amp=0.026)
    r = run(lead=lead, back=back, t0=19.0, t1=22.0)
    assert r["class"] == "unclassified"  # gap 5.0s > 1.0s contiguous window


def test_phrase_tail_dip_does_not_break_echo_contiguity():
    # A phrase whose final ~1s dips sub-floor still counts as the primary
    # for a tail starting at the dip's end (lookback hunts the last >=
    # floor window, not the literal last sample).
    lead = sig([(10.0, 13.0)], amp=0.05)           # vocal body 10-13
    lead[int(13.0 * SR):int(14.0 * SR)] = 0.005    # 1s dip before the tail
    back = sig([(10.0, 17.0)], amp=0.03)
    r = run(lead=lead, back=back, t0=14.0, t1=17.0)
    assert r["class"] == "echo_tail"
