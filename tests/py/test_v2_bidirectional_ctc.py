import torch

from align_v2.ctc_engine import align_global_words_bidirectional


def _make_lattice(T: int, vocab: int, events: list[tuple[int, list[int], float]]) -> torch.Tensor:
    """Create synthetic log_probs (T, vocab) with blank=0, star=1, and token spikes."""
    lp = torch.full((T, vocab), -8.0, dtype=torch.float32)
    lp[:, 0] = -0.05  # blank dominant
    for start_f, toks, score in events:
        for i, tok in enumerate(toks):
            f = start_f + i
            if 0 <= f < T:
                lp[f, 0] = -4.0
                lp[f, tok] = score
    return lp - torch.logsumexp(lp, dim=-1, keepdim=True)


def test_bidirectional_agrees_on_clean_utterance():
    # Words: [2,3] at frame 10, [4,5] at frame 30
    lp = _make_lattice(50, 8, [(10, [2, 3], -0.05), (30, [4, 5], -0.05)])
    res = align_global_words_bidirectional(lp, [[2, 3], [4, 5]], blank_id=0, star_id=1, sec_per_frame=0.02)
    assert len(res) == 2
    assert not res[0].discrepancy
    assert not res[1].discrepancy
    assert 9 <= res[0].posterior.start_frame <= 11
    assert 29 <= res[1].posterior.start_frame <= 31


def test_bidirectional_detects_early_echo_discrepancy():
    # Early weak echo of word [2,3] at frame 5, real strong vocal [2,3] at frame 80, followed by [4,5] at frame 90.
    # Backward pass is anchored from the end ([4,5] at 90) and locks onto frame 80.
    lp = _make_lattice(110, 8, [(5, [2, 3], -1.2), (80, [2, 3], -0.02), (90, [4, 5], -0.02)])
    res = align_global_words_bidirectional(lp, [[2, 3], [4, 5]], blank_id=0, star_id=1, sec_per_frame=0.02)
    assert len(res) == 2
    # Backward pass must land near frame 80
    assert 78 <= res[0].backward.start_frame <= 82
    assert 88 <= res[1].backward.start_frame <= 92
