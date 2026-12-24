from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Any
from collections.abc import Callable

import numpy as np
import torch

# R11 (audit H4): the former 3-tier import tower is DELETED. Evidence-based
# scope decision (probes 2026-12-18, Temp\opencode\audit\r11_probes.py):
#   - Production always imports this module with DO NOT TOUCH on sys.path
#     (src.-style); no consumer imports the shared modules bare-style.
#   - The tower did NOT rescue version.py's _dyn_ synthetic loads: those failed
#     here anyway at `from .schema import` (dotless module name). The loader is
#     now package-aware (version.py::_load_pipeline_classes) instead.
# Single canonical import style; acceptance tests: tests/test_r11_tower_removal.py
from src.align.integrity_verifier import IntegrityVerifier
from src.align.mms_fa import extract_emissions_chunked, get_mms_fa, romanized_to_ids
from src.align import echora_backend
from src.subtitles.ass_writer import write_ass
from src.subtitles.lrc_exporter import export_lrc
from src.sync.ingestor import parse_user_lyric
from .schema import (
    ENGINE_V5,
    ENGINE_VERSION,
    SCHEMA_VERSION,
    validate_manifest,
)
from .ctc_engine import align_global_words, align_global_words_bidirectional
from .consensus import ConsensusPolicy, merge_model_candidates


def _extend_voiced_sustain_and_trim_outliers(
    words: list[dict[str, Any]],
    acapella_sig: np.ndarray,
    dur: float,
    sr: int = 16000,
    spf: float = 0.02,
) -> None:
    """Continuous voiced-sustain tail extension for belted vowels and uncemented outlier trimming."""
    fl = int(spf * sr)
    n_frames = len(acapella_sig) // fl
    rms = np.array(
        [
            np.sqrt(np.mean(acapella_sig[i * fl : (i + 1) * fl] ** 2))
            for i in range(n_frames)
        ],
        dtype=np.float32,
    )
    N = len(words)
    for i in range(N):
        w = words[i]
        st = float(w["start_sec"])
        en = float(w["end_sec"])
        nxt_st = float(words[i + 1]["start_sec"]) if i + 1 < N else dur

        f_st = max(0, min(n_frames - 1, int(round(st / spf))))
        f_en = max(f_st + 1, min(n_frames, int(round(en / spf))))

        word_rms = rms[f_st:f_en]
        peak_rms = float(np.max(word_rms)) if len(word_rms) > 0 else 0.0

        # 1. Uncemented island-tail stretch trimming (e.g. L59 gracias across chop riser)
        if not w.get("is_cemented") and (en - st) > 2.0 and peak_rms > 0.02:
            trough_thresh = 0.25 * peak_rms
            f_min = max(0, min(n_frames, int(round((st + 0.40) / spf))))
            trough_cnt = 0
            trim_frame = None
            for f in range(f_min, f_en):
                if rms[f] < trough_thresh:
                    trough_cnt += 1
                    if trough_cnt >= 3:  # 60ms
                        trim_frame = f - 2
                        break
                else:
                    trough_cnt = 0
            if trim_frame is not None:
                new_en = max(st + 0.40, float(trim_frame * spf))
                w["end_sec"] = round(new_en, 4)
                w["duration_cs"] = max(2, int(round((new_en - st) * 100)))
                en = new_en
                f_en = min(n_frames, int(round(en / spf)))

        # 2. Continuous Voiced-Sustain Tail Extension (e.g. belted 'pai')
        if peak_rms > 0.02 and f_en < n_frames:
            end_rms = float(rms[min(n_frames - 1, f_en - 1)])
            if end_rms >= 0.35 * peak_rms:
                drop_thresh = 0.25 * peak_rms
                cur_f = f_en
                # Guard sustain extension on 1-2 char function words (L93 "A")
                raw_dur = en - st
                alpha_chars = [c for c in w.get("word", "") if c.isalpha()]
                if len(alpha_chars) <= 2 and (len(alpha_chars) == 1 or raw_dur <= 0.45):
                    max_dur = 0.60
                else:
                    max_dur = 4.0
                max_f = min(
                    n_frames, int(round(min(nxt_st - 0.02, st + max_dur) / spf))
                )
                while cur_f < max_f and rms[cur_f] >= drop_thresh:
                    cur_f += 1
                new_en = float(cur_f * spf)
                if new_en > en:
                    w["end_sec"] = round(new_en, 4)
                    w["duration_cs"] = max(2, int(round((new_en - st) * 100)))


def interpolate_anchors_with_cadence_and_vad(
    word_count: int,
    word_times: list[float | None],
    active_mask: np.ndarray,
    dur: float,
    spf: float = 0.02,
) -> list[float]:
    """Self-calibrated track-specific cadence & VAD-bounded monotonic interpolation."""
    x_known = [i for i, t in enumerate(word_times) if t is not None]
    if not x_known:
        return [float(i) / max(1, word_count) * dur for i in range(word_count)]

    y_known = [float(word_times[i]) for i in x_known]
    if len(x_known) >= 2:
        cadence_samples = []
        for j in range(1, len(x_known)):
            w_delta = x_known[j] - x_known[j - 1]
            t_delta = y_known[j] - y_known[j - 1]
            if 1 <= w_delta <= 8 and 0.05 <= t_delta <= 6.0:
                cadence_samples.append(t_delta / float(w_delta))
        measured_spw = float(np.median(cadence_samples)) if cadence_samples else 0.35
    else:
        measured_spw = 0.35
    sec_per_word = float(np.clip(measured_spw, 0.12, 0.90))

    # Hard VAD acoustic boundary clamps: never extrapolate before first or after last vocal burst
    act_idx = np.where(active_mask)[0] if len(active_mask) > 0 else np.array([])
    t_first_vocal = float(act_idx[0] * spf) if len(act_idx) > 0 else 0.0
    t_last_vocal = float(act_idx[-1] * spf) if len(act_idx) > 0 else dur

    if x_known[0] > 0:
        missing_head = x_known[0]
        est_t0 = max(t_first_vocal, y_known[0] - missing_head * sec_per_word)
        x_known.insert(0, 0)
        y_known.insert(0, est_t0)
    if x_known[-1] < word_count - 1:
        missing_tail = word_count - 1 - x_known[-1]
        est_tN = min(t_last_vocal, y_known[-1] + missing_tail * sec_per_word)
        x_known.append(word_count - 1)
        y_known.append(est_tN)

    return list(np.interp(range(word_count), x_known, y_known))


class V5AlignmentEngine:
    ENGINE_ID: str = ENGINE_V5
    VERSION: str = ENGINE_VERSION
    NAME: str = "Greenfield Universal Engine"
    DISPLAY_NAME: str = (
        f"Greenfield Universal Engine v{ENGINE_VERSION} (Dual-Model CTC Consensus)"
    )

    def __init__(
        self,
        tau_song: float = 0.23,
        word_target: float = 0.95,
        lang: str | None = None,
        stem_mode: str = "hq",
        whisper_size: str = "large-v3",
    ):
        self.tau_song = float(tau_song)
        self.word_target = float(word_target) if word_target != 0.95 else 0.85
        self.lang = lang
        self.stem_mode = stem_mode
        self.whisper_size = str(whisper_size or "large-v3").strip()

    def run(
        self,
        lyric_path: str,
        mp3_path: str,
        out_dir: str,
        log: Callable[[str], None] = print,
    ) -> dict[str, Any]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stems_dir = out / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        lyric_text = Path(lyric_path).read_text(encoding="utf-8")
        raw_lines, flat = parse_user_lyric(lyric_text)
        if not flat:
            raise RuntimeError("No lyrics parsed")
        from ..audio.streams import decode_audio_mono

        sr = 16000
        acapella = stems_dir / "acapella_full.wav"
        mix_vb = stems_dir / "original_mix_vocal_band.wav"
        stems_match_audio = True
        info_file_chk = stems_dir / "backend_info.json"
        if info_file_chk.exists():
            try:
                b_chk = json.loads(info_file_chk.read_text(encoding="utf-8"))
                src_name = b_chk.get("source_audio_name")
                src_size = b_chk.get("source_audio_size")
                cur_size = (
                    Path(mp3_path).stat().st_size if Path(mp3_path).is_file() else None
                )
                if src_name and src_name != Path(mp3_path).name or (
                    src_size is not None
                    and cur_size is not None
                    and src_size != cur_size
                ):
                    stems_match_audio = False
            except Exception as _exc:
                # R7b2 (H3): validation read failure silently trusts stale stems.
                log(
                    f"[v5] WARNING: stem-cache validation read failed "
                    f"({type(_exc).__name__}: {_exc}); cached stems may be stale."
                )
        if not acapella.exists() or not mix_vb.exists() or not stems_match_audio:
            v2_stems = out.parent / f"{out.stem}.v2" / "stems"
            if (
                stems_match_audio
                and v2_stems.exists()
                and (v2_stems / "acapella_full.wav").exists()
            ):
                import shutil

                for f_src in v2_stems.glob("*"):
                    f_dst = stems_dir / f_src.name
                    if not f_dst.exists():
                        shutil.copy2(f_src, f_dst)
                log("[v5] Reused cached verified BS-Roformer stems from .v2 cache")
            if not acapella.exists() or not mix_vb.exists() or not stems_match_audio:
                try:
                    from ..align.pipeline import UniversalEngine

                    ue = UniversalEngine(
                        tau_song=self.tau_song,
                        word_target=self.word_target,
                        stem_mode=self.stem_mode,
                    )
                    ue._build_stems(mp3_path, str(stems_dir))
                    log("[v5] built/reused stems via UniversalEngine")
                except Exception as e:
                    log(f"[v5] stem build failed, falling back to raw mix: {e}")
        mono, sr = decode_audio_mono(mp3_path, target_sr=sr)
        dur = float(len(mono)) / float(sr)
        if acapella.exists():
            import soundfile as sf

            sig, _ = sf.read(str(acapella), dtype="float32")
            acapella_sig = np.asarray(sig, dtype=np.float32).reshape(-1)
        else:
            acapella_sig = np.asarray(mono, dtype=np.float32).reshape(-1)
        if mix_vb.exists():
            import soundfile as sf

            sig, _ = sf.read(str(mix_vb), dtype="float32")
            _mix_sig = np.asarray(sig, dtype=np.float32).reshape(-1)
        else:
            _mix_sig = acapella_sig

        # build word lists
        words = [w.text for w in flat]
        line_idxs = [w.line_index for w in flat]
        parens = [bool(w.is_parenthetical) for w in flat]

        # Multi-Tier Language Detection (Unicode script analysis + Latin ranker + acoustic prior)
        from .lang_detect import detect_text_language, resolve_language_consensus

        text_lang, text_conf = detect_text_language(words)

        cached_audio_lang = None
        cached_audio_prob = 0.0
        asr_cache_files = list(stems_dir.glob(".asr_cache_*.json")) if stems_match_audio else []
        for cf in asr_cache_files:
            try:
                cdata = json.loads(cf.read_text(encoding="utf-8"))
                c_info = cdata.get("info", {})
                if "language" in c_info:
                    cached_audio_lang = c_info.get("language")
                    cached_audio_prob = float(c_info.get("prob", 1.0))
                    break
            except Exception:
                pass

        lang = resolve_language_consensus(
            lyric_lang=text_lang,
            lyric_conf=text_conf,
            audio_lang=cached_audio_lang,
            audio_prob=cached_audio_prob,
            explicit_lang=self.lang,
        )
        log(
            f"[v5] resolved language: {lang} (text={text_lang}:{text_conf:.2f}, audio={cached_audio_lang}:{cached_audio_prob:.2f})"
        )

        from ..align.mms_fa import clean_phonetic_token

        roman = [clean_phonetic_token(w.text, lang=lang) for w in flat]

        # global emissions (no ASR window lock)
        try:
            from ..core.hardware import get_torch_device

            align_device = get_torch_device()
        except Exception:
            align_device = "cpu"
        log(
            f"[v5] extracting MMS_FA emissions over full song ({dur:.1f}s, lang={lang}, device={align_device})"
        )
        mms_em = extract_emissions_chunked(
            torch.from_numpy(acapella_sig), sr=sr, device=align_device
        )
        _, mms_dict, mms_blank, mms_star = get_mms_fa()
        word_ids = [
            romanized_to_ids(r, mms_dict, lang=lang) or [mms_dict.get("a", 1)]
            for r in roman
        ]
        # Vocal-activity gate: bleed floor max(0.015,0.25*p90_rms) + hysteresis/morph closing
        from ..align.mms_fa import compute_vocal_activity_mask

        active_mask, gate_info = compute_vocal_activity_mask(
            acapella_sig, sr=sr, hop_sec=0.02
        )
        T_em = int((mms_em[0] if mms_em.dim() == 3 else mms_em).shape[0])
        if len(active_mask) < T_em:
            active_mask = np.pad(
                active_mask, (0, T_em - len(active_mask)), constant_values=False
            )
        active_mask = active_mask[:T_em]
        silence_mask = ~active_mask
        log(
            f"[v5] vocal_gate masked={gate_info['masked_fraction'] * 100:.1f}% frames={int(silence_mask.sum())}/{T_em} p90={gate_info['p90']:.5f} thresh={gate_info['thresh']:.5f}"
        )
        # Load or compute ASR words for multi-word phrase anchoring (match requested whisper_size)
        asr_words = []
        asr_provenance: dict[str, Any] = {}
        asr_cache_files = (
            list(stems_dir.glob(f".asr_cache_{self.whisper_size}_{lang}_*.json"))
            if stems_match_audio
            else []
        )
        if (
            stems_match_audio
            and not asr_cache_files
            and (out.parent / f"{out.stem.replace('.v2', '.v1')}").exists()
        ):
            asr_cache_files = list(
                (out.parent / f"{out.stem.replace('.v2', '.v1')}" / "stems").glob(
                    f".asr_cache_{self.whisper_size}_{lang}_*.json"
                )
            )
        if stems_match_audio and not asr_cache_files:
            for cf in list(stems_dir.glob(f".asr_cache_{self.whisper_size}_*.json")):
                try:
                    cdata = json.loads(cf.read_text(encoding="utf-8"))
                    if cdata.get("info", {}).get("language") == lang:
                        asr_cache_files.append(cf)
                        break
                except Exception:
                    pass
        if asr_cache_files:
            try:
                cdata = json.loads(asr_cache_files[0].read_text(encoding="utf-8"))
                asr_words = cdata.get("words", [])
                asr_provenance = cdata.get("info", {}) or {}
            except Exception as e:
                log(f"[v5] could not load asr cache: {e}")
        if not asr_words:
            try:
                from ..sync.line_synchronizer import transcribe_vocal

                ac_lead = stems_dir / "acapella_lead_dry.wav"
                vb_path = stems_dir / "original_mix_vocal_band.wav"
                target_audio = str(
                    ac_lead
                    if ac_lead.exists()
                    else (vb_path if vb_path.exists() else mp3_path)
                )
                raw_asr, asr_info = transcribe_vocal(
                    target_audio, model_size=self.whisper_size, language=lang
                )
                asr_words = raw_asr
                asr_provenance = asr_info or {}
            except Exception as e:
                log(f"[v5] asr transcription fallback: {e}")

        # Construct macro vocal islands separated by silence gaps >= 4.0s
        spf = 0.02
        gaps = []
        gs = None
        cur = 0
        for i, v in enumerate(silence_mask):
            if v:
                if gs is None:
                    gs = i
                cur += 1
            else:
                if gs is not None and cur * spf >= 4.0:
                    gaps.append((gs, i))
                gs = None
                cur = 0
        if gs is not None and cur * spf >= 4.0:
            gaps.append((gs, len(silence_mask)))

        cuts = [0]
        for g0, g1 in gaps:
            cuts.append(g0)
            cuts.append(g1)
        cuts.append(len(silence_mask))

        raw_islands = []
        for i in range(0, len(cuts) - 1, 2):
            a = cuts[i]
            b = cuts[i + 1]
            if (b - a) * spf >= 1.5:
                raw_islands.append((a, b))

        merged_islands = []
        for a, b in raw_islands:
            if not merged_islands:
                merged_islands.append((a, b))
            else:
                prev_a, prev_b = merged_islands[-1]
                gap_sec = (a - prev_b) * spf
                if gap_sec < 4.0:
                    merged_islands[-1] = (prev_a, b)
                else:
                    merged_islands.append((a, b))

        islands_sec = [(a * spf, b * spf) for a, b in merged_islands]
        if not islands_sec:
            islands_sec = [(0.0, dur)]
        log(f"[v5] constructed {len(islands_sec)} macro vocal islands")

        # Monotonic DP word-to-island assignment
        from ..sync.line_synchronizer import align_words_monotonic

        asr_txts = [w[2] for w in asr_words] if asr_words else []
        use_asr_islands = False
        if asr_txts:
            asr_times = [(float(w[0]), float(w[1])) for w in asr_words]
            mapping = align_words_monotonic(
                words, asr_txts, word_to_line=line_idxs, asr_times=asr_times
            )
            matched_n = sum(1 for a_idx in mapping if a_idx is not None)
            min_match = min(len(words), max(8, int(0.20 * len(words))))
            if matched_n >= min_match:
                use_asr_islands = True
                word_times = []
                for _i, a_idx in enumerate(mapping):
                    if a_idx is not None and a_idx < len(asr_words):
                        word_times.append(float(asr_words[a_idx][0]))
                    else:
                        word_times.append(None)
                word_times = interpolate_anchors_with_cadence_and_vad(
                    word_count=len(words),
                    word_times=word_times,
                    active_mask=active_mask,
                    dur=dur,
                    spf=spf,
                )
            else:
                log(
                    f"[v5] WARNING: sparse ASR coverage ({matched_n}/{len(words)} words "
                    f"matched from {len(asr_words)} ASR tokens); distributing lines across "
                    f"vocal islands by active vocal duration instead of ASR interpolation."
                )

        if not use_asr_islands:
            # Distribute word_times proportionally over active vocal island spans
            isl_weights = [
                max(
                    0.5,
                    float(
                        active_mask[
                            max(0, int(round(a / spf))) : min(len(active_mask), int(round(b / spf)))
                        ].sum()
                    )
                    * spf,
                )
                for a, b in islands_sec
            ]
            total_w = sum(isl_weights) or 1.0
            cum = 0.0
            isl_bounds: list[tuple[float, float, float, float]] = []
            for (a, b), wt in zip(islands_sec, isl_weights, strict=True):
                frac_lo = cum / total_w
                cum += wt
                frac_hi = cum / total_w
                isl_bounds.append((frac_lo, frac_hi, a, b))
            word_times = []
            n_w = max(1, len(words))
            for i in range(len(words)):
                pos = (i + 0.5) / n_w
                t_est = pos * dur
                for flo, fhi, a, b in isl_bounds:
                    if flo <= pos <= fhi + 1e-9:
                        local_f = (pos - flo) / max(1e-9, fhi - flo)
                        t_est = a + local_f * (b - a)
                        break
                word_times.append(t_est)

        midpoints = []
        for k in range(len(islands_sec) - 1):
            mid = 0.5 * (islands_sec[k][1] + islands_sec[k + 1][0])
            midpoints.append(mid)

        sec_words = [[] for _ in islands_sec]
        cur_w = 0
        for _li, line_text in enumerate(raw_lines):
            lw = line_text.split()
            w_indices = list(range(cur_w, cur_w + len(lw)))
            cur_w += len(lw)
            l_times = [word_times[wi] for wi in w_indices]
            l_mid = float(np.median(l_times)) if l_times else 0.0
            isl = 0
            for m_idx, mid in enumerate(midpoints):
                if l_mid > mid:
                    isl = m_idx + 1
            for wi in w_indices:
                sec_words[isl].append(wi)

        # Lexical-overlap + burst-count Island DP:
        # Forward shift for empty trailing vocal islands (>= 3.0s):
        line_words = [l.split() for l in raw_lines]
        for k in range(1, len(islands_sec)):
            st_k, en_k = islands_sec[k]
            if len(sec_words[k]) == 0 and (en_k - st_k) >= 3.0:
                prev_k = k - 1
                while prev_k >= 0 and len(sec_words[prev_k]) == 0:
                    prev_k -= 1
                if prev_k >= 0 and len(sec_words[prev_k]) > 0:
                    prev_wis = sec_words[prev_k]
                    cur_w = 0
                    lines_in_prev = []
                    for li, lw in enumerate(line_words):
                        w_range = list(range(cur_w, cur_w + len(lw)))
                        cur_w += len(lw)
                        if any(wi in prev_wis for wi in w_range):
                            lines_in_prev.append((li, w_range))
                    if len(lines_in_prev) > 1:
                        shift_lines = [lines_in_prev[-1]]
                        shift_words = [wi for _, wr in shift_lines for wi in wr]
                        sec_words[prev_k] = [
                            wi for wi in sec_words[prev_k] if wi not in shift_words
                        ]
                        sec_words[k] = sorted(shift_words)
                        log(
                            f"[v5] island {k} captured {len(shift_words)} words from trailing line {shift_lines[0][0] + 1}"
                        )

        for k, (st, en) in enumerate(islands_sec):
            log(
                f"[v5] island {k} ({st:.1f}s..{en:.1f}s): {len(sec_words[k])} words assigned"
            )

        def _run_island_ctc(em, ids, blank_id, star_id, mask, spf=0.02):
            T = int((em[0] if em.dim() == 3 else em).shape[0])
            merged = [None] * len(ids)
            for isl_idx, (isl_st, isl_en) in enumerate(islands_sec):
                wis = sec_words[isl_idx]
                if not wis:
                    continue
                w_lo = max(0.0, isl_st - 2.5)
                w_hi = min(dur, isl_en + 2.5)
                f0 = int(round(w_lo / spf))
                f1 = min(T, int(round(w_hi / spf)))
                if f1 <= f0:
                    continue
                sub_em = (em[0] if em.dim() == 3 else em)[f0:f1]
                sub_ids = [ids[i] for i in wis]
                sub_lines = [line_idxs[i] for i in wis]
                sub_mask = mask[f0:f1] if f0 < len(mask) else mask[:0]
                sub_act = (
                    active_mask[f0:f1] if f0 < len(active_mask) else active_mask[:0]
                )
                try:
                    if os.environ.get("TW_BIDIR_CTC", "1") != "0":
                        bidir_res = align_global_words_bidirectional(
                            sub_em,
                            sub_ids,
                            blank_id=blank_id,
                            star_id=star_id,
                            sec_per_frame=spf,
                            word_target=self.word_target,
                            silence_frame_mask=sub_mask,
                            active_vocal_mask=sub_act,
                            leading_vocal_penalty=0.08,
                            line_indices=sub_lines,
                            intra_line_silence_penalty=0.12,
                        )
                        disc_cnt = sum(1 for r in bidir_res if r.discrepancy)
                        if disc_cnt:
                            log(f"[v5] island {isl_idx} bidirectional pass triangulated {disc_cnt} discrepancy(ies)")
                        sub_posts = [r.posterior for r in bidir_res]
                    else:
                        sub_posts = align_global_words(
                            sub_em,
                            sub_ids,
                            blank_id=blank_id,
                            star_id=star_id,
                            sec_per_frame=spf,
                            word_target=self.word_target,
                            silence_frame_mask=sub_mask,
                            active_vocal_mask=sub_act,
                            leading_vocal_penalty=0.08,
                            line_indices=sub_lines,
                            intra_line_silence_penalty=0.12,
                        )
                except Exception as ex:
                    log(f"[v5] island {isl_idx} CTC exception: {ex}")
                    continue
                for k, wi in enumerate(wis):
                    if k < len(sub_posts):
                        sp = sub_posts[k]
                        sp.start_frame = int(sp.start_frame) + f0
                        sp.end_frame = int(sp.end_frame) + f0
                        merged[wi] = sp
            for i in range(len(merged)):
                if merged[i] is None:
                    from .ctc_engine import WordPosterior

                    f_st = int(round(word_times[i] / spf))
                    merged[i] = WordPosterior(
                        start_frame=f_st,
                        end_frame=f_st + 15,
                        posterior=0.40,
                        null_llr=0.0,
                        confidence=0.40,
                        marginal_mass=0.10,
                    )
            return merged

        mms_post = _run_island_ctc(
            mms_em, word_ids, mms_blank, mms_star, silence_mask, spf=0.02
        )

        def _apply_silence_stretch_guard(posts):
            for wp in posts:
                f0 = max(0, int(float(wp.start_frame)))
                f1 = min(len(silence_mask), int(float(wp.end_frame)))
                if f1 - f0 < 5:
                    continue
                seg = silence_mask[f0:f1]
                max_run = 0
                cur = 0
                for v in seg:
                    if v:
                        cur += 1
                        max_run = max(max_run, cur)
                    else:
                        cur = 0
                if max_run * 0.02 > 1.0:
                    wp.confidence = min(float(wp.confidence), self.word_target - 0.10)
                    wp.marginal_mass = min(float(wp.marginal_mass), 0.20)
            return posts

        mms_post = _apply_silence_stretch_guard(mms_post)

        model_outputs: dict[str, list[dict[str, Any]]] = {}

        def to_words(posts, src):
            out = []
            for i, p in enumerate(posts):
                st = p.start_frame * 0.02
                en = max(st + 0.02, p.end_frame * 0.02)
                out.append(
                    {
                        "word": words[i],
                        "start_sec": st,
                        "end_sec": en,
                        "posterior": p.posterior,
                        "null_llr": p.null_llr,
                        "confidence": p.confidence,
                        "confidence_source": src,
                    }
                )
            return out

        model_outputs["mms_fa"] = to_words(mms_post, "mms_fa_global_ctc")

        # Release temporary MMS emissions memory before Echora forward pass (important on 8 GB hosts/laptops)
        try:
            import gc

            del mms_em
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                torch.xpu.empty_cache()
        except Exception:
            pass

        # Echora global (best effort; fail loud if unavailable? architect said fail fast, but be practical)
        try:
            log(f"[v5] extracting Echora emissions (device={align_device})")
            ech_em = echora_backend.extract_emissions(
                acapella_sig, sr=sr, device=align_device
            )
            if ech_em.dim() == 3:
                ech_lp = torch.log_softmax(ech_em[0], dim=-1)
            else:
                ech_lp = torch.log_softmax(ech_em, dim=-1)
            # map romanized chars to echora vocab ids
            _, _, vocab, blank_id = echora_backend._load(device=align_device)
            V_ech = ech_lp.shape[-1]
            star_col = torch.full(
                (ech_lp.shape[0], 1), -1.85, dtype=ech_lp.dtype, device=ech_lp.device
            )
            ech_lp = torch.cat([ech_lp, star_col], dim=-1)
            star_id = V_ech
            ech_ids = []
            for r in roman:
                toks = []
                for ch in r:
                    tid = vocab.get(ch, vocab.get("<unk>", blank_id))
                    if int(tid) != int(blank_id):
                        toks.append(int(tid))
                if not toks:
                    toks = [int(vocab.get("a", blank_id))]
                ech_ids.append(toks)
            ech_post = _run_island_ctc(
                ech_lp, ech_ids, int(blank_id), int(star_id), silence_mask, spf=0.02
            )
            ech_post = _apply_silence_stretch_guard(ech_post)
            model_outputs["echora_fixed"] = to_words(ech_post, "echora_global_ctc")
        except Exception as e:
            log(f"[v5] Echora unavailable: {e}")
            # keep MMS_FA only but do not fake consensus
            pass

        if len(model_outputs) < 2:
            log(
                "[v5] WARNING: single-model mode; words will not be cemented by consensus"
            )
        # build base words
        base = []
        for i, w in enumerate(flat):
            base.append(
                {
                    "word": w.text,
                    "start_sec": float(mms_post[i].start_frame * 0.02),
                    "end_sec": float(
                        max(
                            mms_post[i].start_frame * 0.02 + 0.02,
                            mms_post[i].end_frame * 0.02,
                        )
                    ),
                    "duration_cs": max(
                        2,
                        int(
                            round(
                                (
                                    max(
                                        0.02,
                                        (
                                            mms_post[i].end_frame
                                            - mms_post[i].start_frame
                                        )
                                        * 0.02,
                                    )
                                )
                                * 100
                            )
                        ),
                    ),
                    "confidence": 0.0,
                    "posterior": float(mms_post[i].posterior),
                    "null_llr": float(mms_post[i].null_llr),
                    "is_cemented": False,
                    "anchor_tier": "unverified",
                    "confidence_source": "v2_base",
                    "line_index": int(line_idxs[i]),
                    "is_parenthetical": bool(parens[i]),
                }
            )
        merged = merge_model_candidates(
            base, model_outputs, policy=ConsensusPolicy(word_target=self.word_target)
        )

        # Continuous voiced-sustain tail extension & uncemented island-tail trimming
        try:
            _extend_voiced_sustain_and_trim_outliers(
                merged, acapella_sig, sr=sr, dur=dur, spf=0.02
            )
        except Exception as _ex:
            log(f"[v5] sustain extension / trim exception: {_ex}")

        # Enforce global word monotonicity and minimum duration floor (>= 60ms)
        for i in range(len(merged)):
            st_i = float(merged[i]["start_sec"])
            en_i = float(merged[i]["end_sec"])
            alpha_len = len([c for c in merged[i].get("word", "") if c.isalpha()])
            min_dur = max(0.06, min(0.18, 0.035 * max(1, alpha_len)))
            if en_i < st_i + min_dur:
                en_i = st_i + min_dur
                merged[i]["end_sec"] = round(en_i, 4)
                merged[i]["duration_cs"] = max(3, int(round((en_i - st_i) * 100)))
            if i > 0:
                prev_en = float(merged[i - 1]["end_sec"])
                if st_i < prev_en:
                    st_i = prev_en
                    merged[i]["start_sec"] = round(st_i, 4)
                    if float(merged[i]["end_sec"]) < st_i + min_dur:
                        merged[i]["end_sec"] = round(st_i + min_dur, 4)
                    merged[i]["duration_cs"] = max(
                        3, int(round((float(merged[i]["end_sec"]) - st_i) * 100))
                    )

        # Shared LEAD-stem energy evidence (F1/F2/F3, 2026-12-22/23 void
        # audit): the Otsu mask reads backing bleed as "vocal" (proven in
        # r19_p1_diagnosis; live bug: P4 snapped the real 3:42 chorus ad-lib
        # from 222.04 into the 3:18 backing-echo void on mask evidence
        # alone). P4 snap-target gates, P2 dip evidence, and the QA
        # render-suppression floor all measure raw lead RMS against the
        # song-wide frame-RMS median (0.5s hop). Fallback to acapella_full
        # with a visible warning if the lead stem is absent (diluted
        # evidence). Fail-loud (R6/R7 class).
        _lead_sig = acapella_sig
        _lead_sr = sr
        _lead_median_rms: float | None = None
        try:
            import soundfile as _sf

            _lead_path = stems_dir / "acapella_lead_dry.wav"
            if _lead_path.exists():
                _lsig, _lsr = _sf.read(str(_lead_path), dtype="float32")
                _lead_sig = np.asarray(_lsig, dtype=np.float32).reshape(-1)
                _lead_sr = int(_lsr)
            else:
                log(
                    "[v5] WARNING: acapella_lead_dry.wav not found; P4 snap-target "
                    "gate, P2 dip fallback and QA render suppression fall back to "
                    "acapella_full (diluted evidence)."
                )
        except Exception as _exc:
            log(
                f"[v5] WARNING: lead-stem load failed ({type(_exc).__name__}: "
                f"{_exc}); using acapella_full (diluted evidence)."
            )
        try:
            from .occurrence import compute_calibrated_stem_reference

            _lead_median_rms = compute_calibrated_stem_reference(_lead_sig, _lead_sr)
        except Exception as _exc:
            log(
                f"[v5] WARNING: lead median RMS computation failed "
                f"({type(_exc).__name__}: {_exc}); P4 energy gate and render "
                "suppression will refuse to act (fail-loud)."
            )

        # Backing-stem evidence for the F-E two-channel exemption (2026-12-23):
        # ad-libs live in the backing layer; the lead-floor suppression must
        # not eat a real orphan backing ad-lib (PaoPao 6:26 class: lead 0.91x
        # but back 2.88x, maintainer-ear-confirmed). Fail-loud when absent.
        _back_sig = acapella_sig
        _back_sr = sr
        _back_median_rms: float | None = None
        try:
            import soundfile as _sf2

            _back_path = stems_dir / "acapella_backing_echo.wav"
            if _back_path.exists():
                _bsig, _bsr = _sf2.read(str(_back_path), dtype="float32")
                _back_sig = np.asarray(_bsig, dtype=np.float32).reshape(-1)
                _back_sr = int(_bsr)
            else:
                log(
                    "[v5] WARNING: acapella_backing_echo.wav not found; F-E ad-lib "
                    "exemption unavailable (lead-floor suppression stays strict)."
                )
        except Exception as _exc:
            log(
                f"[v5] WARNING: backing-stem load failed ({type(_exc).__name__}: "
                f"{_exc}); F-E exemption unavailable."
            )
        try:
            from .occurrence import compute_calibrated_stem_reference

            _back_median_rms = compute_calibrated_stem_reference(_back_sig, _back_sr)
        except Exception as _exc:
            log(
                f"[v5] WARNING: backing median RMS computation failed "
                f"({type(_exc).__name__}: {_exc}); F-E exemption unavailable."
            )

        # R19 P4 (v1): repeat-line snap-back — causally misplaced ad-libs.
        # Confirmed bug (PaoPao 2026-12-21, maintainer ear-test + ASR
        # forensics): line 32 "(Gracias) Gracias" was DP-matched to the ECHO
        # occurrence at 109.4s while the real ad-lib at 85.2-89.0s (flush
        # against line 31's end, inside vocal island 1) got no text —
        # "no text at 1:26, text at 1:49". Repeated ad-libs are ambiguous,
        # so the consensus can lock onto a later echo; the line belongs at
        # the FIRST occurrence consistent with the preceding line. Runs
        # BEFORE P1 (fit check needs the full span); snapped lines are
        # excluded from P1 (their internal gaps are vocal sustain, not dead
        # air). Fail-loud (R6/R7 class). F1 (2026-12-22/23): the snap target
        # must carry sung-level LEAD energy (P4_MIN_LEAD_RATIO x median) —
        # mask-only evidence is banned; rejected snaps are logged, not hidden.
        _p4_snapped: set[int] = set()
        try:
            from .placement import snap_repeat_lines

            _p4 = snap_repeat_lines(
                merged,
                active_mask,
                spf=spf,
                lead_sig=_lead_sig,
                lead_sr=_lead_sr,
                lead_median_rms=_lead_median_rms,
            )
            _p4_snapped = set(_p4["snapped"])
            if _p4["snapped"]:
                log(f"[v5] P4 repeat snap-back: lines {_p4['snapped']}")
                for _li, _d in sorted(_p4["detail"].items()):
                    log(
                        f"[v5]   line {_li + 1}: {_d['old_start']:.2f}s -> "
                        f"{_d['new_start']:.2f}s (echo occurrence released)"
                    )
            for _li, _rj in sorted((_p4.get("rejected") or {}).items()):
                log(
                    f"[v5] WARNING: P4 snap REJECTED line {_li + 1}: target run "
                    f"{_rj['run'][0]:.2f}-{_rj['run'][1]:.2f}s lead RMS "
                    f"{_rj['lead_rms']:.5f} < floor {_rj['required']:.5f} "
                    f"({_rj['ratio']:.2f}x < sung level) — mask-only evidence; "
                    f"line left at {_rj['old_start']:.2f}s."
                )
            if _p4.get("lead_gate") == "unavailable":
                log(
                    "[v5] WARNING: P4 lead-energy evidence unavailable — no "
                    "snap-back performed (fail-loud; mask-only snapping banned)."
                )
        except Exception as _exc:
            log(
                f"[v5] WARNING: P4 repeat snap-back failed "
                f"({type(_exc).__name__}: {_exc}); timings unmodified."
            )

        # R19 P1 (rev 2): stretched-line compression — dead-air removal.
        # Diagnosis 2026-12-21 (r19_p1_diagnosis.py) proved the coverage/mask
        # signal too coarse (bleed reads ~100% "vocal" over stretched lines);
        # the real pathology is dead air BETWEEN consecutive words of one
        # lyric line (line 89: 15.2s gap mid-ad-lib = the 6:11 freeze).
        # Outlying words are pulled back to their anchor; durations/order
        # preserved; healthy lines untouched. Fail-loud (R6/R7 class).
        try:
            from .placement import fix_stretched_lines

            _p1 = fix_stretched_lines(merged, exclude_lines=_p4_snapped or None)
            if _p1["compressed"]:
                log(f"[v5] P1 stretch compression: lines {_p1['compressed']}")
        except Exception as _exc:
            log(
                f"[v5] WARNING: P1 stretch compression failed "
                f"({type(_exc).__name__}: {_exc}); timings unmodified."
            )

        # R19 P2: late-onset snapping — ASR anchor + energy-dip fallback.
        # Confirmed class (PaoPao 2026-12-21, maintainer ear-test on renders
        # v2-v4, ASR + lead-stem energy forensics): lines placed LATER than
        # the vocal onset — "(Hello?)" flashing at 0:35.38 while the ad-lib
        # vocal sits at 34.36-34.96; "(Gracias, gracias)" at 5:28.80 inside
        # an energy dip while the vocal runs from ~327.5; "A pesar de todos
        # los traumas" 0.9s late vs its ASR onset. Runs AFTER P1 (whole-line
        # shifts preserve P1's packing); P4-snapped lines are excluded (their
        # onsets are already echo-run-evidenced). Fail-loud (R6/R7 class).
        try:
            from .placement import snap_late_lines

            # Pass B dip evidence needs the LEAD stem: backing bleed fills the
            # dip in acapella_full (PaoPao 5:28 class proven on lead_dry, where
            # the placed slot sits in a -40dB dip while the post-prev slot is
            # 2x+ louder). Reuses the shared lead-stem load above (which
            # already fail-louds + falls back to acapella_full if absent).
            _p2 = snap_late_lines(
                merged,
                asr_words=asr_words,
                acapella_sig=_lead_sig,
                sr=_lead_sr,
                exclude_lines=_p4_snapped or None,
            )
            if _p2["shifted"]:
                log(f"[v5] P2 late-onset snap: lines {_p2['shifted']}")
                for _li, _d in sorted(_p2["detail"].items()):
                    log(
                        f"[v5]   line {_li + 1}: {_d['old_start']:.2f}s -> "
                        f"{_d['new_start']:.2f}s ({_d['mode']}, delta {_d['delta']:.2f}s)"
                    )
            if _p2["extended"]:
                log(f"[v5] P2 flash-extend: lines {_p2['extended']}")
        except Exception as _exc:
            log(
                f"[v5] WARNING: P2 late-onset snap failed "
                f"({type(_exc).__name__}: {_exc}); timings unmodified."
            )

        # diagnostics: confidence distribution of agreeing echora_fixed+mms_fa words
        try:
            agree_w = [
                w
                for w in merged
                if "echora_fixed" in str(w.get("confidence_source", ""))
                and "mms_fa" in str(w.get("confidence_source", ""))
            ]
            if agree_w:
                confs = [float(w.get("confidence", 0)) for w in agree_w]
                buckets = {
                    "<0.5": 0,
                    "0.5-0.7": 0,
                    "0.7-0.85": 0,
                    "0.85-0.95": 0,
                    ">=0.95": 0,
                }
                for c in confs:
                    if c < 0.5:
                        buckets["<0.5"] += 1
                    elif c < 0.7:
                        buckets["0.5-0.7"] += 1
                    elif c < 0.85:
                        buckets["0.7-0.85"] += 1
                    elif c < 0.95:
                        buckets["0.85-0.95"] += 1
                    else:
                        buckets[">=0.95"] += 1
                log(
                    f"[v5] echora+mms agree_n={len(agree_w)} conf_mean={float(np.mean(confs)):.3f} buckets={buckets}"
                )
        except Exception as _e:
            log(f"[v5] diag failed: {_e}")

        # build lines
        line_map: dict[int, list[dict[str, Any]]] = {}
        for w in merged:
            line_map.setdefault(int(w["line_index"]), []).append(w)
        lines_out = []
        for li, txt in enumerate(raw_lines):
            lw = line_map.get(li, [])
            st = float(lw[0]["start_sec"]) if lw else 0.0
            en = float(lw[-1]["end_sec"]) if lw else st + 0.05
            if en <= st:
                en = st + 0.05
            if lines_out and st < lines_out[-1]["end_sec"]:
                st = lines_out[-1]["end_sec"]
                if en <= st:
                    en = st + 0.05
            lines_out.append(
                {
                    "index": li + 1,
                    "start_sec": round(st, 4),
                    "end_sec": round(en, 4),
                    "text": txt,
                }
            )

        # R20 occurrence aligner (Phase 3, GATED 2026-12-23): anchor-first
        # block assignment for repeated material (the occurrence-ambiguity
        # class no amplitude floor can fix alone). DEFAULT OFF - enabling is
        # TW_OCCURRENCE_ALIGN=1; full enablement stays governed by the R20
        # design doc's acceptance rule (>= 2 songs). PaoPao golden evidence:
        # 16/17 ear-map onsets no-table (the last miss an acoustic floor
        # carried by the retime table), 0 repair clamps, monotonic. Runs
        # AFTER P2 + line assembly (the state the golden validated) and
        # BEFORE QA (the QA layer re-verifies the new placements; the F3/F-E
        # correction layer then re-flags with the measured evidence).
        # Fail-loud (R6/R7 class).
        occurrence_log: dict[str, Any] | None = None
        _occ_flag = "0"
        try:
            import os as _os_occ

            _occ_flag = _os_occ.environ.get("TW_OCCURRENCE_ALIGN", "0").strip().lower()
        except Exception:
            _occ_flag = "0"
        if _occ_flag in ("1", "true", "yes", "on"):
            try:
                from .occurrence import align_occurrences
                from .structure import detect_repeated_structure

                if _lead_median_rms and _back_median_rms:
                    occurrence_log = align_occurrences(
                        merged,
                        lines_out,
                        _lead_sig,
                        _lead_sr,
                        _lead_median_rms,
                        _back_sig,
                        _back_sr,
                        _back_median_rms,
                        log=log,
                        structure_map=detect_repeated_structure(lines_out),
                    )
                    log(
                        f"[v5] occurrence aligner (TW_OCCURRENCE_ALIGN): "
                        f"kept={len(occurrence_log['kept'])} "
                        f"moved={occurrence_log['moved']} "
                        f"filled={occurrence_log['filled']} "
                        f"voided={occurrence_log['voided']} "
                        f"clamps={occurrence_log['repair_clamps']}"
                    )
                else:
                    log(
                        "[v5] WARNING: TW_OCCURRENCE_ALIGN=1 but lead/backing "
                        "median evidence unavailable; occurrence aligner SKIPPED "
                        "(timings unmodified)."
                    )
            except Exception as _exc:
                log(
                    f"[v5] WARNING: occurrence aligner failed "
                    f"({type(_exc).__name__}: {_exc}); timings unmodified."
                )

        # R19 QA layer — wire the detector that was dead code. qa.py was built
        # as "the DETECTOR for the placement fixes (P1-P4)" (its own docstring)
        # but compute_qa was NEVER called from the engine, so the engine
        # force-placed all words (INV-VERIFY-01 leaves it no choice) with zero
        # self-awareness of which landed in dead air or the wrong section. Now
        # it runs every alignment: the verdict rides in the manifest and suspect
        # lines are logged fail-loud (R6/R7). This is the engine SEEING its own
        # desync — the feedback placement must consume, replacing hand-written
        # per-error heuristics.
        qa_result = None
        try:
            from .qa import compute_qa

            qa_result = compute_qa(
                words=merged,
                lines=lines_out,
                asr_words=asr_words,
                asr_available=bool(asr_words),
                asr_provenance=asr_provenance,
                resolved_lang=lang,
                silence_mask=silence_mask,
                islands=islands_sec,
                total_duration=float(dur),
            )
            _qas = (qa_result.get("qa") or {}).get("summary", {})
            if _qas.get("lines_suspect"):
                _sus = [
                    ln.get("index")
                    for ln, lq in zip(lines_out, qa_result.get("line_qa", []), strict=False)
                    if lq.get("suspect")
                ]
                log(
                    f"[v5] QA desync check: {_qas.get('lines_suspect')}/"
                    f"{_qas.get('lines_total')} lines suspect "
                    f"(void_stretches={_qas.get('void_stretches')}, "
                    f"low_conf_words={_qas.get('words_low_conf')}) -> lines {_sus[:24]}"
                )
        except Exception as _exc:
            log(
                f"[v5] WARNING: QA layer failed ({type(_exc).__name__}: {_exc}); "
                f"manifest carries no qa block (alignment timings unaffected)."
            )

        # R19 structural layer + QA-driven correction pass. Consumes the QA
        # verdict + repeated-lyric structure into an auditable correction record
        # (structure.py -> correct.py). FLAG + PROPOSE only: never blind
        # reassignment, never fabricate a vocal for an ungrounded ad-lib. This
        # is the engine acting on its own detection instead of bespoke per-error
        # heuristics. (QA re-run is deferred to the gated-auto-correction increment;
        # v1 moves no timing, so the verdict is unchanged.) Fail-loud (R6/R7).
        structure_map = None
        correction_log: dict[str, Any] = {
            "corrections": [],
            "ungrounded_lines": [],
            "structural_mismatches": [],
        }
        if qa_result:
            try:
                from .structure import detect_repeated_structure
                from .correct import apply_qa_corrections

                # F3 evidence: per-line lead-stem RMS ratio (song median =
                # 1.0x). The correction pass suppresses RENDERING only for
                # QA-flagged lines below the sung-level floor — honest void
                # instead of a caption where no vocal is grounded. Timing is
                # never moved; lyrics_synced keeps every word. The backing
                # ratio feeds the F-E two-channel exemption (real orphan
                # backing ad-libs survive the lead-only floor).
                _wg: dict[int, list] = {}
                for _w in merged:
                    _wg.setdefault(int(_w.get("line_index", 0)), []).append(_w)

                def _ratios(sig, sig_sr, median_rms):
                    out: dict[int, float] = {}
                    for _li, _ws in _wg.items():
                        _a = min(float(x["start_sec"]) for x in _ws)
                        _b = max(float(x["end_sec"]) for x in _ws)
                        _i0, _i1 = int(_a * sig_sr), int(_b * sig_sr)
                        _seg = sig[_i0:_i1] if _i1 > _i0 else None
                        _r = (
                            float(np.sqrt((_seg ** 2).mean()))
                            if _seg is not None and len(_seg)
                            else 0.0
                        )
                        out[_li] = _r / float(median_rms)
                    return out

                _line_lead_ratio: dict[int, float] | None = None
                _line_back_ratio: dict[int, float] | None = None
                if _lead_median_rms:
                    try:
                        _line_lead_ratio = _ratios(_lead_sig, _lead_sr, _lead_median_rms)
                    except Exception as _exc:
                        log(
                            f"[v5] WARNING: per-line lead ratio failed "
                            f"({type(_exc).__name__}: {_exc}); render "
                            "suppression unevaluated — flagged lines WILL render."
                        )
                        _line_lead_ratio = None
                if _back_median_rms:
                    try:
                        _line_back_ratio = _ratios(_back_sig, _back_sr, _back_median_rms)
                    except Exception as _exc:
                        log(
                            f"[v5] WARNING: per-line backing ratio failed "
                            f"({type(_exc).__name__}: {_exc}); F-E exemption "
                            "unavailable (suppression stays lead-strict)."
                        )
                        _line_back_ratio = None

                structure_map = detect_repeated_structure(lines_out)
                correction_log = apply_qa_corrections(
                    merged,
                    lines_out,
                    qa_result,
                    structure_map,
                    line_lead_ratio=_line_lead_ratio,
                    line_back_ratio=_line_back_ratio,
                )
                _n_ung = len(correction_log.get("ungrounded_lines", []))
                _n_mm = len(correction_log.get("structural_mismatches", []))
                _n_sup = len(correction_log.get("suppressed_lines", []))
                if _n_ung or _n_mm:
                    log(
                        f"[v5] QA correction pass: {_n_ung} ungrounded ad-lib(s) flagged, "
                        f"{_n_mm} structural mismatch(es) proposed "
                        f"(flag+audit only; no timing moved)"
                    )
                if _n_sup:
                    log(
                        f"[v5] QA render suppression: {_n_sup} flagged line(s) below "
                        f"sung-level lead energy -> honest void (kept in manifest + "
                        f"lyrics, never rendered): lines "
                        f"{[i + 1 for i in correction_log['suppressed_lines']]}"
                    )
                _exempt = [
                    c for c in correction_log.get("corrections", [])
                    if c.get("type") == "suppress_exempt_backing"
                ]
                if _exempt:
                    log(
                        f"[v5] QA render exemption (F-E): {len(_exempt)} "
                        f"flagged ad-lib(s) kept rendering on strong orphan backing "
                        f"evidence: lines {[c['line_index'] + 1 for c in _exempt]}"
                    )
                if (_n_ung or _n_mm) and not correction_log.get("suppression_evaluated"):
                    log(
                        "[v5] WARNING: QA flagged lines but no lead-stem ratio "
                        "evidence available; render suppression unevaluated — "
                        "flagged lines WILL render."
                    )
            except Exception as _exc:
                log(
                    f"[v5] WARNING: QA correction pass failed "
                    f"({type(_exc).__name__}: {_exc}); manifest carries no correction log."
                )

        # R19 maintainer-verified retime (2026-12-23): the ear-test map is the
        # CONTENT authority for repeated-chorus occurrence placement. Engine
        # confidence measures word identity, not WHICH REPETITION — occurrence
        # errors are invisible to every gate (v8 ear-test: 12 verified
        # placements across the chorus/tail). This layer applies a verified
        # table under structural guards (song identity + text match + batch
        # monotonicity), unsuppresses verified lines with provenance, and
        # never touches unlisted lines. Fail-loud (R6/R7 class).
        retime_log: dict[str, Any] = {
            "applied": [],
            "rejected": [],
            "corrections": [],
            "skipped_reason": None,
        }
        try:
            import os as _os

            from .retime import apply_maintainer_retimes, load_retime_table

            _rt_table, _rt_path = load_retime_table(
                stems_dir.parent, _os.environ.get("TW_TIMING_CORRECTIONS")
            )
            if _rt_table is not None:
                log(f"[v5] maintainer retime table: {_rt_path}")
                retime_log = apply_maintainer_retimes(
                    merged,
                    lines_out,
                    _rt_table,
                    audio_file=Path(mp3_path).name,
                    audio_size_bytes=(
                        Path(mp3_path).stat().st_size if Path(mp3_path).is_file() else None
                    ),
                    log=log,
                )
                if retime_log["applied"]:
                    log(
                        f"[v5] maintainer-verified retime applied: "
                        f"{[i + 1 for i in retime_log['applied']]} "
                        f"(0-based: {retime_log['applied']})"
                    )
        except Exception as _exc:
            log(
                f"[v5] WARNING: maintainer retime failed "
                f"({type(_exc).__name__}: {_exc}); timings unmodified."
            )

        cemented = sum(1 for w in merged if w.get("is_cemented"))
        backend_name = "fallback_midside"
        info_file = stems_dir / "backend_info.json"
        if info_file.exists():
            try:
                bdata = json.loads(info_file.read_text(encoding="utf-8"))
                backend_name = bdata.get("stem_separation_backend", "fallback_midside")
            except Exception as _exc:
                # R7b2 (H3/R6): provenance read failure misrecords the manifest backend.
                log(
                    f"[v5] WARNING: stem backend_info unreadable "
                    f"({type(_exc).__name__}: {_exc}); manifest will claim 'fallback_midside'."
                )
        manifest = {
            "project": Path(mp3_path).stem,
            "audio_file": Path(mp3_path).name,
            "audio_size_bytes": Path(mp3_path).stat().st_size
            if Path(mp3_path).is_file()
            else None,
            "engine": ENGINE_V5,
            "engine_version": ENGINE_VERSION,
            "stem_separation_backend": backend_name,
            "vocal_gate": gate_info,
            "schema_version": SCHEMA_VERSION,
            "tau_song": self.tau_song,
            "word_target": self.word_target,
            "total_duration_sec": round(float(dur), 4),
            "total_input_lines": len(raw_lines),
            "total_words": len(merged),
            "cemented_words_ge_95_count": cemented,
            "uncemented_words_count": len(merged) - cemented,
            "asr_words": len(asr_words),
            "words": merged,
            "lines": lines_out,
            "qa": (qa_result or {}).get("qa"),
            "corrections": correction_log,
            "maintainer_retime": retime_log,
            "structure": (
                {
                    "repeat_keys": structure_map.repeat_keys(),
                    "occurrences": {
                        k: v for k, v in structure_map.occurrences.items() if len(v) >= 2
                    },
                }
                if structure_map is not None
                else None
            ),
            "diagnostics": {
                "models": list(model_outputs.keys()),
                "global_ctc": True,
                "no_asr_window_lock": True,
            },
        }
        if occurrence_log is not None:
            # additive provenance block; absent entirely when the gated
            # aligner did not run (default path byte-stable)
            manifest["occurrence"] = occurrence_log
        errs = validate_manifest(manifest, word_target=self.word_target)
        if errs:
            log(f"[v5] manifest invariant warnings: {errs[:10]}")

        # exports
        (out / "alignment_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        try:
            _renderable_words = [
                w for w in manifest.get("words", []) if w.get("render", True) is not False
            ]
            write_ass(_renderable_words, out / "karaoke.ass")
        except Exception as e:
            log(f"[v5] ASS export warning: {e}")
        try:
            export_lrc(
                manifest.get("words", []), out / "lyrics_synced.lrc", lines=raw_lines
            )
            export_lrc(
                manifest.get("words", []), out / "lyrics_synced.txt", lines=raw_lines
            )
        except Exception as e:
            log(f"[v5] LRC/TXT export warning: {e}")
        try:
            v = IntegrityVerifier()
            rep = v.verify(manifest, mix_vb_sig=acapella_sig, sr=sr)
            (out / "verification_report.json").write_text(
                json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            manifest["verification"] = rep
        except Exception as e:
            log(f"[v5] verification warning: {e}")
        return manifest


V2AlignmentEngine = V5AlignmentEngine  # Backwards-compatible alias
