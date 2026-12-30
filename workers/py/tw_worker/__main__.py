"""NDJSON stdio worker: `python -m tw_worker`. stdout = frames only; diagnostics -> stderr."""

from __future__ import annotations

import json
import os
import platform
import sys
import traceback
from collections.abc import Callable
from pathlib import Path

from . import PROTOCOL

MAX_FRAME_BYTES = 8 * 1024 * 1024
_ENGINE_ROOT = Path(__file__).resolve().parents[1] / "engine"
_ENGINE_SRC = _ENGINE_ROOT / "src"


def _ensure_engine_path() -> None:
    for p in (str(_ENGINE_ROOT), str(_ENGINE_SRC)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _caps(_: dict) -> dict:
    caps = {"os": platform.system().lower(), "python": platform.python_version(), "backends": ["cpu"]}
    try:
        import torch  # noqa: PLC0415

        caps["torch"] = torch.__version__
        if getattr(torch, "xpu", None) and torch.xpu.is_available():
            caps["backends"].insert(0, "xpu")
        if torch.cuda.is_available():
            caps["backends"].insert(0, "cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            caps["backends"].insert(0, "mps")
    except Exception as exc:  # fail-loud: report, never hide
        caps["torch_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import onnxruntime as ort  # noqa: PLC0415

        if "DmlExecutionProvider" in ort.get_available_providers():
            # Native PyTorch GPU backends (xpu/cuda/mps) take display priority over DirectML
            caps["backends"].insert(max(0, len(caps["backends"]) - 1), "directml")
    except Exception as exc:
        caps["onnxruntime_error"] = f"{type(exc).__name__}: {exc}"
    return caps


def _align(p: dict) -> dict:
    _ensure_engine_path()
    audio_path = Path(p["audio_path"])
    lyrics_path = Path(p["lyrics_path"])
    if not audio_path.is_file() and p.get("audio_backup"):
        audio_path = Path(p["audio_backup"])
    if not lyrics_path.is_file() and p.get("lyrics_backup"):
        lyrics_path = Path(p["lyrics_backup"])
    if not audio_path.is_file():
        raise FileNotFoundError(f"audio not found: {audio_path}")
    if not lyrics_path.is_file():
        raise FileNotFoundError(f"lyrics not found: {lyrics_path}")
    if p.get("compute") in ("cpu", "gpu"):
        os.environ["TW_COMPUTE_MODE"] = p["compute"]
    if p.get("stem"):
        os.environ["TW_STEM_MODEL"] = str(p["stem"])
    os.environ["TW_BIDIR_CTC"] = "1" if p.get("bidir", True) else "0"

    from src.align_v2.pipeline import V5AlignmentEngine  # noqa: PLC0415

    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    elif platform.system() == "Darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    slug = "".join(c for c in str(p.get("job_id") or audio_path.stem) if c.isalnum())[:24] or "default"
    out_dir = base / "TikTokWizard" / "projects" / slug / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem_mode = "fast" if p.get("stem") == "kim_vocal_2" else "hq"
    engine = V5AlignmentEngine(stem_mode=stem_mode)
    try:
        manifest = engine.run(
            str(lyrics_path),
            str(audio_path),
            str(out_dir),
            log=lambda msg: sys.stderr.write(f"[align] {msg}\n"),
        )
    except Exception:
        import shutil  # noqa: PLC0415
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    return {
        "out_dir": str(out_dir),
        "manifest_path": str(out_dir / "alignment_manifest.json"),
        "ass_path": str(out_dir / "karaoke.ass"),
        "lrc_path": str(out_dir / "lyrics_synced.lrc"),
        "engine": manifest.get("engine"),
        "engine_version": manifest.get("engine_version"),
        "lines": manifest.get("lines", []),
        "words": manifest.get("words", []),
        "word_count": len(manifest.get("words", [])),
    }


def _render(p: dict) -> dict:
    _ensure_engine_path()
    from .studio_render import render_studio_video  # noqa: PLC0415

    return render_studio_video(p)


def _narrate(p: dict) -> dict:
    _ensure_engine_path()
    import importlib.util  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    import time  # noqa: PLC0415

    text = str(p.get("text", "")).strip()
    if not text:
        raise ValueError("narration text is empty")

    nar_root = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "TikTokWizard" / "narration"
    nar_root.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = Path(p["output_path"]) if p.get("output_path") else (nar_root / f"narration_{ts}.wav")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    voice_ref = Path(p["voice_ref"]) if p.get("voice_ref") else None

    if importlib.util.find_spec("f5_tts") is not None and voice_ref and voice_ref.is_file():
        from src.narration.generator import generate_narration  # noqa: PLC0415

        job_dir = nar_root / f"job_{ts}"
        job_dir.mkdir(parents=True, exist_ok=True)
        script_path = job_dir / "script.txt"
        script_path.write_text(text, encoding="utf-8")
        res = generate_narration(
            script_path=script_path,
            reference_voice_path=voice_ref,
            output_dir=job_dir,
            ref_text=str(p.get("ref_text") or ""),
            backend=str(p.get("backend") or "auto"),
        )
        return {"output_path": str(res.get("output_path") or out_path), "engine": "f5_tts"}

    # Zero-dependency offline fallback on Windows via native System.Speech SAPI
    if os.name == "nt":
        txt_file = Path(tempfile.gettempdir()) / f"tw_nar_{ts}.txt"
        txt_file.write_text(text, encoding="utf-8")
        try:
            ps_cmd = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.SetOutputToWaveFile('{str(out_path).replace(chr(39), chr(39)*2)}'); "
                f"$s.Speak([System.IO.File]::ReadAllText('{str(txt_file).replace(chr(39), chr(39)*2)}')); "
                "$s.Dispose()"
            )
            subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=True, capture_output=True)
        finally:
            try:
                txt_file.unlink(missing_ok=True)
            except Exception:
                pass
        return {
            "output_path": str(out_path),
            "engine": "windows_sapi",
            "note": "Synthesized with Windows SAPI (install f5-tts + select a reference voice for F5-TTS voice cloning).",
        }

    raise RuntimeError("F5-TTS is not installed and no reference voice sample was provided.")


def _save_editor(p: dict) -> dict:
    _ensure_engine_path()
    ass_path = Path(p["ass_path"])
    lines = p.get("lines") or []
    from src.subtitles.ass_writer import write_ass  # noqa: PLC0415

    write_ass(lines, str(ass_path))

    # Also update alignment_manifest.json so edits persist when reopening the project
    manifest_path = ass_path.with_name("alignment_manifest.json")
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {}
    flat_words = []
    for li, ln in enumerate(lines):
        for w in (ln.get("words") or []):
            wc = dict(w)
            wc["line_index"] = li
            flat_words.append(wc)
    manifest["lines"] = lines
    if flat_words:
        manifest["words"] = flat_words
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(manifest_path)
    return {"ass_path": str(ass_path), "line_count": len(lines), "word_count": len(flat_words)}


def _auto_heal(_: dict) -> dict:
    import importlib.metadata  # noqa: PLC0415
    import importlib.util  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    packages: dict[str, str | None] = {}
    for mod in ("torch", "torchaudio", "soundfile", "numpy", "faster_whisper", "audio_separator", "transformers", "onnxruntime", "scipy", "librosa"):
        if importlib.util.find_spec(mod) is not None:
            try:
                packages[mod] = importlib.metadata.version(mod.replace("_", "-"))
            except Exception:
                packages[mod] = "installed"
        else:
            packages[mod] = None

    tools = {t: (shutil.which(t) is not None) for t in ("ffmpeg", "git", "cargo")}
    caps = _caps({})

    repo_root = Path(__file__).resolve().parents[3]
    git_info: dict[str, str | None] = {"local_head": None, "remote_head": None}
    if tools["git"] and (repo_root / ".git").exists():
        try:
            git_info["local_head"] = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"], text=True, timeout=3).strip()
            out = subprocess.check_output(["git", "-C", str(repo_root), "ls-remote", "origin", "HEAD"], text=True, timeout=5).strip()
            if out:
                git_info["remote_head"] = out.split()[0][:7]
        except Exception:
            pass

    return {
        "python": platform.python_version(),
        "backends": caps.get("backends", ["cpu"]),
        "packages": packages,
        "tools": tools,
        "git": git_info,
        "up_to_date": bool(git_info["local_head"] and git_info["local_head"] == git_info["remote_head"]),
        "ok": all(v is not None for v in packages.values()) and tools["ffmpeg"],
    }


def _snap_word(p: dict) -> dict:
    _ensure_engine_path()
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from src.align.mms_fa import extract_emissions_chunked, get_mms_fa, romanized_to_ids  # noqa: PLC0415
    from src.align_v2.ctc_engine import align_global_words_bidirectional  # noqa: PLC0415
    from src.core.hardware import get_torch_device  # noqa: PLC0415

    word = str(p.get("word") or "").strip()
    if not word:
        raise ValueError("empty word")
    old_s = float(p["start_sec"])
    old_e = float(p["end_sec"])
    win_pad = float(p.get("pad_sec", 1.5))

    # Prefer cached vocal stem next to ass_path, fall back to original audio
    audio_src = None
    if p.get("ass_path"):
        stems_dir = Path(p["ass_path"]).parent / "stems"
        if stems_dir.is_dir():
            for pat in ("*(Vocals)*.wav", "original_mix_vocal_band.wav", "*.wav"):
                hits = sorted(stems_dir.glob(pat))
                if hits:
                    audio_src = hits[0]
                    break
    if audio_src is None:
        audio_src = Path(p["audio_path"])
    if not audio_src.is_file():
        raise FileNotFoundError(f"audio not found: {audio_src}")

    info = sf.info(str(audio_src))
    sr = info.samplerate
    dur = info.frames / sr
    win_s = max(0.0, old_s - win_pad)
    win_e = min(dur, old_e + win_pad)
    data, _ = sf.read(str(audio_src), start=int(win_s * sr), stop=int(win_e * sr), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        import soxr  # noqa: PLC0415
        mono = soxr.resample(mono, sr, 16000)
        sr = 16000

    device = get_torch_device()
    em = extract_emissions_chunked(torch.from_numpy(np.ascontiguousarray(mono)), sr=sr, device=device)
    _, mms_dict, blank_id, star_id = get_mms_fa()
    ids = romanized_to_ids(word.lower(), mms_dict) or [mms_dict.get("a", 1)]
    spf = (win_e - win_s) / max(1, int(em.shape[-2]))
    res = align_global_words_bidirectional(em, [ids], blank_id=blank_id, star_id=star_id, sec_per_frame=spf)
    wp = res[0].posterior
    core_s = win_s + wp.start_frame * spf
    core_e = max(core_s + 0.04, win_s + wp.end_frame * spf)

    # Refine word boundaries with 10ms RMS energy envelope on the clean vocal stem
    # so consonant onsets (e.g. /k/) and releases (e.g. /p/) are not clipped.
    hop = max(1, int(sr * 0.01))
    i_s = max(0, int((core_s - win_s) * sr))
    i_e = min(len(mono), int((core_e - win_s) * sr))
    if i_e > i_s:
        peak_rms = float(np.sqrt(np.mean(mono[i_s:i_e] ** 2))) + 1e-6
        thresh = max(0.015, peak_rms * 0.30)
        # Expand start left up to 150ms while vocal energy is still above threshold
        max_back = max(0, i_s - int(sr * 0.15))
        cur = i_s
        while cur - hop >= max_back:
            seg_rms = float(np.sqrt(np.mean(mono[cur - hop : cur] ** 2)))
            if seg_rms >= thresh:
                cur -= hop
            else:
                break
        i_s = cur
        # Expand end right up to 150ms while vocal energy is still above threshold
        max_fwd = min(len(mono), i_e + int(sr * 0.15))
        cur = i_e
        while cur + hop <= max_fwd:
            seg_rms = float(np.sqrt(np.mean(mono[cur : cur + hop] ** 2)))
            if seg_rms >= thresh:
                cur += hop
            else:
                break
        i_e = cur
        core_s = win_s + i_s / sr
        core_e = max(core_s + 0.05, win_s + i_e / sr)

    new_s = round(core_s, 2)
    new_e = round(core_e, 2)
    old_conf = float(p.get("old_conf") or 0.0)
    best_conf = float(wp.confidence)
    best_s, best_e = new_s, new_e

    # Hill-climb shift: if confidence dropped or is low (<0.91), probe earlier & later
    # offsets against the emission log-probs and keep the peak-confidence position.
    if best_conf < max(0.91, old_conf) and em.shape[-2] > 2:
        import torch.nn.functional as F  # noqa: PLC0415

        em_2d = em[0] if em.ndim == 3 else em
        probs = F.softmax(em_2d.float(), dim=-1).cpu().numpy()
        n_frames = probs.shape[0]
        id_list = [int(i) for i in ids if 0 <= int(i) < probs.shape[1]]
        if id_list:
            f_start = max(0, min(n_frames - 1, int(round((core_s - win_s) / spf))))
            f_end = max(f_start + 1, min(n_frames, int(round((core_e - win_s) / spf))))
            width = f_end - f_start

            def _score_at(fs: int) -> float:
                fe = min(n_frames, fs + width)
                if fe <= fs:
                    return 0.0
                return float(np.mean(np.max(probs[fs:fe, id_list], axis=1)))

            def _climb(direction: int) -> tuple[int, float]:
                step = max(1, int(round(0.04 / spf)))  # ~40ms step
                cur_f = f_start
                cur_sc = _score_at(cur_f)
                for _ in range(18):  # up to ~720ms each way
                    nxt_f = cur_f + direction * step
                    if nxt_f < 0 or nxt_f + width > n_frames:
                        break
                    nxt_sc = _score_at(nxt_f)
                    if nxt_sc > cur_sc + 1e-4:
                        cur_f, cur_sc = nxt_f, nxt_sc
                    else:
                        break
                return cur_f, cur_sc

            cand_back_f, cand_back_sc = _climb(-1)
            cand_fwd_f, cand_fwd_sc = _climb(1)
            best_f, hill_sc = (cand_back_f, cand_back_sc) if cand_back_sc >= cand_fwd_sc else (cand_fwd_f, cand_fwd_sc)
            if hill_sc > best_conf:
                best_conf = hill_sc
                best_s = round(win_s + best_f * spf, 2)
                best_e = round(max(best_s + 0.05, win_s + (best_f + width) * spf), 2)

    # Never downgrade below original confidence
    if best_conf < old_conf:
        best_s, best_e, best_conf = old_s, old_e, old_conf

    new_s, new_e = best_s, best_e
    new_conf = round(best_conf, 3)
    sys.stderr.write(f"[snap-word] '{word}' {old_s:.2f}-{old_e:.2f} -> {new_s:.2f}-{new_e:.2f} (conf {old_conf:.3f} -> {new_conf:.3f})\n")
    sys.stderr.flush()
    return {
        "word": word,
        "start_sec": new_s,
        "end_sec": new_e,
        "old_conf": round(old_conf, 3),
        "new_conf": new_conf,
        "delta_conf": round(new_conf - old_conf, 3),
        "discrepancy": bool(res[0].discrepancy),
        "source": audio_src.name,
    }


_NARRATION_SVC = None
_EVENT_STDOUT = None
_STDOUT_LOCK = None


def _write_frame(stream, frame: dict) -> None:
    if stream is None:
        return
    raw = json.dumps(frame, separators=(",", ":")) + "\n"
    if _STDOUT_LOCK is not None:
        with _STDOUT_LOCK:
            stream.write(raw)
            stream.flush()
    else:
        stream.write(raw)
        stream.flush()


def _get_narration_service():
    global _NARRATION_SVC
    if _NARRATION_SVC is None:
        from .narration.service import NarrationService  # noqa: PLC0415

        def _sink(method: str, payload: dict) -> None:
            _write_frame(_EVENT_STDOUT, {
                "protocol": PROTOCOL,
                "correlation_id": "evt",
                "kind": "event",
                "method": method,
                "payload": payload,
            })

        _NARRATION_SVC = NarrationService(event_sink=_sink)
    return _NARRATION_SVC


HANDLERS: dict[str, Callable[[dict], dict]] = {
    "ping": lambda p: {"pong": True, "echo": p},
    "capabilities": _caps,
    "align": _align,
    "render": _render,
    "narrate": _narrate,
    "save_editor": _save_editor,
    "auto_heal": _auto_heal,
    "snap_word": _snap_word,
    "narration.ingest": lambda p: _get_narration_service().ingest(p["path"], p.get("options")),
    "narration.list_library": lambda p: _get_narration_service().list_library(),
    "narration.get_doc": lambda p: _get_narration_service().get_doc(p["doc_id"]),
    "narration.delete_doc": lambda p: _get_narration_service().delete_doc(p["doc_id"]),
    "narration.save_session": lambda p: _get_narration_service().save_session(p["doc_id"], p.get("session") or p),
    "narration.add_bookmark": lambda p: _get_narration_service().add_bookmark(p),
    "narration.delete_bookmark": lambda p: _get_narration_service().delete_bookmark(p["bookmark_id"]),
    "narration.reanchor_bookmarks": lambda p: _get_narration_service().reanchor_bookmarks(p["old_doc_id"], p["new_doc_id"]),
    "narration.list_voices": lambda p: _get_narration_service().list_voices(p.get("lang")),
    "narration.list_languages": lambda p: _get_narration_service().list_languages(),
    "narration.translate_window": lambda p: _get_narration_service().translate_window(p),
    "narration.run_ocr": lambda p: _get_narration_service().run_ocr(p["doc_id"]),
    "narration.register_voice": lambda p: _get_narration_service().register_voice(p),
    "narration.preview_voice": lambda p: _get_narration_service().preview_voice(p.get("voice_id"), p.get("text")),
    "narration.delete_voice": lambda p: _get_narration_service().delete_voice(p["voice_id"]),
    "narration.synthesize_window": lambda p: _get_narration_service().synthesize_window(p),
    "narration.cancel": lambda p: _get_narration_service().cancel(p.get("gen_id")),
    "narration.unload_models": lambda p: _get_narration_service().unload_models(),
    "narration.reset": lambda p: _get_narration_service().reset(p["scope"], bool(p.get("confirmed", False))),
    "narration.export_audio": lambda p: _get_narration_service().export_audio(p),
    "narration.export_clip_project": lambda p: _get_narration_service().export_clip_project(p),
}


def handle(line: str) -> dict:
    cid = "unknown"
    try:
        if len(line) > MAX_FRAME_BYTES:
            raise ValueError("frame too large")
        req = json.loads(line)
        cid = str(req.get("correlation_id", "unknown"))
        if req.get("protocol") != PROTOCOL:
            raise ValueError(f"protocol mismatch: {req.get('protocol')!r}")
        fn = HANDLERS.get(req.get("method", ""))
        if fn is None:
            raise KeyError(f"unknown method {req.get('method')!r}")
        return {
            "protocol": PROTOCOL,
            "correlation_id": cid,
            "kind": "response",
            "method": req["method"],
            "payload": fn(req.get("payload") or {}),
        }
    except Exception as exc:
        sys.stderr.write(traceback.format_exc() + "\n")
        sys.stderr.flush()
        return {
            "protocol": PROTOCOL,
            "correlation_id": cid,
            "kind": "error",
            "method": "error",
            "payload": {"type": type(exc).__name__, "message": str(exc)},
        }


def main() -> int:
    import threading  # noqa: PLC0415

    global _EVENT_STDOUT, _STDOUT_LOCK
    real_stdout = sys.stdout
    _EVENT_STDOUT = real_stdout
    _STDOUT_LOCK = threading.Lock()
    for line in sys.stdin:
        if line.strip():
            # Allow narration.synthesize_window to stream asynchronously so narration.cancel executes immediately.
            try:
                peek = json.loads(line)
            except Exception:
                peek = {}
            if peek.get("method") == "narration.synthesize_window":
                def _run_async(raw_line: str = line) -> None:
                    resp = handle(raw_line)
                    _write_frame(real_stdout, resp)

                threading.Thread(target=_run_async, daemon=True).start()
                continue
            # Redirect stdout -> stderr during handler execution so library prints never corrupt NDJSON frames.
            sys.stdout = sys.stderr
            try:
                resp = handle(line)
            finally:
                sys.stdout = real_stdout
            _write_frame(real_stdout, resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
