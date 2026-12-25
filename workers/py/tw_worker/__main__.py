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
    import subprocess  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415
    from src.pipeline.render import build_ffmpeg_command  # noqa: PLC0415
    from src.core.hardware import resolve_active_profile  # noqa: PLC0415

    audio_path = Path(p["audio_path"])
    ass_path = Path(p["ass_path"])
    if not audio_path.is_file():
        raise FileNotFoundError(f"audio not found: {audio_path}")
    if not ass_path.is_file():
        raise FileNotFoundError(f"subtitles not found: {ass_path}")

    out_path = Path(p.get("output_path") or ass_path.with_name(f"{audio_path.stem}.mp4"))
    info = sf.info(str(audio_path))
    duration = float(info.frames) / float(info.samplerate)

    # Resolve hardware encoder
    vcodec = "libx264"
    try:
        prof = resolve_active_profile()
        if prof and getattr(prof, "ffmpeg_encoder", None):
            vcodec = prof.ffmpeg_encoder
    except Exception:
        pass

    config = {
        "ffmpeg_path": "ffmpeg",
        "video_width": int(p.get("width", 1080)),
        "video_height": int(p.get("height", 1920)),
        "fps": int(p.get("fps", 30)),
        "video_encoder": vcodec,
        "crf": int(p.get("crf", 18)),
    }
    preset = str(p.get("preset") or "none")
    viz = str(p.get("visualizer") or "vizzy_wave")
    handle = str(p.get("handle") or "").strip()
    accent = str(p.get("accent_color") or "#25f4ee").lstrip("#")

    effect_cfg = {
        "background": {"fit_mode": "blur_pad", "color": "0x06060b"},
        "particles": {"enabled": preset != "none", "preset": preset},
        "visualizer": {"enabled": viz != "none", "style": viz, "color": f"0x{accent}"},
        "watermark": {"enabled": bool(handle), "text": handle},
        "lyrics": {
            "font": str(p.get("font") or "Arial"),
            "font_size": int(p.get("font_size") or 64),
            "primary_color": str(p.get("primary_color") or "#ffffff"),
            "highlight_color": str(p.get("highlight_color") or "#25f4ee"),
            "outline": int(p.get("outline") or 3),
            "position": str(p.get("position") or "center"),
        },
    }

    cmd = build_ffmpeg_command(
        config=config,
        effect_cfg=effect_cfg,
        audio_path=audio_path,
        background_path=None,
        defaults_dir=_ENGINE_ROOT,
        ass_path=ass_path,
        output_path=out_path,
        duration=duration,
    )
    sys.stderr.write(f"[render] Running FFmpeg ({vcodec}, preset={preset}, viz={viz}) -> {out_path}\n")
    sys.stderr.flush()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or "")[-600:]
        raise RuntimeError(f"FFmpeg failed (code {proc.returncode}): {tail}")
    return {"output_path": str(out_path), "encoder": vcodec, "duration": round(duration, 2)}


def _narrate(p: dict) -> dict:
    _ensure_engine_path()
    from src.narration.generator import generate_narration  # noqa: PLC0415

    text = str(p.get("text", "")).strip()
    if not text:
        raise ValueError("narration text is empty")
    out_path = str(p.get("output_path") or Path.home() / "Desktop" / "narration.wav")
    generate_narration(text=text, output_path=out_path, voice_ref=p.get("voice_ref"))
    return {"output_path": out_path}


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
    new_s = round(win_s + wp.start_frame * spf, 2)
    new_e = round(max(new_s + 0.04, win_s + wp.end_frame * spf), 2)
    old_conf = float(p.get("old_conf") or 0.0)
    new_conf = round(float(wp.confidence), 3)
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


HANDLERS: dict[str, Callable[[dict], dict]] = {
    "ping": lambda p: {"pong": True, "echo": p},
    "capabilities": _caps,
    "align": _align,
    "render": _render,
    "narrate": _narrate,
    "save_editor": _save_editor,
    "auto_heal": _auto_heal,
    "snap_word": _snap_word,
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
    real_stdout = sys.stdout
    for line in sys.stdin:
        if line.strip():
            # Redirect stdout -> stderr during handler execution so library prints never corrupt NDJSON frames.
            sys.stdout = sys.stderr
            try:
                resp = handle(line)
            finally:
                sys.stdout = real_stdout
            real_stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
            real_stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
