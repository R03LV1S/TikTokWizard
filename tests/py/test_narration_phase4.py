"""Phase 4 verification: chapterized M4B export, one-click voice preview, and universal dual-env launch.py."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from tw_worker.narration.service import NarrationService


def test_preview_voice_produces_polished_wav(tmp_path: Path):
    svc = NarrationService(root_dir=tmp_path / "nar")
    os_voices = [v for v in svc.list_voices()["voices"] if v["backend"] in ("os_sapi", "os_say", "espeak_ng")]
    vid = os_voices[0]["voice_id"] if os_voices else None
    res = svc.preview_voice(voice_id=vid, text="Voice preview test.")
    p = Path(res["wav_path"])
    assert p.is_file() and p.stat().st_size > 1000
    assert res["duration_ms"] > 100
    svc.store.close()


def test_chapterized_m4b_export(tmp_path: Path):
    svc = NarrationService(root_dir=tmp_path / "nar")
    os_voices = [v for v in svc.list_voices()["voices"] if v["backend"] in ("os_sapi", "os_say", "espeak_ng")]
    vid = os_voices[0]["voice_id"] if os_voices else None
    md = tmp_path / "book.md"
    # Two headings separated enough to produce 2 pseudo-pages/chapters
    p1 = " ".join(["Alpha sentence one."] * 60)
    p2 = " ".join(["Beta sentence two."] * 60)
    md.write_text(f"# Chapter Alpha\n\n{p1}\n\n# Chapter Beta\n\n{p2}\n", encoding="utf-8")
    r = svc.ingest(str(md))
    out_m4b = tmp_path / "audiobook.m4b"
    res = svc.export_audio({
        "doc_id": r["doc_id"],
        "voice_id": vid,
        "format": "m4b",
        "speed": 1.25,
        "sentence_pause_ms": 80,
        "paragraph_pause_ms": 200,
        "output_path": str(out_m4b),
    })
    assert out_m4b.is_file() and out_m4b.stat().st_size > 5000
    assert res["format"] == "m4b"
    assert res["chapters"] >= 2

    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        probe = subprocess.check_output(
            [ffprobe, "-v", "error", "-show_chapters", "-of", "json", str(out_m4b)],
            text=True,
        )
        chs = json.loads(probe).get("chapters") or []
        assert len(chs) >= 2
    svc.store.close()


def test_launch_py_exposes_dual_env_bootstrap():
    import importlib.util

    lp = Path(__file__).resolve().parents[2] / "launch.py"
    spec = importlib.util.spec_from_file_location("launch_mod", str(lp))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(getattr(mod, "install_python_worker", None))
    assert callable(getattr(mod, "install_narration_worker", None))


def test_export_clip_project_bridge_to_render_studio(tmp_path: Path):
    svc = NarrationService(root_dir=tmp_path / "nar")
    os_voices = [v for v in svc.list_voices()["voices"] if v["backend"] in ("os_sapi", "os_say", "espeak_ng")]
    vid = os_voices[0]["voice_id"] if os_voices else None
    txt = tmp_path / "story.txt"
    txt.write_text("First story sentence. Second sentence here.\n\nSecond paragraph content.", encoding="utf-8")
    r = svc.ingest(str(txt))

    # Paragraph scope
    clip = svc.export_clip_project({
        "doc_id": r["doc_id"],
        "scope": "paragraph",
        "page_index": 0,
        "paragraph_index": 0,
        "voice_id": vid,
    })
    assert Path(clip["audio_path"]).is_file()
    assert Path(clip["manifest_path"]).is_file()
    assert clip["profile"] == "speech"
    assert len(clip["lines"]) == 2
    assert clip["lines"][0]["start_sec"] <= clip["lines"][1]["start_sec"]
    assert clip["word_count"] >= 5
    svc.store.close()
