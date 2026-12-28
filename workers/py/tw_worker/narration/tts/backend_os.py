"""Zero-dependency OS native TTS backend (Windows SAPI / macOS say / Linux espeak-ng)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def list_os_voices() -> list[dict[str, Any]]:
    voices: list[dict[str, Any]] = []
    if os.name == "nt":
        ps = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$out = $s.GetInstalledVoices() | Where-Object { $_.Enabled } | ForEach-Object { "
            "$i = $_.VoiceInfo; [PSCustomObject]@{ name=$i.Name; lang=$i.Culture.Name; gender=$i.Gender.ToString() } }; "
            "$s.Dispose(); $out | ConvertTo-Json -Compress"
        )
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=15)
            raw = (r.stdout or "").strip()
            if raw:
                data = json.loads(raw)
                items = [data] if isinstance(data, dict) else data
                for it in items:
                    vname = str(it.get("name") or "Default")
                    slug = "".join(c if c.isalnum() else "_" for c in vname.lower()).strip("_")[:48]
                    lang = str(it.get("lang") or "en-US").split("-")[0].lower()
                    voices.append({
                        "schema_version": 1,
                        "voice_id": f"os_sapi:{slug or 'default'}",
                        "display_name": vname,
                        "backend": "os_sapi",
                        "kind": "system",
                        "languages": [lang],
                        "model_id": vname,
                        "sample_rate": 22050,
                        "ref_audio_path": None,
                        "ref_audio_sha256": None,
                        "ref_duration_sec": None,
                        "ref_text": "",
                        "trim_start_sec": 0.0,
                        "trim_end_sec": None,
                        "preview_wav_path": None,
                        "consent_attested": True,
                    })
        except Exception:
            pass
        if not voices:
            voices.append({
                "schema_version": 1,
                "voice_id": "os_sapi:default",
                "display_name": "Windows Default Voice",
                "backend": "os_sapi",
                "kind": "system",
                "languages": ["en"],
                "model_id": None,
                "sample_rate": 22050,
                "consent_attested": True,
            })
    elif shutil.which("say"):
        voices.append({
            "schema_version": 1, "voice_id": "os_say:default", "display_name": "macOS System Voice",
            "backend": "os_say", "kind": "system", "languages": ["en"], "model_id": None,
            "sample_rate": 22050, "consent_attested": True,
        })
    elif shutil.which("espeak-ng") or shutil.which("espeak"):
        voices.append({
            "schema_version": 1, "voice_id": "espeak_ng:default", "display_name": "eSpeak-NG Voice",
            "backend": "espeak_ng", "kind": "system", "languages": ["en"], "model_id": None,
            "sample_rate": 22050, "consent_attested": True,
        })
    return voices


def synthesize_os_tts(text: str, out_wav: Path, voice_model: str | None = None) -> list[dict[str, Any]] | None:
    """Synthesize spoken_text to WAV. Returns real word_timings list on Windows SAPI, else None."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_txt = Path(tempfile.gettempdir()) / f"tw_sapi_{os.getpid()}_{id(text)}.txt"
    tmp_marks = out_wav.with_suffix(".marks.json")
    tmp_txt.write_text(text, encoding="utf-8")
    try:
        if os.name == "nt":
            t_esc = str(tmp_txt).replace("'", "''")
            w_esc = str(out_wav).replace("'", "''")
            m_esc = str(tmp_marks).replace("'", "''")
            sel = f"try {{ $s.SelectVoice('{voice_model.replace(chr(39), chr(39)*2)}') }} catch {{ }}; " if voice_model else ""
            ps = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"{sel}"
                "$marks = New-Object System.Collections.ArrayList; "
                "$s.add_SpeakProgress({ param($src,$e) [void]$marks.Add(@{ text=$e.Text; start_ms=[int]$e.AudioPosition.TotalMilliseconds }) }); "
                f"$s.SetOutputToWaveFile('{w_esc}'); "
                f"$s.Speak([System.IO.File]::ReadAllText('{t_esc}', [System.Text.Encoding]::UTF8)); "
                "$s.Dispose(); "
                f"[System.IO.File]::WriteAllText('{m_esc}', ($marks | ConvertTo-Json -Compress), [System.Text.Encoding]::UTF8)"
            )
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, capture_output=True)
            timings: list[dict[str, Any]] | None = None
            if tmp_marks.is_file():
                try:
                    raw = tmp_marks.read_text(encoding="utf-8-sig").strip()
                    if raw:
                        arr = json.loads(raw)
                        arr = [arr] if isinstance(arr, dict) else arr
                        timings = []
                        for idx, item in enumerate(arr):
                            st = int(item.get("start_ms", 0))
                            en = int(arr[idx + 1].get("start_ms", st + 220)) if idx + 1 < len(arr) else st + 220
                            timings.append({"text": str(item.get("text", "")), "start_ms": st, "end_ms": max(st + 20, en)})
                except Exception:
                    timings = None
                try:
                    tmp_marks.unlink(missing_ok=True)
                except Exception:
                    pass
            return timings
        if shutil.which("say"):
            cmd = ["say", "-o", str(out_wav), "--data-format=LEI16@22050"]
            if voice_model:
                cmd += ["-v", voice_model]
            cmd += ["-f", str(tmp_txt)]
            subprocess.run(cmd, check=True, capture_output=True)
            return None
        bin_e = shutil.which("espeak-ng") or shutil.which("espeak")
        if bin_e:
            subprocess.run([bin_e, "-w", str(out_wav), "-f", str(tmp_txt)], check=True, capture_output=True)
            return None
        raise RuntimeError("No OS speech synthesizer available.")
    finally:
        try:
            tmp_txt.unlink(missing_ok=True)
        except Exception:
            pass
