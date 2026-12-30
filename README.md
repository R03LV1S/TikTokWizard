# ✦ TikTok Wizard

**Turn any song into a TikTok-ready lyric video — automatic word-level alignment, a visual sync editor, and a real-time 9:16 render studio.** Desktop app for Windows, macOS, and Linux.

TikTok Wizard analyzes your audio (stem separation + Whisper + dual-CTC consensus), aligns every lyric word to the beat, lets you fine-tune timing visually, and renders a polished vertical video with presets, particles, visualizers, and lyric animation — all locally on your machine.

---

## Features

| Feature | What it does |
|---|---|
| 🎯 **Auto Alignment** | Greenfield v5.10 engine: vocal stem separation (BS-Roformer / Kim Vocal 2) → Whisper transcription → dual-CTC consensus → bidirectional triangulation. Word-level timestamps, fully offline. |
| ✏️ **Sync Editor** | Drag-and-drop timeline, ±10/50 ms nudge buttons, 0.5× playback, manual mode, acoustic **Auto-Snap** to the vocal stem, and a live 9:16 preview while you edit. |
| 🎬 **Render Studio** | Real-time Web Audio FFT preview with 10 presets, 17 visualizers, 7 lyric styles, particles, backdrop video/image, vinyl rig, Post-FX, and TikTok UI safe-zone overlay. Renders hardware-encoded 9:16 MP4 via FFmpeg. |
| 🎙️ **Narration Studio** | Isolated `.venv-narration` reader & TTS studio: attach **PDF / EPUB / PPTX / DOCX / MD / JSON / LaTeX / TXT**, toggleable Paragraph/Page Reader, pause/prev-next sentence & paragraph, live pitch-locked `0.5×–3.0×` speed, persistent bookmarks with 3-tier re-anchoring, offline **NLLB-200** translation, optional local OCR hook, GPU-first **Kokoro / F5-TTS / MMS-TTS** + CPU **Piper / Windows SAPI**, and MP3/M4B/WAV export. |
| ⚙️ **Settings** | Auto/GPU/CPU compute selection, stem-separator choice, bidirectional CTC toggle, cache & factory reset, system diagnostics. |

**Supported inputs:** audio `.mp3` `.wav` `.flac` `.m4a` `.ogg` `.aac` `.opus` · lyrics `.txt` `.lrc` `.srt` `.ass` · narration docs `.pdf` `.epub` `.pptx` `.ppt` `.docx` `.md` `.json` `.jsonl` `.tex` `.latex` `.html` `.txt` `.csv` `.yaml`

---

## Easy Install (No Git Needed)

Follow these simple steps to get **TikTok Wizard** running on your computer:

### Step 1: Download the app
Click this link to download the ZIP file:  
👉 **[Download TikTok Wizard (ZIP)](https://github.com/R03LV1S/TikTokWizard/archive/refs/heads/main.zip)**

### Step 2: Unzip the folder
1. Open your **Downloads** folder.
2. Right-click **`TikTokWizard-main.zip`**.
3. Click **Extract All...** → **Extract**.
4. Open the new **`TikTokWizard-main`** folder.

### Step 3: Start TikTok Wizard
- **Universal (any OS):** Run `python launch.py` (auto-detects OS, GPU, and CPU; sets up environments, verifies GPU PyTorch, downloads or builds the app, and launches it).
- **Windows shortcut:** Double-click **`Start TikTok Wizard.bat`** (delegates to `launch.py`).
- **macOS / Linux shortcut:** Run `sh run.sh` (delegates to `launch.py`).

That's it! On the very first run, the launcher sets up your Python environment, checks your GPU, builds the app, and asks if you want a **TikTok Wizard** shortcut on your Desktop.

> **First-time note:** If Windows shows a blue "protected your PC" popup when double-clicking the launcher, click **More info** → **Run anyway**. The first song alignment also downloads AI models (~1–2 GB) automatically.

<details>
<summary><b>Prerequisites (if the launcher asks for a missing tool)</b></summary>

| Tool | Why | Install |
|---|---|---|
| **Rust** (via rustup) | Builds the desktop shell | https://rustup.rs |
| **uv** (Python 3.11) | Manages the AI worker environment | `powershell -c "irm https://astral.sh/uv/install.ps1 \| iex"` (Win) / `curl -LsSf https://astral.sh/uv/install.sh \| sh` (macOS/Linux) |
| **FFmpeg** | Video rendering | `winget install ffmpeg` (Win) / `brew install ffmpeg` (macOS) / `apt install ffmpeg` (Linux) |

> A NVIDIA GPU, Intel Arc GPU, or Apple Silicon Mac enables fast GPU alignment. CPU-only works too, just slower.
</details>

<details>
<summary><b>For developers (Git clone + auto-updates)</b></summary>

If you prefer using Git so the launcher can auto-update itself on launch:

**Windows:**
```bat
git clone https://github.com/R03LV1S/TikTokWizard.git
cd TikTokWizard
.\Start TikTok Wizard.bat
```

**macOS / Linux:**
```sh
git clone https://github.com/R03LV1S/TikTokWizard.git
cd TikTokWizard
sh run.sh
```
</details>

---

## How to use

The workflow is five steps, left-to-right along the dock at the bottom of the window:

### 1. 📁 Projects — load a song
Drop (or click to select) an **audio file** and its **lyrics file** (plain text, one line per lyric). Click **Run Alignment**. Finished jobs appear under *Saved Projects* so you can reopen them anytime.

### 2. 🎯 Align — automatic word timing
Watch the pipeline: **Stems → Whisper → Dual-CTC → Triangulate → Export**. Live logs and an elapsed timer are shown; you can stop a run at any time. When it finishes, a summary reports confidence and any warnings.

### 3. ✏️ Editor — fix timing by eye and ear
- **▶ Play** with the 9:16 live preview to hear lyrics land on the beat.
- Drag word bubbles on the timeline, or use **Manual** mode with ±10/50 ms nudge buttons for frame-accurate fixes.
- **✨ Auto-Snap** re-snaps a selected line acoustically against the vocal stem.
- Click any word or line to edit the text; **Save** persists everything.

### 4. 🎬 Render — make the video
Pick a **Preset**, then fine-tune via the sidebar tabs: **Backdrop**, **Particles**, **Visualizer**, **Lyrics**, **FX & Cover**, **Export**. Drag elements on the canvas, toggle the 📱 **Safe Zone** (TikTok UI overlay), and hit **⚡ 10s Test Clip** for a fast preview before committing to **🎬 Render Full Video**. Output MP4 lands in your project folder with **Play Video** / **Open Folder** buttons.

### 5. 🎙️ Narrate *(optional)*
Type text and generate speech with F5-TTS (or the offline Windows SAPI fallback) for intros, outros, or voice-over.

### ⚙️ Settings
- **Compute Mode** — Auto (best GPU), Force GPU, or Force CPU.
- **Stem Separator** — BS-Roformer (higher quality) or Kim Vocal 2 (faster).
- **Bidirectional CTC Pass** — on by default; disables a second alignment pass for speed.
- **Delete Cache & Logs** / **Factory Reset** — free disk space or wipe everything.
- **System Diagnostics** — hardware and runtime report.

---

## Architecture

Universal (Windows / macOS / Linux) desktop app. Clean-room repo; V1 is untouched at `Desktop\TikTokWizard`.

| Stratum | Path | Tech |
|---|---|---|
| Domain core (side-effect free) | `crates/tw-core` | Rust — job state machine, canonical ids, Merkle |
| IPC framing | `crates/tw-ipc` | Rust — NDJSON `tw.ipc/1` |
| Desktop shell | `apps/desktop/src-tauri` | Tauri 2 |
| UI | `apps/desktop/ui` | HTML/CSS/JS — Liquid Glass docked theme |
| Worker mesh | `workers/py/tw_worker` | Python 3.11 (uv) stdio worker |
| Engine (imported from V1.0.0) | `workers/py/engine/src` | Greenfield v5.10 |
| Contracts (SSOT) | `schemas/` | JSON Schema 2020-12 |

## Development gates (reproducible)

```sh
cargo test                                  # tw-core + tw-ipc
uv run --no-project --with pytest pytest tests/py/test_v2_worker_contract.py -q
cargo run -p tiktokwizard-desktop           # shell (needs icons: `cargo tauri icon`)
```

Plan: `docs/PLAN.yaml` · Import provenance (sha256 per file): `docs/v1_import_provenance.json`

## License

MIT — see [LICENSE](LICENSE).