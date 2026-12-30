# ✦ TikTok Wizard v2.0

**Turn any song into a TikTok-ready lyric video — automatic word-level alignment, a visual sync editor, and a real-time 9:16 render studio.** Desktop app for Windows, macOS, and Linux.

TikTok Wizard analyzes your audio (stem separation + Whisper + dual-CTC consensus), aligns every lyric word to the beat, lets you fine-tune timing visually, and renders a polished vertical video with presets, particles, visualizers, and lyric animation — all locally on your machine.

---

## Features

| Feature | What it does |
|---|---|
| 🎯 **Auto Alignment** | Greenfield v5.10 engine: vocal stem separation (BS-Roformer / Kim Vocal 2) → Whisper transcription → dual-CTC consensus → bidirectional triangulation. Word-level timestamps, fully offline. |
| ✏️ **Sync Editor** | Drag-and-drop timeline, ±10/50 ms nudge buttons, 0.5× playback, manual mode, acoustic **Auto-Snap** to the vocal stem, live 9:16 preview. **New v2.0:** Lock timeline button (🔓/🔒) freezes playhead during playback. |
| 🎬 **Render Studio** | Real-time Web Audio FFT preview with 10 presets, 17 visualizers, 7 lyric styles, particles, backdrop video/image, vinyl rig, Post-FX, TikTok UI safe-zone overlay. Hardware-encoded 9:16 MP4 via FFmpeg. |
| 🎙️ **Narration** | F5-TTS voice generation with offline Windows SAPI fallback. |
| ⚙️ **Settings** | Auto/GPU/CPU compute selection, stem-separator choice, bidirectional CTC toggle, cache & factory reset, system diagnostics. |

**Supported inputs:** audio `.mp3` `.wav` `.flac` `.m4a` `.ogg` `.aac` `.opus` · lyrics `.txt` `.lrc` `.srt` `.ass`

---

## Install — Universal Launcher (v2.0)

One command works on **Windows, macOS, and Linux**. It auto-detects your OS, GPU manufacturer, and CPU manufacturer, installs missing prerequisites, builds the app, and launches it.

### Quick start

```bash
# 1. Clone
git clone https://github.com/R03LV1S/TikTokWizard.git
cd TikTokWizard

# 2. Run (auto-detects OS/GPU/CPU, installs prerequisites, builds, launches)
python launch.py
```

**That's it.** The launcher handles everything:

| Platform | What happens |
|---|---|
| **Windows** | Detects NVIDIA/Intel/AMD GPU → installs Rust/uv/FFmpeg if missing → `cargo build --release` → creates Desktop shortcut → launches |
| **macOS** | Detects Apple Silicon/Intel/AMD GPU → installs via Homebrew if needed → builds universal binary → creates `.app`/Desktop shortcut → launches |
| **Linux** | Detects NVIDIA/Intel/AMD GPU → installs via apt/dnf/pacman → builds → creates `.desktop` entry → launches |

> **First run note:** The initial build takes 3–8 minutes (downloads Rust crates, Python wheels, AI models ~1–2 GB). Subsequent launches are instant.

### Non-interactive / CI mode

```bash
python launch.py --quiet
```

Fails fast on missing prerequisites (no prompts). Use for automated environments.

---

## Alternative: Pre-built installers (if you don't want to build)

Download the latest release for your platform from **GitHub Releases**:

| Platform | File |
|---|---|
| **Windows** | `TikTokWizard-Setup-v2.0.0-windows-x64.exe` or `.msi` |
| **macOS** | `TikTokWizard-v2.0.0-macos.dmg` |
| **Linux** | `TikTokWizard-v2.0.0-linux-x64.AppImage` or `.deb` |

[⬇ Download latest release](https://github.com/R03LV1S/TikTokWizard/releases/latest)

---

## Prerequisites (only if launcher asks)

The universal launcher installs these automatically, but if you prefer manual setup:

| Tool | Why | Install |
|---|---|---|
| **Git** | Source control, auto-updates | [git-scm.com](https://git-scm.com/) |
| **Rust** | Builds the desktop shell | `rustup.rs` |
| **uv** | Python 3.11 manager for AI workers | `curl -LsSf https://astral.sh/uv/install.sh \| sh` (Win: `irm https://astral.sh/uv/install.ps1 \| iex`) |
| **FFmpeg** | Video rendering | `winget install ffmpeg` / `brew install ffmpeg` / `apt install ffmpeg` |

**GPU acceleration (optional but recommended):**

| GPU | Support |
|---|---|
| NVIDIA (CUDA) | ✅ Fastest alignment |
| Intel Arc (XPU) | ✅ Great for Intel GPUs |
| Apple Silicon (MPS) | ✅ Native on M1/M2/M3 |
| AMD (ROCm) | ✅ Linux support |
| CPU only | Works, slower |

---

## How to use

The workflow flows left-to-right along the dock at the bottom:

### 1. 📁 Projects — Load a song
Drop (or click) an **audio file** + **lyrics file** (plain text, one line per lyric). Click **Run Alignment**. Finished jobs appear under *Saved Projects* for reopening.

### 2. 🎯 Align — Automatic word timing
Watch the pipeline: **Stems → Whisper → Dual-CTC → Triangulate → Export**. Live logs + elapsed timer. Stop anytime. Summary shows confidence + warnings.

### 3. ✏️ Editor — Fix timing by eye and ear
- **▶ Play** with 9:16 live preview
- Drag word bubbles on timeline, or **Manual** mode with ±10/50 ms nudge buttons
- **🔓 Lock** button: freezes playhead during playback so you can edit without the view jumping
- **✨ Auto-Snap**: re-snaps a selected word acoustically against the vocal stem
- Click any word/line to edit text; **Save** persists everything

### 4. 🎬 Render — Make the video
Pick a **Preset**, fine-tune via sidebar tabs: **Backdrop**, **Particles**, **Visualizer**, **Lyrics**, **FX & Cover**, **Export**. Drag elements on canvas, toggle 📱 **Safe Zone** (TikTok UI overlay), hit **⚡ 10s Test Clip** for fast preview, then **🎬 Render Full Video**. Output MP4 lands in project folder with **Play Video** / **Open Folder**.

### 5. 🎙️ Narrate *(optional)*
Type text and generate speech with F5-TTS (or offline Windows SAPI fallback) for intros, outros, voice-over.

### ⚙️ Settings
- **Compute Mode** — Auto (best GPU), Force GPU, or Force CPU
- **Stem Separator** — BS-Roformer (HQ) or Kim Vocal 2 (Fast)
- **Bidirectional CTC Pass** — On by default
- **Delete Cache & Logs** / **Factory Reset**
- **System Diagnostics** — Hardware + runtime report

---

## Architecture

Universal (Windows / macOS / Linux) desktop app. Clean-room repo.

| Stratum | Path | Tech |
|---|---|---|
| Domain core | `crates/tw-core` | Rust — job state machine, canonical ids, Merkle |
| IPC framing | `crates/tw-ipc` | Rust — NDJSON `tw.ipc/1` |
| Desktop shell | `apps/desktop/src-tauri` | Tauri 2 |
| UI | `apps/desktop/ui` | HTML/CSS/JS — Liquid Glass docked theme |
| Worker mesh | `workers/py/tw_worker` | Python 3.11 (uv) stdio worker |
| Engine | `workers/py/engine/src` | Greenfield v5.10 |
| Contracts (SSOT) | `schemas/` | JSON Schema 2020-12 |

---

## Development gates (reproducible)

```sh
cargo test                                  # tw-core + tw-ipc
uv run --no-project --with pytest pytest tests/py/test_v2_worker_contract.py -q
cargo run -p tiktokwizard-desktop           # shell (needs icons: `cargo tauri icon`)
```

Plan: `docs/PLAN.yaml` · Import provenance (sha256 per file): `docs/v1_import_provenance.json`

---

## Auto-updates

The app includes **Tauri Updater**. On every launch:
1. Checks GitHub Releases for a newer version
2. Downloads + installs silently in background
3. Notifies you to restart when ready

No manual re-downloads needed.

---

## License

MIT — see [LICENSE](LICENSE).
