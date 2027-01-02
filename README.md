# ✦ TikTok Wizard v2.0.0

**Turn any song or document into a TikTok-ready video — automatic word-level alignment, a visual sync editor, a real-time 9:16 render studio, and a full local Narration Studio.** Desktop app for Windows, macOS, and Linux.

TikTok Wizard analyzes your audio (stem separation + Whisper + dual-CTC consensus), aligns every lyric word to the beat, lets you fine-tune timing visually, narrates PDFs/EPUBs/decks/markdown with offline AI voices, and renders polished vertical videos with presets, particles, visualizers, and animated text — all locally on your machine.

---

## Features

| Feature | What it does |
|---|---|
| 🎯 **Auto Alignment** | **Greenfield v6.0** clean-room engine (zero V5 imports): 4-stream vocal stem separation (BS-Roformer / Kim Vocal 2) → dual-stream Whisper large-v3 word ASR (`original_mix_vocal_band` + `acapella_full`) → elastic soft-prior DP matching → windowed `MMS_FA` star-CTC forced alignment (lexical non-blank peak pooling + typed `MmsFaBundle`) → backing-echo NCC burst recovery (`0.92–0.96` envelope correlation) → 2 ms onset snapping. Word-level timestamps, 100% offline. |
| ✏️ **Sync Editor** | Press-and-hold panning timeline, transport deck underneath (`« 5s`, `▶ Play`, `⏸ Pause`, `⏹ Stop`, `5s »`), labeled **Speed** toggle (`0.25x` / `0.5x` / `1x`), `◀` / `▶` prev/next word jump, single-click hill-climb **Auto-Snap**, color-coded confidence bubbles with `⚠` tooltip, and **`✓ Lock 1.00`** for individual words or entire sentences. |
| 🎬 **Render Studio** | Real-time Web Audio FFT preview with **🎵 Music** (10 presets) & **🎙 Speech** (4 presets) profiles, 17 visualizers, 7 lyric styles, Slow Zoom, multi-pass Bloom, Word & Letter spacing, 3D Lightspeed Warp & Driving in Snow particles, adaptive kick-onset beat reactivity, draggable TikTok safe-zone overlay, and `⟲ Full Reset`. Hardware-encoded 9:16 MP4 via FFmpeg. |
| 🎙️ **Narration Studio** | Dedicated isolated `.venv-narration` environment. Ingests `.pdf` (with scanned `needs_ocr` detection), `.epub`, `.pptx` (with speaker notes), `.docx`, `.html`, `.md`, `.json`/`.jsonl`, `.tex`/`.latex`, and `.txt`/`.csv`/`.yaml`. Toggleable Paragraph/Page Reader, dual-language **NLLB-200** offline translation (16 languages), GPU-first **Kokoro-82M** / **F5-TTS** / **MMS-TTS** + CPU **Piper** / **Windows SAPI**, local voice cloning (consent + SHA-256), persistent SQLite WAL bookmarks, **chapterized `.m4b` / `.mp3` / `.wav` export** (`-18 LUFS`), and 1-click **`🎬 Para → Render` / `🎬 Page → Render`** bridge. |
| ⚙️ **Settings** | Auto/GPU/CPU compute selection, stem-separator choice, bidirectional CTC toggle, cache & factory reset, system diagnostics. |

**Supported inputs:**
- **Audio:** `.mp3` `.wav` `.flac` `.m4a` `.ogg` `.aac` `.opus`
- **Lyrics:** `.txt` `.lrc` `.srt` `.ass`
- **Documents (Narration):** `.pdf` `.epub` `.pptx` `.docx` `.html` `.md` `.json` `.jsonl` `.tex` `.latex` `.txt` `.csv` `.yaml`

---

## Easy Install (No Git Needed — ZIP)

1. **Download the ZIP:** [Download TikTok Wizard (ZIP)](https://github.com/R03LV1S/TikTokWizard/archive/refs/heads/main.zip) to save `TikTokWizard-main.zip`.
2. **Unzip the folder:** Open Downloads, right-click the ZIP, choose **Extract All... → Extract**, and open `TikTokWizard-main`.
3. **Launch the app:**
   - **Windows:** Double-click `Start TikTok Wizard.bat` (click **More info → Run anyway** if SmartScreen prompts).
   - **macOS / Linux:** Run `sh run.sh` (or `python launch.py`).

The launcher automatically detects your OS, GPU, and CPU, bootstraps both isolated Python environments (`.venv` for Karaoke, `.venv-narration` for Narration), builds the app, and launches it.

> **First run note:** The initial setup takes 3–8 minutes (downloads Rust crates, Python wheels, and AI models ~1–2 GB). Subsequent launches are instant.

---

## Install — Universal Launcher (v2.0.0)

One command works on **Windows, macOS, and Linux**:

```bash
# 1. Clone (optional — makes updating easy with git pull)
git clone https://github.com/R03LV1S/TikTokWizard.git
cd TikTokWizard

# 2. Run (auto-detects OS/GPU/CPU, installs prerequisites, builds, launches)
python launch.py
```

| Platform | What happens |
|---|---|
| **Windows** | Detects NVIDIA/Intel/AMD GPU → installs Rust/uv/FFmpeg if missing → `cargo build --release` → creates Desktop shortcut → launches |
| **macOS** | Detects Apple Silicon/Intel/AMD GPU → installs via Homebrew if needed → builds universal binary → creates `.app`/Desktop shortcut → launches |
| **Linux** | Detects NVIDIA/Intel/AMD GPU → installs via apt/dnf/pacman → builds → creates `.desktop` entry → launches |

### Non-interactive / CI mode

```bash
python launch.py --quiet
```

Fails fast on missing prerequisites (no prompts). Use for automated environments.

---

## Pre-built releases (optional)

When available, download pre-built installers for `v2.0.0` from **GitHub Releases**:

- **Windows:** `.exe` / `.msi`
- **macOS:** `.dmg`
- **Linux:** `.AppImage` / `.deb`

[⬇ GitHub Releases](https://github.com/R03LV1S/TikTokWizard/releases/latest)

---

## Prerequisites (only if launcher asks)

The universal launcher installs these automatically, but if you prefer manual setup:

| Tool | Why | Install |
|---|---|---|
| **Git** | Optional source control & updates | [git-scm.com](https://git-scm.com/) |
| **Rust** | Builds the desktop shell | [rustup.rs](https://rustup.rs) |
| **uv** | Python 3.11 manager for isolated AI workers | `curl -LsSf https://astral.sh/uv/install.sh \| sh` (Win: `irm https://astral.sh/uv/install.ps1 \| iex`) |
| **FFmpeg** | Video rendering & `.m4b`/`.mp3` export | `winget install ffmpeg` / `brew install ffmpeg` / `apt install ffmpeg` |

**GPU acceleration (optional but recommended):**

| GPU | Support |
|---|---|
| NVIDIA (CUDA) | ✅ Fastest alignment & TTS |
| Intel Arc (XPU) | ✅ Native Intel GPU acceleration |
| Apple Silicon (MPS) | ✅ Native on M1/M2/M3 |
| AMD (ROCm) | ✅ Linux support |
| CPU only | Works, slower |

---

## How to use

The workflow flows left-to-right along the dock at the bottom (with a flush hide/show toggle pill right beneath it):

### 1. 📁 Projects — Load a song
Drop (or click) an **audio file** + **lyrics file** (plain text, one line per lyric). Click **Run Alignment**. Finished jobs appear under *Saved Projects* for reopening.

### 2. 🎯 Align — Automatic word timing (Greenfield v6.0)
Watch the clean-room pipeline: **4-Stream Stems → Dual-Stream Whisper large-v3 → Elastic Soft-Prior DP → Windowed `MMS_FA` Star-CTC → Backing-Echo NCC Burst Recovery → 2 ms Onset Snap → Export**. Live logs + elapsed timer. Stop anytime. Summary shows multi-signal heuristic confidence (`ctc`, `asr`, `voice`, `stability`, `duration`) + actionable warnings.

> **Verified benchmark (`PaoPao - De Nota en Nota (Trance Remix)`, 235.4 s):** `60/60` lines & `229/229` words anchored · mean confidence `0.807` (median `0.838`, `79.9% >= 0.70`) · `0` V5 imports · all 5 QA gates passing (`strict_monotonic`, `utf8_surface_identity`, `zero_v5_imports`, `decoupled_confidence_cap`, `confidence_bounds`).

> **Headless CLI / legacy alias:** `tw_worker` defaults to `auto` → **Greenfield v6.0** (`greenfield_v6_elastic_audio_first`). The standalone V6 core can also be invoked directly in Python via `from src.align_v6 import V6AlignmentEngine` (legacy `v2`/`v5` alias remains available for regression comparisons).

### 3. ✏️ Editor — Fix timing by eye and ear
- **Press-and-hold panning** anywhere on the timeline to move through the song smoothly
- **Transport deck beneath the timeline:** `« 5s`, `▶ Play`, `⏸ Pause`, `⏹ Stop`, `5s »`, labeled **`Speed`** (`0.25x | 0.5x | 1x`), and **`◀` / `▶`** prev/next word jump buttons
- **Color-coded confidence bubbles:** default (`≥ 0.91`), lime (`0.75–0.90`), yellow (`0.50–0.74`), orange (`0.25–0.49`), red (`< 0.25`) with `⚠` tooltip icon
- **`✓ Lock 1.00`:** manually lock individual words or entire sentences to `1.00` confidence (restores default color scheme)
- **✨ Auto-Snap:** single-click hill-climb search (~40 ms steps) against the vocal stem — never downgrades confidence
- **Manual mode** with ±10/50 ms nudge buttons
- **🔓 Lock** button: freezes playhead during playback so you can edit without the view jumping
- **📊 Stack / 📏 Compress** toggle: stack vertically or compress with overlap badges
- **Multi-select & group drag:** Ctrl/Cmd+Click toggle, Shift+Click range, drag-box lasso on empty timeline
- Click any word/line to edit text; **Save** persists everything

### 4. 🎬 Render — Make the video
- Switch between **🎵 Music** (10 presets) and **🎙 Speech** (4 narration presets: *Clean Storytime*, *Editorial Explainer*, *Warm Audiobook*, *Bold Facts / Hook*)
- Fine-tune via sidebar tabs: **Backdrop**, **Particles** (incl. 3D Lightspeed Warp & Driving in Snow), **Visualizer** (17 styles, 100% bottom reach), **Lyrics** (7 styles, Word & Letter spacing, two-pass Z-order), **FX & Cover** (Slow Zoom, multi-pass Bloom, adaptive beat reactivity), **Export**
- Drag elements directly on canvas, toggle 📱 **Safe Zone** (draggable TikTok UI overlay), or click **`⟲ Full Reset`**
- Hit **⚡ 10s Test Clip** for a fast check, then **🎬 Render Full Video** (outputs 9:16 MP4)

### 5. 🎙️ Narrate — Full local Narration Studio
- Attach a **PDF, EPUB, PPTX, DOCX, HTML, MD, JSON/JSONL, LaTeX, or TXT/CSV/YAML** file
- Toggle the **Paragraph/Page Reader** (`A−`/`A+`, click any sentence to jump)
- Use the **Transport Deck** (`◀¶`, `◀S`, `▶/⏸`, `S▶`, `¶▶`, `⏹`, pitch-locked `0.5×–3.0×` Speed, live sentence/paragraph pauses; `Esc`×2 stops immediately)
- Choose a voice engine (**Kokoro-82M**, **F5-TTS**, **MMS-TTS**, **Piper**, or **Windows SAPI**) and click **🔊 Preview Voice**
- Translate offline with **NLLB-200** (16 languages) with dual-language Reader support
- Register local voice-clone samples (consent attestation + SHA-256 + silence trimming)
- Persistent **SQLite WAL bookmarks** with 3-tier fuzzy re-anchoring when a source file changes
- Export **chapterized `.m4b` / `.mp3` / `.wav`** audiobooks (`-18 LUFS` `loudnorm`)
- Click **`🎬 Para → Render`** or **`🎬 Page → Render`** to send narration straight into Render Studio (`Speech` profile)

### ⚙️ Settings
- **Compute Mode** — Auto (best GPU), Force GPU, or Force CPU
- **Stem Separator** — BS-Roformer (HQ) or Kim Vocal 2 (Fast)
- **Bidirectional CTC Pass** — On by default
- **Purge Cache / Reset Places / Delete Cache & Logs / Factory Reset**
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
| Worker mesh | `workers/py/tw_worker` | Python 3.11 (`uv`) stdio worker |
| Karaoke venv | `.venv` | `torch` + `onnxruntime-directml` / CUDA / MPS |
| Narration venv | `.venv-narration` | Isolated TTS, ingestion (`pymupdf`), NLLB-200 |
| Engine | `workers/py/engine/src/align_v6` | **Greenfield v6.0** (clean-room audio-first dual-stream + star-CTC) |
| Contracts (SSOT) | `schemas/` | JSON Schema 2020-12 |

---

## Development gates (reproducible)

```sh
cargo test                                  # tw-core + tw-ipc
uv run --no-project --with pytest pytest tests/py/test_v2_worker_contract.py -q
cargo run -p tiktokwizard-desktop           # shell
```

Plan: `docs/PLAN.yaml` · Import provenance (sha256 per file): `docs/v1_import_provenance.json`

---

## Updates

To update TikTok Wizard:
- **Git install:** run `git pull && python launch.py`
- **ZIP install:** download the latest [main.zip](https://github.com/R03LV1S/TikTokWizard/archive/refs/heads/main.zip) or check [GitHub Releases](https://github.com/R03LV1S/TikTokWizard/releases/latest)

---

## License

MIT — see [LICENSE](LICENSE).
