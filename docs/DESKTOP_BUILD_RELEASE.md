# TikTok Wizard — Desktop Build & Release Guide

## Overview

This document covers how to build, test, and release the TikTok Wizard desktop app across Windows, macOS, and Linux.

## Project Structure

```
TikTokWizard-V2/
├── apps/desktop/ui/           # Frontend (HTML/CSS/JS) — your changes live here
│   ├── index.html             # UI markup (includes lock button)
│   ├── app.js                 # Application logic (drag fix, lock, inspector bindings)
│   └── styles.css             # Liquid glass theme
├── apps/desktop/src-tauri/    # Rust/Tauri backend
│   ├── Cargo.toml             # Rust dependencies (incl. tauri-plugin-updater)
│   ├── tauri.conf.json        # Tauri config (updater endpoints, version)
│   └── src/main.rs            # Rust entry point (updater plugin registered)
├── .github/workflows/
│   ├── ci.yml                 # Test CI (existing)
│   └── release.yml            # Cross-platform build + release (new)
├── scripts/
│   └── build-desktop.sh       # Local build helper (new)
└── workers/py/                # Python alignment/render workers (unchanged)
```

## What Was Fixed

### 1. Timeline drag/resize glitch (app.js)
Words on the timeline now follow your cursor smoothly while dragging or resizing. Previously, the word would disappear mid-drag and jump to a new position on release.

**Root cause:** The drag handler re-rendered the entire timeline on every mouse event, detaching the word bubble being dragged. The fix binds the inspector to the dragged word *without* re-rendering, so the bubble stays attached and moves with the cursor.

### 2. Lock button (app.js + index.html)
New 🔓 Lock / 🔒 Locked button in the timeline toolbar. When locked:
- The playhead stops auto-advancing during playback
- Active word rows stop auto-scrolling into view
- Track/ruler clicks don't jump the playhead

### 3. Liquid glass theme (styles.css)
- Glossy pillbox buttons with hover lifts and glows
- Animated liquid specular sheen on glass panels
- Modern dock-style navigation with circular buttons
- Graceful fallback for older Linux/WebKitGTK builds

## Building Locally

### Prerequisites
- **Rust**: https://rustup.rs/
- **Tauri CLI**: `cargo install tauri-cli --version 2`
- **System dependencies** (Linux only): `libwebkit2gtk-4.0-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev patchelf`

### Run the build
```bash
# From the repo root
./scripts/build-desktop.sh
```

Artifacts appear in `apps/desktop/src-tauri/target/release/`:
- Windows: `.exe` / `.msi`
- macOS: `.dmg`
- Linux: `.AppImage` / `.deb`

## Cross-Platform Releases (CI/CD)

Releases are built automatically via GitHub Actions when you push a git tag (e.g., `v2.0.0`).

### To create a release
```bash
git tag v2.0.0
git push origin v2.0.0
```

GitHub Actions will:
1. Build the app for Windows, macOS, and Linux in parallel
2. Create a GitHub Release with all installers
3. Users can download the installer for their platform

### Auto-Updates

The app includes the Tauri updater plugin. When a new release is published:
- The app checks for updates on startup
- If a new version is available, it downloads and installs automatically
- Users see a notification dialog

## Versioning

Versions follow SemVer (e.g., `2.0.0-alpha.1`). Update the version in:
- `Cargo.toml` (workspace package version)
- `tauri.conf.json` (app version and updater version)

Both must match for the updater to work correctly.

## Testing Checklist

Before shipping a release, verify:

- [ ] Drag a word on the timeline — it follows the cursor smoothly
- [ ] Resize a word pillbox — the width updates in real time
- [ ] Click 🔓 Lock, then play audio — playhead stays frozen
- [ ] Click 🔓 Lock again — playhead resumes tracking
- [ ] Inspector Start/End fields track the currently dragged word
- [ ] Auto-Snap works on the dragged word
- [ ] App launches on Windows, macOS, and Linux

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `cargo-tauri` not found | Run: `cargo install tauri-cli --version 2` |
| Build fails on Linux | Install system deps: `sudo apt-get install -y libwebkit2gtk-4.0-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev patchelf` |
| Updater doesn't check | Verify `tauri.conf.json` updater endpoints and pubkey are set |
| App won't start | Check `apps/desktop/src-tauri/target/release/tiktokwizard-desktop` runs directly |

## Maintenance

- **New feature**: Edit files in `apps/desktop/ui/`, then create a git tag to trigger a release
- **Bug fix**: Same process — fix, tag, push
- **Worker changes**: Python workers in `workers/py/` are separate; they ship alongside the desktop app but don't require a Tauri rebuild unless the Tauri-Rust interface changes
