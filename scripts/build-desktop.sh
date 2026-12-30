#!/usr/bin/env bash
# =============================================================================
# TikTok Wizard — Local Build Script
# =============================================================================
# Builds the Tauri desktop app for the current platform.
# Run this from the repo root: ./scripts/build-desktop.sh
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAURI_DIR="$REPO_ROOT/apps/desktop/src-tauri"

echo "🔧 TikTok Wizard Desktop Build"
echo "Repo root: $REPO_ROOT"

# Detect platform
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) PLATFORM="windows" ;;
  Darwin*)              PLATFORM="macos" ;;
  Linux*)               PLATFORM="linux" ;;
  *)                    echo "❌ Unsupported platform: $(uname -s)"; exit 1 ;;
esac
echo "📦 Platform: $PLATFORM"

# Check Rust
if ! command -v cargo &> /dev/null; then
  echo "❌ Rust/Cargo not found. Install from https://rustup.rs/"
  exit 1
fi

# Check Tauri CLI
if ! command -v cargo-tauri &> /dev/null; then
  echo "📥 Installing Tauri CLI..."
  cargo install tauri-cli --version 2 || true
fi

# Build
echo "🔨 Building Tauri app..."
cd "$TAURI_DIR"
cargo tauri build

echo ""
echo "✅ Build complete!"
echo "📁 Artifacts are in: $TAURI_DIR/target/release/"
echo ""
echo "Next steps:"
echo "  - Windows: .msi / .exe installer"
echo "  - macOS:   .dmg installer"
echo "  - Linux:   .AppImage / .deb"
