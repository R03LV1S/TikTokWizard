#!/usr/bin/env sh
# TikTok Wizard V2 launcher (macOS/Linux)
set -eu
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

EXE="$ROOT/target/release/tiktokwizard-desktop"
ICON="$ROOT/apps/desktop/src-tauri/icons/icon.png"
OS="$(uname -s)"

if [ "$OS" = "Darwin" ]; then
    LNK="$HOME/Desktop/TikTok Wizard.command"
    FLAG_DIR="$HOME/Library/Application Support/TikTokWizard"
else
    LNK="$HOME/Desktop/TikTok Wizard.desktop"
    FLAG_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/TikTokWizard"
fi
FLAG="$FLAG_DIR/shortcut_declined.flag"

echo "Checking for updates..."
if git fetch -q origin main 2>/dev/null; then
    if [ "$(git rev-parse HEAD 2>/dev/null)" != "$(git rev-parse origin/main 2>/dev/null)" ]; then
        echo "Updating TikTok Wizard..."
        git pull --ff-only origin main
        if command -v uv >/dev/null 2>&1; then
            [ -x ".venv/bin/python" ] && uv pip sync workers/py/engine/requirements.lock.txt --python .venv/bin/python >/dev/null 2>&1 || true
            uv cache prune >/dev/null 2>&1 || true
        fi
    fi
fi

if [ -x ".venv/bin/python" ]; then
    .venv/bin/python scripts/ensure_gpu_stack.py || true
fi

echo "Checking TikTok Wizard build..."
cargo build --release -p tiktokwizard-desktop

if [ ! -e "$LNK" ] && [ ! -f "$FLAG" ] && [ -t 0 ]; then
    printf "Desktop shortcut not found. Add TikTok Wizard to your Desktop? [y/N] "
    read -r ans || ans=""
    case "$ans" in
        [yY]*)
            mkdir -p "$HOME/Desktop"
            if [ "$OS" = "Darwin" ]; then
                printf '#!/usr/bin/env sh\nexec "%s" "$@"\n' "$EXE" > "$LNK"
            else
                printf '[Desktop Entry]\nType=Application\nName=TikTok Wizard\nExec="%s"\nIcon=%s\nTerminal=false\nCategories=AudioVideo;Video;\n' "$EXE" "$ICON" > "$LNK"
            fi
            chmod +x "$LNK"
            ;;
        *)
            mkdir -p "$FLAG_DIR"
            : > "$FLAG"
            ;;
    esac
fi

exec "$EXE" "$@"
