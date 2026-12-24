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

if [ ! -x "$EXE" ]; then
    echo "Building TikTok Wizard (release)..."
    cargo build --release -p tiktokwizard-desktop
fi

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
