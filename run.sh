#!/usr/bin/env sh
# TikTok Wizard v2.0 launcher (macOS/Linux)
set -eu
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "============================================"
echo "  TikTok Wizard v2.0 — Universal Launcher"
echo "============================================"

if ! command -v python3 >/dev/null 2>&1 && ! command -v python >/dev/null 2>&1; then
    echo "Python is required but was not found."
    echo "Install from https://www.python.org/"
    exit 1
fi

PY=python3
command -v python3 >/dev/null 2>&1 || PY=python

"$PY" launch.py "$@"
