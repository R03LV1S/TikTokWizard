#!/usr/bin/env sh
# TikTok Wizard V2 launcher (macOS/Linux)
cd "$(dirname "$0")" && exec cargo run --release -p tiktokwizard-desktop
