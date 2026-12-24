@echo off
rem TikTok Wizard V2 launcher (thin Windows shim; macOS/Linux: run.sh)
cd /d "%~dp0"
cargo run --release -p tiktokwizard-desktop
if errorlevel 1 pause
