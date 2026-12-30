@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo  TikTok Wizard v2.0 — Universal Launcher
echo ============================================

where python >nul 2>&1 || where py >nul 2>&1
if errorlevel 1 (
    echo Python is required but was not found.
    echo Install from https://www.python.org/downloads/
    pause
    exit /b 1
)

where python >nul 2>&1 && (python launch.py %*) || (py -3 launch.py %*)
