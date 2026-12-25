@echo off
setlocal
cd /d "%~dp0"

set "EXE=%~dp0target\release\tiktokwizard-desktop.exe"
set "ICON=%~dp0apps\desktop\src-tauri\icons\icon.ico"
set "LNK=%USERPROFILE%\Desktop\TikTok Wizard.lnk"
set "FLAG_DIR=%LOCALAPPDATA%\TikTokWizard"
set "FLAG=%FLAG_DIR%\shortcut_declined.flag"

echo Checking for updates...
git fetch -q origin main 2>nul
for /f %%i in ('git rev-parse HEAD 2^>nul') do set "LOCAL_REV=%%i"
for /f %%i in ('git rev-parse origin/main 2^>nul') do set "REMOTE_REV=%%i"
if defined REMOTE_REV if not "%LOCAL_REV%"=="%REMOTE_REV%" (
    echo Updating TikTok Wizard...
    git pull --ff-only origin main
    where uv >nul 2>&1 && (
        if exist ".venv\Scripts\python.exe" uv pip sync workers\py\engine\requirements.lock.txt --python .venv\Scripts\python.exe >nul 2>&1
        uv cache prune >nul 2>&1
    )
)

if exist ".venv\Scripts\python.exe" (
    .venv\Scripts\python.exe scripts\ensure_gpu_stack.py
)

echo Checking TikTok Wizard build...
cargo build --release -p tiktokwizard-desktop
if errorlevel 1 (
    pause
    exit /b 1
)

if not exist "%LNK%" if not exist "%FLAG%" (
    choice /C YN /N /M "Desktop shortcut not found. Add TikTok Wizard to your Desktop? [Y/N] "
    if errorlevel 2 (
        if not exist "%FLAG_DIR%" mkdir "%FLAG_DIR%"
        type nul > "%FLAG%"
    ) else (
        powershell -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut('%LNK%'); $s.TargetPath='%EXE%'; $s.WorkingDirectory='%~dp0'; $s.IconLocation='%ICON%'; $s.Save()"
    )
)

start "" "%EXE%"
