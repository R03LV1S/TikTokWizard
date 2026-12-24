@echo off
setlocal
cd /d "%~dp0"

set "EXE=%~dp0target\release\tiktokwizard-desktop.exe"
set "ICON=%~dp0apps\desktop\src-tauri\icons\icon.ico"
set "LNK=%USERPROFILE%\Desktop\TikTok Wizard.lnk"
set "FLAG_DIR=%LOCALAPPDATA%\TikTokWizard"
set "FLAG=%FLAG_DIR%\shortcut_declined.flag"

if not exist "%EXE%" (
    echo Building TikTok Wizard ^(release^)...
    cargo build --release -p tiktokwizard-desktop
    if errorlevel 1 (
        pause
        exit /b 1
    )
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
