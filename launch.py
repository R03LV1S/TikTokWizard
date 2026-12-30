#!/usr/bin/env python3
"""
TikTok Wizard — Universal Launcher (v2.0)
==========================================
Single entry point for Windows, macOS, and Linux.
Auto-detects OS, GPU manufacturer, and CPU manufacturer,
then installs prerequisites, builds/downloads the app, and launches it.

Usage:
    python launch.py          # Interactive (prompts for missing tools)
    python launch.py --quiet  # Non-interactive (fail fast on missing tools)
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent
EXE_NAME = "tiktokwizard-desktop"
EXE_EXT = ".exe" if platform.system() == "Windows" else ""
EXE_PATH = ROOT / "target" / "release" / f"{EXE_NAME}{EXE_EXT}"
ICON_PATH = ROOT / "apps" / "desktop" / "src-tauri" / "icons" / f"icon{'.ico' if platform.system() == 'Windows' else '.png'}"
GITHUB_REPO = "R03LV1S/TikTokWizard"


def log(msg: str, level: str = "INFO") -> None:
    print(f"[{level}] {msg}")


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    log(f"$ {' '.join(cmd)}")
    return subprocess.run(cmd, check=kwargs.pop("check", True), **kwargs)


def which(tool: str) -> Optional[str]:
    return shutil.which(tool)


def detect_os() -> str:
    system = platform.system()
    if system == "Windows":
        return "windows"
    if system == "Darwin":
        return "macos"
    if system == "Linux":
        return "linux"
    return system.lower()


def detect_gpu() -> str:
    """Return best-guess GPU manufacturer: nvidia, intel, apple, amd, or unknown."""
    system = platform.system()
    try:
        if system == "Windows":
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name -join ';'"],
                text=True, timeout=8,
            ).upper()
            if "NVIDIA" in out:
                return "nvidia"
            if "INTEL" in out or "ARC" in out:
                return "intel"
            if "AMD" in out or "RADEON" in out:
                return "amd"
        elif system == "Darwin":
            out = subprocess.check_output(
                ["system_profiler", "SPDisplaysDataType"], text=True, timeout=8
            ).upper()
            if "APPLE" in out or "M1" in out or "M2" in out or "M3" in out or "M4" in out:
                return "apple"
            if "AMD" in out or "RADEON" in out:
                return "amd"
            if "INTEL" in out:
                return "intel"
        elif system == "Linux":
            out = subprocess.check_output(["lspci"], text=True, timeout=5).upper()
            if "NVIDIA" in out:
                return "nvidia"
            if "INTEL" in out or "ARC" in out:
                return "intel"
            if "AMD" in out or "RADEON" in out:
                return "amd"
    except Exception:
        pass
    return "unknown"


def detect_cpu() -> str:
    """Return best-guess CPU manufacturer: intel, amd, apple, arm, or unknown."""
    system = platform.system()
    try:
        if system == "Windows":
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True, timeout=8,
            ).upper()
            if "INTEL" in out:
                return "intel"
            if "AMD" in out:
                return "amd"
            if "QUALCOMM" in out or "ARM" in out:
                return "arm"
        elif system == "Darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=5
            ).upper()
            if "APPLE" in out:
                return "apple"
            if "INTEL" in out:
                return "intel"
        else:
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
                out = f.read().upper()
            if "INTEL" in out:
                return "intel"
            if "AMD" in out:
                return "amd"
            if "ARM" in out:
                return "arm"
    except Exception:
        pass
    return "unknown"


def check_tool(name: str) -> bool:
    return which(name) is not None


def ensure_prerequisites(quiet: bool = False) -> bool:
    """Check for Git, Rust, uv, FFmpeg. Return True if all present."""
    required = {
        "git": "Git (git-scm.com)",
        "rustc": "Rust (rustup.rs)",
        "cargo": "Cargo (part of Rust)",
        "uv": "uv (Python manager, astral.sh)",
        "ffmpeg": "FFmpeg (video export)",
    }
    missing = []
    for tool, label in required.items():
        if not check_tool(tool):
            missing.append((tool, label))

    if not missing:
        log("All prerequisites present.")
        return True

    log("Missing prerequisites:", "WARN")
    for tool, label in missing:
        log(f"  - {tool}: {label}", "WARN")

    if quiet:
        log("Run with --interactive to install missing tools, or install manually.", "ERROR")
        return False

    print("\nTikTok Wizard needs these tools installed first:\n")
    for tool, label in missing:
        print(f"  {tool} — {label}")
    print()
    ans = input("Install missing tools now? [y/N] ").strip().lower()
    if ans != "y":
        log("Cannot proceed without prerequisites.", "ERROR")
        return False

    os_name = detect_os()
    for tool, label in missing:
        if tool == "git":
            if os_name == "windows":
                log("Please install Git from https://git-scm.com/download/win", "WARN")
            else:
                log("Please install Git via your package manager", "WARN")
        elif tool in ("rustc", "cargo"):
            log("Install Rust from https://rustup.rs/", "WARN")
        elif tool == "uv":
            if os_name == "windows":
                run(["powershell", "-ExecutionPolicy", "ByPass", "-c", "irm https://astral.sh/uv/install.ps1 | iex"])
            else:
                subprocess.run("curl -LsSf https://astral.sh/uv/install.sh | sh", shell=True, check=True)
        elif tool == "ffmpeg":
            if os_name == "windows":
                run(["winget", "install", "ffmpeg"])
            elif os_name == "macos":
                run(["brew", "install", "ffmpeg"])
            else:
                run(["sudo", "apt-get", "install", "-y", "ffmpeg"])

    # Re-check
    still_missing = [t for t in required if not check_tool(t)]
    if still_missing:
        log(f"Still missing: {', '.join(still_missing)}", "ERROR")
        return False
    log("Prerequisites installed.")
    return True


def download_release(quiet: bool = False) -> Optional[Path]:
    """Download the latest pre-built release for this OS from GitHub."""
    os_name = detect_os()
    asset_map = {
        "windows": f"TikTokWizard-Setup-latest-windows-x64.exe",
        "macos": f"TikTokWizard-latest-macos.dmg",
        "linux": f"TikTokWizard-latest-linux-x64.AppImage",
    }
    asset = asset_map.get(os_name)
    if not asset:
        log(f"No pre-built asset for {os_name}", "WARN")
        return None

    url = f"https://github.com/{GITHUB_REPO}/releases/latest/download/{asset}"
    dest = ROOT / f"tiktokwizard-installer-{os_name}"
    try:
        log(f"Downloading {asset}...")
        urllib.request.urlretrieve(url, dest)
        log(f"Downloaded to {dest}")
        return dest
    except Exception as e:
        log(f"Download failed: {e}", "WARN")
        return None


def build_from_source(quiet: bool = False) -> bool:
    """Build the Tauri desktop app from source."""
    log("Building TikTok Wizard from source (this may take several minutes)...")
    try:
        run(["cargo", "build", "--release", "-p", "tiktokwizard-desktop"], cwd=ROOT / "apps" / "desktop" / "src-tauri")
        log("Build complete.")
        return True
    except subprocess.CalledProcessError as e:
        log(f"Build failed: {e}", "ERROR")
        return False


def _venv_python(venv_name: str) -> Path:
    is_win = platform.system() == "Windows"
    return ROOT / venv_name / ("Scripts" if is_win else "bin") / ("python.exe" if is_win else "python")


def install_python_worker(quiet: bool = False) -> None:
    """Set up the isolated Karaoke Python worker environment (.venv) with uv and GPU PyTorch."""
    venv_python = _venv_python(".venv")
    if not venv_python.exists():
        log("Creating Karaoke Python virtual environment (.venv)...")
        run(["uv", "venv", ".venv", "--python", "3.11"], cwd=ROOT)
    req_lock = ROOT / "workers" / "py" / "engine" / "requirements.lock.txt"
    if req_lock.exists() and venv_python.exists():
        log("Installing Karaoke worker dependencies...")
        run(["uv", "pip", "sync", str(req_lock), "--python", str(venv_python)],
            cwd=ROOT, check=False)
    gpu_script = ROOT / "scripts" / "ensure_gpu_stack.py"
    if gpu_script.exists() and venv_python.exists():
        log("Verifying Karaoke GPU PyTorch stack...")
        run([str(venv_python), str(gpu_script)], cwd=ROOT, check=False)


def install_narration_worker(quiet: bool = False) -> None:
    """Set up the isolated Narration Studio environment (.venv-narration) with uv and GPU PyTorch."""
    req_nar = ROOT / "workers" / "py" / "tw_worker" / "narration" / "requirements-narration.txt"
    if not req_nar.exists():
        return
    venv_python = _venv_python(".venv-narration")
    if not venv_python.exists():
        log("Creating isolated Narration Studio environment (.venv-narration)...")
        run(["uv", "venv", ".venv-narration", "--python", "3.11"], cwd=ROOT)
    if venv_python.exists():
        log("Installing Narration Studio dependencies (.venv-narration)...")
        run(["uv", "pip", "install", "--python", str(venv_python), "-r", str(req_nar)],
            cwd=ROOT, check=False)
        gpu_script = ROOT / "scripts" / "ensure_gpu_stack.py"
        if gpu_script.exists():
            log("Verifying Narration GPU PyTorch stack...")
            run([str(venv_python), str(gpu_script)], cwd=ROOT, check=False)


def create_shortcut() -> None:
    """Optionally create a desktop shortcut."""
    system = platform.system()
    if system == "Windows":
        desktop = Path(os.environ.get("USERPROFILE", Path.home())) / "Desktop"
        lnk = desktop / "TikTok Wizard.lnk"
        if not lnk.exists():
            ps = (f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{lnk}'); "
                  f"$s.TargetPath='{EXE_PATH}'; $s.WorkingDirectory='{ROOT}'; "
                  f"$s.IconLocation='{ICON_PATH}'; $s.Save()")
            run(["powershell", "-NoProfile", "-Command", ps], check=False)
    else:
        desktop = Path.home() / "Desktop"
        lnk = desktop / "TikTok Wizard.desktop"
        if not lnk.exists():
            lnk.write_text(
                f"[Desktop Entry]\n"
                f"Type=Application\n"
                f"Name=TikTok Wizard\n"
                f"Exec='{EXE_PATH}'\n"
                f"Icon={ICON_PATH}\n"
                f"Terminal=false\n"
                f"Categories=AudioVideo;Video;\n"
            )
            lnk.chmod(0o755)


def launch() -> None:
    """Launch the built desktop app."""
    if not EXE_PATH.exists():
        log(f"Executable not found at {EXE_PATH}", "ERROR")
        sys.exit(1)
    log(f"Launching TikTok Wizard ({detect_gpu()} GPU, {detect_cpu()} CPU)...")
    if platform.system() == "Windows":
        subprocess.Popen([str(EXE_PATH)], cwd=str(ROOT))
    else:
        os.execv(str(EXE_PATH), [str(EXE_PATH)])


def main() -> None:
    parser = argparse.ArgumentParser(description="TikTok Wizard Universal Launcher")
    parser.add_argument("--quiet", action="store_true", help="Non-interactive mode")
    args = parser.parse_args()

    print("=" * 60)
    print("  TikTok Wizard v2.0 — Universal Launcher")
    print("=" * 60)
    print(f"OS:      {detect_os()}")
    print(f"GPU:     {detect_gpu()}")
    print(f"CPU:     {detect_cpu()}")
    print(f"Python:  {sys.version.split()[0]}")
    print("=" * 60)

    if not ensure_prerequisites(quiet=args.quiet):
        sys.exit(1)

    install_python_worker(quiet=args.quiet)
    install_narration_worker(quiet=args.quiet)

    if EXE_PATH.exists():
        log("Pre-built executable found.")
    else:
        installer = download_release(quiet=args.quiet)
        if installer:
            log(f"Run {installer} to install, then re-run this launcher.")
            return
        if not build_from_source(quiet=args.quiet):
            sys.exit(1)

    create_shortcut()
    launch()


if __name__ == "__main__":
    main()
