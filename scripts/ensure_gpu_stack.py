"""Cross-platform GPU PyTorch wheel enforcer. Runs on startup; fast no-op when optimal stack is active."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys


def _detect_gpu_tier() -> str:
    os_name = platform.system().lower()
    if os_name == "darwin":
        return "mps" if platform.machine().lower() in ("arm64", "aarch64") else "cpu"
    if shutil.which("nvidia-smi"):
        try:
            if subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=5).returncode == 0:
                return "cuda"
        except Exception:
            pass
    if os_name == "windows":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name -join ';'"],
                text=True, timeout=8,
            ).lower()
            if "nvidia" in out:
                return "cuda"
            if "intel" in out and ("arc" in out or "battlemage" in out or "b70" in out or "b580" in out or "a770" in out):
                return "xpu"
        except Exception:
            pass
    elif os_name == "linux":
        try:
            out = subprocess.check_output(["lspci"], text=True, timeout=5).lower()
            if "nvidia" in out:
                return "cuda"
            if "intel" in out and ("arc" in out or "dg2" in out or "battlemage" in out):
                return "xpu"
            if "amd" in out and ("radeon" in out or "instinct" in out):
                return "rocm"
        except Exception:
            pass
    return "cpu"


def _current_torch_tag() -> str:
    try:
        import torch  # noqa: PLC0415

        if getattr(torch, "xpu", None) and torch.xpu.is_available():
            return "xpu"
        if torch.cuda.is_available():
            return "rocm" if getattr(torch.version, "hip", None) else "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    except Exception:
        return "missing"


def main() -> int:
    tier = _detect_gpu_tier()
    current = _current_torch_tag()
    if tier == current or tier in ("cpu", "mps"):
        print(f"[gpu-stack] Optimal stack active: {current} (hardware: {tier})")
        return 0

    index_map = {
        "xpu": "https://download.pytorch.org/whl/xpu",
        "cuda": "https://download.pytorch.org/whl/cu126",
        "rocm": "https://download.pytorch.org/whl/rocm6.2",
    }
    url = index_map.get(tier)
    if not url:
        return 0

    print(f"[gpu-stack] Upgrading PyTorch ({current} -> {tier}) from {url} ...")
    uv = shutil.which("uv")
    if uv:
        cmd = [uv, "pip", "install", "--reinstall-package", "torch", "--reinstall-package", "torchaudio",
               "--reinstall-package", "torchvision",
               "--python", sys.executable, "--index-url", url, "torch", "torchaudio", "torchvision"]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--force-reinstall", "--index-url", url, "torch", "torchaudio", "torchvision"]
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
