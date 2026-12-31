# SPDX-License-Identifier: MIT
"""Small, side-effect-free hardware probe for `kyojin launch`.

The probe only reads platform information and short sysfs/CLI queries.  It
never imports a GPU framework and never allocates accelerator memory.
"""
from __future__ import annotations

import ctypes
import glob
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Hardware:
    system: str
    machine: str
    accelerator: str
    backend: str
    vendor: str
    ram_gb: float
    vram_gb: float
    unified: bool

    @property
    def memory_gb(self) -> float:
        if self.unified:
            return self.ram_gb
        if self.vram_gb > 0:
            return min(self.ram_gb * 0.75, self.vram_gb)
        return self.ram_gb * 0.75

    def as_dict(self) -> dict:
        data = asdict(self)
        data["memory_gb"] = round(self.memory_gb, 1)
        return data


DRM, KFD = "/sys/class/drm", "/sys/class/kfd/kfd/topology/nodes"
APU = {"gfx1150": "Radeon (Strix Point)", "gfx1151": "Radeon 8060S (Strix Halo)"}   # one memory for the processor and the GPU


def _run_quiet(cmd: list[str], timeout: float = 3.0) -> str | None:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    return p.stdout.strip()


def _windows_ram_gb() -> float:
    class _MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(_MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullTotalPhys / (1024 ** 3)
    except Exception:
        pass
    return 0.0


def _ram_gb() -> float:
    from kyojin_core.engine.kv_budget import physical_ram_bytes
    ram = physical_ram_bytes() or 0
    if ram > 0:
        return ram / (1024 ** 3)
    return _windows_ram_gb() if sys.platform.startswith("win") else 0.0


def _cpu_name() -> str:
    if platform.system() == "Darwin":
        out = _run_quiet(["sysctl", "-n", "machdep.cpu.brand_string"])
        if out:
            return out
    return platform.processor() or platform.machine() or "CPU"


def _nvidia_probe() -> tuple[str, float] | None:
    tool = shutil.which("nvidia-smi")
    if not tool:
        return None
    out = _run_quiet([tool, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    if not out:
        return None
    first = out.splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    name = parts[0] if parts and parts[0] else "NVIDIA GPU"
    vram = 0.0
    if len(parts) > 1:
        try:
            vram = float(parts[1]) / 1024.0
        except ValueError:
            vram = 0.0
    return name, vram


def _amd_vram_gb() -> tuple[str, float]:
    tool = shutil.which("rocm-smi")
    if tool:
        out = _run_quiet([tool, "--showmeminfo", "vram"])
        if out:
            for line in out.splitlines():
                if "Total Memory" in line and "B" in line:
                    nums = re.findall(r"\d+", line.split(":", 1)[-1])
                    if nums:
                        return "AMD GPU (ROCm)", int(nums[-1]) / (1024 ** 3)
    return "AMD GPU (ROCm)", _amd_sysfs_gb("vram")


def _amd_sysfs_gb(kind: str) -> float:
    """the driver's own totals, the largest card: `vram` (on an APU: what the BIOS set aside) or `gtt` (system memory the GPU may use)"""
    best = 0
    for path in glob.glob(f"{DRM}/card[0-9]*/device/mem_info_{kind}_total"):
        try:
            with open(path, encoding="utf-8") as fh:
                best = max(best, int(fh.read().strip()))
        except (OSError, ValueError):
            pass
    return best / (1024 ** 3)


def _amd_arch() -> str:
    """the card's target from the Linux driver (gfx_target_version 110501 is gfx1151), "" without one; install.sh reads the same file"""
    best = 0
    for path in glob.glob(f"{KFD}/*/properties"):
        try:
            with open(path, encoding="utf-8") as fh:
                best = max([best] + [int(v) for v in re.findall(r"^gfx_target_version (\d+)", fh.read(), re.M)])
        except OSError:
            pass
    return f"gfx{best // 10000}{best // 100 % 100:x}{best % 100:x}" if best else ""


def detect_hardware() -> Hardware:
    """Return the detected accelerator and memory, without touching a model."""
    system = platform.system()
    machine = platform.machine()
    ram = _ram_gb()

    if system == "Darwin":
        if machine.lower() in ("arm64", "aarch64"):
            return Hardware(system, machine, _cpu_name(), "mlx", "apple", ram, ram, True)
        return Hardware(system, machine, _cpu_name(), "cpu", "cpu", ram, 0.0, False)

    if system == "Windows":
        gpu = _nvidia_probe()
        if gpu:
            name, vram = gpu
            return Hardware(system, machine, name, "cuda", "nvidia", ram, vram, False)
        return Hardware(system, machine, _cpu_name(), "cpu", "cpu", ram, 0.0, False)

    # Linux and other Unix hosts: dedicated GPU first, CPU fallback.
    gpu = _nvidia_probe()
    if gpu:
        name, vram = gpu
        return Hardware(system, machine, name, "cuda", "nvidia", ram, vram, False)
    arch = _amd_arch()
    if arch in APU:
        usable = min(_amd_sysfs_gb("vram") + _amd_sysfs_gb("gtt") or ram, ram + _amd_sysfs_gb("vram"))   # Linux lends the GPU half of the RAM unless told otherwise
        return Hardware(system, machine, f"AMD {APU[arch]}", "cuda", "amd", usable, usable, True)
    amd_tool = shutil.which("rocm-smi") or shutil.which("rocminfo")
    if amd_tool:
        name, vram = _amd_vram_gb()
        unified = vram <= 0.0 or vram >= ram * 0.75
        return Hardware(system, machine, name, "cuda", "amd", ram, ram if unified else vram, unified)
    return Hardware(system, machine, _cpu_name(), "cpu", "cpu", ram, 0.0, False)
