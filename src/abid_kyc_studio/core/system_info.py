"""Windows compatibility, CPU architecture, RAM, storage, and runtime inspection."""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

from abid_kyc_studio.core.constants import MIN_DISK_SPACE_MB, get_app_data_dir, get_bundle_dir, is_frozen

try:
    import winreg  # type: ignore
except ImportError:
    winreg = None


@dataclass(frozen=True)
class VCRuntimeStatus:
    """Detection state for Microsoft Visual C++ 2015-2022 x64 runtime components."""

    installed: bool
    version: str
    source: str
    missing_dlls: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class MemoryStatus:
    """Host physical RAM and low-end PC readiness classification."""

    total_ram_mb: int
    available_ram_mb: int
    meets_minimum_4gb: bool
    meets_recommended_8gb: bool
    tier_label: str


@dataclass(frozen=True)
class SystemCheckResult:
    """Snapshot of host Windows environment."""

    os_name: str
    os_release: str
    os_version: str
    windows_build: int
    is_windows_10_or_11: bool
    architecture: str
    is_64bit: bool
    cpu_count: int
    python_version: str
    is_bundled_runtime: bool
    free_disk_mb: int
    total_disk_mb: int
    has_enough_disk_space: bool
    vc_runtime: VCRuntimeStatus
    memory: MemoryStatus


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_system_memory_status() -> MemoryStatus:
    """Query host RAM using Win32 GlobalMemoryStatusEx without external dependencies."""
    total_mb = 0
    avail_mb = 0
    if platform.system() == "Windows":
        try:
            mem = _MEMORYSTATUSEX()
            mem.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):  # type: ignore[attr-defined]
                total_mb = int(mem.ullTotalPhys // (1024 * 1024))
                avail_mb = int(mem.ullAvailPhys // (1024 * 1024))
        except Exception:
            pass

    if total_mb <= 0:
        total_mb = 8192
        avail_mb = 4096

    meets_min = total_mb >= 3800  # ~4 GB physical RAM accounting for hardware reservation
    meets_rec = total_mb >= 7800  # ~8 GB physical RAM
    if meets_rec:
        tier = "Optimal (8 GB+ RAM)"
    elif meets_min:
        tier = "Low-End Optimized (4 GB+ RAM)"
    else:
        tier = "Below 4 GB Minimum"

    return MemoryStatus(
        total_ram_mb=total_mb,
        available_ram_mb=avail_mb,
        meets_minimum_4gb=meets_min,
        meets_recommended_8gb=meets_rec,
        tier_label=tier,
    )


def get_process_memory_mb() -> float:
    """Return current process WorkingSetSize in MB."""
    if platform.system() != "Windows":
        return 0.0
    try:
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        h_proc = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
        if ctypes.windll.psapi.GetProcessMemoryInfo(h_proc, ctypes.byref(counters), counters.cb):  # type: ignore[attr-defined]
            return counters.WorkingSetSize / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def _parse_windows_build(version_str: str) -> int:
    parts = version_str.split(".")
    if len(parts) >= 3:
        try:
            return int(parts[2])
        except ValueError:
            return 0
    return 0


def detect_vc_redist_x64() -> VCRuntimeStatus:
    """Inspect Windows Registry, System32, and bundled _internal for VC++ 2015-2022 x64 DLLs."""
    if platform.system() != "Windows":
        return VCRuntimeStatus(installed=True, version="Non-Windows", source="Host OS")

    required_dlls = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "ucrtbase.dll")
    sys_dir = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    bundle_dir = get_bundle_dir()

    missing: list[str] = []
    found_in_bundle = False
    for dll in required_dlls:
        in_sys = (sys_dir / dll).exists()
        in_bundle = is_frozen() and (bundle_dir / dll).exists()
        if in_bundle and not in_sys:
            found_in_bundle = True
        if not in_sys and not in_bundle:
            missing.append(dll)

    reg_version = ""
    reg_installed = False
    if winreg is not None:
        for subkey in (
            r"SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64",
            r"SOFTWARE\WOW6432Node\Microsoft\VisualStudio\14.0\VC\Runtimes\x64",
        ):
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, subkey) as key:
                    inst_val, _ = winreg.QueryValueEx(key, "Installed")
                    if inst_val == 1:
                        reg_installed = True
                        ver_val, _ = winreg.QueryValueEx(key, "Version")
                        reg_version = str(ver_val).lstrip("vV")
                        break
            except OSError:
                continue

    if not missing and (reg_installed or not is_frozen()):
        return VCRuntimeStatus(
            installed=True,
            version=reg_version or "System32 DLLs Present",
            source="Windows Registry + System32" if reg_installed else "System32",
            missing_dlls=[],
        )

    if not missing and found_in_bundle:
        return VCRuntimeStatus(
            installed=True,
            version=reg_version or "Bundled",
            source="Bundled App Runtime",
            missing_dlls=[],
        )

    if not missing:
        return VCRuntimeStatus(
            installed=True,
            version=reg_version or "Present",
            source="System32",
            missing_dlls=[],
        )

    return VCRuntimeStatus(
        installed=False,
        version=reg_version or "Missing",
        source="Not Installed",
        missing_dlls=missing,
    )


def inspect_system(target_path: Path | None = None) -> SystemCheckResult:
    """Collect Windows compatibility, architecture, RAM, and storage metrics."""
    path = target_path or get_app_data_dir()
    usage = shutil.disk_usage(path)
    free_mb = int(usage.free // (1024 * 1024))
    total_mb = int(usage.total // (1024 * 1024))

    os_name = platform.system()
    os_release = platform.release()
    os_version = platform.version()
    build = _parse_windows_build(os_version) if os_name == "Windows" else 0
    is_win_supported = (os_name == "Windows") and (os_release in {"10", "11"} or build >= 10240)

    machine = platform.machine().upper()
    is_64 = sys.maxsize > 2**32 or machine in {"AMD64", "X86_64", "ARM64"}

    return SystemCheckResult(
        os_name=os_name,
        os_release=os_release,
        os_version=os_version,
        windows_build=build,
        is_windows_10_or_11=is_win_supported,
        architecture=machine or "UNKNOWN",
        is_64bit=is_64,
        cpu_count=os.cpu_count() or 2,
        python_version=platform.python_version(),
        is_bundled_runtime=is_frozen(),
        free_disk_mb=free_mb,
        total_disk_mb=total_mb,
        has_enough_disk_space=free_mb >= MIN_DISK_SPACE_MB,
        vc_runtime=detect_vc_redist_x64(),
        memory=get_system_memory_status(),
    )
