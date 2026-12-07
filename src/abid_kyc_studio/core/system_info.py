"""Windows compatibility, CPU architecture, storage, and runtime inspection."""
from __future__ import annotations

import platform
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from abid_kyc_studio.core.constants import MIN_DISK_SPACE_MB, get_app_data_dir, is_frozen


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
    python_version: str
    is_bundled_runtime: bool
    free_disk_mb: int
    total_disk_mb: int
    has_enough_disk_space: bool


def _parse_windows_build(version_str: str) -> int:
    parts = version_str.split(".")
    if len(parts) >= 3:
        try:
            return int(parts[2])
        except ValueError:
            return 0
    return 0


def inspect_system(target_path: Path | None = None) -> SystemCheckResult:
    """Collect Windows compatibility, architecture, and storage metrics."""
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
        python_version=platform.python_version(),
        is_bundled_runtime=is_frozen(),
        free_disk_mb=free_mb,
        total_disk_mb=total_mb,
        has_enough_disk_space=free_mb >= MIN_DISK_SPACE_MB,
    )
