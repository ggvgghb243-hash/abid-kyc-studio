"""Secure ADB discovery, device diagnostics, and screenshot capture."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from abid_kyc_studio.core.constants import get_tools_dir
from abid_kyc_studio.core.logger import get_log_manager

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ENDPOINT_PATTERN = re.compile(r"^[A-Za-z0-9._-]+:\d{1,5}$")


@dataclass(frozen=True)
class AdbDiscoveryResult:
    """Result of searching for a working adb.exe executable."""

    found: bool
    adb_path: Path | None
    version: str
    source: str
    searched_locations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AdbDeviceInfo:
    """Detailed status and properties for an ADB-connected Android device/emulator."""

    serial: str
    state: str
    model: str
    manufacturer: str
    android_version: str
    screen_resolution: str
    transport_info: str


def _run_subprocess(args: list[str], timeout: float = 10.0) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        args,
        capture_output=True,
        timeout=timeout,
        shell=False,
        creationflags=CREATE_NO_WINDOW,
    )


def get_adb_version(adb_path: Path) -> str | None:
    """Verify an ADB binary responds to `adb version`."""
    if not adb_path.exists() or not adb_path.is_file():
        return None
    try:
        proc = _run_subprocess([str(adb_path), "version"], timeout=5.0)
        if proc.returncode == 0:
            out = proc.stdout.decode("utf-8", errors="replace").strip().splitlines()
            return out[0] if out else "ADB detected"
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def discover_adb(
    custom_path: str | Path | None = None,
    ldplayer_dirs: list[Path] | None = None,
) -> AdbDiscoveryResult:
    """Locate adb.exe across user configuration, app-managed tools, PATH, and emulator dirs."""
    candidates: list[tuple[str, Path]] = []
    searched: list[str] = []

    if custom_path:
        candidates.append(("User-configured ADB", Path(custom_path)))

    managed_adb = get_tools_dir() / "platform-tools" / "adb.exe"
    candidates.append(("App-managed Platform-Tools", managed_adb))

    which_adb = shutil.which("adb")
    if which_adb:
        candidates.append(("System PATH", Path(which_adb)))

    if ldplayer_dirs:
        for d in ldplayer_dirs:
            candidates.append((f"LDPlayer ({d.name})", d / "adb.exe"))

    local_app = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    candidates.extend(
        [
            ("Android SDK (LocalAppData)", local_app / "Android" / "Sdk" / "platform-tools" / "adb.exe"),
            ("C:\\Android Platform-Tools", Path("C:/Android/platform-tools/adb.exe")),
            ("C:\\platform-tools", Path("C:/platform-tools/adb.exe")),
        ]
    )

    seen_paths: set[str] = set()
    for source_label, path in candidates:
        norm = str(path).lower()
        if norm in seen_paths:
            continue
        seen_paths.add(norm)
        searched.append(str(path))
        ver = get_adb_version(path)
        if ver:
            return AdbDiscoveryResult(
                found=True,
                adb_path=path,
                version=ver,
                source=source_label,
                searched_locations=searched,
            )

    return AdbDiscoveryResult(
        found=False,
        adb_path=None,
        version="",
        source="Not found",
        searched_locations=searched,
    )


class AdbManager:
    """Execute read-only diagnostics, user-confirmed connections, and screenshot capture via ADB."""

    def __init__(self, adb_path: Path | None = None) -> None:
        self.adb_path = adb_path
        self._log = get_log_manager().get_logger("emulator")

    def set_adb_path(self, adb_path: Path | None) -> None:
        self.adb_path = adb_path

    def _exec_text(self, args: list[str], timeout: float = 10.0) -> tuple[int, str, str]:
        if not self.adb_path or not self.adb_path.exists():
            raise FileNotFoundError("ADB executable is not configured or not found.")
        proc = _run_subprocess([str(self.adb_path), *args], timeout=timeout)
        stdout = proc.stdout.decode("utf-8", errors="replace").strip()
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        return proc.returncode, stdout, stderr

    def get_prop(self, serial: str, prop_name: str) -> str:
        """Query an Android system property via `adb -s <serial> shell getprop`."""
        try:
            rc, out, _ = self._exec_text(["-s", serial, "shell", "getprop", prop_name], timeout=5.0)
            return out.strip() if rc == 0 else ""
        except (OSError, subprocess.SubprocessError):
            return ""

    def get_screen_resolution(self, serial: str) -> str:
        """Query device screen resolution via `wm size`."""
        try:
            rc, out, _ = self._exec_text(["-s", serial, "shell", "wm", "size"], timeout=5.0)
            if rc == 0 and out:
                # Prefer Override size if present, else Physical size
                lines = [ln.strip() for ln in out.splitlines() if ":" in ln]
                if lines:
                    return lines[-1].split(":", 1)[1].strip()
        except (OSError, subprocess.SubprocessError):
            pass
        return "Unknown"

    def list_devices(self) -> list[AdbDeviceInfo]:
        """List connected ADB devices and fetch metadata for online devices."""
        rc, out, err = self._exec_text(["devices", "-l"], timeout=8.0)
        if rc != 0:
            self._log.warning("adb devices failed (%s): %s", rc, err)
            return []

        devices: list[AdbDeviceInfo] = []
        for line in out.splitlines()[1:]:
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) < 2:
                continue
            serial, state = parts[0], parts[1]
            transport = " ".join(parts[2:])

            if state == "device":
                model = self.get_prop(serial, "ro.product.model") or "Unknown"
                manufacturer = self.get_prop(serial, "ro.product.manufacturer") or "Unknown"
                android_ver = self.get_prop(serial, "ro.build.version.release") or "Unknown"
                res = self.get_screen_resolution(serial)
            else:
                model = "Unavailable"
                manufacturer = "-"
                android_ver = "-"
                res = "-"

            devices.append(
                AdbDeviceInfo(
                    serial=serial,
                    state=state,
                    model=model,
                    manufacturer=manufacturer,
                    android_version=android_ver,
                    screen_resolution=res,
                    transport_info=transport,
                )
            )
        return devices

    def connect_endpoint(self, endpoint: str) -> tuple[bool, str]:
        """Connect to a user-confirmed host:port ADB endpoint."""
        clean = endpoint.strip()
        if not ENDPOINT_PATTERN.match(clean):
            return False, "Invalid endpoint format. Expected host:port (for example, 127.0.0.1:5555)."
        port = int(clean.rsplit(":", 1)[1])
        if port < 1 or port > 65535:
            return False, "Port number must be between 1 and 65535."

        self._log.info("Connecting to ADB endpoint %s", clean)
        rc, out, err = self._exec_text(["connect", clean], timeout=10.0)
        msg = out or err or f"ADB exited with code {rc}"
        success = rc == 0 and ("connected" in msg.lower() or "already connected" in msg.lower())
        if success:
            self._log.info("ADB connection response: %s", msg)
        else:
            self._log.warning("ADB connection failed: %s", msg)
        return success, msg

    def disconnect_endpoint(self, endpoint: str) -> tuple[bool, str]:
        """Disconnect a specific ADB endpoint."""
        clean = endpoint.strip()
        rc, out, err = self._exec_text(["disconnect", clean], timeout=6.0)
        msg = out or err or f"ADB exited with code {rc}"
        return rc == 0, msg

    def capture_screenshot(self, serial: str, destination: Path) -> Path:
        """Capture an PNG screenshot from a connected device/emulator."""
        if not self.adb_path or not self.adb_path.exists():
            raise FileNotFoundError("ADB executable is not configured.")
        proc = _run_subprocess([str(self.adb_path), "-s", serial, "exec-out", "screencap", "-p"], timeout=15.0)
        if proc.returncode != 0 or not proc.stdout.startswith(b"\x89PNG"):
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Failed to capture screenshot from {serial}: {err or 'invalid PNG stream'}")

        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(proc.stdout)
        self._log.info("Captured emulator screenshot from %s -> %s", serial, destination)
        return destination

    @staticmethod
    def troubleshooting_tips() -> list[str]:
        return [
            "Ensure the emulator instance is fully booted before probing ADB.",
            "In LDPlayer Settings -> Other Settings, set ADB Debugging to 'Open local connection' or 'Open remote connection'.",
            "Verify the discovered ADB port in LDPlayer's vms/config/leidian*.config rather than assuming a fixed port.",
            "If an existing ADB server version mismatches LDPlayer's bundled adb.exe, select LDPlayer's adb.exe manually or restart ADB.",
            "Confirm Windows Firewall is not blocking loopback ADB socket connections.",
        ]
