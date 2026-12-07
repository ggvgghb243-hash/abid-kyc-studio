"""LDPlayer installation and dynamic instance/port discovery."""
from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from abid_kyc_studio.core.logger import get_log_manager

try:
    import winreg  # type: ignore
except ImportError:
    winreg = None

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class LDPlayerInstance:
    """Metadata and discovered configuration for a single LDPlayer VM instance."""

    index: int
    name: str
    running: bool
    pid: int
    vbox_pid: int
    width: int
    height: int
    dpi: int
    adb_debug_mode: str
    discovered_endpoint: str
    config_file: str


@dataclass
class LDPlayerDiscoveryResult:
    """Overall LDPlayer detection status."""

    installed: bool
    install_dir: Path | None
    console_exe: Path | None
    player_exe: Path | None
    bundled_adb: Path | None
    instances: list[LDPlayerInstance] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _read_registry_install_dirs() -> list[Path]:
    if winreg is None:
        return []
    found: list[Path] = []
    reg_paths = [
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\XuanZhi\LDPlayer9"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\XuanZhi\LDPlayer9"),
        (winreg.HKEY_CURRENT_USER, r"SOFTWARE\XuanZhi\LDPlayer9"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\XuanZhi\LDPlayer"),
        (winreg.HKEY_CURRENT_USER, r"SOFTWARE\XuanZhi\LDPlayer"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\ChangZhi\dnplayer2"),
        (winreg.HKEY_CURRENT_USER, r"SOFTWARE\ChangZhi\dnplayer2"),
    ]
    for hive, subkey in reg_paths:
        try:
            with winreg.OpenKey(hive, subkey) as key:
                for val_name in ("InstallDir", "DataDir", "Path"):
                    try:
                        val, _ = winreg.QueryValueEx(key, val_name)
                        if isinstance(val, str) and val.strip():
                            found.append(Path(val.strip()))
                    except OSError:
                        continue
        except OSError:
            continue
    return found


def find_ldplayer_install_dirs(custom_dir: str | Path | None = None) -> list[Path]:
    """Return candidate LDPlayer installation directories that actually exist."""
    candidates: list[Path] = []
    if custom_dir:
        candidates.append(Path(custom_dir))

    candidates.extend(_read_registry_install_dirs())

    for drive in ("C:", "D:", "E:"):
        candidates.extend(
            [
                Path(f"{drive}/LDPlayer/LDPlayer9"),
                Path(f"{drive}/LDPlayer/LDPlayer4.0"),
                Path(f"{drive}/LDPlayer/LDPlayer4"),
                Path(f"{drive}/Program Files/LDPlayer/LDPlayer9"),
                Path(f"{drive}/Program Files (x86)/LDPlayer/LDPlayer9"),
            ]
        )

    prog_files = os.environ.get("ProgramFiles")
    if prog_files:
        candidates.append(Path(prog_files) / "LDPlayer" / "LDPlayer9")

    unique_existing: list[Path] = []
    seen: set[str] = set()
    for p in candidates:
        try:
            resolved = str(p).lower()
            if resolved in seen:
                continue
            seen.add(resolved)
            if p.exists() and p.is_dir():
                if (p / "dnplayer.exe").exists() or (p / "ldconsole.exe").exists() or (p / "dnconsole.exe").exists():
                    unique_existing.append(p)
        except OSError:
            continue
    return unique_existing


def _parse_instance_config(config_path: Path) -> tuple[str, str]:
    """Inspect LDPlayer config JSON for ADB debug mode and configured endpoint without assuming fixed ports."""
    if not config_path.exists():
        return "Unknown", ""
    try:
        data = json.loads(config_path.read_text(encoding="utf-8", errors="replace"))
        if not isinstance(data, dict):
            return "Unknown", ""

        adb_debug = data.get("basicSettings.adbDebug")
        if adb_debug is None and isinstance(data.get("basicSettings"), dict):
            adb_debug = data["basicSettings"].get("adbDebug")

        mode_map = {
            0: "Disabled",
            1: "Local connection enabled",
            2: "Remote connection enabled",
        }
        mode_str = mode_map.get(adb_debug, f"Setting={adb_debug}" if adb_debug is not None else "Not configured")

        # Check explicit port fields if present in configuration
        port_val = None
        for key in ("basicSettings.adbPort", "propertySettings.adbPort", "networkSettings.adbPort"):
            if key in data and isinstance(data[key], int):
                port_val = data[key]
                break

        if port_val:
            return mode_str, f"127.0.0.1:{port_val}"
        return mode_str, ""
    except (OSError, json.JSONDecodeError):
        return "Unreadable", ""


def _parse_vbox_adb_ports(install_dir: Path, index: int) -> str:
    """Inspect VirtualBox / LDPlayer VM definition XML/vbox for forwarded ADB hostport if configured."""
    vms_dir = install_dir / "vms"
    candidates = [
        vms_dir / f"leidian{index}" / f"leidian{index}.vbox",
        vms_dir / f"leidian{index}" / f"leidian{index}.vbox-prev",
    ]
    forwarding_re = re.compile(r'<Forwarding[^>]*name=["\']adb["\'][^>]*hostport=["\'](\d+)["\']', re.IGNORECASE)
    for vbox_file in candidates:
        if vbox_file.exists():
            try:
                content = vbox_file.read_text(encoding="utf-8", errors="replace")
                match = forwarding_re.search(content)
                if match:
                    return f"127.0.0.1:{match.group(1)}"
            except OSError:
                continue
    return ""


def detect_ldplayer(custom_dir: str | Path | None = None) -> LDPlayerDiscoveryResult:
    """Detect LDPlayer installation, binaries, and configured VM instances."""
    log = get_log_manager().get_logger("emulator")
    dirs = find_ldplayer_install_dirs(custom_dir)
    if not dirs:
        return LDPlayerDiscoveryResult(
            installed=False,
            install_dir=None,
            console_exe=None,
            player_exe=None,
            bundled_adb=None,
            notes=["LDPlayer installation was not detected in Registry or standard directories."],
        )

    install_dir = dirs[0]
    console_exe = next((install_dir / n for n in ("ldconsole.exe", "dnconsole.exe") if (install_dir / n).exists()), None)
    player_exe = install_dir / "dnplayer.exe" if (install_dir / "dnplayer.exe").exists() else None
    bundled_adb = install_dir / "adb.exe" if (install_dir / "adb.exe").exists() else None

    instances: list[LDPlayerInstance] = []
    notes: list[str] = []

    if console_exe:
        try:
            proc = subprocess.run(
                [str(console_exe), "list2"],
                capture_output=True,
                timeout=8.0,
                shell=False,
                creationflags=CREATE_NO_WINDOW,
            )
            if proc.returncode == 0:
                text = proc.stdout.decode("utf-8", errors="replace")
                for line in text.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) < 5 or not parts[0].isdigit():
                        continue
                    idx = int(parts[0])
                    name = parts[1] or f"LDPlayer-{idx}"
                    running = parts[4] == "1"
                    pid = int(parts[5]) if len(parts) > 5 and parts[5].lstrip("-").isdigit() else -1
                    vbox_pid = int(parts[6]) if len(parts) > 6 and parts[6].lstrip("-").isdigit() else -1
                    width = int(parts[7]) if len(parts) > 7 and parts[7].isdigit() else 0
                    height = int(parts[8]) if len(parts) > 8 and parts[8].isdigit() else 0
                    dpi = int(parts[9]) if len(parts) > 9 and parts[9].isdigit() else 0

                    cfg_file = install_dir / "vms" / "config" / f"leidian{idx}.config"
                    adb_mode, cfg_endpoint = _parse_instance_config(cfg_file)
                    vbox_endpoint = _parse_vbox_adb_ports(install_dir, idx)
                    endpoint = cfg_endpoint or vbox_endpoint

                    instances.append(
                        LDPlayerInstance(
                            index=idx,
                            name=name,
                            running=running,
                            pid=pid,
                            vbox_pid=vbox_pid,
                            width=width,
                            height=height,
                            dpi=dpi,
                            adb_debug_mode=adb_mode,
                            discovered_endpoint=endpoint,
                            config_file=str(cfg_file) if cfg_file.exists() else "",
                        )
                    )
            else:
                notes.append(f"{console_exe.name} list2 exited with code {proc.returncode}.")
        except (OSError, subprocess.SubprocessError) as exc:
            log.warning("Failed to query LDPlayer console: %s", exc)
            notes.append(f"Error querying {console_exe.name}: {exc}")

    # Fallback: discover instances directly from vms/config if console query yielded none
    if not instances:
        cfg_dir = install_dir / "vms" / "config"
        if cfg_dir.exists():
            for cfg in sorted(cfg_dir.glob("leidian*.config")):
                m = re.match(r"leidian(\d+)\.config$", cfg.name)
                if not m:
                    continue
                idx = int(m.group(1))
                adb_mode, cfg_endpoint = _parse_instance_config(cfg)
                vbox_endpoint = _parse_vbox_adb_ports(install_dir, idx)
                instances.append(
                    LDPlayerInstance(
                        index=idx,
                        name=f"LDPlayer-{idx}",
                        running=False,
                        pid=-1,
                        vbox_pid=-1,
                        width=0,
                        height=0,
                        dpi=0,
                        adb_debug_mode=adb_mode,
                        discovered_endpoint=cfg_endpoint or vbox_endpoint,
                        config_file=str(cfg),
                    )
                )

    if not instances:
        notes.append("LDPlayer directory found, but no VM instance configurations were discovered.")

    return LDPlayerDiscoveryResult(
        installed=True,
        install_dir=install_dir,
        console_exe=console_exe,
        player_exe=player_exe,
        bundled_adb=bundled_adb,
        instances=instances,
        notes=notes,
    )
