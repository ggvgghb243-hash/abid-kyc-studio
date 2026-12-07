"""Offline/Online connectivity detection without uploading any user data."""
from __future__ import annotations

import ctypes
import platform
import socket
from dataclasses import dataclass


@dataclass(frozen=True)
class ConnectivityStatus:
    """Current host network reachability and user offline mode state."""

    online: bool
    forced_offline: bool
    status_label: str
    detail: str


def check_connectivity(force_offline: bool = False, timeout: float = 1.2) -> ConnectivityStatus:
    """Determine if internet access is available using local OS state + fast TCP reachability."""
    if force_offline:
        return ConnectivityStatus(
            online=False,
            forced_offline=True,
            status_label="OFFLINE MODE (Forced)",
            detail="Offline Mode is enabled in Settings. External network checks and optional downloads are disabled.",
        )

    # First check Windows WinINet connection flag if available
    if platform.system() == "Windows":
        try:
            flags = ctypes.c_ulong(0)
            wininet = ctypes.windll.wininet  # type: ignore[attr-defined]
            connected = bool(wininet.InternetGetConnectedState(ctypes.byref(flags), 0))
            if not connected:
                return ConnectivityStatus(
                    online=False,
                    forced_offline=False,
                    status_label="OFFLINE MODE",
                    detail="No active network interface detected. All local AI & Image Studio tools remain available.",
                )
        except Exception:
            pass

    # Lightweight socket connect probe (DNS/HTTPS port, zero data transmitted)
    for host, port in (("1.1.1.1", 443), ("8.8.8.8", 443)):
        sock = None
        try:
            sock = socket.create_connection((host, port), timeout=timeout)
            return ConnectivityStatus(
                online=True,
                forced_offline=False,
                status_label="ONLINE (Local Processing Only)",
                detail="Internet detected. All images and AI inference stay 100% on your PC.",
            )
        except OSError:
            continue
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    return ConnectivityStatus(
        online=False,
        forced_offline=False,
        status_label="OFFLINE MODE",
        detail="No internet access detected. Core image tools and local AI continue working offline.",
    )
