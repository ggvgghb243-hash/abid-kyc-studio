"""Physical webcam detection, permission checking, and hardware diagnostics."""
from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import dataclass, field

from abid_kyc_studio.core.logger import get_log_manager

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

try:
    import winreg  # type: ignore
except ImportError:
    winreg = None

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class PhysicalCameraDevice:
    """Detected hardware webcam entry."""

    name: str
    device_type: str  # "USB Webcam", "Built-in / Integrated", or "Unknown"
    status: str
    pnp_device_id: str
    probe_index: int | None = None
    resolution: str = "Not probed"
    fps: float = 0.0
    accessible: bool = False


@dataclass
class CameraDiagnosticsReport:
    """Complete physical camera availability and diagnostic report."""

    has_physical_camera: bool
    banner_message: str
    permission_status: str
    opencv_available: bool
    devices: list[PhysicalCameraDevice] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    troubleshooting_steps: list[str] = field(default_factory=list)


def check_windows_camera_permission() -> str:
    """Inspect Windows privacy consent registry key for webcam access."""
    if platform.system() != "Windows" or winreg is None:
        return "Non-Windows environment"
    key_paths = [
        r"SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam",
        r"SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam\NonPackaged",
    ]
    statuses: list[str] = []
    for subkey in key_paths:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, subkey) as key:
                val, _ = winreg.QueryValueEx(key, "Value")
                statuses.append(str(val))
        except OSError:
            continue
    if not statuses:
        return "Unknown (registry consent key not present)"
    if any(s.lower() == "deny" for s in statuses):
        return "Denied in Windows Privacy Settings"
    if any(s.lower() == "allow" for s in statuses):
        return "Allowed"
    return ", ".join(statuses)


def _query_pnp_cameras() -> tuple[list[dict[str, str]], list[str]]:
    if platform.system() != "Windows":
        return [], []
    ps_script = (
        "Get-CimInstance Win32_PnPEntity | "
        "Where-Object { $_.PNPClass -in @('Camera', 'Image') -and $_.Status -eq 'OK' } | "
        "Select-Object Name, Status, PNPDeviceID, Service | ConvertTo-Json -Compress"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
            capture_output=True,
            timeout=10.0,
            shell=False,
            creationflags=CREATE_NO_WINDOW,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            return [], [f"PnP camera query failed: {err}"]
        raw = proc.stdout.decode("utf-8", errors="replace").strip()
        if not raw:
            return [], []
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return [parsed], []
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)], []
        return [], []
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        return [], [f"Unable to query Windows PnP cameras: {exc}"]


def _classify_camera_type(name: str, pnp_id: str) -> str:
    combined = f"{name} {pnp_id}".upper()
    if "USB" in combined or "VID_" in combined:
        if "INTEGRATED" in combined or "INTERNAL" in combined or "FACETIME" in combined:
            return "Built-in / Integrated"
        return "USB Webcam"
    if "ACPI" in combined or "INTEGRATED" in combined or "INTERNAL" in combined or "MIPI" in combined:
        return "Built-in / Integrated"
    return "Camera Device"


def _probe_opencv_cameras(max_indices: int = 4) -> list[tuple[int, str, float, bool]]:
    if cv2 is None:
        return []
    probed: list[tuple[int, str, float, bool]] = []
    backend = getattr(cv2, "CAP_DSHOW", 0) if platform.system() == "Windows" else 0
    for idx in range(max_indices):
        cap = None
        try:
            cap = cv2.VideoCapture(idx, backend)
            if cap is not None and cap.isOpened():
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = float(cap.get(cv2.CAP_PROP_FPS))
                ok, _frame = cap.read()
                res_str = f"{width}×{height}" if width > 0 and height > 0 else "Unknown"
                probed.append((idx, res_str, fps if fps > 0 else 0.0, bool(ok)))
        except Exception:
            continue
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
    return probed


def run_camera_diagnostics(probe_hardware: bool = True) -> CameraDiagnosticsReport:
    """Inspect physical cameras, permissions, resolution, and FPS honestly."""
    log = get_log_manager().get_logger("application")
    permission = check_windows_camera_permission()
    pnp_items, errors = _query_pnp_cameras()
    probed = _probe_opencv_cameras() if probe_hardware else []

    devices: list[PhysicalCameraDevice] = []
    for i, item in enumerate(pnp_items):
        name = str(item.get("Name") or "Unknown Camera")
        pnp_id = str(item.get("PNPDeviceID") or "")
        status = str(item.get("Status") or "Unknown")
        dev_type = _classify_camera_type(name, pnp_id)
        probe_match = probed[i] if i < len(probed) else None
        devices.append(
            PhysicalCameraDevice(
                name=name,
                device_type=dev_type,
                status=status,
                pnp_device_id=pnp_id,
                probe_index=probe_match[0] if probe_match else None,
                resolution=probe_match[1] if probe_match else ("OpenCV not installed" if cv2 is None else "Not opened"),
                fps=probe_match[2] if probe_match else 0.0,
                accessible=probe_match[3] if probe_match else False,
            )
        )

    # Include any probed OpenCV indices if PnP returned empty
    if not devices and probed:
        for idx, res_str, fps, ok in probed:
            devices.append(
                PhysicalCameraDevice(
                    name=f"Video Capture Device #{idx}",
                    device_type="USB / DirectShow Camera",
                    status="OK" if ok else "Opened (no frame)",
                    pnp_device_id="",
                    probe_index=idx,
                    resolution=res_str,
                    fps=fps,
                    accessible=ok,
                )
            )

    has_camera = len(devices) > 0
    if has_camera:
        banner = f"{len(devices)} PHYSICAL CAMERA(S) DETECTED"
        tips = [
            "If a camera is listed but shows 0 FPS or inaccessible, close other apps using the webcam (Teams, Zoom, browser).",
            "Ensure Windows Settings -> Privacy & security -> Camera allows desktop apps.",
        ]
    else:
        banner = "NO PHYSICAL CAMERA DETECTED"
        tips = [
            "No USB or built-in webcam was detected on this PC.",
            "If you own a webcam, connect it directly to a motherboard USB port and verify it appears under Device Manager -> Cameras.",
            "Check Windows Settings -> Privacy & security -> Camera and ensure 'Camera access' and 'Let desktop apps access your camera' are On.",
            "Check any physical camera shutter switch or laptop function key (Fn + Camera key).",
            "Note: ABID KYC STUDIO does not simulate a live camera or biometric liveness feed from still images.",
        ]

    log.info("Camera diagnostics complete: %s (devices=%d, permission=%s)", banner, len(devices), permission)
    return CameraDiagnosticsReport(
        has_physical_camera=has_camera,
        banner_message=banner,
        permission_status=permission,
        opencv_available=cv2 is not None,
        devices=devices,
        errors=errors,
        troubleshooting_steps=tips,
    )
