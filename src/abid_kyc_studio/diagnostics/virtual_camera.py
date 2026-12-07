"""Virtual camera driver detection, signed installer management, and app compatibility diagnostics."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import shutil
import ssl
import subprocess
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from abid_kyc_studio.core.constants import get_tools_dir
from abid_kyc_studio.core.logger import get_log_manager
from abid_kyc_studio.diagnostics.adb_manager import AdbManager, discover_adb
from abid_kyc_studio.diagnostics.camera import check_windows_camera_permission
from abid_kyc_studio.diagnostics.ldplayer import detect_ldplayer

try:
    import winreg  # type: ignore
except ImportError:
    winreg = None

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

DSHOW_VIDEO_CAPTURE_CATEGORY = "{860BB310-5D01-11d0-BD3B-00A0C911CE86}"
OBS_VIRTUAL_CAMERA_CLSID = "{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"
OBS_RELEASES_API_URL = "https://api.github.com/repos/obsproject/obs-studio/releases/latest"
OBS_FALLBACK_VERSION = "33.0.3"
OBS_FALLBACK_SIZE_MB = 184.83
OBS_FALLBACK_URL = (
    "https://github.com/obsproject/obs-studio/releases/download/33.0.3/"
    "OBS-Studio-33.0.3-Windows-x64-Installer.exe"
)


@dataclass(frozen=True)
class DirectShowFilterInfo:
    """Registered Windows DirectShow Video Capture filter."""

    friendly_name: str
    clsid: str
    dll_path: str
    dll_exists: bool
    signature_status: str


@dataclass(frozen=True)
class ObsReleaseInfo:
    """Official signed OBS Studio Windows x64 installer metadata."""

    version: str
    asset_name: str
    size_bytes: int
    download_url: str

    @property
    def size_mb_label(self) -> str:
        return f"{self.size_bytes / (1024 * 1024):.1f} MB"


@dataclass
class VirtualCameraStatus:
    """Comprehensive detection result for supported and evaluated virtual camera drivers."""

    obs_installed: bool
    obs_version: str
    obs_install_dir: str
    obs_uninstall_cmd: str
    obs_filter_registered: bool
    obs_dll_path: str
    obs_dll_exists: bool
    obs_signature_status: str
    obs_functioning: bool
    unity_capture_detected: bool
    unity_capture_filters: list[DirectShowFilterInfo] = field(default_factory=list)
    all_dshow_filters: list[DirectShowFilterInfo] = field(default_factory=list)
    summary_status: str = "Not Installed"
    evaluation_notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AppCompatibilityItem:
    """Compatibility diagnostics for a specific Windows application or emulator."""

    application: str
    app_installed: bool
    virtual_cam_supported: str  # "Compatible", "Conditional", "Unsupported / Limited", "Not Installed"
    verified_on_host: bool
    details: str
    instructions: str


def verify_authenticode_signature(file_path: Path) -> tuple[bool, str]:
    """Verify Microsoft Authenticode digital signature using PowerShell Get-AuthenticodeSignature."""
    if platform.system() != "Windows" or not file_path.exists():
        return False, "File missing or non-Windows host"
    escaped = str(file_path).replace("'", "''")
    cmd = (
        f"$s = Get-AuthenticodeSignature -LiteralPath '{escaped}'; "
        "$subj = if ($s.SignerCertificate) { $s.SignerCertificate.Subject } else { '' }; "
        "Write-Output \"$($s.Status)|$subj\""
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
            capture_output=True,
            timeout=20.0,
            shell=False,
            creationflags=CREATE_NO_WINDOW,
        )
        out = proc.stdout.decode("utf-8", errors="replace").strip()
        if "|" in out:
            status, subj = out.split("|", 1)
            return status.strip() == "Valid", f"{status.strip()} ({subj.strip()})" if subj.strip() else status.strip()
        return False, out or "Unknown signature status"
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"Signature check error: {exc}"


def _read_reg_str(hive, subkey: str, val_name: str, sam_flags: int = 0) -> str:
    if winreg is None:
        return ""
    try:
        with winreg.OpenKey(hive, subkey, 0, winreg.KEY_READ | sam_flags) as key:
            val, _ = winreg.QueryValueEx(key, val_name)
            return str(val).strip() if val is not None else ""
    except OSError:
        return ""


def _enumerate_dshow_video_capture_filters() -> list[DirectShowFilterInfo]:
    """Enumerate registered DirectShow Video Capture filters from Windows Registry."""
    if platform.system() != "Windows" or winreg is None:
        return []

    filters: list[DirectShowFilterInfo] = []
    seen_clsids: set[str] = set()
    instance_subkey = rf"SOFTWARE\Classes\CLSID\{DSHOW_VIDEO_CAPTURE_CATEGORY}\Instance"

    for sam in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, instance_subkey, 0, winreg.KEY_READ | sam) as inst_root:
                sub_count, _, _ = winreg.QueryInfoKey(inst_root)
                for idx in range(sub_count):
                    try:
                        sub_name = winreg.EnumKey(inst_root, idx)
                        clsid = _read_reg_str(
                            winreg.HKEY_LOCAL_MACHINE, f"{instance_subkey}\\{sub_name}", "CLSID", sam
                        ) or sub_name
                        if clsid.lower() in seen_clsids:
                            continue
                        seen_clsids.add(clsid.lower())
                        friendly = _read_reg_str(
                            winreg.HKEY_LOCAL_MACHINE, f"{instance_subkey}\\{sub_name}", "FriendlyName", sam
                        ) or sub_name
                        dll_path = _read_reg_str(
                            winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Classes\CLSID\{clsid}\InprocServer32", "", sam
                        )
                        if not dll_path:
                            dll_path = _read_reg_str(
                                winreg.HKEY_CLASSES_ROOT, rf"CLSID\{clsid}\InprocServer32", "", sam
                            )
                        dll_exists = bool(dll_path) and Path(os.path.expandvars(dll_path)).exists()
                        sig_status = "Not checked"
                        if dll_exists and (
                            "obs" in friendly.lower()
                            or "unity" in friendly.lower()
                            or clsid.upper() == OBS_VIRTUAL_CAMERA_CLSID
                        ):
                            _ok, sig_status = verify_authenticode_signature(Path(os.path.expandvars(dll_path)))
                        filters.append(
                            DirectShowFilterInfo(
                                friendly_name=friendly,
                                clsid=clsid,
                                dll_path=dll_path,
                                dll_exists=dll_exists,
                                signature_status=sig_status,
                            )
                        )
                    except OSError:
                        continue
        except OSError:
            continue
    return filters


def _find_obs_uninstall_info() -> tuple[str, str, str]:
    """Return (display_version, install_location, uninstall_string) for OBS Studio if installed."""
    if platform.system() != "Windows" or winreg is None:
        return "", "", ""

    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for sam in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            base = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"
            try:
                with winreg.OpenKey(root, base, 0, winreg.KEY_READ | sam) as key:
                    count, _, _ = winreg.QueryInfoKey(key)
                    for i in range(count):
                        sub = winreg.EnumKey(key, i)
                        dname = _read_reg_str(root, f"{base}\\{sub}", "DisplayName", sam)
                        if "obs studio" in dname.lower():
                            ver = _read_reg_str(root, f"{base}\\{sub}", "DisplayVersion", sam)
                            loc = _read_reg_str(root, f"{base}\\{sub}", "InstallLocation", sam)
                            uninst = _read_reg_str(root, f"{base}\\{sub}", "UninstallString", sam)
                            return ver, loc, uninst
            except OSError:
                continue

    reg_dir = _read_reg_str(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\OBS Studio", "", winreg.KEY_WOW64_64KEY)
    if not reg_dir:
        reg_dir = _read_reg_str(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\OBS Studio", "", winreg.KEY_WOW64_32KEY)
    if reg_dir:
        return "Installed", reg_dir, ""

    default_dir = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "obs-studio"
    if (default_dir / "bin" / "64bit" / "obs64.exe").exists():
        return "Installed", str(default_dir), str(default_dir / "uninstall.exe")
    return "", "", ""


def detect_virtual_cameras() -> VirtualCameraStatus:
    """Detect OBS Virtual Camera, Unity Capture, and DirectShow registration state."""
    filters = _enumerate_dshow_video_capture_filters()
    obs_ver, obs_dir, obs_uninst = _find_obs_uninstall_info()

    obs_filter = next(
        (
            f
            for f in filters
            if f.clsid.upper() == OBS_VIRTUAL_CAMERA_CLSID or "obs virtual camera" in f.friendly_name.lower()
        ),
        None,
    )
    unity_filters = [
        f
        for f in filters
        if "unity" in f.friendly_name.lower() or "unitycapture" in f.dll_path.lower()
    ]

    obs_installed = bool(obs_dir) or (obs_filter is not None and obs_filter.dll_exists)
    obs_registered = obs_filter is not None
    obs_dll_path = obs_filter.dll_path if obs_filter else ""
    obs_dll_exists = obs_filter.dll_exists if obs_filter else False
    obs_sig = obs_filter.signature_status if obs_filter else "Not Installed"
    obs_functioning = obs_registered and obs_dll_exists

    if obs_functioning:
        summary = f"Installed & Registered (OBS Virtual Camera {obs_ver or ''})".strip()
    elif obs_installed and not obs_registered:
        summary = "OBS Studio Installed, Virtual Camera Filter Not Registered (Repair Recommended)"
    elif unity_filters:
        summary = "Unsigned Unity Capture Detected (Not Recommended / Policy Restricted)"
    else:
        summary = "Not Installed"

    notes = [
        "Primary Supported Solution: OBS Virtual Camera (official signed OBS Studio Windows x64 installer).",
        "Evaluated Alternative: Unity Capture (UnityCaptureFilter64.dll) is distributed unsigned by default; ABID KYC STUDIO blocks automatic download/installation of unsigned camera drivers.",
        "DirectShow virtual cameras do not replace physical webcams and are not exposed as Media Foundation hardware devices to UWP Windows Camera.",
    ]

    return VirtualCameraStatus(
        obs_installed=obs_installed,
        obs_version=obs_ver or ("Registered" if obs_registered else "Not installed"),
        obs_install_dir=obs_dir,
        obs_uninstall_cmd=obs_uninst,
        obs_filter_registered=obs_registered,
        obs_dll_path=obs_dll_path,
        obs_dll_exists=obs_dll_exists,
        obs_signature_status=obs_sig,
        obs_functioning=obs_functioning,
        unity_capture_detected=len(unity_filters) > 0,
        unity_capture_filters=unity_filters,
        all_dshow_filters=filters,
        summary_status=summary,
        evaluation_notes=notes,
    )


def _find_app_exe(exe_name: str, fallback_paths: list[Path]) -> Path | None:
    if platform.system() == "Windows" and winreg is not None:
        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            val = _read_reg_str(hive, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}", "")
            if val:
                p = Path(val.strip('"'))
                if p.exists():
                    return p
    for candidate in fallback_paths:
        if candidate.exists():
            return candidate
    found = shutil.which(exe_name)
    return Path(found) if found else None


def check_application_compatibility(
    vcam_status: VirtualCameraStatus | None = None,
    custom_adb_path: str = "",
    custom_ldplayer_path: str = "",
) -> list[AppCompatibilityItem]:
    """Evaluate verified compatibility for Windows Camera, Chrome, Edge, Android Studio, LDPlayer, and DirectShow apps."""
    status = vcam_status or detect_virtual_cameras()
    has_dshow_vcam = status.obs_functioning or any(f.dll_exists for f in status.unity_capture_filters)
    perm = check_windows_camera_permission()
    perm_ok = perm == "Allowed"

    items: list[AppCompatibilityItem] = []

    # 1. Windows Camera (UWP / Media Foundation)
    items.append(
        AppCompatibilityItem(
            application="Windows Camera (UWP)",
            app_installed=platform.system() == "Windows",
            virtual_cam_supported="Unsupported / Limited",
            verified_on_host=False,
            details=(
                "Windows Camera uses Media Foundation / PnP kernel camera enumeration. "
                "DirectShow-only virtual cameras (OBS Virtual Camera, Unity Capture) do not appear in Windows Camera."
            ),
            instructions="Use a physical UVC/integrated webcam if you specifically require the UWP Windows Camera app.",
        )
    )

    # 2. Google Chrome
    pf = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    pfx86 = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    local_app = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    chrome_exe = _find_app_exe(
        "chrome.exe",
        [pf / "Google" / "Chrome" / "Application" / "chrome.exe", pfx86 / "Google" / "Chrome" / "Application" / "chrome.exe"],
    )
    if not chrome_exe:
        chrome_compat = "Not Installed"
        chrome_det = "Google Chrome executable was not found on this PC."
    elif not has_dshow_vcam:
        chrome_compat = "Virtual Camera Missing"
        chrome_det = f"Chrome installed ({chrome_exe}), but no registered DirectShow virtual camera was detected."
    elif not perm_ok:
        chrome_compat = "Permission Blocked"
        chrome_det = f"Chrome installed & DirectShow registered, but Windows webcam permission is '{perm}'."
    else:
        chrome_compat = "Compatible (Conditional)"
        chrome_det = (
            f"Chrome installed ({chrome_exe}), DirectShow filter registered, Windows camera permission '{perm}'. "
            "OBS Virtual Camera must be started in OBS before opening the site."
        )
    items.append(
        AppCompatibilityItem(
            application="Google Chrome",
            app_installed=chrome_exe is not None,
            virtual_cam_supported=chrome_compat,
            verified_on_host=bool(chrome_exe and has_dshow_vcam and perm_ok),
            details=chrome_det,
            instructions=(
                "1) Start Virtual Camera in OBS Studio first. "
                "2) Open chrome://settings/content/camera, select the camera in the dropdown, and allow site camera permission."
            ),
        )
    )

    # 3. Microsoft Edge
    edge_exe = _find_app_exe(
        "msedge.exe",
        [pfx86 / "Microsoft" / "Edge" / "Application" / "msedge.exe", pf / "Microsoft" / "Edge" / "Application" / "msedge.exe"],
    )
    if not edge_exe:
        edge_compat = "Not Installed"
        edge_det = "Microsoft Edge executable was not found."
    elif not has_dshow_vcam:
        edge_compat = "Virtual Camera Missing"
        edge_det = f"Edge installed ({edge_exe}), but no DirectShow virtual camera filter is registered."
    elif not perm_ok:
        edge_compat = "Permission Blocked"
        edge_det = f"Edge installed & DirectShow registered, but Windows webcam permission is '{perm}'."
    else:
        edge_compat = "Compatible (Conditional)"
        edge_det = (
            f"Edge installed ({edge_exe}), DirectShow filter registered, Windows camera permission '{perm}'. "
            "Start Virtual Camera before launching or refreshing the Edge tab."
        )
    items.append(
        AppCompatibilityItem(
            application="Microsoft Edge",
            app_installed=edge_exe is not None,
            virtual_cam_supported=edge_compat,
            verified_on_host=bool(edge_exe and has_dshow_vcam and perm_ok),
            details=edge_det,
            instructions=(
                "1) Start Virtual Camera in OBS Studio. "
                "2) Open edge://settings/content/camera, choose the camera device, and confirm site access is Allowed."
            ),
        )
    )

    # 4. Android Studio Emulator
    emu_exe = local_app / "Android" / "Sdk" / "emulator" / "emulator.exe"
    avd_dir = Path.home() / ".android" / "avd"
    avd_webcam_configured = False
    if avd_dir.exists():
        for ini in avd_dir.glob("*.avd/config.ini"):
            try:
                txt = ini.read_text(encoding="utf-8", errors="replace").lower()
                if "webcam" in txt:
                    avd_webcam_configured = True
                    break
            except OSError:
                continue
    items.append(
        AppCompatibilityItem(
            application="Android Studio Emulator",
            app_installed=emu_exe.exists(),
            virtual_cam_supported=(
                "Conditional (AVD Webcam Configured)"
                if (emu_exe.exists() and avd_webcam_configured)
                else ("Conditional (Needs AVD webcam0 config)" if emu_exe.exists() else "Not Installed")
            ),
            verified_on_host=emu_exe.exists() and avd_webcam_configured and has_dshow_vcam,
            details=(
                f"Emulator binary: {emu_exe if emu_exe.exists() else 'Not found'}. "
                "Android Studio Emulator maps host cameras via `-camera-back webcam0` / AVD config.ini."
            ),
            instructions="Run `emulator -webcam-list` to verify which host camera index Android Emulator enumerates.",
        )
    )

    # 5. LDPlayer
    ld = detect_ldplayer(custom_ldplayer_path or None)
    ld_cam_verified = False
    ld_detail = "LDPlayer is not installed on this PC."
    if ld.installed:
        ld_detail = (
            f"LDPlayer detected at {ld.install_dir}. Limitation: LDPlayer exposes its own bridged camera HAL and "
            "does NOT automatically expose DirectShow-only virtual cameras to Android apps unless LDPlayer's "
            "device bridge binds a supported host camera."
        )
        adb_res = discover_adb(custom_adb_path or None, [ld.install_dir] if ld.install_dir else None)
        if adb_res.found and adb_res.adb_path:
            mgr = AdbManager(adb_res.adb_path)
            online = [d for d in mgr.list_devices() if d.state == "device"]
            if online:
                rc, out, _ = mgr._exec_text(["-s", online[0].serial, "shell", "dumpsys", "media.camera"], timeout=6.0)
                if rc == 0 and "Camera 0" in out:
                    ld_cam_verified = True
                    ld_detail += " (ADB `dumpsys media.camera` shows an Android camera HAL present in the running instance.)"
                else:
                    ld_detail += " (ADB `dumpsys media.camera` did not confirm a virtual camera device inside the running instance.)"
    items.append(
        AppCompatibilityItem(
            application="LDPlayer",
            app_installed=ld.installed,
            virtual_cam_supported=(
                "Limited (Verify via ADB Camera HAL)" if ld.installed else "Not Installed"
            ),
            verified_on_host=ld_cam_verified,
            details=ld_detail,
            instructions=(
                "Do not assume installing a Windows virtual camera grants LDPlayer camera access. "
                "Verify active Android cameras inside a running instance using Device Diagnostics / `dumpsys media.camera`."
            ),
        )
    )

    # 6. Other DirectShow-Compatible Applications
    items.append(
        AppCompatibilityItem(
            application="Other DirectShow Apps (Zoom, Desktop WebRTC, OpenCV CAP_DSHOW)",
            app_installed=True,
            virtual_cam_supported="Compatible" if has_dshow_vcam else "Virtual Camera Missing",
            verified_on_host=has_dshow_vcam,
            details=(
                f"{len(status.all_dshow_filters)} DirectShow Video Capture filter(s) registered."
                if has_dshow_vcam
                else "No DirectShow virtual camera filter is currently registered."
            ),
            instructions="Start OBS Virtual Camera and choose 'OBS Virtual Camera' inside the desktop app's video settings.",
        )
    )

    return items


class VirtualCameraManager:
    """Download, signature-verify, install, repair, and uninstall official OBS Virtual Camera."""

    def __init__(self) -> None:
        self.log = get_log_manager().get_logger("installation")

    def fetch_latest_obs_release(self) -> ObsReleaseInfo:
        """Query official GitHub Releases metadata over HTTPS for OBS Studio x64 Installer."""
        try:
            ssl_ctx = ssl.create_default_context()
            req = urllib.request.Request(
                OBS_RELEASES_API_URL,
                headers={"User-Agent": "ABID-KYC-STUDIO/1.0", "Accept": "application/vnd.github+json"},
            )
            with urllib.request.urlopen(req, context=ssl_ctx, timeout=15.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            tag = str(data.get("tag_name") or OBS_FALLBACK_VERSION).lstrip("v")
            for asset in data.get("assets", []):
                name = str(asset.get("name") or "")
                if name.endswith("Windows-x64-Installer.exe") or name.endswith("Full-Installer-x64.exe"):
                    return ObsReleaseInfo(
                        version=tag,
                        asset_name=name,
                        size_bytes=int(asset.get("size") or int(OBS_FALLBACK_SIZE_MB * 1024 * 1024)),
                        download_url=str(asset["browser_download_url"]),
                    )
        except Exception as exc:
            self.log.warning("Could not query latest OBS release metadata (%s); using verified fallback.", exc)

        return ObsReleaseInfo(
            version=OBS_FALLBACK_VERSION,
            asset_name=f"OBS-Studio-{OBS_FALLBACK_VERSION}-Windows-x64-Installer.exe",
            size_bytes=int(OBS_FALLBACK_SIZE_MB * 1024 * 1024),
            download_url=OBS_FALLBACK_URL,
        )

    def install_obs_virtual_camera(
        self,
        release: ObsReleaseInfo | None = None,
        progress_cb: Callable[[int, str, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[bool, str]:
        """Download official OBS Studio installer over HTTPS, verify signature, install, and verify registration."""
        rel = release or self.fetch_latest_obs_release()
        if not rel.download_url.startswith("https://"):
            return False, "Refusing insecure non-HTTPS installer URL."

        installer_path = get_tools_dir() / rel.asset_name
        size_label = rel.size_mb_label
        self.log.info("Downloading official OBS Studio %s from %s", rel.version, rel.download_url)

        try:
            ssl_ctx = ssl.create_default_context()
            req = urllib.request.Request(rel.download_url, headers={"User-Agent": "ABID-KYC-STUDIO/1.0"})
            with urllib.request.urlopen(req, context=ssl_ctx, timeout=60.0) as resp:
                total_hdr = resp.headers.get("Content-Length")
                total_bytes = int(total_hdr) if total_hdr and total_hdr.isdigit() else rel.size_bytes
                size_label = f"{total_bytes / (1024 * 1024):.1f} MB"
                hasher = hashlib.sha256()
                downloaded = 0
                installer_path.parent.mkdir(parents=True, exist_ok=True)
                with installer_path.open("wb") as fh:
                    while True:
                        if cancel_event and cancel_event.is_set():
                            fh.close()
                            installer_path.unlink(missing_ok=True)
                            return False, "Cancelled by user"
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        fh.write(chunk)
                        hasher.update(chunk)
                        downloaded += len(chunk)
                        if progress_cb:
                            pct = int(min(75, (downloaded * 75) / max(1, total_bytes)))
                            progress_cb(
                                pct,
                                size_label,
                                f"Downloading {rel.asset_name} ({downloaded / (1024 * 1024):.1f} / {size_label})...",
                            )

            sha256_hex = hasher.hexdigest()
            self.log.info("Downloaded %s SHA-256: %s", rel.asset_name, sha256_hex)

            if progress_cb:
                progress_cb(80, size_label, "Verifying Authenticode digital signature...")

            sig_ok, sig_detail = verify_authenticode_signature(installer_path)
            if not sig_ok:
                installer_path.unlink(missing_ok=True)
                msg = f"Refusing unsigned or invalid installer signature: {sig_detail}"
                self.log.error(msg)
                return False, msg

            if progress_cb:
                progress_cb(88, size_label, f"Verified signature ({sig_detail}). Running official installer...")

            # Run official NSIS installer silently (/S), elevating via ShellExecuteExW if needed
            rc = self._run_elevated_and_wait(installer_path, "/S")
            installer_path.unlink(missing_ok=True)
            if rc != 0:
                return False, f"Official OBS Studio installer exited with code {rc}."

            if progress_cb:
                progress_cb(96, size_label, "Verifying OBS Virtual Camera DirectShow registration...")

            post = detect_virtual_cameras()
            if post.obs_functioning:
                if progress_cb:
                    progress_cb(100, size_label, f"Verified OBS Virtual Camera ({post.obs_version}).")
                return True, f"OBS Virtual Camera installed & verified (v{post.obs_version}, SHA-256: {sha256_hex[:12]}...)."
            return False, (
                "OBS Studio installer finished, but OBS Virtual Camera DirectShow filter was not detected. "
                "Try Repair Registration as Administrator."
            )
        except (urllib.error.URLError, OSError, subprocess.SubprocessError) as exc:
            installer_path.unlink(missing_ok=True)
            self.log.error("Virtual camera installation failed: %s", exc)
            return False, str(exc)

    def repair_registration(self) -> tuple[bool, str]:
        """Re-register OBS Virtual Camera DirectShow DLLs using OBS's signed virtualcam-install.bat."""
        status = detect_virtual_cameras()
        if not status.obs_install_dir:
            return False, "OBS Studio install directory not found. Install official OBS Studio first."

        bat_path = Path(status.obs_install_dir) / "data" / "obs-plugins" / "win-dshow" / "virtualcam-install.bat"
        if not bat_path.exists():
            return False, f"Registration script not found at {bat_path}."

        rc = self._run_elevated_and_wait(Path("cmd.exe"), f'/c ""{bat_path}""')
        post = detect_virtual_cameras()
        if rc == 0 and post.obs_functioning:
            return True, "OBS Virtual Camera DirectShow registration repaired and verified."
        return False, f"Repair exited with code {rc} (registered={post.obs_filter_registered})."

    def uninstall_obs_virtual_camera(self) -> tuple[bool, str]:
        """Run OBS Studio's registered Windows uninstaller."""
        status = detect_virtual_cameras()
        if not status.obs_uninstall_cmd:
            return False, "No registered OBS Studio uninstaller found."
        exe = Path(status.obs_uninstall_cmd.strip('"'))
        if not exe.exists():
            return False, f"Uninstaller executable missing: {exe}"
        rc = self._run_elevated_and_wait(exe, "/S")
        if rc == 0:
            return True, "OBS Studio & Virtual Camera uninstalled cleanly."
        return False, f"Uninstaller exited with code {rc}."

    @staticmethod
    def _run_elevated_and_wait(exe_path: Path, args: str) -> int:
        """Execute an official installer/uninstaller with elevation if required and wait for completion."""
        if platform.system() != "Windows":
            return 1

        try:
            proc = subprocess.run(
                [str(exe_path), args] if args else [str(exe_path)],
                capture_output=True,
                timeout=300.0,
                shell=False,
                creationflags=CREATE_NO_WINDOW,
            )
            return proc.returncode
        except OSError as exc:
            if getattr(exc, "winerror", None) != 740:  # ERROR_ELEVATION_REQUIRED
                raise

        class _SHELLEXECUTEINFOW(ctypes.Structure):
            _fields_ = [
                ("cbSize", ctypes.c_ulong),
                ("fMask", ctypes.c_ulong),
                ("hwnd", ctypes.c_void_p),
                ("lpVerb", ctypes.c_wchar_p),
                ("lpFile", ctypes.c_wchar_p),
                ("lpParameters", ctypes.c_wchar_p),
                ("lpDirectory", ctypes.c_wchar_p),
                ("nShow", ctypes.c_int),
                ("hInstApp", ctypes.c_void_p),
                ("lpIDList", ctypes.c_void_p),
                ("lpClass", ctypes.c_wchar_p),
                ("hkeyClass", ctypes.c_void_p),
                ("dwHotKey", ctypes.c_ulong),
                ("hIconOrMonitor", ctypes.c_void_p),
                ("hProcess", ctypes.c_void_p),
            ]

        sei = _SHELLEXECUTEINFOW()
        sei.cbSize = ctypes.sizeof(_SHELLEXECUTEINFOW)
        sei.fMask = 0x00000040  # SEE_MASK_NOCLOSEPROCESS
        sei.lpVerb = "runas"
        sei.lpFile = str(exe_path)
        sei.lpParameters = args
        sei.nShow = 1  # SW_SHOWNORMAL
        if not ctypes.windll.shell32.ShellExecuteExW(ctypes.byref(sei)):  # type: ignore[attr-defined]
            return 1
        if sei.hProcess:
            ctypes.windll.kernel32.WaitForSingleObject(sei.hProcess, 300_000)  # type: ignore[attr-defined]
            exit_code = ctypes.c_ulong(1)
            ctypes.windll.kernel32.GetExitCodeProcess(sei.hProcess, ctypes.byref(exit_code))  # type: ignore[attr-defined]
            ctypes.windll.kernel32.CloseHandle(sei.hProcess)  # type: ignore[attr-defined]
            return int(exit_code.value)
        return 0
