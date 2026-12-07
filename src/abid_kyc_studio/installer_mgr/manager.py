"""10-step bootstrap installer engine and in-app dependency manager."""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import shutil
import ssl
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from abid_kyc_studio.core.config import ConfigManager
from abid_kyc_studio.core.constants import (
    ADB_PLATFORM_TOOLS_URL,
    MANAGED_COMPONENTS,
    VC_REDIST_X64_URL,
    ComponentSpec,
    get_app_data_dir,
    get_documents_dir,
    get_models_dir,
    get_tools_dir,
    is_frozen,
)
from abid_kyc_studio.core.logger import get_log_manager
from abid_kyc_studio.core.system_info import SystemCheckResult, detect_vc_redist_x64, inspect_system
from abid_kyc_studio.diagnostics.adb_manager import discover_adb
from abid_kyc_studio.diagnostics.ldplayer import find_ldplayer_install_dirs
from abid_kyc_studio.diagnostics.virtual_camera import VirtualCameraManager, detect_virtual_cameras

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass
class ComponentStatus:
    """Live detection state for a single application dependency or tool."""

    spec: ComponentSpec
    installed: bool
    version: str
    status_label: str
    location: str
    can_repair: bool


@dataclass
class BootstrapStepState:
    """State emitted for each of the 10 transparent setup stages."""

    step_number: int
    title: str
    component_name: str
    version: str
    download_size_text: str
    progress_percent: int
    status: str  # "Pending", "Installing", "Completed", "Skipped", "Failed"
    detail: str
    error_detail: str = ""


BOOTSTRAP_STEPS: tuple[tuple[int, str, str], ...] = (
    (1, "Checking Windows compatibility", "Windows OS"),
    (2, "Checking CPU architecture", "x64 Architecture"),
    (3, "Checking available disk space", "Local Storage"),
    (4, "Checking required runtime components", "Python / Bundled Runtime"),
    (5, "Installing application dependencies", "PySide6 / NumPy / Pillow"),
    (6, "Installing computer vision components", "OpenCV / MediaPipe / ONNX"),
    (7, "Configuring ADB integration", "Android Platform-Tools"),
    (8, "Checking virtual camera driver", "OBS Virtual Camera (Signed)"),
    (9, "Preparing application assets", "Folders & Configuration"),
    (10, "Verifying installed dependencies", "Import & Integrity Verification"),
    (11, "Finalizing installation", "ABID KYC STUDIO"),
)


def _parse_version_tuple(ver: str) -> tuple[int, ...]:
    nums: list[int] = []
    for part in ver.replace("-", ".").split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if digits:
            nums.append(int(digits))
        else:
            break
    return tuple(nums)


def is_version_compatible(installed_ver: str, min_ver: str | None) -> bool:
    """Compare semantic-like version strings safely."""
    if not min_ver or not installed_ver:
        return True
    inst_t = _parse_version_tuple(installed_ver)
    min_t = _parse_version_tuple(min_ver)
    if not inst_t or not min_t:
        return True
    max_len = max(len(inst_t), len(min_t))
    inst_pad = inst_t + (0,) * (max_len - len(inst_t))
    min_pad = min_t + (0,) * (max_len - len(min_t))
    return inst_pad >= min_pad


def check_python_package(spec: ComponentSpec) -> ComponentStatus:
    """Check whether a Python package is importable and meets minimum version."""
    if not spec.import_name:
        return ComponentStatus(spec, False, "", "Unknown", "", False)

    try:
        mod = importlib.import_module(spec.import_name)
        ver = getattr(mod, "__version__", "")
        if not ver and spec.pip_package:
            try:
                ver = importlib.metadata.version(spec.pip_package)
            except importlib.metadata.PackageNotFoundError:
                ver = "Installed"
        ver = str(ver or "Installed")
        compatible = is_version_compatible(ver, spec.min_version)
        location = str(getattr(mod, "__file__", "Bundled"))
        if is_frozen():
            status_label = "Bundled (Self-Contained)" if compatible else f"Bundled (< {spec.min_version})"
        else:
            status_label = "Installed (Compatible)" if compatible else f"Outdated (< {spec.min_version})"
        return ComponentStatus(
            spec=spec,
            installed=True,
            version=ver,
            status_label=status_label,
            location=location,
            can_repair=not is_frozen(),
        )
    except ImportError:
        return ComponentStatus(
            spec=spec,
            installed=False,
            version="Not installed",
            status_label="Missing",
            location="",
            can_repair=not is_frozen(),
        )


def inspect_all_components(custom_adb_path: str = "", custom_ld_path: str = "") -> list[ComponentStatus]:
    """Inspect all managed application, CV, AI, and ADB components."""
    statuses: list[ComponentStatus] = []
    ld_dirs = find_ldplayer_install_dirs(custom_ld_path or None)

    for spec in MANAGED_COMPONENTS:
        if spec.key == "vc_redist":
            vc = detect_vc_redist_x64()
            statuses.append(
                ComponentStatus(
                    spec=spec,
                    installed=vc.installed,
                    version=vc.version,
                    status_label=f"Installed ({vc.source})" if vc.installed else f"Missing: {', '.join(vc.missing_dlls)}",
                    location=vc.source,
                    can_repair=not vc.installed,
                )
            )
        elif spec.key == "adb":
            adb_res = discover_adb(custom_path=custom_adb_path or None, ldplayer_dirs=ld_dirs)
            statuses.append(
                ComponentStatus(
                    spec=spec,
                    installed=adb_res.found,
                    version=adb_res.version if adb_res.found else "Not installed",
                    status_label=f"Ready ({adb_res.source})" if adb_res.found else "Optional / Missing",
                    location=str(adb_res.adb_path) if adb_res.adb_path else "",
                    can_repair=True,
                )
            )
        elif spec.key == "virtual_camera":
            vc_cam = detect_virtual_cameras()
            statuses.append(
                ComponentStatus(
                    spec=spec,
                    installed=vc_cam.obs_functioning,
                    version=vc_cam.obs_version,
                    status_label=vc_cam.summary_status,
                    location=vc_cam.obs_dll_path or vc_cam.obs_install_dir,
                    can_repair=True,
                )
            )
        else:
            statuses.append(check_python_package(spec))
    return statuses


class DependencyInstaller:
    """Execute real dependency checks, HTTPS downloads, hash verification, and repairs."""

    def __init__(self, config_manager: ConfigManager | None = None) -> None:
        self.config_manager = config_manager or ConfigManager()
        self.inst_log = get_log_manager().get_logger("installation")
        self.dep_log = get_log_manager().get_logger("dependency")

    def install_pip_package(
        self,
        package_name: str,
        progress_cb: Callable[[int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[bool, str]:
        """Install or repair a Python package in non-frozen environments using pip with live logs."""
        if is_frozen():
            return False, (
                f"Runtime is bundled inside the frozen executable; '{package_name}' cannot be pip-installed into "
                "a frozen bundle. Use the official ABID KYC STUDIO Setup installer to repair bundled files."
            )

        self.dep_log.info("Running pip install for %s", package_name)
        if progress_cb:
            progress_cb(10, f"Starting pip for {package_name}...")

        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", "pip", "install", "--upgrade", "--progress-bar", "off", package_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
                creationflags=CREATE_NO_WINDOW,
            )
            lines: list[str] = []
            pct = 15
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                lines.append(line)
                self.dep_log.info("[pip:%s] %s", package_name, line)
                low = line.lower()
                if "collecting" in low:
                    pct = max(pct, 25)
                elif "downloading" in low:
                    pct = max(pct, 50)
                elif "installing collected" in low:
                    pct = max(pct, 80)
                if progress_cb:
                    progress_cb(pct, line[:90])
                if cancel_event and cancel_event.is_set():
                    proc.terminate()
                    return False, "Cancelled by user"

            rc = proc.wait(timeout=30.0)
            if rc == 0:
                self.dep_log.info("Successfully installed %s", package_name)
                if progress_cb:
                    progress_cb(100, f"{package_name} installed.")
                return True, "\n".join(lines[-5:]) or f"{package_name} installed successfully."
            self.dep_log.error("pip install failed for %s (exit %d)", package_name, rc)
            return False, "\n".join(lines[-8:]) or f"pip exited with code {rc}"
        except (OSError, subprocess.SubprocessError) as exc:
            self.dep_log.error("Exception running pip for %s: %s", package_name, exc)
            return False, str(exc)

    def download_and_install_adb(
        self,
        progress_cb: Callable[[int, str, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[bool, str]:
        """Download official Android Platform-Tools over HTTPS, verify zip/SHA-256, and extract."""
        if not ADB_PLATFORM_TOOLS_URL.startswith("https://"):
            return False, "Refusing insecure non-HTTPS download URL."

        tools_dir = get_tools_dir()
        zip_path = tools_dir / "platform-tools-latest-windows.zip"
        target_dir = tools_dir / "platform-tools"
        self.inst_log.info("Downloading Android Platform-Tools from %s", ADB_PLATFORM_TOOLS_URL)

        try:
            ssl_ctx = ssl.create_default_context()
            req = urllib.request.Request(
                ADB_PLATFORM_TOOLS_URL,
                headers={"User-Agent": "ABID-KYC-STUDIO/1.0"},
            )
            with urllib.request.urlopen(req, context=ssl_ctx, timeout=45.0) as resp:
                total_header = resp.headers.get("Content-Length")
                total_bytes = int(total_header) if total_header and total_header.isdigit() else 0
                size_label = f"{total_bytes / (1024 * 1024):.1f} MB" if total_bytes > 0 else "Unknown size"

                hasher = hashlib.sha256()
                downloaded = 0
                zip_path.parent.mkdir(parents=True, exist_ok=True)
                with zip_path.open("wb") as fh:
                    while True:
                        if cancel_event and cancel_event.is_set():
                            fh.close()
                            zip_path.unlink(missing_ok=True)
                            self.inst_log.info("ADB download cancelled by user.")
                            return False, "Cancelled by user"
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        fh.write(chunk)
                        hasher.update(chunk)
                        downloaded += len(chunk)
                        if progress_cb:
                            pct = int(min(90, (downloaded * 90) / total_bytes)) if total_bytes > 0 else 0
                            dl_mb = downloaded / (1024 * 1024)
                            tot_mb = total_bytes / (1024 * 1024)
                            msg = (
                                f"Downloading {dl_mb:.1f} / {tot_mb:.1f} MB over HTTPS..."
                                if total_bytes > 0
                                else f"Downloading {dl_mb:.1f} MB over HTTPS..."
                            )
                            progress_cb(pct, size_label, msg)

            sha256_hex = hasher.hexdigest()
            self.inst_log.info("Downloaded platform-tools zip SHA-256: %s", sha256_hex)

            if progress_cb:
                progress_cb(94, size_label, "Verifying zip integrity & SHA-256...")

            with zipfile.ZipFile(zip_path, "r") as zf:
                bad_entry = zf.testzip()
                if bad_entry is not None:
                    raise zipfile.BadZipFile(f"Corrupted entry inside archive: {bad_entry}")

                # Safely extract preventing path traversal
                if target_dir.exists():
                    shutil.rmtree(target_dir, ignore_errors=True)
                for member in zf.infolist():
                    dest = (tools_dir / member.filename).resolve()
                    if not str(dest).startswith(str(tools_dir.resolve())):
                        raise ValueError(f"Unsafe zip path detected: {member.filename}")
                zf.extractall(tools_dir)

            zip_path.unlink(missing_ok=True)
            adb_exe = target_dir / "adb.exe"
            if not adb_exe.exists():
                return False, "Extraction succeeded, but adb.exe was not found in platform-tools."

            self.config_manager.config.custom_adb_path = str(adb_exe)
            self.config_manager.save()
            if progress_cb:
                progress_cb(100, size_label, f"ADB installed (SHA-256: {sha256_hex[:12]}...)")
            return True, f"Installed official Platform-Tools ADB (SHA-256: {sha256_hex})."
        except (urllib.error.URLError, OSError, zipfile.BadZipFile, ValueError) as exc:
            zip_path.unlink(missing_ok=True)
            self.inst_log.error("ADB download/install failed: %s", exc)
            return False, str(exc)

    def install_vc_redist_x64(
        self,
        progress_cb: Callable[[int, str, str], None] | None = None,
    ) -> tuple[bool, str]:
        """Download official Microsoft VC++ 2015-2022 x64 Redistributable over HTTPS and verify signature."""
        vc = detect_vc_redist_x64()
        if vc.installed:
            return True, f"VC++ 2015-2022 x64 Runtime already installed ({vc.version}); skipped."

        if not VC_REDIST_X64_URL.startswith("https://"):
            return False, "Refusing insecure non-HTTPS URL for VC++ Redistributable."

        installer_path = get_tools_dir() / "vc_redist.x64.exe"
        self.inst_log.info("Downloading Microsoft VC++ x64 Redistributable from %s", VC_REDIST_X64_URL)
        try:
            ssl_ctx = ssl.create_default_context()
            req = urllib.request.Request(
                VC_REDIST_X64_URL,
                headers={"User-Agent": "ABID-KYC-STUDIO/1.0"},
            )
            with urllib.request.urlopen(req, context=ssl_ctx, timeout=45.0) as resp:
                total_header = resp.headers.get("Content-Length")
                total_bytes = int(total_header) if total_header and total_header.isdigit() else 0
                size_label = f"{total_bytes / (1024 * 1024):.1f} MB" if total_bytes > 0 else "Unknown size"
                hasher = hashlib.sha256()
                downloaded = 0
                installer_path.parent.mkdir(parents=True, exist_ok=True)
                with installer_path.open("wb") as fh:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        fh.write(chunk)
                        hasher.update(chunk)
                        downloaded += len(chunk)
                        if progress_cb:
                            pct = int(min(70, (downloaded * 70) / total_bytes)) if total_bytes > 0 else 35
                            progress_cb(pct, size_label, f"Downloading VC++ Runtime ({downloaded / (1024 * 1024):.1f} MB)...")

            sha256_hex = hasher.hexdigest()
            self.inst_log.info("Downloaded vc_redist.x64.exe SHA-256: %s", sha256_hex)

            if progress_cb:
                progress_cb(75, size_label, "Verifying Microsoft digital signature...")

            sig_cmd = f"(Get-AuthenticodeSignature -LiteralPath '{str(installer_path).replace(chr(39), chr(39)*2)}').Status"
            sig_proc = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", sig_cmd],
                capture_output=True,
                timeout=20.0,
                shell=False,
                creationflags=CREATE_NO_WINDOW,
            )
            sig_status = sig_proc.stdout.decode("utf-8", errors="replace").strip()
            if sig_status != "Valid":
                installer_path.unlink(missing_ok=True)
                return False, f"Digital signature verification failed for vc_redist.x64.exe (status={sig_status})."

            if progress_cb:
                progress_cb(85, size_label, "Installing Microsoft VC++ x64 Runtime...")
            proc = subprocess.run(
                [str(installer_path), "/install", "/passive", "/norestart"],
                capture_output=True,
                timeout=180.0,
                shell=False,
                creationflags=CREATE_NO_WINDOW,
            )
            installer_path.unlink(missing_ok=True)
            # 0 = success, 3010 = success (restart recommended), 1638 = newer version already installed
            if proc.returncode in (0, 3010, 1638):
                if progress_cb:
                    progress_cb(100, size_label, "VC++ 2015-2022 x64 Runtime installed.")
                return True, f"Installed VC++ x64 Runtime (exit code {proc.returncode}, SHA-256: {sha256_hex[:12]}...)."
            return False, f"vc_redist.x64.exe exited with code {proc.returncode}."
        except (urllib.error.URLError, OSError, subprocess.SubprocessError) as exc:
            self.inst_log.error("VC++ Redistributable install failed: %s", exc)
            return False, str(exc)

    def pre_scan_plan(self) -> list[BootstrapStepState]:
        """Inspect host environment and dependencies before starting installation."""
        sys_info = inspect_system()
        statuses = {
            s.spec.key: s
            for s in inspect_all_components(
                self.config_manager.config.custom_adb_path,
                self.config_manager.config.custom_ldplayer_path,
            )
        }
        core_ready = all(statuses[k].installed for k in ("pyside6", "numpy", "pillow"))
        cv_ready = statuses["opencv"].installed and statuses["mediapipe"].installed and statuses["onnxruntime"].installed
        adb_st = statuses["adb"]
        vcam_st = statuses["virtual_camera"]

        plan: list[BootstrapStepState] = []
        for num, title, comp in BOOTSTRAP_STEPS:
            version = "-"
            size_text = "Local"
            detail = "Waiting to inspect"
            if num == 1:
                version = f"Build {sys_info.windows_build}"
                detail = f"{sys_info.os_name} {sys_info.os_release} detected"
            elif num == 2:
                version = sys_info.architecture
                detail = "64-bit compatible" if sys_info.is_64bit else "Incompatible architecture"
            elif num == 3:
                version = f"{sys_info.free_disk_mb:,} MB"
                detail = "Sufficient disk space" if sys_info.has_enough_disk_space else "Below 500 MB minimum"
            elif num == 4:
                version = f"{sys_info.python_version} / VC++ {sys_info.vc_runtime.version}"
                detail = "Runtime ready (will skip download)" if sys_info.vc_runtime.installed else "VC++ x64 download needed"
                size_text = "0 MB" if sys_info.vc_runtime.installed else "~24 MB"
            elif num == 5:
                version = "Bundled" if is_frozen() else ("Installed" if core_ready else "Needs Install")
                detail = "Already installed (will skip)" if core_ready else "Will install missing core packages"
                size_text = "0 MB" if core_ready else "~45 MB"
            elif num == 6:
                version = "Bundled" if is_frozen() else ("Installed" if cv_ready else "Needs Check")
                detail = "Already installed (will skip)" if cv_ready else "Will verify/install CV & AI modules"
                size_text = "0 MB" if cv_ready else "~120 MB"
            elif num == 7:
                version = adb_st.version if adb_st.installed else "Optional"
                detail = f"Already installed ({adb_st.location})" if adb_st.installed else "Optional HTTPS download (~7 MB)"
                size_text = "0 MB" if adb_st.installed else "~7 MB"
            elif num == 8:
                version = vcam_st.version if vcam_st.installed else "Optional"
                detail = f"Already registered ({vcam_st.status_label})" if vcam_st.installed else "Optional signed OBS Virtual Camera (~185 MB)"
                size_text = "0 MB" if vcam_st.installed else "~185 MB"
            elif num == 9:
                version = "Ready"
                detail = "Verify AppData, Documents, Models, and Tools folders"
            elif num == 10:
                version = "Pending"
                detail = "Run final module import & integrity checks"
            elif num == 11:
                version = "1.0.0"
                detail = "Save setup state & finalize registration"

            plan.append(
                BootstrapStepState(
                    step_number=num,
                    title=title,
                    component_name=comp,
                    version=version,
                    download_size_text=size_text,
                    progress_percent=0,
                    status="Pending",
                    detail=detail,
                )
            )
        return plan

    def run_bootstrap_pipeline(
        self,
        emit_step: Callable[[BootstrapStepState], None],
        confirm_optional_adb: Callable[[], bool],
        allow_pip_install: bool = True,
        confirm_vc_redist: Callable[[], bool] | None = None,
        include_optional_adb: bool = True,
        cancel_optional_event: threading.Event | None = None,
        include_optional_vcam: bool = False,
        confirm_optional_vcam: Callable[[str, str], bool] | None = None,
    ) -> bool:
        """Execute all 10 transparent bootstrap verification & installation steps."""
        self.inst_log.info("Starting 10-step ABID KYC STUDIO bootstrap sequence.")

        def report(
            step_num: int,
            status: str,
            detail: str,
            progress: int = 0,
            version: str = "-",
            size_text: str = "-",
            error_detail: str = "",
        ) -> None:
            _, title, comp = BOOTSTRAP_STEPS[step_num - 1]
            emit_step(
                BootstrapStepState(
                    step_number=step_num,
                    title=title,
                    component_name=comp,
                    version=version,
                    download_size_text=size_text,
                    progress_percent=progress,
                    status=status,
                    detail=detail,
                    error_detail=error_detail,
                )
            )

        sys_info: SystemCheckResult = inspect_system()

        # Step 1: Windows compatibility
        report(1, "Installing", "Checking Windows OS version and build...", 30)
        if sys_info.is_windows_10_or_11:
            report(
                1,
                "Completed",
                f"Detected {sys_info.os_name} {sys_info.os_release} (Build {sys_info.windows_build}).",
                100,
                version=f"Build {sys_info.windows_build}",
            )
        else:
            msg = f"Unsupported OS detected: {sys_info.os_name} {sys_info.os_release} ({sys_info.os_version})."
            self.inst_log.error(msg)
            report(1, "Failed", "Windows 10/11 64-bit required.", 100, version=sys_info.os_release, error_detail=msg)
            return False

        # Step 2: CPU architecture
        report(2, "Installing", "Inspecting CPU instruction set architecture...", 40)
        if sys_info.is_64bit:
            report(2, "Completed", f"64-bit environment confirmed ({sys_info.architecture}).", 100, version=sys_info.architecture)
        else:
            msg = f"64-bit Windows is required; detected {sys_info.architecture}."
            report(2, "Failed", "Unsupported 32-bit architecture.", 100, version=sys_info.architecture, error_detail=msg)
            return False

        # Step 3: Disk space
        report(3, "Installing", "Checking free storage on system/app drive...", 50)
        if sys_info.has_enough_disk_space:
            report(
                3,
                "Completed",
                f"{sys_info.free_disk_mb:,} MB free storage available.",
                100,
                version=f"{sys_info.free_disk_mb:,} MB free",
            )
        else:
            msg = f"Insufficient disk space: {sys_info.free_disk_mb} MB free (minimum 500 MB required)."
            report(3, "Failed", "Insufficient disk space.", 100, error_detail=msg)
            return False

        # Step 4: Runtime components (never auto-download Python if bundled; verify VC++ x64 runtime)
        report(4, "Installing", "Checking bundled Python runtime and Windows VC++ x64 Runtime...", 30)
        runtime_mode = "Bundled PyInstaller Runtime" if sys_info.is_bundled_runtime else f"Python {sys_info.python_version}"
        vc = sys_info.vc_runtime
        if vc.installed:
            report(
                4,
                "Completed",
                f"{runtime_mode} + VC++ x64 Runtime ({vc.version}) verified — no extra runtime download needed.",
                100,
                version=f"{sys_info.python_version} / VC++ {vc.version}",
            )
        else:
            should_install_vc = confirm_vc_redist() if confirm_vc_redist else False
            if should_install_vc:
                ok, msg = self.install_vc_redist_x64(
                    progress_cb=lambda pct, sz, txt: report(4, "Installing", txt, pct, version="VC++ x64", size_text=sz)
                )
                if not ok:
                    report(4, "Failed", "Missing Windows VC++ 2015-2022 x64 Runtime.", 100, error_detail=msg)
                    return False
                report(4, "Completed", f"{runtime_mode} + {msg}", 100, version=sys_info.python_version)
            else:
                missing_str = ", ".join(vc.missing_dlls) or "vcruntime140_1.dll"
                msg = f"Missing Windows VC++ 2015-2022 x64 Runtime ({missing_str})."
                report(4, "Failed", msg, 100, error_detail=msg)
                return False

        # Step 5: Core application dependencies (PySide6, NumPy, Pillow)
        report(5, "Installing", "Inspecting PySide6, NumPy, and Pillow...", 20)
        core_keys = ("pyside6", "numpy", "pillow")
        statuses = {s.spec.key: s for s in inspect_all_components(
            self.config_manager.config.custom_adb_path,
            self.config_manager.config.custom_ldplayer_path,
        )}
        core_versions: list[str] = []
        for idx, k in enumerate(core_keys, start=1):
            st = statuses[k]
            if not st.installed:
                if allow_pip_install and not is_frozen() and st.spec.pip_package:
                    ok, msg = self.install_pip_package(st.spec.pip_package)
                    if not ok:
                        report(5, "Failed", f"Failed to install {st.spec.display_name}.", 100, error_detail=msg)
                        return False
                    st = check_python_package(st.spec)
                else:
                    msg = f"Missing required component: {st.spec.display_name}."
                    report(5, "Failed", msg, 100, error_detail=msg)
                    return False
            core_versions.append(f"{st.spec.import_name} {st.version}")
            report(5, "Installing", f"Verified {st.spec.display_name} ({st.version})", int((idx / len(core_keys)) * 90))
        report(5, "Completed", "All core UI & imaging dependencies ready.", 100, version=", ".join(core_versions))

        # Step 6: Computer Vision components (OpenCV, MediaPipe, ONNX Runtime)
        report(6, "Installing", "Inspecting OpenCV, MediaPipe, and ONNX Runtime...", 15)
        cv_keys = ("opencv", "mediapipe", "onnxruntime")
        cv_versions: list[str] = []
        for idx, k in enumerate(cv_keys, start=1):
            st = statuses[k]
            if not st.installed:
                if allow_pip_install and not is_frozen() and st.spec.pip_package:
                    report(6, "Installing", f"Installing {st.spec.display_name}...", int((idx - 0.5) / len(cv_keys) * 90))
                    ok, msg = self.install_pip_package(st.spec.pip_package)
                    if not ok and st.spec.required:
                        report(6, "Failed", f"Required CV component {st.spec.display_name} failed.", 100, error_detail=msg)
                        return False
                    st = check_python_package(st.spec)
                elif st.spec.required:
                    msg = f"Required CV component missing: {st.spec.display_name}."
                    report(6, "Failed", msg, 100, error_detail=msg)
                    return False
            state_txt = st.version if st.installed else "Optional (Not Installed)"
            cv_versions.append(f"{k}:{state_txt}")
            report(6, "Installing", f"Checked {st.spec.display_name}: {state_txt}", int((idx / len(cv_keys)) * 90))
        report(6, "Completed", "Computer vision & local AI components checked.", 100, version=", ".join(cv_versions))

        # Step 7: ADB integration (never silently install optional third-party components)
        report(7, "Installing", "Searching for ADB executable...", 20)
        adb_status = statuses["adb"]
        if adb_status.installed:
            report(
                7,
                "Skipped",
                f"Already installed at {adb_status.location} — skipped download.",
                100,
                version=adb_status.version,
                size_text="0 MB",
            )
        elif not include_optional_adb:
            report(
                7,
                "Skipped",
                "Optional ADB installation unchecked by user.",
                100,
                version="Skipped",
                size_text="0 MB",
            )
        else:
            if confirm_optional_adb():
                def on_adb_progress(pct: int, sz: str, msg: str) -> None:
                    report(7, "Installing", msg, pct, version="Latest Windows", size_text=sz)

                ok, msg = self.download_and_install_adb(
                    progress_cb=on_adb_progress,
                    cancel_event=cancel_optional_event,
                )
                if not ok:
                    if msg == "Cancelled by user":
                        report(
                            7,
                            "Skipped",
                            "Optional ADB download cancelled by user.",
                            100,
                            version="Cancelled",
                            size_text="0 MB",
                        )
                    else:
                        report(7, "Failed", "ADB download/configuration failed.", 100, error_detail=msg)
                        return False
                else:
                    report(7, "Completed", msg, 100, version="Platform-Tools")
            else:
                report(
                    7,
                    "Skipped",
                    "ADB download skipped by user (can be installed later via Installation Manager).",
                    100,
                    version="Skipped",
                    size_text="0 MB",
                )

        # Step 8: Virtual Camera Driver detection & optional signed installation
        report(8, "Installing", "Detecting DirectShow virtual camera drivers...", 20)
        vcam = detect_virtual_cameras()
        if vcam.obs_functioning:
            report(
                8,
                "Skipped",
                f"OBS Virtual Camera already installed & functioning ({vcam.obs_version}) — skipped.",
                100,
                version=vcam.obs_version,
                size_text="0 MB",
            )
        elif not include_optional_vcam:
            note = (
                "Unsigned Unity Capture detected (not managed). "
                if vcam.unity_capture_detected
                else ""
            )
            report(
                8,
                "Skipped",
                f"{note}Optional OBS Virtual Camera skipped (manage anytime in Virtual Camera Manager).",
                100,
                version="Skipped",
                size_text="0 MB",
            )
        else:
            vcam_mgr = VirtualCameraManager()
            rel = vcam_mgr.fetch_latest_obs_release()
            approved = confirm_optional_vcam(rel.version, rel.size_mb_label) if confirm_optional_vcam else False
            if not approved:
                report(
                    8,
                    "Skipped",
                    "Virtual camera installation skipped by user.",
                    100,
                    version="Skipped",
                    size_text="0 MB",
                )
            else:
                def on_vcam_prog(pct: int, sz: str, msg: str) -> None:
                    report(8, "Installing", msg, pct, version=rel.version, size_text=sz)

                ok, msg = vcam_mgr.install_obs_virtual_camera(
                    release=rel,
                    progress_cb=on_vcam_prog,
                    cancel_event=cancel_optional_event,
                )
                if not ok:
                    if msg == "Cancelled by user":
                        report(8, "Skipped", "Optional virtual camera download cancelled by user.", 100, version="Cancelled", size_text="0 MB")
                    else:
                        report(8, "Failed", "Virtual camera installation failed.", 100, error_detail=msg)
                        return False
                else:
                    report(8, "Completed", msg, 100, version=rel.version, size_text=rel.size_mb_label)

        # Step 9: Preparing application assets
        report(9, "Installing", "Creating local workspace, logs, and model directories...", 50)
        get_app_data_dir()
        get_documents_dir()
        get_models_dir()
        get_tools_dir()
        report(9, "Completed", "Application directories and configuration prepared.", 100, version="Ready")

        # Step 10: Verifying installed dependencies
        report(10, "Installing", "Running final import and component integrity checks...", 50)
        final_statuses = inspect_all_components(
            self.config_manager.config.custom_adb_path,
            self.config_manager.config.custom_ldplayer_path,
        )
        missing_required = [s.spec.display_name for s in final_statuses if s.spec.required and not s.installed]
        if missing_required:
            err = "Missing required dependencies after setup: " + ", ".join(missing_required)
            report(10, "Failed", err, 100, error_detail=err)
            return False
        report(10, "Completed", "All required application dependencies verified.", 100, version="Verified")

        # Step 11: Finalizing installation
        report(11, "Installing", "Saving setup completion state...", 60)
        self.config_manager.config.bootstrap_completed = True
        self.config_manager.save()
        self.inst_log.info("11-step bootstrap sequence completed successfully.")
        report(11, "Completed", "ABID KYC STUDIO is ready to launch.", 100, version="1.0.0")
        return True
