"""Application constants, paths, and component definitions."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

APP_NAME = "ABID KYC STUDIO"
APP_SHORT_NAME = "abid_kyc_studio"
APP_VERSION = "1.0.0"
APP_PUBLISHER = "Abid Studio Tools"
APP_DESCRIPTION = "Windows Desktop Environment for Identity-Document Preparation, Local Image Quality Analysis, and Emulator Diagnostics"
APP_REGISTRY_UNINSTALL_NAME = "ABID KYC STUDIO"

ADB_PLATFORM_TOOLS_URL = "https://dl.google.com/android/repository/platform-tools-latest-windows.zip"
VC_REDIST_X64_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"
MIN_DISK_SPACE_MB = 500
MIN_IMAGE_WIDTH = 600
MIN_IMAGE_HEIGHT = 400


@dataclass(frozen=True)
class ComponentSpec:
    """Definition of an application-managed or optional runtime component."""

    key: str
    display_name: str
    category: str
    required: bool
    import_name: str | None = None
    pip_package: str | None = None
    min_version: str | None = None
    description: str = ""


MANAGED_COMPONENTS: tuple[ComponentSpec, ...] = (
    ComponentSpec(
        key="pyside6",
        display_name="PySide6 Desktop Framework",
        category="UI Runtime",
        required=True,
        import_name="PySide6",
        pip_package="PySide6",
        min_version="6.6.0",
        description="Qt6 Python bindings powering the dark desktop interface.",
    ),
    ComponentSpec(
        key="numpy",
        display_name="NumPy Array Engine",
        category="Core Compute",
        required=True,
        import_name="numpy",
        pip_package="numpy",
        min_version="1.26.0",
        description="Numerical matrix operations for image transforms and metrics.",
    ),
    ComponentSpec(
        key="pillow",
        display_name="Pillow Imaging Core",
        category="Image Studio",
        required=True,
        import_name="PIL",
        pip_package="Pillow",
        min_version="10.0.0",
        description="Image codec, metadata preservation, and non-destructive export.",
    ),
    ComponentSpec(
        key="opencv",
        display_name="OpenCV Computer Vision",
        category="Computer Vision",
        required=True,
        import_name="cv2",
        pip_package="opencv-python",
        min_version="4.9.0",
        description="Local blur detection, lighting analysis, camera probing, and Haar fallback.",
    ),
    ComponentSpec(
        key="mediapipe",
        display_name="MediaPipe Local Face Guidance",
        category="Local AI",
        required=False,
        import_name="mediapipe",
        pip_package="mediapipe",
        min_version="0.10.0",
        description="Local face-box and landmark centering guidance without cloud APIs.",
    ),
    ComponentSpec(
        key="onnxruntime",
        display_name="ONNX Runtime Inference Engine",
        category="Local AI",
        required=False,
        import_name="onnxruntime",
        pip_package="onnxruntime",
        min_version="1.17.0",
        description="Hardware-independent local ONNX model execution runtime.",
    ),
    ComponentSpec(
        key="vc_redist",
        display_name="Microsoft Visual C++ 2015-2022 x64 Runtime",
        category="Windows Runtime",
        required=True,
        import_name=None,
        pip_package=None,
        min_version="14.20",
        description="Required native C++ runtime DLLs for OpenCV, Qt6, MediaPipe, and ONNX Runtime on clean Windows.",
    ),
    ComponentSpec(
        key="adb",
        display_name="Android Debug Bridge (ADB)",
        category="Emulator Diagnostics",
        required=False,
        import_name=None,
        pip_package=None,
        min_version=None,
        description="Official Google Platform-Tools ADB binary for LDPlayer diagnostics.",
    ),
    ComponentSpec(
        key="virtual_camera",
        display_name="OBS Virtual Camera (Signed DirectShow)",
        category="Virtual Camera",
        required=False,
        import_name=None,
        pip_package=None,
        min_version=None,
        description="Optional signed DirectShow virtual camera via official OBS Studio installer.",
    ),
)


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller bundle."""
    return bool(getattr(sys, "frozen", False))


def get_bundle_dir() -> Path:
    """Return the root directory containing bundled assets or repository root."""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parents[3]


def get_app_data_dir() -> Path:
    """Return writable per-user application data directory."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        base = Path(local_app_data)
    else:
        base = Path.home() / "AppData" / "Local"
    path = base / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_documents_dir() -> Path:
    """Return user documents workspace folder for exports (preserved on uninstall)."""
    docs = Path.home() / "Documents" / APP_NAME
    docs.mkdir(parents=True, exist_ok=True)
    return docs


def get_logs_dir() -> Path:
    """Return directory for application and installation logs."""
    path = get_app_data_dir() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_tools_dir() -> Path:
    """Return directory for app-managed external tools such as ADB platform-tools."""
    path = get_app_data_dir() / "tools"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_models_dir() -> Path:
    """Return directory for optional local ONNX/MediaPipe assets."""
    path = get_app_data_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path
