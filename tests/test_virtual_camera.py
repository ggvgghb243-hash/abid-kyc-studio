"""Tests for Virtual Camera detection, signed installer policy, compatibility checks, and UI."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QApplication

from abid_kyc_studio.core.config import ConfigManager
from abid_kyc_studio.diagnostics.virtual_camera import (
    OBS_VIRTUAL_CAMERA_CLSID,
    DirectShowFilterInfo,
    ObsReleaseInfo,
    VirtualCameraManager,
    check_application_compatibility,
    detect_virtual_cameras,
)
from abid_kyc_studio.ui.pages.virtual_camera_page import VirtualCameraPage


def test_detect_virtual_camera_signed_obs_vs_unsigned_unity(monkeypatch) -> None:
    obs_filter = DirectShowFilterInfo(
        friendly_name="OBS Virtual Camera",
        clsid=OBS_VIRTUAL_CAMERA_CLSID,
        dll_path=r"C:\Program Files\obs-studio\data\obs-plugins\win-dshow\obs-virtualcam-module64.dll",
        dll_exists=True,
        signature_status="Valid (CN=OBS Studio)",
    )
    unity_filter = DirectShowFilterInfo(
        friendly_name="Unity Video Capture",
        clsid="{11111111-2222-3333-4444-555555555555}",
        dll_path=r"C:\UnityCapture\UnityCaptureFilter64.dll",
        dll_exists=True,
        signature_status="NotSigned",
    )
    monkeypatch.setattr(
        "abid_kyc_studio.diagnostics.virtual_camera._enumerate_dshow_video_capture_filters",
        lambda: [obs_filter, unity_filter],
    )
    monkeypatch.setattr(
        "abid_kyc_studio.diagnostics.virtual_camera._find_obs_uninstall_info",
        lambda: ("33.0.3", r"C:\Program Files\obs-studio", r"C:\Program Files\obs-studio\uninstall.exe"),
    )

    status = detect_virtual_cameras()
    assert status.obs_installed
    assert status.obs_filter_registered
    assert status.obs_functioning
    assert status.unity_capture_detected
    assert "33.0.3" in status.summary_status


def test_unsigned_installer_is_rejected(tmp_path: Path, monkeypatch) -> None:
    class _DummyResp:
        headers = {"Content-Length": "4096"}

        def __init__(self) -> None:
            self._chunks = [b"MZ" + b"\x00" * 2048, b""]

        def read(self, _n: int) -> bytes:
            return self._chunks.pop(0)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: _DummyResp())
    monkeypatch.setattr(
        "abid_kyc_studio.diagnostics.virtual_camera.verify_authenticode_signature",
        lambda _p: (False, "NotSigned"),
    )

    mgr = VirtualCameraManager()
    rel = ObsReleaseInfo(
        version="33.0.3",
        asset_name="OBS-Studio-33.0.3-Windows-x64-Installer.exe",
        size_bytes=4096,
        download_url="https://github.com/obsproject/obs-studio/releases/download/33.0.3/OBS-Studio-33.0.3-Windows-x64-Installer.exe",
    )
    ok, msg = mgr.install_obs_virtual_camera(release=rel)
    assert not ok
    assert "unsigned" in msg.lower() or "signature" in msg.lower()


def test_application_compatibility_matrix_and_ldplayer_limitation(monkeypatch) -> None:
    obs_filter = DirectShowFilterInfo(
        friendly_name="OBS Virtual Camera",
        clsid=OBS_VIRTUAL_CAMERA_CLSID,
        dll_path=r"C:\obs\obs-virtualcam-module64.dll",
        dll_exists=True,
        signature_status="Valid",
    )
    monkeypatch.setattr(
        "abid_kyc_studio.diagnostics.virtual_camera._enumerate_dshow_video_capture_filters",
        lambda: [obs_filter],
    )
    monkeypatch.setattr(
        "abid_kyc_studio.diagnostics.virtual_camera._find_obs_uninstall_info",
        lambda: ("33.0.3", r"C:\obs", ""),
    )
    monkeypatch.setattr(
        "abid_kyc_studio.diagnostics.virtual_camera.check_windows_camera_permission",
        lambda: "Allowed",
    )

    status = detect_virtual_cameras()
    compat = check_application_compatibility(status)
    names = {c.application: c for c in compat}
    assert len(compat) == 6
    assert "Windows Camera (UWP)" in names
    assert "Unsupported" in names["Windows Camera (UWP)"].virtual_cam_supported
    assert "Google Chrome" in names
    assert "Microsoft Edge" in names
    assert "Android Studio Emulator" in names
    assert "LDPlayer" in names
    assert "Other DirectShow Apps" in names["Other DirectShow Apps (Zoom, Desktop WebRTC, OpenCV CAP_DSHOW)"].application
    assert names["Other DirectShow Apps (Zoom, Desktop WebRTC, OpenCV CAP_DSHOW)"].verified_on_host


def test_virtual_camera_page_ui(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    assert app is not None

    page = VirtualCameraPage(ConfigManager(tmp_path / "cfg.json"))
    status = detect_virtual_cameras()
    compat = check_application_compatibility(status)
    page._on_probed(status, compat)
    assert page.compat_table.rowCount() == 6
    page.shutdown()
    page.close()
