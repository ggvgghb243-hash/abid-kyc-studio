"""Tests for physical camera diagnostics."""
from __future__ import annotations

from abid_kyc_studio.diagnostics.camera import run_camera_diagnostics


def test_no_physical_camera_detected_banner(monkeypatch) -> None:
    monkeypatch.setattr("abid_kyc_studio.diagnostics.camera._query_pnp_cameras", lambda: ([], []))
    monkeypatch.setattr("abid_kyc_studio.diagnostics.camera._probe_opencv_cameras", lambda: [])

    report = run_camera_diagnostics(probe_hardware=True)
    assert not report.has_physical_camera
    assert report.banner_message == "NO PHYSICAL CAMERA DETECTED"
    assert len(report.troubleshooting_steps) >= 3


def test_usb_camera_classification(monkeypatch) -> None:
    monkeypatch.setattr(
        "abid_kyc_studio.diagnostics.camera._query_pnp_cameras",
        lambda: ([{"Name": "Logitech HD Webcam C920", "Status": "OK", "PNPDeviceID": "USB\\VID_046D&PID_082D"}], []),
    )
    monkeypatch.setattr(
        "abid_kyc_studio.diagnostics.camera._probe_opencv_cameras",
        lambda: [(0, "1280×720", 30.0, True)],
    )

    report = run_camera_diagnostics(probe_hardware=True)
    assert report.has_physical_camera
    assert report.devices[0].device_type == "USB Webcam"
    assert report.devices[0].accessible
    assert report.devices[0].resolution == "1280×720"
