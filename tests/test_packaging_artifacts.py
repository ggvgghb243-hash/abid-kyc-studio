"""Tests verifying packaging specs, Inno Setup script, icon, and CI workflow."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_packaging_and_installer_files_exist() -> None:
    assert (ROOT / "assets" / "app.ico").exists()
    assert (ROOT / "requirements.txt").exists()
    assert (ROOT / "packaging" / "abid_kyc_studio.spec").exists()
    assert (ROOT / "installer" / "abid_kyc_studio.iss").exists()
    assert (ROOT / ".github" / "workflows" / "build.yml").exists()

    iss_text = (ROOT / "installer" / "abid_kyc_studio.iss").read_text(encoding="utf-8")
    assert "ABID KYC STUDIO" in iss_text
    assert "OutputBaseFilename=ABID-KYC-STUDIO-Setup" in iss_text
    assert "ABID-KYC-STUDIO-Portable" in iss_text

    wf_text = (ROOT / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")
    assert "ABID-KYC-STUDIO-Setup.exe" in wf_text
    assert "ISCC.exe" in wf_text
