"""Tests for dependency inspection and 10-step bootstrap pipeline."""
from __future__ import annotations

from pathlib import Path

from abid_kyc_studio.core.config import ConfigManager
from abid_kyc_studio.installer_mgr.manager import (
    BootstrapStepState,
    DependencyInstaller,
    inspect_all_components,
    is_version_compatible,
)


def test_version_compatibility_helper() -> None:
    assert is_version_compatible("6.11.1", "6.6.0")
    assert is_version_compatible("1.26.4", "1.26.0")
    assert not is_version_compatible("6.5.2", "6.6.0")


def test_inspect_components_reports_installed_core() -> None:
    statuses = {s.spec.key: s for s in inspect_all_components()}
    assert statuses["pyside6"].installed
    assert statuses["numpy"].installed
    assert statuses["pillow"].installed
    assert "vc_redist" in statuses
    assert statuses["vc_redist"].installed


def test_bootstrap_pipeline_emits_steps_and_respects_skip(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    cfg = ConfigManager(tmp_path / "config.json")
    installer = DependencyInstaller(cfg)

    events: list[BootstrapStepState] = []
    # Force optional ADB skip confirmation and disable pip installs during unit test
    ok = installer.run_bootstrap_pipeline(
        emit_step=events.append,
        confirm_optional_adb=lambda: False,
        allow_pip_install=False,
    )
    step_nums = {e.step_number for e in events}
    assert {1, 2, 3, 4, 5}.issubset(step_nums)
    # If OpenCV is present (like in CI), all 10 steps complete cleanly
    if ok:
        assert step_nums == set(range(1, 11))
        assert cfg.config.bootstrap_completed


def test_pre_scan_and_bootstrap_wizard_dashboard(tmp_path: Path, monkeypatch) -> None:
    from PySide6.QtWidgets import QApplication
    from abid_kyc_studio.ui.bootstrap_wizard import BootstrapWizardDialog

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    cfg = ConfigManager(tmp_path / "wiz.json")
    installer = DependencyInstaller(cfg)

    plan = installer.pre_scan_plan()
    assert len(plan) == 11
    assert all(s.status == "Pending" for s in plan)

    app = QApplication.instance() or QApplication([])
    assert app is not None
    dlg = BootstrapWizardDialog(cfg)
    assert dlg.table.rowCount() == 11
    assert not dlg.console_frame.isHidden()
    dlg._toggle_console(False)
    assert dlg.console_frame.isHidden()
    dlg.close()
