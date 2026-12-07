"""Tests for startup, configuration, logging, and system checks."""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtWidgets import QApplication

from abid_kyc_studio.core.config import ConfigManager
from abid_kyc_studio.core.logger import LogManager
from abid_kyc_studio.core.system_info import inspect_system
from abid_kyc_studio.main import run_app
from abid_kyc_studio.ui.main_window import MainWindow


def test_config_roundtrip_and_invalid_fallback(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    mgr = ConfigManager(cfg_path)
    assert mgr.config.default_export_format == "PNG"

    mgr.config.jpeg_export_quality = 88
    mgr.config.custom_adb_path = "C:/Tools/adb.exe"
    mgr.save()

    reloaded = ConfigManager(cfg_path)
    assert reloaded.config.jpeg_export_quality == 88
    assert reloaded.config.custom_adb_path == "C:/Tools/adb.exe"

    cfg_path.write_text("{corrupt json", encoding="utf-8")
    fallback = ConfigManager(cfg_path)
    assert fallback.config.jpeg_export_quality == 95


def test_log_manager_and_redaction(tmp_path: Path) -> None:
    lm = LogManager(tmp_path / "logs")
    logger = lm.get_logger("application")
    username = os.environ.get("USERNAME", "testuser")
    logger.info("Opened file under C:\\Users\\%s\\Documents\\id.png token=supersecret123", username)

    report = lm.export_diagnostic_report(
        tmp_path / "report.txt",
        {"OS": "Windows 11"},
        redact=True,
    )
    text = report.read_text(encoding="utf-8")
    assert "supersecret123" not in text
    assert "<REDACTED>" in text
    if username:
        assert f"C:\\Users\\{username}" not in text


def test_system_info_fields(tmp_path: Path) -> None:
    info = inspect_system(tmp_path)
    assert info.free_disk_mb > 0
    assert info.python_version.startswith("3.")


def test_app_startup_self_check(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    exit_code = run_app(["--self-check"])
    assert exit_code == 0

    verify_code = run_app(["--verify-bundle"])
    assert verify_code == 0

    app = QApplication.instance()
    assert app is not None
    win = MainWindow(ConfigManager(tmp_path / "cfg.json"))
    assert win.stack.count() == 10
    win.close()
