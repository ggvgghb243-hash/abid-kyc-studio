"""Dedicated Bootstrap Installer entrypoint (Stage 1 / Post-install Setup)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from abid_kyc_studio.core.config import ConfigManager
from abid_kyc_studio.core.constants import APP_NAME, APP_VERSION
from abid_kyc_studio.ui.bootstrap_wizard import BootstrapWizardDialog
from abid_kyc_studio.ui.theme import apply_dark_theme


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=f"{APP_NAME} Bootstrap")
    parser.add_argument("--post-install", action="store_true", help="Run post-install verification wizard")
    parser.add_argument("--launch-main", action="store_true", help="Launch main application on success")
    args, qt_args = parser.parse_known_args(argv)

    app = QApplication.instance() or QApplication([sys.argv[0], *qt_args])
    app.setApplicationName(f"{APP_NAME} Bootstrap")
    app.setApplicationVersion(APP_VERSION)
    apply_dark_theme(app)

    cfg_mgr = ConfigManager()
    wizard = BootstrapWizardDialog(cfg_mgr)
    result = wizard.exec()
    if result == wizard.DialogCode.Accepted and args.launch_main:
        main_exe = Path(sys.executable).parent / "ABID-KYC-STUDIO.exe"
        if main_exe.exists():
            subprocess.Popen([str(main_exe)], shell=False)
    return 0 if wizard.setup_succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
