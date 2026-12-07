"""Main GUI entrypoint for ABID KYC STUDIO."""
from __future__ import annotations

import argparse
import sys

from PySide6.QtWidgets import QApplication

from abid_kyc_studio.core.config import ConfigManager
from abid_kyc_studio.core.constants import APP_NAME, APP_VERSION
from abid_kyc_studio.core.logger import get_log_manager
from abid_kyc_studio.ui.bootstrap_wizard import BootstrapWizardDialog
from abid_kyc_studio.ui.main_window import MainWindow
from abid_kyc_studio.ui.theme import apply_dark_theme


def run_app(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=APP_NAME)
    parser.add_argument("--bootstrap", action="store_true", help="Open the 10-step bootstrap setup wizard first")
    parser.add_argument("--self-check", action="store_true", help="Verify startup initialization and exit cleanly")
    args, qt_args = parser.parse_known_args(argv)

    app = QApplication.instance() or QApplication([sys.argv[0], *qt_args])
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    apply_dark_theme(app)

    log = get_log_manager().get_logger("application")
    cfg_mgr = ConfigManager()
    log.info("Starting %s v%s", APP_NAME, APP_VERSION)

    if args.self_check:
        win = MainWindow(cfg_mgr)
        win.close()
        return 0

    if args.bootstrap or not cfg_mgr.config.bootstrap_completed:
        wizard = BootstrapWizardDialog(cfg_mgr)
        if wizard.exec() != wizard.DialogCode.Accepted and args.bootstrap:
            return 0

    window = MainWindow(cfg_mgr)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(run_app())
