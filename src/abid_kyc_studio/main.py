"""Main GUI entrypoint for ABID KYC STUDIO."""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from PIL import Image
from PySide6.QtWidgets import QApplication

from abid_kyc_studio.core.config import ConfigManager
from abid_kyc_studio.core.constants import APP_NAME, APP_VERSION, is_frozen
from abid_kyc_studio.core.logger import get_log_manager
from abid_kyc_studio.core.system_info import inspect_system
from abid_kyc_studio.imaging.quality_ai import (
    analyze_image_quality,
    get_ai_engine_status,
    get_ai_import_errors,
    unload_cached_models,
)
from abid_kyc_studio.imaging.studio import ImageEditParams, ImageStudioSession
from abid_kyc_studio.ui.bootstrap_wizard import BootstrapWizardDialog
from abid_kyc_studio.ui.main_window import MainWindow
from abid_kyc_studio.ui.theme import apply_dark_theme


def _verify_bundle() -> int:
    """Verify bundled runtime, CV/AI imports, image pipeline, and GUI launch."""
    sys_info = inspect_system()
    ai_status = get_ai_engine_status()
    missing_ai = [k for k, ok in ai_status.items() if not ok]
    if is_frozen() and missing_ai:
        errs = get_ai_import_errors()
        print(f"Bundle verification failed: missing AI/CV modules {missing_ai}; details={errs}", file=sys.stderr)
        return 2

    if not sys_info.vc_runtime.installed:
        print(f"VC++ Runtime missing: {sys_info.vc_runtime.missing_dlls}", file=sys.stderr)
        return 3

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        src_img = tmp_dir / "verify.png"
        out_img = tmp_dir / "verify_out.png"
        Image.new("RGB", (900, 650), (140, 150, 160)).save(src_img, format="PNG")

        session = ImageStudioSession()
        session.load_image(src_img)
        rendered = session.render_processed(ImageEditParams(rotation_deg=90.0, brightness=0.1))
        session.export_image(out_img, ImageEditParams())
        report = analyze_image_quality(rendered)
        if report.width != 650 or report.height != 900:
            print("Unexpected processed dimensions during bundle verify", file=sys.stderr)
            return 4

    win = MainWindow(ConfigManager())
    win.close()
    unload_cached_models()
    print(
        f"BUNDLE VERIFIED: frozen={is_frozen()} python={sys_info.python_version} "
        f"vc={sys_info.vc_runtime.version} ai={ai_status}"
    )
    return 0


def run_app(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=APP_NAME)
    parser.add_argument("--bootstrap", action="store_true", help="Open the 10-step bootstrap setup wizard first")
    parser.add_argument("--self-check", action="store_true", help="Verify startup initialization and exit cleanly")
    parser.add_argument("--verify-bundle", action="store_true", help="Verify self-contained bundle dependencies and exit")
    args, qt_args = parser.parse_known_args(argv)

    app = QApplication.instance() or QApplication([sys.argv[0], *qt_args])
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    apply_dark_theme(app)

    log = get_log_manager().get_logger("application")
    cfg_mgr = ConfigManager()
    log.info("Starting %s v%s", APP_NAME, APP_VERSION)

    if args.verify_bundle:
        return _verify_bundle()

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
