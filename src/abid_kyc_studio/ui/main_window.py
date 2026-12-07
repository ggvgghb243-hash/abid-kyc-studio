"""Main application window with 10-section sidebar navigation."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from abid_kyc_studio.core.config import ConfigManager
from abid_kyc_studio.core.constants import APP_NAME, APP_VERSION, get_bundle_dir
from abid_kyc_studio.ui.pages.about_page import AboutPage
from abid_kyc_studio.ui.pages.camera_diagnostics_page import CameraDiagnosticsPage
from abid_kyc_studio.ui.pages.dashboard_page import DashboardPage
from abid_kyc_studio.ui.pages.device_diagnostics_page import DeviceDiagnosticsPage
from abid_kyc_studio.ui.pages.emulator_page import EmulatorManagerPage
from abid_kyc_studio.ui.pages.image_studio_page import ImageStudioPage
from abid_kyc_studio.ui.pages.installation_manager_page import InstallationManagerPage
from abid_kyc_studio.ui.pages.logs_page import LogsPage
from abid_kyc_studio.ui.pages.portrait_studio_page import PortraitStudioPage
from abid_kyc_studio.ui.pages.quality_ai_page import QualityAIPage
from abid_kyc_studio.ui.pages.settings_page import SettingsPage
from abid_kyc_studio.ui.pages.virtual_camera_page import VirtualCameraPage


class MainWindow(QMainWindow):
    """Primary desktop shell for ABID KYC STUDIO."""

    def __init__(self, config_mgr: ConfigManager | None = None) -> None:
        super().__init__()
        self.config_mgr = config_mgr or ConfigManager()
        self.setWindowTitle(f"{APP_NAME} — v{APP_VERSION}")
        self.resize(1320, 820)
        self.setMinimumSize(1040, 680)

        icon_path = get_bundle_dir() / "assets" / "app.ico"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        self._nav_buttons: list[QPushButton] = []
        self._build_ui()
        self._select_page(0)

    def _build_ui(self) -> None:
        root_widget = QWidget()
        root_widget.setObjectName("RootWidget")
        self.setCentralWidget(root_widget)

        layout = QHBoxLayout(root_widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(240)
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(14, 18, 14, 16)
        sb_layout.setSpacing(6)

        brand = QLabel(APP_NAME)
        brand.setObjectName("BrandTitle")
        sub = QLabel(f"Desktop Suite v{APP_VERSION}")
        sub.setObjectName("BrandSubtitle")
        sb_layout.addWidget(brand)
        sb_layout.addWidget(sub)
        sb_layout.addSpacing(14)

        self.stack = QStackedWidget()

        self.page_dashboard = DashboardPage(self.config_mgr)
        self.page_studio = ImageStudioPage(self.config_mgr)
        self.page_quality = QualityAIPage(self.config_mgr)
        self.page_portrait = PortraitStudioPage()
        self.page_emulator = EmulatorManagerPage(self.config_mgr)
        self.page_devices = DeviceDiagnosticsPage(self.config_mgr)
        self.page_camera = CameraDiagnosticsPage()
        self.page_vcam = VirtualCameraPage(self.config_mgr)
        self.page_installer = InstallationManagerPage(self.config_mgr)
        self.page_logs = LogsPage(self.config_mgr)
        self.page_settings = SettingsPage(self.config_mgr)
        self.page_about = AboutPage()

        pages = [
            ("Dashboard", self.page_dashboard),
            ("Image Studio", self.page_studio),
            ("Image Quality AI", self.page_quality),
            ("AI Portrait Studio", self.page_portrait),
            ("Emulator Manager", self.page_emulator),
            ("Device Diagnostics", self.page_devices),
            ("Camera Diagnostics", self.page_camera),
            ("Virtual Camera Manager", self.page_vcam),
            ("Installation Manager", self.page_installer),
            ("Logs", self.page_logs),
            ("Settings", self.page_settings),
            ("About", self.page_about),
        ]

        for idx, (label, widget) in enumerate(pages):
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _chk, i=idx: self._select_page(i))
            sb_layout.addWidget(btn)
            self._nav_buttons.append(btn)
            self.stack.addWidget(widget)

        sb_layout.addStretch()

        footer = QLabel("Local-only processing\nNo cloud API keys")
        footer.setObjectName("MutedLabel")
        sb_layout.addWidget(footer)

        layout.addWidget(sidebar)
        layout.addWidget(self.stack, 1)

        # Cross-page signals
        self.page_studio.send_to_quality_ai.connect(self._open_in_quality_ai)
        self.page_emulator.screenshot_captured.connect(self._load_screenshot_in_studio)
        self.page_devices.screenshot_captured.connect(self._load_screenshot_in_studio)

    def _select_page(self, index: int) -> None:
        for i, btn in enumerate(self._nav_buttons):
            btn.setChecked(i == index)
        self.stack.setCurrentIndex(index)

        current = self.stack.currentWidget()
        if current is self.page_dashboard:
            self.page_dashboard.refresh_status()
        elif current is self.page_vcam:
            self.page_vcam.refresh_status()
        elif current is self.page_installer:
            self.page_installer.refresh_components()
        elif current is self.page_logs:
            self.page_logs.refresh_logs()

    def _open_in_quality_ai(self, pil_image) -> None:
        self._select_page(2)
        self.page_quality.analyze_pil_image(pil_image)

    def _load_screenshot_in_studio(self, path: Path) -> None:
        self.page_studio.load_image_file(path)
        self._select_page(1)

    def closeEvent(self, event) -> None:
        for page in (
            self.page_dashboard,
            self.page_quality,
            self.page_portrait,
            self.page_emulator,
            self.page_devices,
            self.page_camera,
            self.page_vcam,
            self.page_installer,
        ):
            page.shutdown()
        super().closeEvent(event)
