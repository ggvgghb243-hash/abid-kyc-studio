"""Live 10-step Bootstrap Installer Wizard UI."""
from __future__ import annotations

import threading

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QIcon
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from abid_kyc_studio.core.config import ConfigManager
from abid_kyc_studio.core.constants import APP_NAME, APP_VERSION, get_bundle_dir
from abid_kyc_studio.core.logger import get_log_manager
from abid_kyc_studio.installer_mgr.manager import (
    BOOTSTRAP_STEPS,
    BootstrapStepState,
    DependencyInstaller,
)


class _BootstrapWorker(QThread):
    step_updated = Signal(object)
    adb_confirm_requested = Signal()
    vc_confirm_requested = Signal()
    finished_signal = Signal(bool)

    def __init__(self, installer: DependencyInstaller, allow_pip: bool = True) -> None:
        super().__init__()
        self.installer = installer
        self.allow_pip = allow_pip
        self._adb_event = threading.Event()
        self._adb_choice = False
        self._vc_event = threading.Event()
        self._vc_choice = False

    def set_adb_confirmation(self, accepted: bool) -> None:
        self._adb_choice = accepted
        self._adb_event.set()

    def set_vc_confirmation(self, accepted: bool) -> None:
        self._vc_choice = accepted
        self._vc_event.set()

    def _ask_adb_confirm(self) -> bool:
        self._adb_event.clear()
        self.adb_confirm_requested.emit()
        self._adb_event.wait()
        return self._adb_choice

    def _ask_vc_confirm(self) -> bool:
        self._vc_event.clear()
        self.vc_confirm_requested.emit()
        self._vc_event.wait()
        return self._vc_choice

    def run(self) -> None:
        ok = self.installer.run_bootstrap_pipeline(
            emit_step=lambda state: self.step_updated.emit(state),
            confirm_optional_adb=self._ask_adb_confirm,
            allow_pip_install=self.allow_pip,
            confirm_vc_redist=self._ask_vc_confirm,
        )
        self.finished_signal.emit(ok)


class BootstrapWizardDialog(QDialog):
    """Transparent 10-step dependency verification & bootstrap installation window."""

    def __init__(self, config_manager: ConfigManager | None = None, parent=None) -> None:
        super().__init__(parent)
        self.config_manager = config_manager or ConfigManager()
        self.installer = DependencyInstaller(self.config_manager)
        self.log_mgr = get_log_manager()
        self._worker: _BootstrapWorker | None = None
        self.setup_succeeded = False

        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION} — Bootstrap & Dependency Setup")
        self.resize(860, 640)
        icon_path = get_bundle_dir() / "assets" / "app.ico"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        self._build_ui()
        self.log_mgr.subscribe(self._on_log_line)
        self.start_installation()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(12)

        header = QLabel(f"{APP_NAME} — Environment & Dependency Installer")
        header.setObjectName("PageTitle")
        root.addWidget(header)

        sub = QLabel(
            "Automatically inspects Windows compatibility, bundled runtime, computer vision modules, "
            "and ADB integration without reinstalling compatible components."
        )
        sub.setObjectName("MutedLabel")
        sub.setWordWrap(True)
        root.addWidget(sub)

        self.overall_progress = QProgressBar()
        self.overall_progress.setRange(0, 100)
        self.overall_progress.setValue(0)
        root.addWidget(self.overall_progress)

        self.current_status_label = QLabel("Initializing setup checks...")
        root.addWidget(self.current_status_label)

        self.table = QTableWidget(len(BOOTSTRAP_STEPS), 6)
        self.table.setHorizontalHeaderLabels(
            ["#", "Installation Step", "Component", "Version", "Size", "Status"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)

        for row, (num, title, comp) in enumerate(BOOTSTRAP_STEPS):
            self.table.setItem(row, 0, QTableWidgetItem(str(num)))
            self.table.setItem(row, 1, QTableWidgetItem(title))
            self.table.setItem(row, 2, QTableWidgetItem(comp))
            self.table.setItem(row, 3, QTableWidgetItem("-"))
            self.table.setItem(row, 4, QTableWidgetItem("-"))
            self.table.setItem(row, 5, QTableWidgetItem("[Pending]"))
        root.addWidget(self.table, 3)

        self.error_box = QFrame()
        self.error_box.setObjectName("BannerWarning")
        self.error_box.setVisible(False)
        err_layout = QVBoxLayout(self.error_box)
        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        err_layout.addWidget(self.error_label)
        root.addWidget(self.error_box)

        log_lbl = QLabel("Installation Log")
        log_lbl.setObjectName("SectionTitle")
        root.addWidget(log_lbl)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(140)
        root.addWidget(self.log_view, 1)

        btn_row = QHBoxLayout()
        self.btn_retry = QPushButton("Retry Failed Installation")
        self.btn_retry.setVisible(False)
        self.btn_retry.clicked.connect(self.start_installation)

        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.reject)

        self.btn_launch = QPushButton("Continue to ABID KYC STUDIO")
        self.btn_launch.setObjectName("PrimaryButton")
        self.btn_launch.setEnabled(False)
        self.btn_launch.clicked.connect(self.accept)

        btn_row.addWidget(self.btn_retry)
        btn_row.addStretch()
        btn_row.addWidget(self.btn_close)
        btn_row.addWidget(self.btn_launch)
        root.addLayout(btn_row)

    def _on_log_line(self, category: str, message: str) -> None:
        if category in {"installation", "dependency"}:
            self.log_view.appendPlainText(message)

    def start_installation(self) -> None:
        if self._worker and self._worker.isRunning():
            return
        self.error_box.setVisible(False)
        self.btn_retry.setVisible(False)
        self.btn_launch.setEnabled(False)
        self.overall_progress.setValue(0)
        for row in range(len(BOOTSTRAP_STEPS)):
            self.table.item(row, 3).setText("-")
            self.table.item(row, 4).setText("-")
            self.table.item(row, 5).setText("[Pending]")

        self._worker = _BootstrapWorker(self.installer, allow_pip=True)
        self._worker.step_updated.connect(self._on_step_updated)
        self._worker.adb_confirm_requested.connect(self._on_adb_confirm)
        self._worker.vc_confirm_requested.connect(self._on_vc_confirm)
        self._worker.finished_signal.connect(self._on_finished)
        self._worker.start()

    def _on_vc_confirm(self) -> None:
        reply = QMessageBox.question(
            self,
            "Windows Runtime Component Required",
            "Microsoft Visual C++ 2015-2022 x64 Runtime DLLs were not detected on this Windows PC.\n\n"
            "Would you like to download and install the official Microsoft VC++ x64 Redistributable "
            "(verified via HTTPS and Authenticode digital signature)?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if self._worker:
            self._worker.set_vc_confirmation(reply == QMessageBox.StandardButton.Yes)

    def _on_adb_confirm(self) -> None:
        reply = QMessageBox.question(
            self,
            "Optional Component Confirmation",
            "ADB (Android Platform-Tools) was not detected on this system.\n\n"
            "Would you like to download official Google Android Platform-Tools over HTTPS (~6–10 MB) "
            "for LDPlayer diagnostics?\n\n"
            "(You can skip now and install or configure ADB later in Installation Manager.)",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if self._worker:
            self._worker.set_adb_confirmation(reply == QMessageBox.StandardButton.Yes)

    def _on_step_updated(self, state: BootstrapStepState) -> None:
        row = state.step_number - 1
        badge_map = {
            "Pending": "[Pending]",
            "Installing": f"[Installing {state.progress_percent}%]",
            "Completed": "[✓]",
            "Skipped": "[Skipped]",
            "Failed": "[✗ Failed]",
        }
        badge = badge_map.get(state.status, state.status)
        self.table.item(row, 3).setText(state.version)
        self.table.item(row, 4).setText(state.download_size_text)
        status_item = self.table.item(row, 5)
        status_item.setText(badge)

        if state.status == "Completed":
            status_item.setForeground(QColor("#10b981"))
        elif state.status == "Installing":
            status_item.setForeground(QColor("#38bdf8"))
        elif state.status == "Failed":
            status_item.setForeground(QColor("#ef4444"))
        elif state.status == "Skipped":
            status_item.setForeground(QColor("#f59e0b"))

        self.current_status_label.setText(f"Step {state.step_number}/10: {state.detail}")
        overall = int(((state.step_number - 1) * 100 + state.progress_percent) / len(BOOTSTRAP_STEPS))
        self.overall_progress.setValue(max(0, min(100, overall)))

        if state.status == "Failed" and state.error_detail:
            self.error_box.setVisible(True)
            self.error_label.setText(f"Error in '{state.title}': {state.error_detail}")

    def _on_finished(self, ok: bool) -> None:
        self.setup_succeeded = ok
        if ok:
            self.overall_progress.setValue(100)
            self.current_status_label.setText("All verification and setup steps completed.")
            self.btn_launch.setEnabled(True)
            self.btn_retry.setVisible(False)
        else:
            self.btn_retry.setVisible(True)
            self.btn_launch.setEnabled(False)

    def closeEvent(self, event) -> None:
        self.log_mgr.unsubscribe(self._on_log_line)
        if self._worker and self._worker.isRunning():
            self._worker.set_adb_confirmation(False)
            self._worker.set_vc_confirmation(False)
            self._worker.wait(5000)
        super().closeEvent(event)
