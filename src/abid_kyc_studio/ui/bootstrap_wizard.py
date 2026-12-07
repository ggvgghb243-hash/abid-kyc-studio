"""Live 10-step Bootstrap Installer Wizard with modern progress dashboard UI."""
from __future__ import annotations

import threading

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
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
    vcam_confirm_requested = Signal(str, str)
    finished_signal = Signal(bool)

    def __init__(
        self,
        installer: DependencyInstaller,
        allow_pip: bool = True,
        include_optional_adb: bool = True,
        include_optional_vcam: bool = False,
    ) -> None:
        super().__init__()
        self.installer = installer
        self.allow_pip = allow_pip
        self.include_optional_adb = include_optional_adb
        self.include_optional_vcam = include_optional_vcam
        self.cancel_optional_event = threading.Event()
        self._adb_event = threading.Event()
        self._adb_choice = False
        self._vc_event = threading.Event()
        self._vc_choice = False
        self._vcam_event = threading.Event()
        self._vcam_choice = False

    def set_adb_confirmation(self, accepted: bool) -> None:
        self._adb_choice = accepted
        self._adb_event.set()

    def set_vc_confirmation(self, accepted: bool) -> None:
        self._vc_choice = accepted
        self._vc_event.set()

    def set_vcam_confirmation(self, accepted: bool) -> None:
        self._vcam_choice = accepted
        self._vcam_event.set()

    def cancel_optional(self) -> None:
        self.cancel_optional_event.set()

    def _ask_adb_confirm(self) -> bool:
        if self.cancel_optional_event.is_set():
            return False
        self._adb_event.clear()
        self.adb_confirm_requested.emit()
        self._adb_event.wait()
        return self._adb_choice

    def _ask_vc_confirm(self) -> bool:
        self._vc_event.clear()
        self.vc_confirm_requested.emit()
        self._vc_event.wait()
        return self._vc_choice

    def _ask_vcam_confirm(self, version: str, size_label: str) -> bool:
        if self.cancel_optional_event.is_set():
            return False
        self._vcam_event.clear()
        self.vcam_confirm_requested.emit(version, size_label)
        self._vcam_event.wait()
        return self._vcam_choice

    def run(self) -> None:
        ok = self.installer.run_bootstrap_pipeline(
            emit_step=lambda state: self.step_updated.emit(state),
            confirm_optional_adb=self._ask_adb_confirm,
            allow_pip_install=self.allow_pip,
            confirm_vc_redist=self._ask_vc_confirm,
            include_optional_adb=self.include_optional_adb,
            cancel_optional_event=self.cancel_optional_event,
            include_optional_vcam=self.include_optional_vcam,
            confirm_optional_vcam=self._ask_vcam_confirm,
        )
        self.finished_signal.emit(ok)


class BootstrapWizardDialog(QDialog):
    """Transparent 10-step dependency verification & bootstrap installation dashboard."""

    def __init__(self, config_manager: ConfigManager | None = None, parent=None) -> None:
        super().__init__(parent)
        self.config_manager = config_manager or ConfigManager()
        self.installer = DependencyInstaller(self.config_manager)
        self.log_mgr = get_log_manager()
        self._worker: _BootstrapWorker | None = None
        self.setup_succeeded = False
        self._step_states: dict[int, BootstrapStepState] = {}
        self._row_progress_bars: list[QProgressBar] = []
        self._stat_labels: dict[str, QLabel] = {}
        self._last_error_text = ""

        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION} — Setup & Dependency Dashboard")
        self.resize(980, 720)
        icon_path = get_bundle_dir() / "assets" / "app.ico"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        self._build_ui()
        self.log_mgr.subscribe(self._on_log_line)
        self.refresh_pre_scan()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(12)

        header = QLabel(f"{APP_NAME} — Transparent Setup & Dependency Dashboard")
        header.setObjectName("PageTitle")
        root.addWidget(header)

        sub = QLabel(
            "Inspects every system requirement and bundled dependency before and during setup. "
            "Compatible components are skipped automatically; downloads use verified HTTPS."
        )
        sub.setObjectName("MutedLabel")
        sub.setWordWrap(True)
        root.addWidget(sub)

        # Dashboard status summary cards
        stats_row = QHBoxLayout()
        stats_row.setSpacing(10)
        stat_defs = [
            ("Completed", "Completed", "#10b981"),
            ("Installing", "Installing", "#38bdf8"),
            ("Pending", "Pending", "#94a3b8"),
            ("Skipped", "Skipped", "#f59e0b"),
            ("Failed", "Failed", "#ef4444"),
        ]
        for key, label_txt, color in stat_defs:
            card = QFrame()
            card.setObjectName("Card")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(12, 8, 12, 8)
            cl.setSpacing(2)
            lbl_t = QLabel(label_txt)
            lbl_t.setObjectName("MutedLabel")
            lbl_v = QLabel("0")
            lbl_v.setStyleSheet(f"font-size: 14pt; font-weight: 700; color: {color};")
            cl.addWidget(lbl_t)
            cl.addWidget(lbl_v)
            self._stat_labels[key] = lbl_v
            stats_row.addWidget(card, 1)
        root.addLayout(stats_row)

        # Total progress bar
        prog_row = QHBoxLayout()
        self.overall_progress = QProgressBar()
        self.overall_progress.setRange(0, 100)
        self.overall_progress.setValue(0)
        self.overall_progress.setFormat("Total Progress: %p%")
        prog_row.addWidget(self.overall_progress, 1)
        root.addLayout(prog_row)

        self.current_status_label = QLabel("Pre-scan complete. Ready to verify and configure dependencies.")
        root.addWidget(self.current_status_label)

        # Component / step table with real inline progress bars
        self.table = QTableWidget(len(BOOTSTRAP_STEPS), 7)
        self.table.setHorizontalHeaderLabels(
            ["#", "Status", "Installation Step", "Component", "Version", "Size", "Progress"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(6, 130)

        for row, (num, title, comp) in enumerate(BOOTSTRAP_STEPS):
            self.table.setItem(row, 0, QTableWidgetItem(str(num)))
            self.table.setItem(row, 1, QTableWidgetItem("[Pending]"))
            self.table.setItem(row, 2, QTableWidgetItem(title))
            self.table.setItem(row, 3, QTableWidgetItem(comp))
            self.table.setItem(row, 4, QTableWidgetItem("-"))
            self.table.setItem(row, 5, QTableWidgetItem("-"))
            pbar = QProgressBar()
            pbar.setRange(0, 100)
            pbar.setValue(0)
            pbar.setFixedHeight(16)
            self._row_progress_bars.append(pbar)
            self.table.setCellWidget(row, 6, pbar)
        root.addWidget(self.table, 3)

        # Error banner with copy action
        self.error_box = QFrame()
        self.error_box.setObjectName("BannerWarning")
        self.error_box.setVisible(False)
        err_layout = QHBoxLayout(self.error_box)
        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        btn_copy_err = QPushButton("Copy Error")
        btn_copy_err.clicked.connect(self._copy_error)
        err_layout.addWidget(self.error_label, 1)
        err_layout.addWidget(btn_copy_err)
        root.addWidget(self.error_box)

        # Optional component opt-in + expandable console controls
        opt_row = QHBoxLayout()
        opt_checks = QVBoxLayout()
        self.chk_optional_adb = QCheckBox(
            "Install optional Android Platform-Tools (ADB) over HTTPS if missing (~7 MB)"
        )
        self.chk_optional_adb.setChecked(True)
        self.chk_optional_vcam = QCheckBox(
            "Install optional signed OBS Virtual Camera (official OBS Studio, ~185 MB) if missing"
        )
        self.chk_optional_vcam.setChecked(False)
        opt_checks.addWidget(self.chk_optional_adb)
        opt_checks.addWidget(self.chk_optional_vcam)
        self.btn_toggle_console = QPushButton("Hide Installation Console")
        self.btn_toggle_console.setCheckable(True)
        self.btn_toggle_console.setChecked(True)
        self.btn_toggle_console.clicked.connect(self._toggle_console)
        opt_row.addLayout(opt_checks, 1)
        opt_row.addWidget(self.btn_toggle_console)
        root.addLayout(opt_row)

        self.console_frame = QFrame()
        self.console_frame.setObjectName("Card")
        cf_layout = QVBoxLayout(self.console_frame)
        cf_layout.setContentsMargins(10, 8, 10, 8)
        console_lbl = QLabel("Installation Console (Live Logs)")
        console_lbl.setObjectName("SectionTitle")
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(130)
        cf_layout.addWidget(console_lbl)
        cf_layout.addWidget(self.log_view)
        root.addWidget(self.console_frame, 1)

        # Action bar
        btn_row = QHBoxLayout()
        self.btn_start = QPushButton("Start Installation / Verify")
        self.btn_start.setObjectName("PrimaryButton")
        self.btn_start.clicked.connect(self.start_installation)

        self.btn_cancel_opt = QPushButton("Cancel Optional")
        self.btn_cancel_opt.setEnabled(False)
        self.btn_cancel_opt.clicked.connect(self._cancel_optional)

        self.btn_retry = QPushButton("Retry Failed")
        self.btn_retry.setVisible(False)
        self.btn_retry.clicked.connect(self.start_installation)

        self.btn_repair = QPushButton("Repair / Re-scan")
        self.btn_repair.clicked.connect(self._repair_rescan)

        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.reject)

        self.btn_launch = QPushButton("Continue to ABID KYC STUDIO")
        self.btn_launch.setObjectName("SuccessButton")
        self.btn_launch.setEnabled(False)
        self.btn_launch.clicked.connect(self.accept)

        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_cancel_opt)
        btn_row.addWidget(self.btn_retry)
        btn_row.addWidget(self.btn_repair)
        btn_row.addStretch()
        btn_row.addWidget(self.btn_close)
        btn_row.addWidget(self.btn_launch)
        root.addLayout(btn_row)

    def refresh_pre_scan(self) -> None:
        """Inspect all components before installation starts and display them."""
        plan = self.installer.pre_scan_plan()
        self._step_states.clear()
        for state in plan:
            self._apply_step_to_row(state)
        self._update_dashboard_counters()
        self.overall_progress.setValue(0)
        self.current_status_label.setText("Pre-scan complete. Click 'Start Installation / Verify' to proceed.")

    def _toggle_console(self, checked: bool) -> None:
        self.console_frame.setVisible(checked)
        self.btn_toggle_console.setText("Hide Installation Console" if checked else "Show Installation Console")

    def _copy_error(self) -> None:
        if self._last_error_text:
            QApplication.clipboard().setText(self._last_error_text)

    def _on_log_line(self, category: str, message: str) -> None:
        if category in {"installation", "dependency"}:
            self.log_view.appendPlainText(message)

    def _repair_rescan(self) -> None:
        if self._worker and self._worker.isRunning():
            return
        self.refresh_pre_scan()
        self.start_installation()

    def _cancel_optional(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.cancel_optional()
            self.btn_cancel_opt.setEnabled(False)
            self.current_status_label.setText("Cancelling optional component download...")

    def start_installation(self) -> None:
        if self._worker and self._worker.isRunning():
            return
        self.error_box.setVisible(False)
        self._last_error_text = ""
        self.btn_retry.setVisible(False)
        self.btn_launch.setEnabled(False)
        self.btn_start.setEnabled(False)
        self.btn_repair.setEnabled(False)
        self.chk_optional_adb.setEnabled(False)
        self.chk_optional_vcam.setEnabled(False)
        self.btn_cancel_opt.setEnabled(True)
        self.overall_progress.setValue(0)
        self.refresh_pre_scan()

        self._worker = _BootstrapWorker(
            self.installer,
            allow_pip=True,
            include_optional_adb=self.chk_optional_adb.isChecked(),
            include_optional_vcam=self.chk_optional_vcam.isChecked(),
        )
        self._worker.step_updated.connect(self._on_step_updated)
        self._worker.adb_confirm_requested.connect(self._on_adb_confirm)
        self._worker.vc_confirm_requested.connect(self._on_vc_confirm)
        self._worker.vcam_confirm_requested.connect(self._on_vcam_confirm)
        self._worker.finished_signal.connect(self._on_finished)
        self._worker.start()

    def _on_vcam_confirm(self, version: str, size_label: str) -> None:
        reply = QMessageBox.question(
            self,
            "Optional Virtual Camera Confirmation",
            f"OBS Virtual Camera (via official signed OBS Studio {version}) was not detected.\n\n"
            f"Download Size: {size_label}\n"
            "Signature: Microsoft Authenticode verified before running.\n\n"
            "Install official OBS Virtual Camera now?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if self._worker:
            self._worker.set_vcam_confirmation(reply == QMessageBox.StandardButton.Yes)

    def _on_adb_confirm(self) -> None:
        reply = QMessageBox.question(
            self,
            "Optional Component Confirmation",
            "ADB (Android Platform-Tools) was not detected on this system.\n\n"
            "Download official Google Android Platform-Tools over HTTPS (~6–10 MB) "
            "for LDPlayer diagnostics?\n\n"
            "(Choose No to skip safely without affecting core features.)",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if self._worker:
            self._worker.set_adb_confirmation(reply == QMessageBox.StandardButton.Yes)

    def _on_vc_confirm(self) -> None:
        reply = QMessageBox.question(
            self,
            "Windows Runtime Component Required",
            "Microsoft Visual C++ 2015-2022 x64 Runtime DLLs were not detected on this Windows PC.\n\n"
            "Download and install the official Microsoft VC++ x64 Redistributable "
            "(verified via HTTPS and Authenticode signature)?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if self._worker:
            self._worker.set_vc_confirmation(reply == QMessageBox.StandardButton.Yes)

    def _apply_step_to_row(self, state: BootstrapStepState) -> None:
        self._step_states[state.step_number] = state
        row = state.step_number - 1
        badge_map = {
            "Pending": "[Pending]",
            "Installing": "[Installing]",
            "Completed": "[✓]",
            "Skipped": "[Skipped]",
            "Failed": "[✗ Failed]",
        }
        status_item = self.table.item(row, 1)
        status_item.setText(badge_map.get(state.status, state.status))
        if state.status == "Completed":
            status_item.setForeground(QColor("#10b981"))
        elif state.status == "Installing":
            status_item.setForeground(QColor("#38bdf8"))
        elif state.status == "Failed":
            status_item.setForeground(QColor("#ef4444"))
        elif state.status == "Skipped":
            status_item.setForeground(QColor("#f59e0b"))
        else:
            status_item.setForeground(QColor("#94a3b8"))

        self.table.item(row, 2).setText(f"{state.title} — {state.detail}")
        self.table.item(row, 4).setText(state.version)
        self.table.item(row, 5).setText(state.download_size_text)
        self._row_progress_bars[row].setValue(max(0, min(100, state.progress_percent)))

    def _update_dashboard_counters(self) -> None:
        counts = {"Completed": 0, "Installing": 0, "Pending": 0, "Skipped": 0, "Failed": 0}
        for s in self._step_states.values():
            if s.status in counts:
                counts[s.status] += 1
        for k, lbl in self._stat_labels.items():
            lbl.setText(str(counts[k]))

    def _on_step_updated(self, state: BootstrapStepState) -> None:
        self._apply_step_to_row(state)
        self._update_dashboard_counters()

        self.current_status_label.setText(f"Step {state.step_number}/10: {state.detail}")
        total_pct = sum(s.progress_percent for s in self._step_states.values()) // len(BOOTSTRAP_STEPS)
        self.overall_progress.setValue(max(0, min(100, total_pct)))

        if state.status == "Failed" and state.error_detail:
            self._last_error_text = f"Step {state.step_number} ({state.title}): {state.error_detail}"
            self.error_box.setVisible(True)
            self.error_label.setText(self._last_error_text)

    def _on_finished(self, ok: bool) -> None:
        self.setup_succeeded = ok
        self.btn_cancel_opt.setEnabled(False)
        self.btn_repair.setEnabled(True)
        self.chk_optional_adb.setEnabled(True)
        self.chk_optional_vcam.setEnabled(True)
        self.btn_start.setEnabled(True)
        if ok:
            self.overall_progress.setValue(100)
            self.current_status_label.setText("All verification and setup steps completed successfully.")
            self.btn_launch.setEnabled(True)
            self.btn_retry.setVisible(False)
        else:
            self.btn_retry.setVisible(True)
            self.btn_launch.setEnabled(False)

    def closeEvent(self, event) -> None:
        self.log_mgr.unsubscribe(self._on_log_line)
        if self._worker and self._worker.isRunning():
            self._worker.cancel_optional()
            self._worker.set_adb_confirmation(False)
            self._worker.set_vc_confirmation(False)
            self._worker.set_vcam_confirmation(False)
            self._worker.wait(5000)
        super().closeEvent(event)
