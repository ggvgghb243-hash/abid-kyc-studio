"""Virtual Camera Manager sidebar page."""
from __future__ import annotations

import threading

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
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
    QWidget,
)

from abid_kyc_studio.core.config import ConfigManager
from abid_kyc_studio.core.logger import get_log_manager
from abid_kyc_studio.core.network import check_connectivity
from abid_kyc_studio.diagnostics.virtual_camera import (
    AppCompatibilityItem,
    ObsReleaseInfo,
    VirtualCameraManager,
    VirtualCameraStatus,
    check_application_compatibility,
    detect_virtual_cameras,
)


class _VcamProbeWorker(QThread):
    probed = Signal(object, object)

    def __init__(self, custom_adb: str, custom_ld: str) -> None:
        super().__init__()
        self.custom_adb = custom_adb
        self.custom_ld = custom_ld

    def run(self) -> None:
        status = detect_virtual_cameras()
        compat = check_application_compatibility(status, self.custom_adb, self.custom_ld)
        self.probed.emit(status, compat)


class _VcamActionWorker(QThread):
    progress = Signal(int, str, str)
    finished_action = Signal(bool, str)

    def __init__(self, action: str, release: ObsReleaseInfo | None = None) -> None:
        super().__init__()
        self.action = action
        self.release = release
        self.mgr = VirtualCameraManager()
        self.cancel_event = threading.Event()

    def run(self) -> None:
        if self.action == "install":
            ok, msg = self.mgr.install_obs_virtual_camera(
                release=self.release,
                progress_cb=lambda pct, sz, txt: self.progress.emit(pct, sz, txt),
                cancel_event=self.cancel_event,
            )
            self.finished_action.emit(ok, msg)
        elif self.action == "repair":
            ok, msg = self.mgr.repair_registration()
            self.finished_action.emit(ok, msg)
        elif self.action == "uninstall":
            ok, msg = self.mgr.uninstall_obs_virtual_camera()
            self.finished_action.emit(ok, msg)


class VirtualCameraPage(QWidget):
    """Manage signed OBS Virtual Camera, inspect Unity Capture policy, and diagnose app compatibility."""

    def __init__(self, config_mgr: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.config_mgr = config_mgr
        self.log_mgr = get_log_manager()
        self._probe_worker: _VcamProbeWorker | None = None
        self._action_worker: _VcamActionWorker | None = None
        self._cards: dict[str, QLabel] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(12)

        top = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Virtual Camera Manager")
        title.setObjectName("PageTitle")
        sub = QLabel(
            "Manages signed DirectShow virtual cameras (OBS Virtual Camera) and checks Windows, browser, and LDPlayer compatibility"
        )
        sub.setObjectName("MutedLabel")
        title_box.addWidget(title)
        title_box.addWidget(sub)

        self.btn_refresh = QPushButton("Check Status & Compatibility")
        self.btn_refresh.setObjectName("PrimaryButton")
        self.btn_refresh.clicked.connect(self.refresh_status)

        self.btn_install = QPushButton("Install OBS Virtual Camera")
        self.btn_install.setObjectName("SuccessButton")
        self.btn_install.clicked.connect(self._install_obs)

        self.btn_repair = QPushButton("Repair Registration")
        self.btn_repair.clicked.connect(self._repair_obs)

        self.btn_uninstall = QPushButton("Uninstall")
        self.btn_uninstall.setObjectName("DangerButton")
        self.btn_uninstall.clicked.connect(self._uninstall_obs)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_action)

        top.addLayout(title_box)
        top.addStretch()
        top.addWidget(self.btn_refresh)
        top.addWidget(self.btn_install)
        top.addWidget(self.btn_repair)
        top.addWidget(self.btn_uninstall)
        top.addWidget(self.btn_cancel)
        root.addLayout(top)

        # Status summary cards
        grid = QGridLayout()
        grid.setSpacing(10)
        card_defs = [
            ("installed", "Installed Status"),
            ("version", "Driver Version"),
            ("registered", "Device Registration"),
            ("signature", "Signature Status"),
            ("availability", "Camera Availability"),
            ("unity", "Unity Capture Evaluation"),
        ]
        for idx, (key, heading) in enumerate(card_defs):
            card = QFrame()
            card.setObjectName("Card")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(12, 10, 12, 10)
            lh = QLabel(heading)
            lh.setObjectName("MutedLabel")
            lv = QLabel("Not checked")
            lv.setStyleSheet("font-size: 10.5pt; font-weight: 600;")
            lv.setWordWrap(True)
            cl.addWidget(lh)
            cl.addWidget(lv)
            self._cards[key] = lv
            grid.addWidget(card, idx // 3, idx % 3)
        root.addLayout(grid)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.lbl_progress = QLabel("Idle — uses signed official installers only; never installs unsigned drivers.")
        self.lbl_progress.setObjectName("MutedLabel")
        root.addWidget(self.progress)
        root.addWidget(self.lbl_progress)

        compat_lbl = QLabel("Application, Browser & Emulator Compatibility Matrix")
        compat_lbl.setObjectName("SectionTitle")
        root.addWidget(compat_lbl)

        self.compat_table = QTableWidget(0, 5)
        self.compat_table.setHorizontalHeaderLabels(
            ["Application", "Installed", "Compatibility", "Details", "Selection / Troubleshooting"]
        )
        self.compat_table.verticalHeader().setVisible(False)
        self.compat_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.compat_table.setWordWrap(True)
        self.compat_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self.compat_table, 2)

        log_lbl = QLabel("Virtual Camera Diagnostic Logs")
        log_lbl.setObjectName("SectionTitle")
        root.addWidget(log_lbl)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(120)
        root.addWidget(self.log_view, 1)

    def refresh_status(self) -> None:
        if self._probe_worker and self._probe_worker.isRunning():
            return
        self.btn_refresh.setEnabled(False)
        self.lbl_progress.setText("Inspecting DirectShow filters, driver signatures, browsers, and emulators...")
        self._probe_worker = _VcamProbeWorker(
            self.config_mgr.config.custom_adb_path,
            self.config_mgr.config.custom_ldplayer_path,
        )
        self._probe_worker.probed.connect(self._on_probed)
        self._probe_worker.start()

    def _on_probed(self, status: VirtualCameraStatus, compat: list[AppCompatibilityItem]) -> None:
        self.btn_refresh.setEnabled(True)
        self.lbl_progress.setText(status.summary_status)

        self._cards["installed"].setText("Installed" if status.obs_installed else "Not Installed")
        self._cards["version"].setText(status.obs_version)
        self._cards["registered"].setText(
            "Registered (DirectShow CLSID)" if status.obs_filter_registered else "Not Registered"
        )
        self._cards["signature"].setText(status.obs_signature_status)
        self._cards["availability"].setText(
            "Functioning (DirectShow Ready)" if status.obs_functioning else "Unavailable"
        )
        self._cards["unity"].setText(
            "Detected (Unsigned — Blocked from Auto-Install)"
            if status.unity_capture_detected
            else "Not Installed (Unsigned; Auto-Install Disabled)"
        )

        self.compat_table.setRowCount(len(compat))
        for row, item in enumerate(compat):
            self.compat_table.setItem(row, 0, QTableWidgetItem(item.application))
            self.compat_table.setItem(row, 1, QTableWidgetItem("Yes" if item.app_installed else "No"))
            c_item = QTableWidgetItem(item.virtual_cam_supported)
            if item.verified_on_host:
                c_item.setForeground(QColor("#10b981"))
            elif "Unsupported" in item.virtual_cam_supported or "Missing" in item.virtual_cam_supported:
                c_item.setForeground(QColor("#ef4444"))
            else:
                c_item.setForeground(QColor("#f59e0b"))
            self.compat_table.setItem(row, 2, c_item)
            self.compat_table.setItem(row, 3, QTableWidgetItem(item.details))
            self.compat_table.setItem(row, 4, QTableWidgetItem(item.instructions))
        self.compat_table.resizeRowsToContents()

        logs = self.log_mgr.read_log("installation", max_lines=60)
        self.log_view.setPlainText(logs or "No virtual camera installation logs recorded yet.")

    def _install_obs(self) -> None:
        if self._action_worker and self._action_worker.isRunning():
            return
        cur = detect_virtual_cameras()
        if cur.obs_functioning:
            QMessageBox.information(
                self,
                "Already Installed",
                f"OBS Virtual Camera ({cur.obs_version}) is already installed and registered.\n"
                "Skipping unnecessary download.",
            )
            return

        conn = check_connectivity(force_offline=self.config_mgr.config.force_offline_mode)
        if not conn.online:
            QMessageBox.warning(
                self,
                "Offline Mode Active",
                f"Cannot download OBS Studio installer while offline ({conn.status_label}).",
            )
            return

        rel = VirtualCameraManager().fetch_latest_obs_release()
        confirm = QMessageBox.question(
            self,
            "Confirm Virtual Camera Installation",
            f"Install official signed OBS Studio & Virtual Camera?\n\n"
            f"Component: {rel.asset_name}\n"
            f"Version: {rel.version}\n"
            f"Download Size: {rel.size_mb_label}\n"
            f"Source: {rel.download_url}\n\n"
            "The downloaded installer's Authenticode digital signature will be verified before execution.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return

        self._start_action("install", release=rel)

    def _repair_obs(self) -> None:
        if self._action_worker and self._action_worker.isRunning():
            return
        self._start_action("repair")

    def _uninstall_obs(self) -> None:
        if self._action_worker and self._action_worker.isRunning():
            return
        confirm = QMessageBox.question(
            self,
            "Confirm Uninstall",
            "Run OBS Studio's official uninstaller to remove OBS Virtual Camera?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if confirm == QMessageBox.StandardButton.Yes:
            self._start_action("uninstall")

    def _start_action(self, action: str, release: ObsReleaseInfo | None = None) -> None:
        self.btn_install.setEnabled(False)
        self.btn_repair.setEnabled(False)
        self.btn_uninstall.setEnabled(False)
        self.btn_cancel.setEnabled(action == "install")
        self.progress.setValue(0)
        self._action_worker = _VcamActionWorker(action, release=release)
        self._action_worker.progress.connect(self._on_action_progress)
        self._action_worker.finished_action.connect(self._on_action_done)
        self._action_worker.start()

    def _cancel_action(self) -> None:
        if self._action_worker and self._action_worker.isRunning():
            self._action_worker.cancel_event.set()
            self.btn_cancel.setEnabled(False)

    def _on_action_progress(self, pct: int, _sz: str, msg: str) -> None:
        self.progress.setValue(pct)
        self.lbl_progress.setText(msg)

    def _on_action_done(self, ok: bool, msg: str) -> None:
        self.btn_install.setEnabled(True)
        self.btn_repair.setEnabled(True)
        self.btn_uninstall.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.progress.setValue(100 if ok else 0)
        self.lbl_progress.setText(msg)
        self.refresh_status()
        if ok:
            QMessageBox.information(self, "Virtual Camera Manager", msg)
        else:
            QMessageBox.warning(self, "Virtual Camera Manager", f"{msg}\n\nYou can retry or inspect logs below.")

    def shutdown(self) -> None:
        if self._probe_worker and self._probe_worker.isRunning():
            self._probe_worker.wait(5000)
        if self._action_worker and self._action_worker.isRunning():
            self._action_worker.cancel_event.set()
            self._action_worker.wait(5000)
