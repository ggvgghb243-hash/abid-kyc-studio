"""ADB connected device diagnostics page."""
from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from abid_kyc_studio.core.config import ConfigManager
from abid_kyc_studio.core.constants import get_documents_dir
from abid_kyc_studio.diagnostics.adb_manager import AdbDeviceInfo, AdbManager, discover_adb
from abid_kyc_studio.diagnostics.ldplayer import find_ldplayer_install_dirs


class _DeviceQueryWorker(QThread):
    loaded = Signal(object, str)

    def __init__(self, custom_adb: str, custom_ld: str) -> None:
        super().__init__()
        self.custom_adb = custom_adb
        self.custom_ld = custom_ld

    def run(self) -> None:
        ld_dirs = find_ldplayer_install_dirs(self.custom_ld or None)
        adb_res = discover_adb(self.custom_adb or None, ld_dirs)
        if not adb_res.found or not adb_res.adb_path:
            self.loaded.emit([], "ADB executable not found.")
            return
        mgr = AdbManager(adb_res.adb_path)
        devices = mgr.list_devices()
        self.loaded.emit(devices, str(adb_res.adb_path))


class DeviceDiagnosticsPage(QWidget):
    """Display connected ADB devices, Android version, resolution, and model info."""

    screenshot_captured = Signal(object)

    def __init__(self, config_mgr: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.config_mgr = config_mgr
        self._worker: _DeviceQueryWorker | None = None
        self._adb_path_str: str = ""
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(14)

        top = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Device Diagnostics (ADB)")
        title.setObjectName("PageTitle")
        self.lbl_adb = QLabel("Inspects connected Android emulators and devices via ADB")
        self.lbl_adb.setObjectName("MutedLabel")
        title_box.addWidget(title)
        title_box.addWidget(self.lbl_adb)

        self.btn_refresh = QPushButton("Refresh Devices")
        self.btn_refresh.setObjectName("PrimaryButton")
        self.btn_refresh.clicked.connect(self.refresh_devices)

        self.btn_capture = QPushButton("Capture Selected Screenshot")
        self.btn_capture.clicked.connect(self._capture_selected)

        top.addLayout(title_box)
        top.addStretch()
        top.addWidget(self.btn_capture)
        top.addWidget(self.btn_refresh)
        root.addLayout(top)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Serial", "State", "Model", "Manufacturer", "Android Version", "Resolution", "Transport"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self.table, 1)

    def refresh_devices(self) -> None:
        if self._worker and self._worker.isRunning():
            return
        self.btn_refresh.setEnabled(False)
        self._worker = _DeviceQueryWorker(
            self.config_mgr.config.custom_adb_path,
            self.config_mgr.config.custom_ldplayer_path,
        )
        self._worker.loaded.connect(self._on_loaded)
        self._worker.start()

    def _on_loaded(self, devices: list[AdbDeviceInfo], adb_status: str) -> None:
        self.btn_refresh.setEnabled(True)
        self._adb_path_str = adb_status if adb_status.lower().endswith("adb.exe") else ""
        self.lbl_adb.setText(f"ADB Binary: {adb_status}  |  Devices Listed: {len(devices)}")
        self.table.setRowCount(len(devices))
        for row, dev in enumerate(devices):
            self.table.setItem(row, 0, QTableWidgetItem(dev.serial))
            self.table.setItem(row, 1, QTableWidgetItem(dev.state))
            self.table.setItem(row, 2, QTableWidgetItem(dev.model))
            self.table.setItem(row, 3, QTableWidgetItem(dev.manufacturer))
            self.table.setItem(row, 4, QTableWidgetItem(dev.android_version))
            self.table.setItem(row, 5, QTableWidgetItem(dev.screen_resolution))
            self.table.setItem(row, 6, QTableWidgetItem(dev.transport_info))

    def _capture_selected(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            QMessageBox.information(self, "Select Device", "Select an online device row first.")
            return
        serial = self.table.item(row, 0).text()
        state = self.table.item(row, 1).text()
        if state != "device":
            QMessageBox.warning(self, "Device Offline", f"Device {serial} is in state '{state}'.")
            return
        if not self._adb_path_str:
            QMessageBox.warning(self, "ADB Missing", "ADB binary is not configured.")
            return
        try:
            from pathlib import Path
            mgr = AdbManager(Path(self._adb_path_str))
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            dest = get_documents_dir() / "Screenshots" / f"device_{ts}.png"
            out = mgr.capture_screenshot(serial, dest)
            self.screenshot_captured.emit(out)
            QMessageBox.information(self, "Screenshot Saved", f"Saved to:\n{out}")
        except Exception as exc:
            QMessageBox.critical(self, "Screenshot Failed", str(exc))

    def shutdown(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.wait(5000)
