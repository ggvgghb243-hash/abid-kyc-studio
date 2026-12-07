"""LDPlayer detection, instance inspection, ADB connection, and screenshot capture page."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from abid_kyc_studio.core.config import ConfigManager
from abid_kyc_studio.core.constants import get_documents_dir
from abid_kyc_studio.core.logger import get_log_manager
from abid_kyc_studio.diagnostics.adb_manager import AdbDiscoveryResult, AdbManager, discover_adb
from abid_kyc_studio.diagnostics.ldplayer import LDPlayerDiscoveryResult, detect_ldplayer


class _EmulatorScanWorker(QThread):
    scanned = Signal(object, object)

    def __init__(self, custom_adb: str, custom_ld: str) -> None:
        super().__init__()
        self.custom_adb = custom_adb
        self.custom_ld = custom_ld

    def run(self) -> None:
        ld_res = detect_ldplayer(self.custom_ld or None)
        ld_dirs = [ld_res.install_dir] if ld_res.install_dir else None
        adb_res = discover_adb(self.custom_adb or None, ld_dirs)
        self.scanned.emit(ld_res, adb_res)


class EmulatorManagerPage(QWidget):
    """Dedicated LDPlayer & ADB integration diagnostic page."""

    screenshot_captured = Signal(object)

    def __init__(self, config_mgr: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.config_mgr = config_mgr
        self.log = get_log_manager().get_logger("emulator")
        self._adb_mgr = AdbManager()
        self._worker: _EmulatorScanWorker | None = None
        self._last_ld: LDPlayerDiscoveryResult | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(14)

        top = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Emulator Manager — LDPlayer & ADB")
        title.setObjectName("PageTitle")
        sub = QLabel("Detects LDPlayer installations, dynamic VM ADB endpoints, and captures screenshots safely")
        sub.setObjectName("MutedLabel")
        title_box.addWidget(title)
        title_box.addWidget(sub)

        self.btn_scan = QPushButton("Scan LDPlayer & ADB")
        self.btn_scan.setObjectName("PrimaryButton")
        self.btn_scan.clicked.connect(self.refresh_discovery)

        top.addLayout(title_box)
        top.addStretch()
        top.addWidget(self.btn_scan)
        root.addLayout(top)

        # Paths configuration card
        path_card = QFrame()
        path_card.setObjectName("Card")
        pl = QVBoxLayout(path_card)
        pl.setContentsMargins(14, 12, 14, 12)
        pl.setSpacing(8)

        self.lbl_ld_status = QLabel("LDPlayer Status: Not scanned yet")
        self.lbl_adb_status = QLabel("ADB Status: Not scanned yet")
        pl.addWidget(self.lbl_ld_status)
        pl.addWidget(self.lbl_adb_status)

        adb_row = QHBoxLayout()
        self.txt_adb_path = QLineEdit(self.config_mgr.config.custom_adb_path)
        self.txt_adb_path.setPlaceholderText("Optional: Select adb.exe manually...")
        btn_browse_adb = QPushButton("Select adb.exe")
        btn_browse_adb.clicked.connect(self._browse_adb)
        adb_row.addWidget(QLabel("ADB Path:"))
        adb_row.addWidget(self.txt_adb_path, 1)
        adb_row.addWidget(btn_browse_adb)
        pl.addLayout(adb_row)

        conn_row = QHBoxLayout()
        self.txt_endpoint = QLineEdit(self.config_mgr.config.last_adb_endpoint)
        self.txt_endpoint.setPlaceholderText("Discovered endpoint (e.g. 127.0.0.1:<port>) — click row or enter host:port")
        self.btn_connect = QPushButton("Confirm & Connect ADB")
        self.btn_connect.setObjectName("SuccessButton")
        self.btn_connect.clicked.connect(self._connect_endpoint)

        self.btn_screenshot = QPushButton("Capture Screenshot")
        self.btn_screenshot.clicked.connect(self._capture_first_device_screenshot)

        conn_row.addWidget(QLabel("Endpoint:"))
        conn_row.addWidget(self.txt_endpoint, 1)
        conn_row.addWidget(self.btn_connect)
        conn_row.addWidget(self.btn_screenshot)
        pl.addLayout(conn_row)

        root.addWidget(path_card)

        # Instances table
        inst_lbl = QLabel("Discovered LDPlayer Instances")
        inst_lbl.setObjectName("SectionTitle")
        root.addWidget(inst_lbl)

        self.instance_table = QTableWidget(0, 6)
        self.instance_table.setHorizontalHeaderLabels(
            ["Index", "Instance Name", "Status", "Resolution / DPI", "ADB Debug Setting", "Discovered Endpoint"]
        )
        self.instance_table.verticalHeader().setVisible(False)
        self.instance_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.instance_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.instance_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.instance_table.cellClicked.connect(self._on_instance_clicked)
        root.addWidget(self.instance_table, 2)

        tips_lbl = QLabel("Connection Troubleshooting & Notes")
        tips_lbl.setObjectName("SectionTitle")
        root.addWidget(tips_lbl)

        self.notes_list = QListWidget()
        for tip in AdbManager.troubleshooting_tips():
            self.notes_list.addItem(f"• {tip}")
        root.addWidget(self.notes_list, 1)

    def _browse_adb(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(self, "Select adb.exe", "C:/", "ADB Executable (adb.exe);;All Files (*)")
        if file_path:
            self.txt_adb_path.setText(file_path)
            self.config_mgr.config.custom_adb_path = file_path
            self.config_mgr.save()
            self.refresh_discovery()

    def refresh_discovery(self) -> None:
        if self._worker and self._worker.isRunning():
            return
        self.btn_scan.setEnabled(False)
        self.lbl_ld_status.setText("Scanning LDPlayer installation and VM configs...")
        self._worker = _EmulatorScanWorker(
            self.txt_adb_path.text().strip(),
            self.config_mgr.config.custom_ldplayer_path,
        )
        self._worker.scanned.connect(self._on_scanned)
        self._worker.start()

    def _on_scanned(self, ld_res: LDPlayerDiscoveryResult, adb_res: AdbDiscoveryResult) -> None:
        self._last_ld = ld_res
        self.btn_scan.setEnabled(True)

        if ld_res.installed and ld_res.install_dir:
            self.lbl_ld_status.setText(
                f"LDPlayer Detected: {ld_res.install_dir}  |  Instances: {len(ld_res.instances)}"
            )
        else:
            self.lbl_ld_status.setText("LDPlayer Detected: No (install directory not found)")

        if adb_res.found and adb_res.adb_path:
            self._adb_mgr.set_adb_path(adb_res.adb_path)
            self.lbl_adb_status.setText(f"ADB Ready ({adb_res.source}): {adb_res.adb_path} — {adb_res.version}")
        else:
            self._adb_mgr.set_adb_path(None)
            self.lbl_adb_status.setText("ADB Not Found — install via Installation Manager or select adb.exe manually.")

        self.instance_table.setRowCount(len(ld_res.instances))
        for row, inst in enumerate(ld_res.instances):
            self.instance_table.setItem(row, 0, QTableWidgetItem(str(inst.index)))
            self.instance_table.setItem(row, 1, QTableWidgetItem(inst.name))
            self.instance_table.setItem(row, 2, QTableWidgetItem("Running" if inst.running else "Stopped"))
            res_txt = f"{inst.width}×{inst.height} ({inst.dpi} DPI)" if inst.width else "Unknown"
            self.instance_table.setItem(row, 3, QTableWidgetItem(res_txt))
            self.instance_table.setItem(row, 4, QTableWidgetItem(inst.adb_debug_mode))
            self.instance_table.setItem(row, 5, QTableWidgetItem(inst.discovered_endpoint or "Not exposed in config"))

        self.notes_list.clear()
        for note in ld_res.notes:
            self.notes_list.addItem(f"[LDPlayer] {note}")
        for tip in AdbManager.troubleshooting_tips():
            self.notes_list.addItem(f"• {tip}")

    def _on_instance_clicked(self, row: int, _col: int) -> None:
        item = self.instance_table.item(row, 5)
        if item and ":" in item.text():
            self.txt_endpoint.setText(item.text())

    def _connect_endpoint(self) -> None:
        if not self._adb_mgr.adb_path:
            QMessageBox.warning(self, "ADB Missing", "Configure or install ADB first.")
            return
        endpoint = self.txt_endpoint.text().strip()
        if not endpoint:
            QMessageBox.information(self, "Endpoint Required", "Enter or select a discovered host:port endpoint first.")
            return

        confirm = QMessageBox.question(
            self,
            "Confirm ADB Connection",
            f"Connect ADB to endpoint '{endpoint}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return

        ok, msg = self._adb_mgr.connect_endpoint(endpoint)
        if ok:
            self.config_mgr.config.last_adb_endpoint = endpoint
            self.config_mgr.save()
            QMessageBox.information(self, "ADB Connect", msg)
        else:
            QMessageBox.warning(self, "ADB Connect Failed", msg)

    def _capture_first_device_screenshot(self) -> None:
        if not self._adb_mgr.adb_path:
            QMessageBox.warning(self, "ADB Missing", "Configure or install ADB first.")
            return
        try:
            devices = [d for d in self._adb_mgr.list_devices() if d.state == "device"]
            if not devices:
                QMessageBox.information(self, "No Online Device", "No online ADB device/emulator detected.")
                return
            serial = devices[0].serial
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            dest = get_documents_dir() / "Screenshots" / f"emulator_{ts}.png"
            out_path = self._adb_mgr.capture_screenshot(serial, dest)
            self.screenshot_captured.emit(out_path)
            QMessageBox.information(self, "Screenshot Captured", f"Saved emulator screenshot:\n{out_path}")
        except Exception as exc:
            QMessageBox.critical(self, "Screenshot Failed", str(exc))

    def shutdown(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.wait(5000)
