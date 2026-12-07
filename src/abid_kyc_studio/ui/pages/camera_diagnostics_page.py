"""Physical Camera Diagnostics page."""
from __future__ import annotations

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from abid_kyc_studio.diagnostics.camera import CameraDiagnosticsReport, run_camera_diagnostics


class _CameraDiagWorker(QThread):
    completed = Signal(object)

    def run(self) -> None:
        self.completed.emit(run_camera_diagnostics(probe_hardware=True))


class CameraDiagnosticsPage(QWidget):
    """Honest physical webcam detection, permissions, resolution, FPS, and troubleshooting."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._worker: _CameraDiagWorker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(14)

        top = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Camera Diagnostics")
        title.setObjectName("PageTitle")
        sub = QLabel("Checks USB & built-in webcams, Windows privacy permissions, supported resolution, and FPS")
        sub.setObjectName("MutedLabel")
        title_box.addWidget(title)
        title_box.addWidget(sub)

        self.btn_probe = QPushButton("Run Camera Check")
        self.btn_probe.setObjectName("PrimaryButton")
        self.btn_probe.clicked.connect(self.run_check)

        top.addLayout(title_box)
        top.addStretch()
        top.addWidget(self.btn_probe)
        root.addLayout(top)

        self.banner_frame = QFrame()
        self.banner_frame.setObjectName("BannerWarning")
        bl = QVBoxLayout(self.banner_frame)
        bl.setContentsMargins(16, 14, 16, 14)
        self.lbl_banner = QLabel("Click 'Run Camera Check' to inspect physical camera hardware.")
        self.lbl_banner.setStyleSheet("font-size: 13pt; font-weight: 700;")
        self.lbl_perm = QLabel("Windows Camera Permission: Pending check")
        bl.addWidget(self.lbl_banner)
        bl.addWidget(self.lbl_perm)
        root.addWidget(self.banner_frame)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Device Name", "Type", "Status", "Resolution", "FPS", "Accessible"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self.table, 2)

        tips_lbl = QLabel("Troubleshooting & Error Diagnostics")
        tips_lbl.setObjectName("SectionTitle")
        root.addWidget(tips_lbl)

        self.tips_list = QListWidget()
        root.addWidget(self.tips_list, 1)

    def run_check(self) -> None:
        if self._worker and self._worker.isRunning():
            return
        self.btn_probe.setEnabled(False)
        self.lbl_banner.setText("Checking physical camera devices and Windows permissions...")
        self._worker = _CameraDiagWorker()
        self._worker.completed.connect(self._on_completed)
        self._worker.start()

    def _on_completed(self, report: CameraDiagnosticsReport) -> None:
        self.btn_probe.setEnabled(True)
        self.lbl_banner.setText(report.banner_message)
        self.banner_frame.setObjectName("BannerSuccess" if report.has_physical_camera else "BannerWarning")
        self.banner_frame.style().unpolish(self.banner_frame)
        self.banner_frame.style().polish(self.banner_frame)

        cv_note = "OpenCV Active" if report.opencv_available else "OpenCV Not Installed (PnP Check Only)"
        self.lbl_perm.setText(f"Windows Camera Permission: {report.permission_status}  |  Probe Engine: {cv_note}")

        self.table.setRowCount(len(report.devices))
        for row, dev in enumerate(report.devices):
            self.table.setItem(row, 0, QTableWidgetItem(dev.name))
            self.table.setItem(row, 1, QTableWidgetItem(dev.device_type))
            self.table.setItem(row, 2, QTableWidgetItem(dev.status))
            self.table.setItem(row, 3, QTableWidgetItem(dev.resolution))
            self.table.setItem(row, 4, QTableWidgetItem(f"{dev.fps:.1f}" if dev.fps > 0 else "-"))
            self.table.setItem(row, 5, QTableWidgetItem("Yes" if dev.accessible else "No"))

        self.tips_list.clear()
        for err in report.errors:
            self.tips_list.addItem(f"[Error] {err}")
        for tip in report.troubleshooting_steps:
            self.tips_list.addItem(f"• {tip}")

    def shutdown(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.wait(5000)
