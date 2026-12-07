"""In-app Installation Manager page for inspecting and repairing dependencies."""
from __future__ import annotations

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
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
from abid_kyc_studio.installer_mgr.manager import (
    ComponentStatus,
    DependencyInstaller,
    inspect_all_components,
)
from abid_kyc_studio.ui.bootstrap_wizard import BootstrapWizardDialog


class _RepairWorker(QThread):
    progress = Signal(int, str)
    finished_repair = Signal(bool, str)

    def __init__(self, installer: DependencyInstaller, component_key: str, pip_pkg: str | None) -> None:
        super().__init__()
        self.installer = installer
        self.component_key = component_key
        self.pip_pkg = pip_pkg

    def run(self) -> None:
        if self.component_key == "vc_redist":
            ok, msg = self.installer.install_vc_redist_x64(
                progress_cb=lambda pct, _sz, txt: self.progress.emit(pct, txt)
            )
            self.finished_repair.emit(ok, msg)
        elif self.component_key == "adb":
            ok, msg = self.installer.download_and_install_adb(
                progress_cb=lambda pct, _sz, txt: self.progress.emit(pct, txt)
            )
            self.finished_repair.emit(ok, msg)
        elif self.pip_pkg:
            ok, msg = self.installer.install_pip_package(
                self.pip_pkg,
                progress_cb=lambda pct, txt: self.progress.emit(pct, txt),
            )
            self.finished_repair.emit(ok, msg)
        else:
            self.finished_repair.emit(False, "No automated repair action available for this component.")


class InstallationManagerPage(QWidget):
    """Display component versions, update/compatibility status, repair, and installation logs."""

    def __init__(self, config_mgr: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.config_mgr = config_mgr
        self.installer = DependencyInstaller(config_mgr)
        self.log_mgr = get_log_manager()
        self._statuses: list[ComponentStatus] = []
        self._repair_worker: _RepairWorker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(12)

        top = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Installation Manager")
        title.setObjectName("PageTitle")
        sub = QLabel("Inspect installed components, repair missing modules, and review setup logs")
        sub.setObjectName("MutedLabel")
        title_box.addWidget(title)
        title_box.addWidget(sub)

        self.btn_recheck = QPushButton("Recheck Dependencies")
        self.btn_recheck.clicked.connect(self.refresh_components)

        self.btn_repair = QPushButton("Install / Repair Selected")
        self.btn_repair.setObjectName("PrimaryButton")
        self.btn_repair.clicked.connect(self._repair_selected)

        self.btn_wizard = QPushButton("Run Bootstrap Wizard")
        self.btn_wizard.clicked.connect(self._open_bootstrap)

        top.addLayout(title_box)
        top.addStretch()
        top.addWidget(self.btn_recheck)
        top.addWidget(self.btn_repair)
        top.addWidget(self.btn_wizard)
        root.addLayout(top)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Component", "Category", "Required", "Version", "Status", "Location"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self.table, 2)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.lbl_progress = QLabel("Idle")
        self.lbl_progress.setObjectName("MutedLabel")
        root.addWidget(self.progress)
        root.addWidget(self.lbl_progress)

        log_lbl = QLabel("Installation & Dependency Logs")
        log_lbl.setObjectName("SectionTitle")
        root.addWidget(log_lbl)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        root.addWidget(self.log_box, 1)

    def refresh_components(self) -> None:
        self._statuses = inspect_all_components(
            self.config_mgr.config.custom_adb_path,
            self.config_mgr.config.custom_ldplayer_path,
        )
        self.table.setRowCount(len(self._statuses))
        for row, st in enumerate(self._statuses):
            self.table.setItem(row, 0, QTableWidgetItem(st.spec.display_name))
            self.table.setItem(row, 1, QTableWidgetItem(st.spec.category))
            self.table.setItem(row, 2, QTableWidgetItem("Required" if st.spec.required else "Optional"))
            self.table.setItem(row, 3, QTableWidgetItem(st.version))
            status_item = QTableWidgetItem(st.status_label)
            status_item.setForeground(QColor("#10b981") if st.installed else QColor("#f59e0b"))
            self.table.setItem(row, 4, status_item)
            self.table.setItem(row, 5, QTableWidgetItem(st.location or "-"))

        inst_txt = self.log_mgr.read_log("installation", max_lines=100)
        dep_txt = self.log_mgr.read_log("dependency", max_lines=100)
        combined = "\n".join(filter(None, [inst_txt, dep_txt]))
        self.log_box.setPlainText(combined or "No installation logs recorded yet.")

    def _repair_selected(self) -> None:
        if self._repair_worker and self._repair_worker.isRunning():
            return
        row = self.table.currentRow()
        if row < 0 or row >= len(self._statuses):
            QMessageBox.information(self, "Select Component", "Select a component row first.")
            return
        st = self._statuses[row]
        if st.spec.key == "vc_redist":
            if st.installed:
                QMessageBox.information(
                    self,
                    "Already Installed",
                    f"Microsoft Visual C++ x64 Runtime ({st.version}) is already installed.",
                )
                return
            confirm = QMessageBox.question(
                self,
                "Confirm Microsoft VC++ Runtime Install",
                "Download and install official Microsoft Visual C++ 2015-2022 x64 Redistributable over HTTPS?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if confirm != QMessageBox.StandardButton.Yes:
                return
        elif st.spec.key == "adb":
            confirm = QMessageBox.question(
                self,
                "Confirm ADB Download",
                "Download and install official Google Android Platform-Tools (ADB) over HTTPS?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if confirm != QMessageBox.StandardButton.Yes:
                return
        elif not st.can_repair:
            QMessageBox.information(
                self,
                "Bundled Component",
                f"'{st.spec.display_name}' is bundled in the frozen package. Re-run ABID-KYC-STUDIO-Setup.exe to repair bundled files.",
            )
            return

        self.btn_repair.setEnabled(False)
        self.progress.setValue(5)
        self.lbl_progress.setText(f"Processing {st.spec.display_name}...")
        self._repair_worker = _RepairWorker(self.installer, st.spec.key, st.spec.pip_package)
        self._repair_worker.progress.connect(self._on_repair_progress)
        self._repair_worker.finished_repair.connect(self._on_repair_done)
        self._repair_worker.start()

    def _on_repair_progress(self, pct: int, msg: str) -> None:
        self.progress.setValue(pct)
        self.lbl_progress.setText(msg)

    def _on_repair_done(self, ok: bool, msg: str) -> None:
        self.btn_repair.setEnabled(True)
        self.progress.setValue(100 if ok else 0)
        self.lbl_progress.setText("Completed" if ok else "Failed")
        self.refresh_components()
        if ok:
            QMessageBox.information(self, "Repair Completed", msg)
        else:
            QMessageBox.warning(self, "Repair Failed", msg)

    def _open_bootstrap(self) -> None:
        dlg = BootstrapWizardDialog(self.config_mgr, parent=self)
        dlg.exec()
        self.refresh_components()

    def shutdown(self) -> None:
        if self._repair_worker and self._repair_worker.isRunning():
            self._repair_worker.wait(5000)
