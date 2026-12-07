"""In-app Installation Manager and Local AI Model Manager."""
from __future__ import annotations

import os
import threading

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
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from abid_kyc_studio.core.config import ConfigManager
from abid_kyc_studio.core.logger import get_log_manager
from abid_kyc_studio.core.network import check_connectivity
from abid_kyc_studio.diagnostics.virtual_camera import VirtualCameraManager
from abid_kyc_studio.imaging.model_manager import LocalModelInfo, LocalModelManager
from abid_kyc_studio.imaging.quality_ai import get_loaded_model_count, unload_cached_models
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
        elif self.component_key == "virtual_camera":
            mgr = VirtualCameraManager()
            rel = mgr.fetch_latest_obs_release()
            ok, msg = mgr.install_obs_virtual_camera(
                release=rel,
                progress_cb=lambda pct, _sz, txt: self.progress.emit(pct, txt),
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


class _ModelDownloadWorker(QThread):
    progress = Signal(int, str)
    finished_download = Signal(bool, str)

    def __init__(self, model_mgr: LocalModelManager, model_key: str) -> None:
        super().__init__()
        self.model_mgr = model_mgr
        self.model_key = model_key
        self.cancel_event = threading.Event()

    def run(self) -> None:
        ok, msg = self.model_mgr.download_model(
            self.model_key,
            progress_cb=lambda pct, txt: self.progress.emit(pct, txt),
            cancel_event=self.cancel_event,
        )
        self.finished_download.emit(ok, msg)


class InstallationManagerPage(QWidget):
    """Manage runtime dependencies and local offline AI models."""

    def __init__(self, config_mgr: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.config_mgr = config_mgr
        self.installer = DependencyInstaller(config_mgr)
        self.model_mgr = LocalModelManager()
        self.log_mgr = get_log_manager()
        self._statuses: list[ComponentStatus] = []
        self._models: list[LocalModelInfo] = []
        self._repair_worker: _RepairWorker | None = None
        self._model_worker: _ModelDownloadWorker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(12)

        title = QLabel("Installation & Local Model Manager")
        title.setObjectName("PageTitle")
        root.addWidget(title)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_components_tab(), "Runtime & Dependencies")
        self.tabs.addTab(self._build_models_tab(), "Local AI Models (Offline Cache)")
        root.addWidget(self.tabs, 1)

    def _build_components_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        top = QHBoxLayout()
        self.btn_recheck = QPushButton("Recheck Dependencies")
        self.btn_recheck.clicked.connect(self.refresh_components)

        self.btn_repair = QPushButton("Install / Repair Selected")
        self.btn_repair.setObjectName("PrimaryButton")
        self.btn_repair.clicked.connect(self._repair_selected)

        self.btn_wizard = QPushButton("Open Setup Dashboard")
        self.btn_wizard.clicked.connect(self._open_bootstrap)

        top.addStretch()
        top.addWidget(self.btn_recheck)
        top.addWidget(self.btn_repair)
        top.addWidget(self.btn_wizard)
        layout.addLayout(top)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Component", "Category", "Required", "Version", "Status", "Location"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, 2)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.lbl_progress = QLabel("Idle")
        self.lbl_progress.setObjectName("MutedLabel")
        layout.addWidget(self.progress)
        layout.addWidget(self.lbl_progress)

        log_lbl = QLabel("Installation & Dependency Logs")
        log_lbl.setObjectName("SectionTitle")
        layout.addWidget(log_lbl)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        layout.addWidget(self.log_box, 1)
        return tab

    def _build_models_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        top = QHBoxLayout()
        self.lbl_model_summary = QLabel("Inspecting local AI models...")
        self.lbl_model_summary.setObjectName("MutedLabel")

        self.btn_model_refresh = QPushButton("Refresh Models")
        self.btn_model_refresh.clicked.connect(self.refresh_models)

        self.btn_model_download = QPushButton("Download / Update Selected")
        self.btn_model_download.setObjectName("PrimaryButton")
        self.btn_model_download.clicked.connect(self._download_selected_model)

        self.btn_model_cancel = QPushButton("Cancel Download")
        self.btn_model_cancel.setEnabled(False)
        self.btn_model_cancel.clicked.connect(self._cancel_model_download)

        self.btn_model_remove = QPushButton("Remove Cached")
        self.btn_model_remove.clicked.connect(self._remove_selected_model)

        btn_unload = QPushButton("Unload from RAM")
        btn_unload.clicked.connect(self._unload_models_ram)

        btn_open_cache = QPushButton("Open Cache Folder")
        btn_open_cache.clicked.connect(self._open_models_folder)

        top.addWidget(self.lbl_model_summary, 1)
        top.addWidget(self.btn_model_refresh)
        top.addWidget(self.btn_model_download)
        top.addWidget(self.btn_model_cancel)
        top.addWidget(self.btn_model_remove)
        top.addWidget(btn_unload)
        top.addWidget(btn_open_cache)
        layout.addLayout(top)

        self.model_table = QTableWidget(0, 7)
        self.model_table.setHorizontalHeaderLabels(
            ["Model Name", "Version", "Engine", "Size", "Status", "License", "Local Path"]
        )
        self.model_table.verticalHeader().setVisible(False)
        self.model_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.model_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.model_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.model_table, 1)

        self.model_progress = QProgressBar()
        self.model_progress.setValue(0)
        self.lbl_model_status = QLabel("Models are never downloaded automatically during image processing.")
        self.lbl_model_status.setObjectName("MutedLabel")
        layout.addWidget(self.model_progress)
        layout.addWidget(self.lbl_model_status)
        return tab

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
        self.refresh_models()

    def refresh_models(self) -> None:
        self._models = self.model_mgr.list_models()
        self.model_table.setRowCount(len(self._models))
        for row, m in enumerate(self._models):
            self.model_table.setItem(row, 0, QTableWidgetItem(m.spec.name))
            self.model_table.setItem(row, 1, QTableWidgetItem(m.spec.version))
            self.model_table.setItem(row, 2, QTableWidgetItem(m.spec.engine))
            self.model_table.setItem(row, 3, QTableWidgetItem(m.size_label))
            st_item = QTableWidgetItem(m.source if m.installed else "Not Downloaded (Optional)")
            st_item.setForeground(QColor("#10b981") if m.installed else QColor("#94a3b8"))
            self.model_table.setItem(row, 4, st_item)
            self.model_table.setItem(row, 5, QTableWidgetItem(m.spec.license_name))
            self.model_table.setItem(row, 6, QTableWidgetItem(m.local_path or "-"))

        total_mb = self.model_mgr.get_total_cached_size_mb()
        self.lbl_model_summary.setText(
            f"Total Local Model Size: {total_mb:.2f} MB  |  "
            f"Lazily Loaded in RAM: {get_loaded_model_count()}  |  Cache: {self.model_mgr.models_dir}"
        )

    def _download_selected_model(self) -> None:
        if self._model_worker and self._model_worker.isRunning():
            return
        row = self.model_table.currentRow()
        if row < 0 or row >= len(self._models):
            QMessageBox.information(self, "Select Model", "Select an optional model row first.")
            return
        m = self._models[row]
        if m.spec.bundled or not m.spec.download_url:
            QMessageBox.information(self, "Bundled Model", f"'{m.spec.name}' is bundled locally and requires no download.")
            return

        conn = check_connectivity(force_offline=self.config_mgr.config.force_offline_mode)
        if not conn.online:
            QMessageBox.warning(
                self,
                "Offline Mode Active",
                f"Cannot download optional model while offline ({conn.status_label}).\n{conn.detail}",
            )
            return

        confirm = QMessageBox.question(
            self,
            "Confirm Manual Model Download",
            f"Download '{m.spec.name}' (v{m.spec.version}, {m.spec.license_name})?\n\n"
            f"Estimated download size: {m.size_label}\n"
            f"Destination: {self.model_mgr.models_dir}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return

        self.btn_model_download.setEnabled(False)
        self.btn_model_cancel.setEnabled(True)
        self.model_progress.setValue(0)
        self._model_worker = _ModelDownloadWorker(self.model_mgr, m.spec.key)
        self._model_worker.progress.connect(self._on_model_progress)
        self._model_worker.finished_download.connect(self._on_model_done)
        self._model_worker.start()

    def _cancel_model_download(self) -> None:
        if self._model_worker and self._model_worker.isRunning():
            self._model_worker.cancel_event.set()
            self.btn_model_cancel.setEnabled(False)

    def _on_model_progress(self, pct: int, msg: str) -> None:
        self.model_progress.setValue(pct)
        self.lbl_model_status.setText(msg)

    def _on_model_done(self, ok: bool, msg: str) -> None:
        self.btn_model_download.setEnabled(True)
        self.btn_model_cancel.setEnabled(False)
        self.model_progress.setValue(100 if ok else 0)
        self.lbl_model_status.setText(msg)
        self.refresh_models()
        if ok:
            QMessageBox.information(self, "Model Ready", msg)
        else:
            QMessageBox.warning(self, "Model Download", msg)

    def _remove_selected_model(self) -> None:
        row = self.model_table.currentRow()
        if row < 0 or row >= len(self._models):
            return
        m = self._models[row]
        ok, msg = self.model_mgr.remove_cached_model(m.spec.key)
        self.refresh_models()
        if ok:
            QMessageBox.information(self, "Removed", msg)
        else:
            QMessageBox.warning(self, "Cannot Remove", msg)

    def _unload_models_ram(self) -> None:
        freed = unload_cached_models()
        self.refresh_models()
        QMessageBox.information(self, "RAM Freed", f"Unloaded {freed} cached AI model(s) from memory.")

    def _open_models_folder(self) -> None:
        try:
            os.startfile(str(self.model_mgr.models_dir))  # type: ignore[attr-defined]
        except Exception as exc:
            QMessageBox.information(self, "Models Folder", f"{self.model_mgr.models_dir}\n({exc})")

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
        elif st.spec.key == "virtual_camera":
            if st.installed:
                QMessageBox.information(
                    self,
                    "Already Installed",
                    f"OBS Virtual Camera ({st.version}) is already installed and registered.",
                )
                return
            mgr = VirtualCameraManager()
            rel = mgr.fetch_latest_obs_release()
            confirm = QMessageBox.question(
                self,
                "Confirm Signed OBS Virtual Camera Install",
                f"Download and install official signed OBS Studio {rel.version} ({rel.size_mb_label})?\n"
                "Authenticode digital signature will be verified before installation.",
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
        if self._model_worker and self._model_worker.isRunning():
            self._model_worker.cancel_event.set()
            self._model_worker.wait(5000)
