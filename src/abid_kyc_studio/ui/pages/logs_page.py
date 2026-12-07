"""Logs & Diagnostic Export page."""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from abid_kyc_studio.core.config import ConfigManager
from abid_kyc_studio.core.constants import APP_VERSION, get_documents_dir
from abid_kyc_studio.core.logger import LOG_CATEGORIES, get_log_manager
from abid_kyc_studio.core.system_info import inspect_system


class LogsPage(QWidget):
    """View category logs, copy errors, open log folder, and export redacted diagnostic reports."""

    def __init__(self, config_mgr: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.config_mgr = config_mgr
        self.log_mgr = get_log_manager()
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(12)

        top = QHBoxLayout()
        title = QLabel("Logs & Error Diagnostics")
        title.setObjectName("PageTitle")

        self.cat_combo = QComboBox()
        self.cat_combo.addItems(list(LOG_CATEGORIES))
        self.cat_combo.currentTextChanged.connect(self.refresh_logs)

        btn_refresh = QPushButton("Refresh")
        btn_refresh.clicked.connect(self.refresh_logs)

        btn_copy_err = QPushButton("Copy Errors")
        btn_copy_err.clicked.connect(self._copy_errors)

        btn_export = QPushButton("Export Diagnostic Report")
        btn_export.setObjectName("PrimaryButton")
        btn_export.clicked.connect(self._export_report)

        btn_folder = QPushButton("Open Log Folder")
        btn_folder.clicked.connect(self._open_log_folder)

        btn_clear = QPushButton("Clear All Logs")
        btn_clear.setObjectName("DangerButton")
        btn_clear.clicked.connect(self._clear_logs)

        top.addWidget(title)
        top.addStretch()
        top.addWidget(QLabel("Category:"))
        top.addWidget(self.cat_combo)
        top.addWidget(btn_refresh)
        top.addWidget(btn_copy_err)
        top.addWidget(btn_export)
        top.addWidget(btn_folder)
        top.addWidget(btn_clear)
        root.addLayout(top)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        root.addWidget(self.log_view, 1)

    def refresh_logs(self) -> None:
        cat = self.cat_combo.currentText()
        content = self.log_mgr.read_log(cat, max_lines=600)
        self.log_view.setPlainText(content or f"No entries in '{cat}.log'.")

    def _copy_errors(self) -> None:
        text = self.log_view.toPlainText()
        err_lines = [ln for ln in text.splitlines() if "[ERROR]" in ln or "[WARNING]" in ln]
        payload = "\n".join(err_lines) if err_lines else text
        QApplication.clipboard().setText(payload)
        QMessageBox.information(self, "Copied", "Log/error details copied to clipboard.")

    def _export_report(self) -> None:
        suggested = get_documents_dir() / "abid_kyc_studio_diagnostic_report.txt"
        dest_str, _ = QFileDialog.getSaveFileName(
            self, "Export Diagnostic Report", str(suggested), "Text Files (*.txt)"
        )
        if not dest_str:
            return
        sys_info = inspect_system()
        summary = {
            "App Version": APP_VERSION,
            "OS": f"{sys_info.os_name} {sys_info.os_release} (Build {sys_info.windows_build})",
            "Architecture": sys_info.architecture,
            "Python": sys_info.python_version,
            "Bundled": str(sys_info.is_bundled_runtime),
            "Free Disk MB": str(sys_info.free_disk_mb),
        }
        out = self.log_mgr.export_diagnostic_report(
            Path(dest_str),
            summary,
            redact=self.config_mgr.config.redact_sensitive_paths_in_reports,
        )
        QMessageBox.information(
            self,
            "Report Exported",
            f"Diagnostic report saved (sensitive paths scrubbed={self.config_mgr.config.redact_sensitive_paths_in_reports}):\n{out}",
        )

    def _open_log_folder(self) -> None:
        try:
            os.startfile(str(self.log_mgr.logs_dir))  # type: ignore[attr-defined]
        except Exception as exc:
            QMessageBox.warning(self, "Open Folder", f"Log folder: {self.log_mgr.logs_dir}\n({exc})")

    def _clear_logs(self) -> None:
        if QMessageBox.question(self, "Clear Logs", "Clear all application log files?") == QMessageBox.StandardButton.Yes:
            self.log_mgr.clear_logs()
            self.refresh_logs()
