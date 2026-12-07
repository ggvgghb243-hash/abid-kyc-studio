"""Persistent Settings page."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from abid_kyc_studio.core.config import ConfigManager


class SettingsPage(QWidget):
    """Configure paths, export preferences, local AI thresholds, and privacy options."""

    def __init__(self, config_mgr: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.config_mgr = config_mgr
        self._build_ui()
        self.load_from_config()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(14)

        title = QLabel("Settings")
        title.setObjectName("PageTitle")
        root.addWidget(title)

        card = QFrame()
        card.setObjectName("Card")
        form = QFormLayout(card)
        form.setContentsMargins(18, 18, 18, 18)
        form.setSpacing(12)

        # ADB Path
        self.txt_adb = QLineEdit()
        btn_adb = QPushButton("Browse")
        btn_adb.clicked.connect(self._browse_adb)
        row_adb = QHBoxLayout()
        row_adb.addWidget(self.txt_adb, 1)
        row_adb.addWidget(btn_adb)
        form.addRow("Custom ADB Executable:", row_adb)

        # LDPlayer Path
        self.txt_ld = QLineEdit()
        btn_ld = QPushButton("Browse")
        btn_ld.clicked.connect(self._browse_ld)
        row_ld = QHBoxLayout()
        row_ld.addWidget(self.txt_ld, 1)
        row_ld.addWidget(btn_ld)
        form.addRow("Custom LDPlayer Folder:", row_ld)

        # Export dir
        self.txt_export = QLineEdit()
        btn_exp = QPushButton("Browse")
        btn_exp.clicked.connect(self._browse_export)
        row_exp = QHBoxLayout()
        row_exp.addWidget(self.txt_export, 1)
        row_exp.addWidget(btn_exp)
        form.addRow("Default Export Directory:", row_exp)

        self.cmb_format = QComboBox()
        self.cmb_format.addItems(["PNG", "JPEG"])
        form.addRow("Default Export Format:", self.cmb_format)

        self.spn_jpeg_q = QSpinBox()
        self.spn_jpeg_q.setRange(50, 100)
        form.addRow("JPEG Quality:", self.spn_jpeg_q)

        self.spn_min_w = QSpinBox()
        self.spn_min_w.setRange(320, 4000)
        self.spn_min_h = QSpinBox()
        self.spn_min_h.setRange(240, 4000)
        dim_row = QHBoxLayout()
        dim_row.addWidget(self.spn_min_w)
        dim_row.addWidget(QLabel("×"))
        dim_row.addWidget(self.spn_min_h)
        dim_row.addStretch()
        form.addRow("Min Recommended Resolution:", dim_row)

        self.spn_blur = QDoubleSpinBox()
        self.spn_blur.setRange(10.0, 500.0)
        form.addRow("Blur Threshold (Laplacian Var):", self.spn_blur)

        self.chk_startup_deps = QCheckBox("Automatically check dependencies on startup")
        form.addRow("", self.chk_startup_deps)

        self.chk_redact = QCheckBox("Scrub username/sensitive paths in exported diagnostic reports")
        form.addRow("", self.chk_redact)

        self.chk_force_offline = QCheckBox("Force Offline Mode (block all optional downloads & external checks)")
        form.addRow("", self.chk_force_offline)

        self.chk_low_ram = QCheckBox("Low-RAM Optimization Mode (4 GB PC friendly; downscale AI input <=960px)")
        form.addRow("", self.chk_low_ram)

        self.spn_threads = QSpinBox()
        self.spn_threads.setRange(1, 4)
        form.addRow("Max CPU AI Inference Threads:", self.spn_threads)

        root.addWidget(card)

        btns = QHBoxLayout()
        btn_reset = QPushButton("Reset to Defaults")
        btn_reset.clicked.connect(self._reset)
        btn_save = QPushButton("Save Settings")
        btn_save.setObjectName("PrimaryButton")
        btn_save.clicked.connect(self._save)
        btns.addWidget(btn_reset)
        btns.addStretch()
        btns.addWidget(btn_save)
        root.addLayout(btns)
        root.addStretch()

    def load_from_config(self) -> None:
        c = self.config_mgr.config
        self.txt_adb.setText(c.custom_adb_path)
        self.txt_ld.setText(c.custom_ldplayer_path)
        self.txt_export.setText(c.default_export_dir)
        self.cmb_format.setCurrentText(c.default_export_format)
        self.spn_jpeg_q.setValue(c.jpeg_export_quality)
        self.spn_min_w.setValue(c.min_recommended_width)
        self.spn_min_h.setValue(c.min_recommended_height)
        self.spn_blur.setValue(c.blur_threshold)
        self.chk_startup_deps.setChecked(c.auto_check_dependencies_on_startup)
        self.chk_redact.setChecked(c.redact_sensitive_paths_in_reports)
        self.chk_force_offline.setChecked(c.force_offline_mode)
        self.chk_low_ram.setChecked(c.low_ram_mode)
        self.spn_threads.setValue(c.max_inference_threads)

    def _save(self) -> None:
        c = self.config_mgr.config
        c.custom_adb_path = self.txt_adb.text().strip()
        c.custom_ldplayer_path = self.txt_ld.text().strip()
        c.default_export_dir = self.txt_export.text().strip()
        c.default_export_format = self.cmb_format.currentText()
        c.jpeg_export_quality = self.spn_jpeg_q.value()
        c.min_recommended_width = self.spn_min_w.value()
        c.min_recommended_height = self.spn_min_h.value()
        c.blur_threshold = self.spn_blur.value()
        c.auto_check_dependencies_on_startup = self.chk_startup_deps.isChecked()
        c.redact_sensitive_paths_in_reports = self.chk_redact.isChecked()
        c.force_offline_mode = self.chk_force_offline.isChecked()
        c.low_ram_mode = self.chk_low_ram.isChecked()
        c.max_inference_threads = self.spn_threads.value()
        path = self.config_mgr.save()
        QMessageBox.information(self, "Settings Saved", f"Configuration saved to:\n{path}")

    def _reset(self) -> None:
        self.config_mgr.reset_defaults()
        self.load_from_config()

    def _browse_adb(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Select adb.exe", "C:/", "adb.exe (adb.exe);;All Files (*)")
        if p:
            self.txt_adb.setText(p)

    def _browse_ld(self) -> None:
        p = QFileDialog.getExistingDirectory(self, "Select LDPlayer Directory", "C:/")
        if p:
            self.txt_ld.setText(p)

    def _browse_export(self) -> None:
        p = QFileDialog.getExistingDirectory(self, "Select Export Directory", self.txt_export.text())
        if p:
            self.txt_export.setText(p)
