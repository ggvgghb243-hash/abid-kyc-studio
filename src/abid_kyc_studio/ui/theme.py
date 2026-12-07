"""Premium dark theme stylesheet and color constants for ABID KYC STUDIO."""
from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

DARK_QSS = """
QMainWindow, QDialog, QWidget#RootWidget {
    background-color: #0b1120;
    color: #e2e8f0;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 10pt;
}

QFrame#Sidebar {
    background-color: #0f172a;
    border-right: 1px solid #1e293b;
}

QLabel#BrandTitle {
    color: #38bdf8;
    font-size: 13pt;
    font-weight: 700;
    letter-spacing: 0.6px;
}

QLabel#BrandSubtitle {
    color: #94a3b8;
    font-size: 8.5pt;
}

QLabel#PageTitle {
    color: #f8fafc;
    font-size: 16pt;
    font-weight: 700;
}

QLabel#SectionTitle {
    color: #cbd5e1;
    font-size: 11pt;
    font-weight: 600;
}

QLabel#MutedLabel {
    color: #94a3b8;
}

QPushButton#NavButton {
    background-color: transparent;
    color: #cbd5e1;
    border: none;
    border-radius: 8px;
    padding: 10px 14px;
    text-align: left;
    font-size: 10pt;
    font-weight: 500;
}

QPushButton#NavButton:hover {
    background-color: #1e293b;
    color: #f8fafc;
}

QPushButton#NavButton:checked {
    background-color: #0c4a6e;
    color: #38bdf8;
    font-weight: 600;
    border-left: 3px solid #38bdf8;
}

QFrame#Card {
    background-color: #111827;
    border: 1px solid #1e293b;
    border-radius: 10px;
}

QFrame#BannerWarning {
    background-color: #2c1b12;
    border: 1px solid #f59e0b;
    border-radius: 10px;
}

QFrame#BannerSuccess {
    background-color: #0b2920;
    border: 1px solid #10b981;
    border-radius: 10px;
}

QPushButton {
    background-color: #1e293b;
    color: #f1f5f9;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 7px 14px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #334155;
    border-color: #475569;
}

QPushButton:pressed {
    background-color: #0f172a;
}

QPushButton:disabled {
    background-color: #0f172a;
    color: #475569;
    border-color: #1e293b;
}

QPushButton#PrimaryButton {
    background-color: #0284c7;
    border-color: #0ea5e9;
    color: #ffffff;
    font-weight: 600;
}

QPushButton#PrimaryButton:hover {
    background-color: #0ea5e9;
}

QPushButton#SuccessButton {
    background-color: #059669;
    border-color: #10b981;
    color: #ffffff;
    font-weight: 600;
}

QPushButton#DangerButton {
    background-color: #991b1b;
    border-color: #dc2626;
    color: #ffffff;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {
    background-color: #0f172a;
    color: #f1f5f9;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 8px;
    selection-background-color: #0284c7;
}

QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus {
    border-color: #38bdf8;
}

QTableWidget, QListWidget {
    background-color: #0f172a;
    alternate-background-color: #131c31;
    color: #e2e8f0;
    border: 1px solid #1e293b;
    border-radius: 8px;
    gridline-color: #1e293b;
    selection-background-color: #0c4a6e;
    selection-color: #f8fafc;
}

QHeaderView::section {
    background-color: #1e293b;
    color: #cbd5e1;
    padding: 7px 10px;
    border: none;
    border-right: 1px solid #334155;
    border-bottom: 1px solid #334155;
    font-weight: 600;
}

QProgressBar {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 6px;
    text-align: center;
    color: #f8fafc;
    height: 20px;
}

QProgressBar::chunk {
    background-color: #0ea5e9;
    border-radius: 5px;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #1e293b;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #38bdf8;
    width: 14px;
    margin: -4px 0;
    border-radius: 7px;
}

QScrollArea {
    border: none;
    background-color: transparent;
}

QScrollBar:vertical {
    background: #0b1120;
    width: 10px;
}

QScrollBar::handle:vertical {
    background: #334155;
    border-radius: 5px;
    min-height: 24px;
}

QTabWidget::pane {
    border: 1px solid #1e293b;
    border-radius: 8px;
    background-color: #0f172a;
    padding: 8px;
}

QTabBar::tab {
    background-color: #111827;
    color: #94a3b8;
    border: 1px solid #1e293b;
    padding: 8px 16px;
    margin-right: 4px;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
}

QTabBar::tab:selected {
    background-color: #0c4a6e;
    color: #38bdf8;
    font-weight: 600;
}

QCheckBox {
    color: #e2e8f0;
    spacing: 8px;
}
"""


def apply_dark_theme(app: QApplication) -> None:
    """Configure Qt Fusion style, dark palette, and QSS stylesheet."""
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#0b1120"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#e2e8f0"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#0f172a"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#131c31"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#e2e8f0"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#1e293b"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#f1f5f9"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#0284c7"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    app.setPalette(palette)
    app.setStyleSheet(DARK_QSS)
