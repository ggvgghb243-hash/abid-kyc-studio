"""About page."""
from __future__ import annotations

from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from abid_kyc_studio.core.constants import APP_DESCRIPTION, APP_NAME, APP_PUBLISHER, APP_VERSION


class AboutPage(QWidget):
    """Application metadata, open-source stack, and ethical usage boundaries."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(14)

        title = QLabel(f"About {APP_NAME}")
        title.setObjectName("PageTitle")
        root.addWidget(title)

        card = QFrame()
        card.setObjectName("Card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(20, 20, 20, 20)
        cl.setSpacing(10)

        info = QLabel(
            f"<b>{APP_NAME}</b> — Version {APP_VERSION}<br>"
            f"Publisher: {APP_PUBLISHER}<br><br>"
            f"{APP_DESCRIPTION}<br><br>"
            "<b>Technology Stack:</b><br>"
            "• Python 3.11+ &amp; PySide6 (Qt6 Dark Desktop Interface)<br>"
            "• OpenCV, NumPy, Pillow, MediaPipe, and ONNX Runtime (100% Local Processing)<br>"
            "• Android Debug Bridge (ADB) &amp; LDPlayer Diagnostics<br>"
            "• PyInstaller + Inno Setup Windows Installer + GitHub Actions CI/CD<br><br>"
            "<b>Design &amp; Integrity Commitments:</b><br>"
            "• Original uploaded images are preserved untouched.<br>"
            "• No facial identity manipulation, biometric synthesis, or fake camera stream injection.<br>"
            "• Honest physical camera reporting ('NO PHYSICAL CAMERA DETECTED' when absent).<br>"
            "• No cloud API keys or telemetry required."
        )
        info.setWordWrap(True)
        cl.addWidget(info)
        root.addWidget(card)
        root.addStretch()
