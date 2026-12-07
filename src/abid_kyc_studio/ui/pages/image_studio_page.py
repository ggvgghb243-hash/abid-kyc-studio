"""Image Studio page with drag-and-drop, non-destructive editing, and before/after comparison."""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from abid_kyc_studio.core.config import ConfigManager
from abid_kyc_studio.core.logger import get_log_manager
from abid_kyc_studio.imaging.studio import (
    SUPPORTED_EXTENSIONS,
    ImageEditParams,
    ImageStudioSession,
)


def pil_to_qpixmap(img: Image.Image) -> QPixmap:
    rgb = img.convert("RGB")
    data = rgb.tobytes("raw", "RGB")
    qimg = QImage(data, rgb.width, rgb.height, rgb.width * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class ImageStudioPage(QWidget):
    """Non-destructive document & portrait preparation workspace."""

    send_to_quality_ai = Signal(object)

    def __init__(self, config_mgr: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.config_mgr = config_mgr
        self.session = ImageStudioSession()
        self.params = ImageEditParams()
        self.log = get_log_manager().get_logger("application")
        self._sliders: dict[str, tuple[QSlider, QLabel, float, str]] = {}
        self._latest_rendered: Image.Image | None = None

        self.setAcceptDrops(True)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(12)

        top = QHBoxLayout()
        title = QLabel("Image Studio — Non-Destructive Preparation")
        title.setObjectName("PageTitle")

        self.btn_upload = QPushButton("Upload Image (JPG/PNG)")
        self.btn_upload.setObjectName("PrimaryButton")
        self.btn_upload.clicked.connect(self._browse_image)

        self.view_mode = QComboBox()
        self.view_mode.addItems(["Edited Preview", "Original Preview", "Before / After Split"])
        self.view_mode.currentIndexChanged.connect(self._update_preview)

        self.btn_send_ai = QPushButton("Analyze in Quality AI")
        self.btn_send_ai.setEnabled(False)
        self.btn_send_ai.clicked.connect(self._emit_to_ai)

        self.btn_export = QPushButton("Export Image")
        self.btn_export.setObjectName("SuccessButton")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_image)

        top.addWidget(title)
        top.addStretch()
        top.addWidget(QLabel("View:"))
        top.addWidget(self.view_mode)
        top.addWidget(self.btn_upload)
        top.addWidget(self.btn_send_ai)
        top.addWidget(self.btn_export)
        root.addLayout(top)

        body = QHBoxLayout()
        body.setSpacing(14)

        # Left/Center preview canvas
        preview_card = QFrame()
        preview_card.setObjectName("Card")
        pl = QVBoxLayout(preview_card)
        pl.setContentsMargins(12, 12, 12, 12)

        self.preview_container = QHBoxLayout()
        self.lbl_before = QLabel("Original")
        self.lbl_before.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_before.setMinimumSize(220, 320)
        self.lbl_before.setVisible(False)
        self.lbl_before.setStyleSheet("background-color: #090e1a; border: 1px dashed #334155; border-radius: 8px;")

        self.lbl_preview = QLabel("Drag & drop JPG, JPEG, or PNG here\nor click 'Upload Image'")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setMinimumSize(360, 360)
        self.lbl_preview.setStyleSheet("background-color: #090e1a; border: 1px dashed #334155; border-radius: 8px; color: #94a3b8;")

        self.preview_container.addWidget(self.lbl_before, 1)
        self.preview_container.addWidget(self.lbl_preview, 1)
        pl.addLayout(self.preview_container, 1)

        self.meta_label = QLabel("Original file is always preserved untouched. No image loaded.")
        self.meta_label.setObjectName("MutedLabel")
        self.meta_label.setWordWrap(True)
        pl.addWidget(self.meta_label)
        body.addWidget(preview_card, 3)

        # Right controls scroll area
        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        ctrl_card.setFixedWidth(340)
        ctrl_outer = QVBoxLayout(ctrl_card)
        ctrl_outer.setContentsMargins(10, 10, 10, 10)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        ctrl_inner = QWidget()
        cl = QVBoxLayout(ctrl_inner)
        cl.setSpacing(8)

        rot_row = QHBoxLayout()
        btn_rot_l = QPushButton("Rotate -90°")
        btn_rot_l.clicked.connect(lambda: self._nudge_rotation(-90.0))
        btn_rot_r = QPushButton("Rotate +90°")
        btn_rot_r.clicked.connect(lambda: self._nudge_rotation(90.0))
        btn_reset = QPushButton("Reset All")
        btn_reset.clicked.connect(self._reset_controls)
        rot_row.addWidget(btn_rot_l)
        rot_row.addWidget(btn_rot_r)
        rot_row.addWidget(btn_reset)
        cl.addLayout(rot_row)

        slider_specs = [
            ("rotation_deg", "Fine Rotation (°)", -180, 180, 0, 1.0, "°"),
            ("zoom", "Zoom", 25, 400, 100, 0.01, "x"),
            ("pan_x", "Position Pan X", -50, 50, 0, 0.01, ""),
            ("pan_y", "Position Pan Y", -50, 50, 0, 0.01, ""),
            ("crop_left", "Crop Left (%)", 0, 90, 0, 0.01, "%"),
            ("crop_top", "Crop Top (%)", 0, 90, 0, 0.01, "%"),
            ("crop_right", "Crop Right (%)", 10, 100, 100, 0.01, "%"),
            ("crop_bottom", "Crop Bottom (%)", 10, 100, 100, 0.01, "%"),
            ("brightness", "Brightness", -100, 100, 0, 0.01, ""),
            ("contrast", "Contrast", -100, 100, 0, 0.01, ""),
            ("exposure", "Exposure (EV)", -200, 200, 0, 0.01, " EV"),
            ("sharpness", "Sharpness", 0, 300, 100, 0.01, "x"),
        ]

        grid = QGridLayout()
        for row_idx, (key, text, smin, smax, sdef, scale, unit) in enumerate(slider_specs):
            lbl = QLabel(text)
            val_lbl = QLabel(self._format_slider_val(key, sdef * scale, unit))
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(smin, smax)
            slider.setValue(sdef)
            slider.valueChanged.connect(lambda _v, k=key: self._on_slider_changed(k))
            self._sliders[key] = (slider, val_lbl, scale, unit)
            grid.addWidget(lbl, row_idx * 2, 0)
            grid.addWidget(val_lbl, row_idx * 2, 1)
            grid.addWidget(slider, row_idx * 2 + 1, 0, 1, 2)
        cl.addLayout(grid)
        cl.addStretch()

        scroll.setWidget(ctrl_inner)
        ctrl_outer.addWidget(scroll)
        body.addWidget(ctrl_card, 1)
        root.addLayout(body, 1)

    @staticmethod
    def _format_slider_val(key: str, val: float, unit: str) -> str:
        if key.startswith("crop_"):
            return f"{int(round(val * 100))}%"
        if key == "rotation_deg":
            return f"{val:.0f}°"
        return f"{val:.2f}{unit}"

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if Path(url.toLocalFile()).suffix.lower() in SUPPORTED_EXTENSIONS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                self.load_image_file(path)
                break

    def _browse_image(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Image",
            str(Path.home()),
            "Images (*.jpg *.jpeg *.png)",
        )
        if file_path:
            self.load_image_file(Path(file_path))

    def load_image_file(self, path: Path) -> None:
        try:
            meta = self.session.load_image(path)
            self._reset_controls()
            self.btn_export.setEnabled(True)
            self.btn_send_ai.setEnabled(True)
            self.log.info("Loaded image into Image Studio: %s (%s)", meta.file_name, meta.resolution_label)
            self._update_preview()
        except Exception as exc:
            QMessageBox.critical(self, "Image Load Error", str(exc))

    def _nudge_rotation(self, delta: float) -> None:
        slider, _, _, _ = self._sliders["rotation_deg"]
        new_val = slider.value() + int(delta)
        if new_val > 180:
            new_val -= 360
        elif new_val < -180:
            new_val += 360
        slider.setValue(new_val)

    def _reset_controls(self) -> None:
        defaults = {
            "rotation_deg": 0,
            "zoom": 100,
            "pan_x": 0,
            "pan_y": 0,
            "crop_left": 0,
            "crop_top": 0,
            "crop_right": 100,
            "crop_bottom": 100,
            "brightness": 0,
            "contrast": 0,
            "exposure": 0,
            "sharpness": 100,
        }
        for key, def_v in defaults.items():
            slider, _, _, _ = self._sliders[key]
            slider.blockSignals(True)
            slider.setValue(def_v)
            slider.blockSignals(False)
            self._sync_param_from_slider(key)
        self._update_preview()

    def _sync_param_from_slider(self, key: str) -> None:
        slider, lbl, scale, unit = self._sliders[key]
        val = slider.value() * scale
        setattr(self.params, key, val)
        lbl.setText(self._format_slider_val(key, val, unit))

    def _on_slider_changed(self, key: str) -> None:
        self._sync_param_from_slider(key)
        self._update_preview()

    def _update_preview(self) -> None:
        if self.session.original_image is None or self.session.metadata is None:
            return

        rendered = self.session.render_processed(self.params)
        self._latest_rendered = rendered
        orig_pix = pil_to_qpixmap(self.session.original_image)
        edit_pix = pil_to_qpixmap(rendered)

        mode = self.view_mode.currentIndex()
        if mode == 1:  # Original
            self.lbl_before.setVisible(False)
            self._set_scaled_pixmap(self.lbl_preview, orig_pix)
        elif mode == 2:  # Before / After Split
            self.lbl_before.setVisible(True)
            self._set_scaled_pixmap(self.lbl_before, orig_pix)
            self._set_scaled_pixmap(self.lbl_preview, edit_pix)
        else:  # Edited
            self.lbl_before.setVisible(False)
            self._set_scaled_pixmap(self.lbl_preview, edit_pix)

        m = self.session.metadata
        dpi_txt = f"{m.dpi[0]}×{m.dpi[1]} DPI" if m.dpi else "DPI n/a"
        self.meta_label.setText(
            f"Original: {m.file_name} | {m.image_format} | {m.resolution_label} | {m.file_size_label} | {dpi_txt}    "
            f"→    Output: {rendered.width} × {rendered.height} px (original preserved)"
        )

    @staticmethod
    def _set_scaled_pixmap(label: QLabel, pix: QPixmap) -> None:
        target = label.size()
        scaled = pix.scaled(
            max(120, target.width() - 8),
            max(120, target.height() - 8),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_preview()

    def _emit_to_ai(self) -> None:
        if self._latest_rendered is not None:
            self.send_to_quality_ai.emit(self._latest_rendered)

    def _export_image(self) -> None:
        if self.session.metadata is None:
            return
        fmt = self.config_mgr.config.default_export_format.upper()
        ext = "jpg" if fmt in {"JPG", "JPEG"} else "png"
        default_dir = Path(self.config_mgr.config.default_export_dir)
        default_dir.mkdir(parents=True, exist_ok=True)
        stem = self.session.metadata.file_path.stem
        suggested = default_dir / f"{stem}_prepared.{ext}"

        dest_str, _ = QFileDialog.getSaveFileName(
            self,
            "Export Prepared Image",
            str(suggested),
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg)",
        )
        if not dest_str:
            return
        dest = Path(dest_str)
        out_fmt = "JPEG" if dest.suffix.lower() in {".jpg", ".jpeg"} else "PNG"
        try:
            out_path, w, h, sz = self.session.export_image(
                dest,
                self.params,
                export_format=out_fmt,
                jpeg_quality=self.config_mgr.config.jpeg_export_quality,
            )
            self.log.info("Exported prepared image to %s (%dx%d, %d bytes)", out_path, w, h, sz)
            QMessageBox.information(
                self,
                "Export Complete",
                f"Saved successfully:\n{out_path}\nDimensions: {w} × {h} px\nSize: {sz / 1024:.1f} KB",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", str(exc))
