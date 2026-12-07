"""Separate AI Portrait Studio page (creative consented animations only, isolated from verification)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from abid_kyc_studio.core.constants import get_documents_dir
from abid_kyc_studio.portrait_studio.analyzer import PortraitAnalysis, analyze_portrait_image
from abid_kyc_studio.portrait_studio.animator import (
    ANIMATION_PRESETS,
    AnimationKeyframe,
    AnimationQualityReport,
    evaluate_animation_quality,
    export_animation,
    render_portrait_frame,
    render_timeline,
)
from abid_kyc_studio.portrait_studio.models import evaluate_portrait_backends, get_available_ort_providers
from abid_kyc_studio.ui.pages.image_studio_page import pil_to_qpixmap


class _PortraitRenderWorker(QThread):
    progress = Signal(int, int)
    finished_render = Signal(object, object)

    def __init__(
        self,
        base_image: Image.Image,
        analysis: PortraitAnalysis,
        keyframes: list[AnimationKeyframe],
        duration: float,
        fps: int,
        max_side: int,
    ) -> None:
        super().__init__()
        self.base_image = base_image
        self.analysis = analysis
        self.keyframes = keyframes
        self.duration = duration
        self.fps = fps
        self.max_side = max_side

    def run(self) -> None:
        frames = render_timeline(
            self.base_image,
            self.analysis.regions,
            self.keyframes,
            duration_sec=self.duration,
            fps=self.fps,
            max_side=self.max_side,
            progress_cb=lambda cur, tot: self.progress.emit(cur, tot),
        )
        quality = evaluate_animation_quality(frames, self.analysis.regions)
        self.finished_render.emit(frames, quality)


class PortraitStudioPage(QWidget):
    """Timeline-based local AI creative portrait animation workspace."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._base_image: Image.Image | None = None
        self._analysis: PortraitAnalysis | None = None
        self._keyframes: list[AnimationKeyframe] = [
            AnimationKeyframe(**vars(k)) for k in ANIMATION_PRESETS["Gentle Idle & Blink"]
        ]
        self._rendered_frames: list[Image.Image] = []
        self._play_index = 0
        self._render_worker: _PortraitRenderWorker | None = None
        self._sliders: dict[str, tuple[QSlider, QLabel, float, str]] = {}

        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._advance_playback_frame)

        self._build_ui()
        self._sync_keyframe_list()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(10)

        top = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("AI Portrait Studio (Creative Animation Module)")
        title.setObjectName("PageTitle")
        sub = QLabel(
            "ISOLATED CREATIVE WORKSPACE — Local CPU/Optional GPU animation with visible AI labeling. "
            "Not connected to virtual cameras, emulators, or identity verification."
        )
        sub.setObjectName("MutedLabel")
        sub.setWordWrap(True)
        title_box.addWidget(title)
        title_box.addWidget(sub)

        btn_upload = QPushButton("Upload Portrait (JPG/PNG)")
        btn_upload.setObjectName("PrimaryButton")
        btn_upload.clicked.connect(self._browse_portrait)

        self.btn_render = QPushButton("Render Preview")
        self.btn_render.setObjectName("SuccessButton")
        self.btn_render.setEnabled(False)
        self.btn_render.clicked.connect(self._render_preview)

        self.btn_play_pause = QPushButton("Pause")
        self.btn_play_pause.setEnabled(False)
        self.btn_play_pause.clicked.connect(self._toggle_playback)

        self.btn_export = QPushButton("Export Animation")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_animation)

        top.addLayout(title_box, 1)
        top.addWidget(btn_upload)
        top.addWidget(self.btn_render)
        top.addWidget(self.btn_play_pause)
        top.addWidget(self.btn_export)
        root.addLayout(top)

        body = QHBoxLayout()
        body.setSpacing(12)

        # Left column: Preview + Analysis + Quality/Artifact report
        left_col = QVBoxLayout()
        preview_card = QFrame()
        preview_card.setObjectName("Card")
        pl = QVBoxLayout(preview_card)
        self.lbl_preview = QLabel("Upload a single JPG, JPEG, or PNG portrait to analyze landmarks and animate.")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setMinimumSize(360, 340)
        self.lbl_preview.setStyleSheet("background-color: #090e1a; border-radius: 8px; color: #94a3b8;")
        pl.addWidget(self.lbl_preview, 1)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.lbl_analysis = QLabel(self._backend_summary_text())
        self.lbl_analysis.setObjectName("MutedLabel")
        self.lbl_analysis.setWordWrap(True)
        pl.addWidget(self.progress)
        pl.addWidget(self.lbl_analysis)
        left_col.addWidget(preview_card, 3)

        self.lbl_anim_quality = QLabel("Animation Quality & Artifact Check: Render a preview to measure smoothness.")
        self.lbl_anim_quality.setObjectName("MutedLabel")
        self.lbl_anim_quality.setWordWrap(True)
        left_col.addWidget(self.lbl_anim_quality)

        self.chk_consent = QCheckBox(
            "Consent Confirmed: This portrait is consented for creative animation only and will NOT be used for KYC/liveness."
        )
        left_col.addWidget(self.chk_consent)
        body.addLayout(left_col, 3)

        # Right column: Timeline & Keyframe Controls
        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        ctrl_card.setFixedWidth(400)
        ctrl_outer = QVBoxLayout(ctrl_card)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        ctrl_inner = QWidget()
        cl = QVBoxLayout(ctrl_inner)
        cl.setSpacing(8)

        preset_row = QHBoxLayout()
        self.cmb_preset = QComboBox()
        self.cmb_preset.addItems(list(ANIMATION_PRESETS.keys()))
        self.cmb_preset.currentTextChanged.connect(self._load_preset)
        preset_row.addWidget(QLabel("Preset:"))
        preset_row.addWidget(self.cmb_preset, 1)
        cl.addLayout(preset_row)

        time_row = QHBoxLayout()
        self.spn_duration = QDoubleSpinBox()
        self.spn_duration.setRange(1.0, 10.0)
        self.spn_duration.setSingleStep(0.5)
        self.spn_duration.setValue(3.0)
        self.spn_fps = QSpinBox()
        self.spn_fps.setRange(10, 30)
        self.spn_fps.setValue(18)
        self.cmb_quality = QComboBox()
        self.cmb_quality.addItems(["480p (Fast)", "720p (Balanced)", "1080p (High)"])
        self.cmb_quality.setCurrentIndex(1)
        time_row.addWidget(QLabel("Sec:"))
        time_row.addWidget(self.spn_duration)
        time_row.addWidget(QLabel("FPS:"))
        time_row.addWidget(self.spn_fps)
        time_row.addWidget(self.cmb_quality)
        cl.addLayout(time_row)

        self.chk_gpu = QCheckBox("Enable optional GPU execution provider if available (CPU default)")
        self.chk_gpu.stateChanged.connect(self._on_gpu_toggled)
        cl.addWidget(self.chk_gpu)

        kf_lbl = QLabel("Timeline Keyframes")
        kf_lbl.setObjectName("SectionTitle")
        cl.addWidget(kf_lbl)

        self.kf_list = QListWidget()
        self.kf_list.setMaximumHeight(110)
        self.kf_list.currentRowChanged.connect(self._on_kf_selected)
        cl.addWidget(self.kf_list)

        kf_btns = QHBoxLayout()
        self.spn_kf_time = QDoubleSpinBox()
        self.spn_kf_time.setRange(0.0, 10.0)
        self.spn_kf_time.setSingleStep(0.25)
        btn_add_kf = QPushButton("Add KF")
        btn_add_kf.clicked.connect(self._add_keyframe)
        btn_upd_kf = QPushButton("Update KF")
        btn_upd_kf.clicked.connect(self._update_keyframe)
        btn_del_kf = QPushButton("Remove")
        btn_del_kf.clicked.connect(self._remove_keyframe)
        kf_btns.addWidget(self.spn_kf_time)
        kf_btns.addWidget(btn_add_kf)
        kf_btns.addWidget(btn_upd_kf)
        kf_btns.addWidget(btn_del_kf)
        cl.addLayout(kf_btns)

        slider_defs = [
            ("head_turn_deg", "Head Turn (°)", -15, 15, 0, 1.0, "°"),
            ("head_tilt_deg", "Head Tilt (°)", -12, 12, 0, 1.0, "°"),
            ("eye_gaze_x", "Eye Direction X", -100, 100, 0, 0.01, ""),
            ("eye_gaze_y", "Eye Direction Y", -100, 100, 0, 0.01, ""),
            ("blink", "Eye Blink", 0, 100, 0, 0.01, ""),
            ("smile", "Smile Expression", 0, 100, 0, 0.01, ""),
            ("mouth_open", "Speech Mouth Open", 0, 100, 0, 0.01, ""),
            ("expression_warmth", "Expression Warmth", -50, 50, 0, 0.01, ""),
        ]
        grid = QGridLayout()
        for r, (key, txt, smin, smax, sdef, scale, unit) in enumerate(slider_defs):
            lbl = QLabel(txt)
            val_lbl = QLabel(f"{sdef * scale:.2f}{unit}")
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(smin, smax)
            sl.setValue(sdef)
            sl.valueChanged.connect(lambda _v, k=key: self._on_slider_moved(k))
            self._sliders[key] = (sl, val_lbl, scale, unit)
            grid.addWidget(lbl, r * 2, 0)
            grid.addWidget(val_lbl, r * 2, 1)
            grid.addWidget(sl, r * 2 + 1, 0, 1, 2)
        cl.addLayout(grid)
        cl.addStretch()

        scroll.setWidget(ctrl_inner)
        ctrl_outer.addWidget(scroll)
        body.addWidget(ctrl_card, 1)
        root.addLayout(body, 1)

    @staticmethod
    def _backend_summary_text() -> str:
        evals = evaluate_portrait_backends()
        parts = [f"{e.name}: {e.notes}" for e in evals]
        return "Local Backends — " + " | ".join(parts)

    def _on_gpu_toggled(self) -> None:
        providers = get_available_ort_providers(prefer_gpu=self.chk_gpu.isChecked())
        self.lbl_analysis.setText(f"Active ONNX Providers: {', '.join(providers)}")

    def _browse_portrait(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(self, "Select Portrait Image", str(Path.home()), "Images (*.jpg *.jpeg *.png)")
        if path_str:
            self.load_portrait_file(Path(path_str))

    def load_portrait_file(self, path: Path) -> None:
        try:
            self._play_timer.stop()
            with Image.open(path) as raw:
                self._base_image = ImageOps.exif_transpose(raw).convert("RGB")
            self._analysis = analyze_portrait_image(self._base_image)
            self.btn_render.setEnabled(True)
            self._show_annotated_portrait()
        except Exception as exc:
            QMessageBox.critical(self, "Portrait Load Error", str(exc))

    def _show_annotated_portrait(self) -> None:
        if self._base_image is None or self._analysis is None:
            return
        pix = pil_to_qpixmap(self._base_image)
        reg = self._analysis.regions
        painter = QPainter(pix)
        painter.setPen(QPen(QColor("#38bdf8"), max(2, pix.width() // 220)))
        fx, fy, fw, fh = reg.face_box
        painter.drawRect(int(fx * pix.width()), int(fy * pix.height()), int(fw * pix.width()), int(fh * pix.height()))

        if len(reg.boundary_polygon) >= 8:
            from PySide6.QtCore import QPointF
            from PySide6.QtGui import QPolygonF
            painter.setPen(QPen(QColor("#a855f7"), max(1, pix.width() // 280)))
            poly = QPolygonF([QPointF(px * pix.width(), py * pix.height()) for px, py in reg.boundary_polygon])
            painter.drawPolygon(poly)

        painter.setPen(QPen(QColor("#10b981"), max(2, pix.width() // 260)))
        for ex, ey, erx, ery in (reg.left_eye, reg.right_eye, reg.mouth):
            painter.drawEllipse(
                int((ex - erx) * pix.width()),
                int((ey - ery) * pix.height()),
                int(erx * 2 * pix.width()),
                int(ery * 2 * pix.height()),
            )
        painter.end()

        self._display_pixmap(pix)
        q = self._analysis.quality_report
        self.lbl_analysis.setText(
            f"{self._analysis.notes[0]}  |  Quality: {q.overall_score}/100 ({q.grade})  |  "
            f"Lighting: {q.lighting_status}  |  Size: {self._analysis.width}×{self._analysis.height}"
        )

    def _display_pixmap(self, pix: QPixmap) -> None:
        scaled = pix.scaled(
            max(180, self.lbl_preview.width() - 10),
            max(180, self.lbl_preview.height() - 10),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.lbl_preview.setPixmap(scaled)

    def _load_preset(self, name: str) -> None:
        preset = ANIMATION_PRESETS.get(name)
        if preset:
            self._keyframes = [AnimationKeyframe(**vars(k)) for k in preset]
            self._sync_keyframe_list()

    def _sync_keyframe_list(self) -> None:
        self._keyframes.sort(key=lambda k: k.time_sec)
        self.kf_list.clear()
        for k in self._keyframes:
            self.kf_list.addItem(
                f"t={k.time_sec:.2f}s | Turn {k.head_turn_deg:+.0f}° | Tilt {k.head_tilt_deg:+.0f}° | "
                f"Blink {k.blink:.1f} | Smile {k.smile:.1f} | Mouth {k.mouth_open:.1f}"
            )
        if self._keyframes:
            self.kf_list.setCurrentRow(0)

    def _on_kf_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._keyframes):
            return
        kf = self._keyframes[row]
        self.spn_kf_time.setValue(kf.time_sec)
        for key, (sl, lbl, scale, unit) in self._sliders.items():
            val = getattr(kf, key)
            sl.blockSignals(True)
            sl.setValue(int(round(val / scale)))
            sl.blockSignals(False)
            lbl.setText(f"{val:.2f}{unit}")

    def _on_slider_moved(self, key: str) -> None:
        sl, lbl, scale, unit = self._sliders[key]
        val = sl.value() * scale
        lbl.setText(f"{val:.2f}{unit}")
        if self._base_image is not None and self._analysis is not None and not self._play_timer.isActive():
            preview_kf = self._collect_slider_keyframe()
            fr = render_portrait_frame(self._base_image, self._analysis.regions, preview_kf, max_side=540)
            self._display_pixmap(pil_to_qpixmap(fr))

    def _collect_slider_keyframe(self) -> AnimationKeyframe:
        vals = {k: sl.value() * scale for k, (sl, _lbl, scale, _u) in self._sliders.items()}
        return AnimationKeyframe(time_sec=self.spn_kf_time.value(), **vals).clamped()

    def _add_keyframe(self) -> None:
        self._keyframes.append(self._collect_slider_keyframe())
        self._sync_keyframe_list()

    def _update_keyframe(self) -> None:
        row = self.kf_list.currentRow()
        if 0 <= row < len(self._keyframes):
            self._keyframes[row] = self._collect_slider_keyframe()
            self._sync_keyframe_list()

    def _remove_keyframe(self) -> None:
        row = self.kf_list.currentRow()
        if len(self._keyframes) > 1 and 0 <= row < len(self._keyframes):
            self._keyframes.pop(row)
            self._sync_keyframe_list()

    def _selected_max_side(self) -> int:
        idx = self.cmb_quality.currentIndex()
        return 480 if idx == 0 else (1080 if idx == 2 else 720)

    def _render_preview(self) -> None:
        if self._base_image is None or self._analysis is None:
            return
        if not self.chk_consent.isChecked():
            QMessageBox.information(
                self,
                "Consent Confirmation Required",
                "Please confirm the creative portrait consent checkbox before generating an animation.",
            )
            return
        if self._render_worker and self._render_worker.isRunning():
            return

        self._play_timer.stop()
        self.btn_render.setEnabled(False)
        self.btn_export.setEnabled(False)
        self.progress.setValue(0)

        self._render_worker = _PortraitRenderWorker(
            self._base_image,
            self._analysis,
            list(self._keyframes),
            self.spn_duration.value(),
            self.spn_fps.value(),
            self._selected_max_side(),
        )
        self._render_worker.progress.connect(self._on_render_progress)
        self._render_worker.finished_render.connect(self._on_render_done)
        self._render_worker.start()

    def _on_render_progress(self, cur: int, tot: int) -> None:
        self.progress.setValue(int((cur / max(1, tot)) * 100))

    def _on_render_done(self, frames: list[Image.Image], quality: AnimationQualityReport) -> None:
        self.btn_render.setEnabled(True)
        self._rendered_frames = frames
        self._play_index = 0
        self.btn_play_pause.setEnabled(bool(frames))
        self.btn_play_pause.setText("Pause")
        self.btn_export.setEnabled(bool(frames))

        self.lbl_anim_quality.setText(
            f"Animation Quality Score: {quality.overall_score}/100  |  "
            f"Temporal Consistency: {quality.temporal_consistency_score:.1f}  |  "
            f"Background Stability: {quality.background_consistency_score:.1f}  |  "
            f"Boundary Preservation: {quality.boundary_preservation_score:.1f}\n"
            f"Note: {quality.warnings[0]}"
        )
        if frames:
            interval = max(25, int(round(1000.0 / max(1, self.spn_fps.value()))))
            self._play_timer.start(interval)

    def _advance_playback_frame(self) -> None:
        if not self._rendered_frames:
            return
        fr = self._rendered_frames[self._play_index]
        self._display_pixmap(pil_to_qpixmap(fr))
        self._play_index = (self._play_index + 1) % len(self._rendered_frames)

    def _toggle_playback(self) -> None:
        if self._play_timer.isActive():
            self._play_timer.stop()
            self.btn_play_pause.setText("Play")
        else:
            interval = max(25, int(round(1000.0 / max(1, self.spn_fps.value()))))
            self._play_timer.start(interval)
            self.btn_play_pause.setText("Pause")

    def _export_animation(self) -> None:
        if not self._rendered_frames:
            return
        if not self.chk_consent.isChecked():
            QMessageBox.warning(self, "Consent Required", "Consent confirmation is required before export.")
            return

        default_dir = get_documents_dir() / "CreativeAnimations"
        default_dir.mkdir(parents=True, exist_ok=True)
        dest_str, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export Creative AI Portrait Animation",
            str(default_dir / "portrait_animation.gif"),
            "Animated GIF (*.gif);;MP4 Video (*.mp4);;PNG Sequence Folder (*)",
        )
        if not dest_str:
            return
        dest = Path(dest_str)
        if "MP4" in selected_filter or dest.suffix.lower() == ".mp4":
            fmt = "MP4"
        elif "PNG" in selected_filter or not dest.suffix:
            fmt = "PNG_SEQUENCE"
        else:
            fmt = "GIF"

        try:
            out = export_animation(
                self._rendered_frames,
                dest,
                fps=self.spn_fps.value(),
                export_format=fmt,
                consent_confirmed=self.chk_consent.isChecked(),
            )
            QMessageBox.information(
                self,
                "Export Complete",
                f"Saved consented creative animation with AI-generated metadata & visible label:\n{out}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", str(exc))

    def shutdown(self) -> None:
        self._play_timer.stop()
        if self._render_worker and self._render_worker.isRunning():
            self._render_worker.wait(5000)
