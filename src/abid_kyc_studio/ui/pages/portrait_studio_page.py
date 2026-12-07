"""Separate AI Portrait Studio page with easy 1-click, drag-to-look, and timeline controls."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps
from PySide6.QtCore import QPointF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen, QPixmap, QPolygonF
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
    QTabWidget,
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
from abid_kyc_studio.portrait_studio.liveportrait_engine import (
    LIVEPORTRAIT_TOTAL_MB,
    download_liveportrait_pack,
    is_liveportrait_installed,
)
from abid_kyc_studio.portrait_studio.models import evaluate_portrait_backends, get_available_ort_providers
from abid_kyc_studio.ui.pages.image_studio_page import pil_to_qpixmap


class _LivePortraitDownloadWorker(QThread):
    progress = Signal(int, str)
    finished_download = Signal(bool, str)

    def __init__(self) -> None:
        super().__init__()
        import threading

        self.cancel_event = threading.Event()

    def run(self) -> None:
        ok, msg = download_liveportrait_pack(
            progress_cb=lambda pct, text: self.progress.emit(pct, text),
            cancel_event=self.cancel_event,
        )
        self.finished_download.emit(ok, msg)


class _InteractivePortraitPreview(QLabel):
    """Preview canvas supporting mouse drag-to-look 3D head/eye interaction."""

    dragged_pose = Signal(float, float)  # delta_turn_deg, delta_tilt_deg

    def __init__(self, text: str = "", parent=None) -> None:
        super().__init__(text, parent)
        self._dragging = False
        self._last_pos = QPointF()
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Tip: Click and drag directly on the portrait to turn & tilt the 3D head!")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._last_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            pos = event.position()
            dx = pos.x() - self._last_pos.x()
            dy = pos.y() - self._last_pos.y()
            self._last_pos = pos
            self.dragged_pose.emit(float(dx * 0.14), float(dy * 0.10))
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        super().mouseReleaseEvent(event)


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
        prefer_neural: bool = True,
        prefer_gpu: bool = False,
    ) -> None:
        super().__init__()
        self.base_image = base_image
        self.analysis = analysis
        self.keyframes = keyframes
        self.duration = duration
        self.fps = fps
        self.max_side = max_side
        self.prefer_neural = prefer_neural
        self.prefer_gpu = prefer_gpu

    def run(self) -> None:
        frames = render_timeline(
            self.base_image,
            self.analysis.regions,
            self.keyframes,
            duration_sec=self.duration,
            fps=self.fps,
            max_side=self.max_side,
            progress_cb=lambda cur, tot: self.progress.emit(cur, tot),
            prefer_neural=self.prefer_neural,
            prefer_gpu=self.prefer_gpu,
            organic_life=True,
        )
        quality = evaluate_animation_quality(frames, self.analysis.regions)
        self.finished_render.emit(frames, quality)


class PortraitStudioPage(QWidget):
    """Easy-to-use 3D creative portrait animation workspace with 1-click presets & drag controls."""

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
        self._lp_download_worker: _LivePortraitDownloadWorker | None = None
        self._sliders: dict[str, tuple[QSlider, QLabel, float, str]] = {}
        self._suppress_slider_sync = False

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
        title = QLabel("AI Portrait Studio (3D Creative Animation)")
        title.setObjectName("PageTitle")
        sub = QLabel(
            "ISOLATED CREATIVE WORKSPACE — Drag on portrait or use 1-click presets. "
            "Visible AI labeling enabled; never connected to KYC or virtual cameras."
        )
        sub.setObjectName("MutedLabel")
        sub.setWordWrap(True)
        title_box.addWidget(title)
        title_box.addWidget(sub)

        btn_upload = QPushButton("Upload Portrait")
        btn_upload.setObjectName("PrimaryButton")
        btn_upload.clicked.connect(self._browse_portrait)

        self.btn_render = QPushButton("Generate Video Preview")
        self.btn_render.setObjectName("SuccessButton")
        self.btn_render.setEnabled(False)
        self.btn_render.clicked.connect(self._render_preview)

        self.btn_play_pause = QPushButton("Pause")
        self.btn_play_pause.setEnabled(False)
        self.btn_play_pause.clicked.connect(self._toggle_playback)

        self.btn_export = QPushButton("Export MP4 / GIF")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_animation)

        top.addLayout(title_box, 1)
        top.addWidget(btn_upload)
        top.addWidget(self.btn_render)
        top.addWidget(self.btn_play_pause)
        top.addWidget(self.btn_export)
        root.addLayout(top)

        body = QHBoxLayout()
        body.setSpacing(14)

        # Left column: Interactive Drag-to-Look Preview + Status
        left_col = QVBoxLayout()
        preview_card = QFrame()
        preview_card.setObjectName("Card")
        pl = QVBoxLayout(preview_card)
        self.lbl_preview = _InteractivePortraitPreview(
            "Upload a JPG, JPEG, or PNG portrait\n(Then drag directly on the face or click a preset)"
        )
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setMinimumSize(360, 360)
        self.lbl_preview.setStyleSheet("background-color: #090e1a; border-radius: 8px; color: #94a3b8;")
        self.lbl_preview.dragged_pose.connect(self._on_preview_dragged)
        pl.addWidget(self.lbl_preview, 1)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.lbl_analysis = QLabel(self._backend_summary_text())
        self.lbl_analysis.setObjectName("MutedLabel")
        self.lbl_analysis.setWordWrap(True)
        pl.addWidget(self.progress)
        pl.addWidget(self.lbl_analysis)
        left_col.addWidget(preview_card, 3)

        self.lbl_anim_quality = QLabel("Tip: Pick a preset or drag on the portrait, confirm consent, then click 'Animate & Preview'.")
        self.lbl_anim_quality.setObjectName("MutedLabel")
        self.lbl_anim_quality.setWordWrap(True)
        left_col.addWidget(self.lbl_anim_quality)

        self.chk_consent = QCheckBox(
            "Consent Confirmed: Consented creative portrait only (never used for identity verification/liveness)."
        )
        left_col.addWidget(self.chk_consent)
        body.addLayout(left_col, 3)

        # Right column: Clean Easy Controls + Optional Advanced Timeline (NO horizontal scrollbar)
        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        ctrl_card.setFixedWidth(430)
        ctrl_outer = QVBoxLayout(ctrl_card)
        ctrl_outer.setContentsMargins(10, 10, 10, 10)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        ctrl_inner = QWidget()
        cl = QVBoxLayout(ctrl_inner)
        cl.setContentsMargins(4, 4, 8, 4)
        cl.setSpacing(10)

        # 1. One-Click Animation Presets
        preset_lbl = QLabel("1-Click Animation Presets")
        preset_lbl.setObjectName("SectionTitle")
        cl.addWidget(preset_lbl)

        preset_grid = QGridLayout()
        preset_grid.setSpacing(6)
        preset_names = list(ANIMATION_PRESETS.keys())
        for idx, pname in enumerate(preset_names):
            pbtn = QPushButton(pname)
            pbtn.clicked.connect(lambda _c=False, n=pname: self._apply_preset_and_optionally_render(n))
            preset_grid.addWidget(pbtn, idx // 2, idx % 2)
        cl.addLayout(preset_grid)

        # 2. Quick 1-Click Pose Buttons
        pose_lbl = QLabel("Quick 1-Click Pose & Reset")
        pose_lbl.setObjectName("SectionTitle")
        cl.addWidget(pose_lbl)

        pose_grid = QGridLayout()
        pose_grid.setSpacing(6)
        quick_poses = [
            ("Look Left", {"head_turn_deg": -10.0, "eye_gaze_x": -0.3}),
            ("Center", {"head_turn_deg": 0.0, "head_tilt_deg": 0.0, "eye_gaze_x": 0.0, "eye_gaze_y": 0.0}),
            ("Look Right", {"head_turn_deg": 10.0, "eye_gaze_x": 0.3}),
            ("Reset All", {"head_turn_deg": 0.0, "head_tilt_deg": 0.0, "eye_gaze_x": 0.0, "eye_gaze_y": 0.0, "blink": 0.0, "smile": 0.0, "mouth_open": 0.0, "expression_warmth": 0.0}),
            ("Tilt Left", {"head_tilt_deg": -7.0}),
            ("Tilt Right", {"head_tilt_deg": 7.0}),
            ("Blink", {"blink": 0.95}),
            ("Warm Smile", {"smile": 0.75, "expression_warmth": 0.15}),
        ]
        for idx, (label_txt, overrides) in enumerate(quick_poses):
            qbtn = QPushButton(label_txt)
            if label_txt == "Reset All":
                qbtn.setObjectName("DangerButton")
            qbtn.clicked.connect(lambda _c=False, ov=overrides: self._apply_quick_pose(ov))
            pose_grid.addWidget(qbtn, idx // 4, idx % 4)
        cl.addLayout(pose_grid)

        # 3. Easy Pose & Expression Sliders (auto-updates without needing Update KF)
        slider_hdr = QHBoxLayout()
        sl_lbl = QLabel("Easy Expression & 3D Pose Sliders")
        sl_lbl.setObjectName("SectionTitle")
        btn_loop_pose = QPushButton("Make Loop From Sliders")
        btn_loop_pose.setObjectName("PrimaryButton")
        btn_loop_pose.setToolTip("Automatically builds a smooth Neutral -> Current Sliders -> Neutral animation")
        btn_loop_pose.clicked.connect(self._build_loop_from_current_sliders)
        slider_hdr.addWidget(sl_lbl, 1)
        slider_hdr.addWidget(btn_loop_pose)
        cl.addLayout(slider_hdr)

        slider_defs = [
            ("head_turn_deg", "Head Turn (Left / Right)", -15, 15, 0, 1.0, "°"),
            ("head_tilt_deg", "Head Tilt", -12, 12, 0, 1.0, "°"),
            ("eye_gaze_x", "Eye Gaze (Left / Right)", -100, 100, 0, 0.01, ""),
            ("eye_gaze_y", "Eye Gaze (Up / Down)", -100, 100, 0, 0.01, ""),
            ("blink", "Eye Blink", 0, 100, 0, 0.01, ""),
            ("smile", "Smile", 0, 100, 0, 0.01, ""),
            ("mouth_open", "Mouth Open (Speech)", 0, 100, 0, 0.01, ""),
            ("expression_warmth", "Warmth", -50, 50, 0, 0.01, ""),
        ]
        sgrid = QGridLayout()
        sgrid.setVerticalSpacing(4)
        for r, (key, txt, smin, smax, sdef, scale, unit) in enumerate(slider_defs):
            lbl = QLabel(txt)
            val_lbl = QLabel(f"{sdef * scale:.2f}{unit}")
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(smin, smax)
            sl.setValue(sdef)
            sl.valueChanged.connect(lambda _v, k=key: self._on_slider_moved(k))
            self._sliders[key] = (sl, val_lbl, scale, unit)
            sgrid.addWidget(lbl, r * 2, 0)
            sgrid.addWidget(val_lbl, r * 2, 1)
            sgrid.addWidget(sl, r * 2 + 1, 0, 1, 2)
        cl.addLayout(sgrid)

        # 4. Output Settings (Duration / FPS / Quality)
        out_lbl = QLabel("Output Settings")
        out_lbl.setObjectName("SectionTitle")
        cl.addWidget(out_lbl)

        time_row = QHBoxLayout()
        self.spn_duration = QDoubleSpinBox()
        self.spn_duration.setRange(1.0, 10.0)
        self.spn_duration.setSingleStep(0.5)
        self.spn_duration.setValue(3.0)
        self.spn_fps = QSpinBox()
        self.spn_fps.setRange(10, 30)
        self.spn_fps.setValue(15)
        self.cmb_quality = QComboBox()
        self.cmb_quality.addItems(["480p (Fast)", "720p (Balanced)", "1080p (High)"])
        self.cmb_quality.setCurrentIndex(1)
        time_row.addWidget(QLabel("Sec:"))
        time_row.addWidget(self.spn_duration)
        time_row.addWidget(QLabel("FPS:"))
        time_row.addWidget(self.spn_fps)
        time_row.addWidget(self.cmb_quality, 1)
        cl.addLayout(time_row)

        self.chk_neural = QCheckBox("Use Neural LivePortrait Video Engine (Photorealistic 3D)")
        self.chk_neural.setChecked(True)
        cl.addWidget(self.chk_neural)

        lp_row = QHBoxLayout()
        self.lbl_lp_status = QLabel()
        self.lbl_lp_status.setObjectName("MutedLabel")
        self.lbl_lp_status.setWordWrap(True)
        self.btn_install_lp = QPushButton(f"Download Neural Pack (~{LIVEPORTRAIT_TOTAL_MB:.0f} MB)")
        self.btn_install_lp.clicked.connect(self._toggle_lp_download)
        lp_row.addWidget(self.lbl_lp_status, 1)
        lp_row.addWidget(self.btn_install_lp)
        cl.addLayout(lp_row)
        self._refresh_lp_engine_status()

        self.chk_gpu = QCheckBox("Use optional GPU acceleration if available (CPU default)")
        self.chk_gpu.stateChanged.connect(self._on_gpu_toggled)
        cl.addWidget(self.chk_gpu)

        # 5. Advanced Timeline (Collapsible via TabWidget)
        adv_tabs = QTabWidget()
        adv_tab = QWidget()
        al = QVBoxLayout(adv_tab)
        al.setSpacing(6)
        self.kf_list = QListWidget()
        self.kf_list.setMaximumHeight(110)
        self.kf_list.currentRowChanged.connect(self._on_kf_selected)
        al.addWidget(self.kf_list)

        kf_btns = QHBoxLayout()
        self.spn_kf_time = QDoubleSpinBox()
        self.spn_kf_time.setRange(0.0, 10.0)
        self.spn_kf_time.setSingleStep(0.25)
        btn_add_kf = QPushButton("Add KF")
        btn_add_kf.clicked.connect(self._add_keyframe)
        btn_del_kf = QPushButton("Remove")
        btn_del_kf.clicked.connect(self._remove_keyframe)
        kf_btns.addWidget(self.spn_kf_time)
        kf_btns.addWidget(btn_add_kf)
        kf_btns.addWidget(btn_del_kf)
        al.addLayout(kf_btns)
        adv_tabs.addTab(adv_tab, "Advanced Timeline Keyframes")
        cl.addWidget(adv_tabs)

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

    def _refresh_lp_engine_status(self) -> None:
        installed = is_liveportrait_installed()
        if installed:
            self.lbl_lp_status.setText("Neural Engine: Active (LivePortrait ONNX Ready)")
            self.btn_install_lp.setText("Installed")
            self.btn_install_lp.setEnabled(False)
            self.chk_neural.setEnabled(True)
        else:
            self.lbl_lp_status.setText("Neural Engine: Not downloaded yet (using Segmentation 3D Mesh)")
            self.btn_install_lp.setText(f"Download Neural Pack (~{LIVEPORTRAIT_TOTAL_MB:.0f} MB)")
            self.btn_install_lp.setEnabled(True)

    def _toggle_lp_download(self) -> None:
        if self._lp_download_worker and self._lp_download_worker.isRunning():
            self._lp_download_worker.cancel_event.set()
            self.btn_install_lp.setText("Cancelling...")
            return
        reply = QMessageBox.question(
            self,
            "Download Neural LivePortrait Pack",
            f"Download MIT-licensed FasterLivePortrait ONNX models (~{LIVEPORTRAIT_TOTAL_MB:.0f} MB total) "
            "from HuggingFace for photorealistic 3D video synthesis?",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self.progress.setValue(0)
        self.btn_install_lp.setText("Cancel Download")
        self._lp_download_worker = _LivePortraitDownloadWorker()
        self._lp_download_worker.progress.connect(self._on_lp_download_progress)
        self._lp_download_worker.finished_download.connect(self._on_lp_download_done)
        self._lp_download_worker.start()

    def _on_lp_download_progress(self, pct: int, msg: str) -> None:
        self.progress.setValue(pct)
        self.lbl_lp_status.setText(msg)

    def _on_lp_download_done(self, ok: bool, msg: str) -> None:
        self._refresh_lp_engine_status()
        self.lbl_analysis.setText(self._backend_summary_text())
        if ok:
            self.progress.setValue(100)
            QMessageBox.information(self, "Neural Engine Ready", msg)
        else:
            QMessageBox.warning(self, "Download Interrupted", msg)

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

    def _apply_preset_and_optionally_render(self, name: str) -> None:
        preset = ANIMATION_PRESETS.get(name)
        if not preset:
            return
        self._keyframes = [AnimationKeyframe(**vars(k)) for k in preset]
        self._sync_keyframe_list()
        if self._base_image is not None and self.chk_consent.isChecked():
            self._render_preview()

    def _apply_quick_pose(self, overrides: dict[str, float]) -> None:
        self._play_timer.stop()
        self._suppress_slider_sync = True
        for key, val in overrides.items():
            if key in self._sliders:
                sl, lbl, scale, unit = self._sliders[key]
                sl.setValue(int(round(val / scale)))
                lbl.setText(f"{val:.2f}{unit}")
        self._suppress_slider_sync = False
        self._auto_update_selected_keyframe()
        self._render_live_single_frame()

    def _on_preview_dragged(self, delta_turn: float, delta_tilt: float) -> None:
        if self._base_image is None:
            return
        self._play_timer.stop()
        turn_sl, turn_lbl, _, _ = self._sliders["head_turn_deg"]
        tilt_sl, tilt_lbl, _, _ = self._sliders["head_tilt_deg"]
        gaze_sl, gaze_lbl, gaze_scale, _ = self._sliders["eye_gaze_x"]

        new_turn = max(-15, min(15, turn_sl.value() + int(round(delta_turn))))
        new_tilt = max(-12, min(12, tilt_sl.value() + int(round(delta_tilt))))
        new_gaze = max(-100, min(100, int(round((new_turn / 15.0) * 60))))

        self._suppress_slider_sync = True
        turn_sl.setValue(new_turn)
        turn_lbl.setText(f"{new_turn:.2f}°")
        tilt_sl.setValue(new_tilt)
        tilt_lbl.setText(f"{new_tilt:.2f}°")
        gaze_sl.setValue(new_gaze)
        gaze_lbl.setText(f"{new_gaze * gaze_scale:.2f}")
        self._suppress_slider_sync = False

        self._auto_update_selected_keyframe()
        self._render_live_single_frame()

    def _build_loop_from_current_sliders(self) -> None:
        target = self._collect_slider_keyframe()
        neutral = AnimationKeyframe(time_sec=0.0)
        mid1 = AnimationKeyframe(**{**vars(target), "time_sec": 1.0})
        mid2 = AnimationKeyframe(**{**vars(target), "time_sec": 2.0, "blink": max(target.blink, 0.85)})
        end = AnimationKeyframe(time_sec=3.0)
        self._keyframes = [neutral, mid1, mid2, end]
        self._sync_keyframe_list()
        if self._base_image is not None and self.chk_consent.isChecked():
            self._render_preview()

    def _sync_keyframe_list(self) -> None:
        self._keyframes.sort(key=lambda k: k.time_sec)
        cur_row = max(0, self.kf_list.currentRow())
        self.kf_list.blockSignals(True)
        self.kf_list.clear()
        for k in self._keyframes:
            self.kf_list.addItem(
                f"t={k.time_sec:.2f}s | Turn {k.head_turn_deg:+.0f}° | Tilt {k.head_tilt_deg:+.0f}° | "
                f"Blink {k.blink:.1f} | Smile {k.smile:.1f} | Mouth {k.mouth_open:.1f}"
            )
        if self._keyframes:
            self.kf_list.setCurrentRow(min(cur_row, len(self._keyframes) - 1))
        self.kf_list.blockSignals(False)
        if self._keyframes:
            self._on_kf_selected(self.kf_list.currentRow())

    def _on_kf_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._keyframes):
            return
        kf = self._keyframes[row]
        self.spn_kf_time.setValue(kf.time_sec)
        self._suppress_slider_sync = True
        for key, (sl, lbl, scale, unit) in self._sliders.items():
            val = getattr(kf, key)
            sl.setValue(int(round(val / scale)))
            lbl.setText(f"{val:.2f}{unit}")
        self._suppress_slider_sync = False

    def _auto_update_selected_keyframe(self) -> None:
        row = self.kf_list.currentRow()
        if 0 <= row < len(self._keyframes):
            kf = self._collect_slider_keyframe()
            kf.time_sec = self._keyframes[row].time_sec
            self._keyframes[row] = kf
            item = self.kf_list.item(row)
            if item:
                item.setText(
                    f"t={kf.time_sec:.2f}s | Turn {kf.head_turn_deg:+.0f}° | Tilt {kf.head_tilt_deg:+.0f}° | "
                    f"Blink {kf.blink:.1f} | Smile {kf.smile:.1f} | Mouth {kf.mouth_open:.1f}"
                )

    def _render_live_single_frame(self) -> None:
        if self._base_image is not None and self._analysis is not None:
            preview_kf = self._collect_slider_keyframe()
            # Keep live drag/slider scrubbing instantaneous; full neural LivePortrait runs asynchronously on Generate
            fr = render_portrait_frame(
                self._base_image,
                self._analysis.regions,
                preview_kf,
                max_side=560,
                prefer_neural=False,
                prefer_gpu=self.chk_gpu.isChecked(),
            )
            self._display_pixmap(pil_to_qpixmap(fr))

    def _on_slider_moved(self, key: str) -> None:
        sl, lbl, scale, unit = self._sliders[key]
        val = sl.value() * scale
        lbl.setText(f"{val:.2f}{unit}")
        if self._suppress_slider_sync:
            return
        self._play_timer.stop()
        self._auto_update_selected_keyframe()
        self._render_live_single_frame()

    def _collect_slider_keyframe(self) -> AnimationKeyframe:
        vals = {k: sl.value() * scale for k, (sl, _lbl, scale, _u) in self._sliders.items()}
        return AnimationKeyframe(time_sec=self.spn_kf_time.value(), **vals).clamped()

    def _add_keyframe(self) -> None:
        self._keyframes.append(self._collect_slider_keyframe())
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
                "Please check 'Consent Confirmed' before generating an AI animation.",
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
            prefer_neural=self.chk_neural.isChecked(),
            prefer_gpu=self.chk_gpu.isChecked(),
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
            "Export Creative AI Portrait Video",
            str(default_dir / "portrait_video.mp4"),
            "MP4 Video (*.mp4);;Animated GIF (*.gif);;PNG Sequence Folder (*)",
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
        if self._lp_download_worker and self._lp_download_worker.isRunning():
            self._lp_download_worker.cancel_event.set()
            self._lp_download_worker.wait(3000)
        if self._render_worker and self._render_worker.isRunning():
            self._render_worker.wait(5000)
