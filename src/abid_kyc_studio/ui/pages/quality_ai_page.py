"""Local Offline CPU AI Image Quality & Benchmarking page."""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from abid_kyc_studio.core.config import ConfigManager
from abid_kyc_studio.core.logger import get_log_manager
from abid_kyc_studio.imaging.quality_ai import (
    BenchmarkResult,
    QualityReport,
    analyze_image_quality,
    benchmark_local_ai,
    unload_cached_models,
)
from abid_kyc_studio.ui.pages.image_studio_page import pil_to_qpixmap


class _QualityWorker(QThread):
    finished_report = Signal(object)

    def __init__(
        self,
        image: Image.Image,
        min_w: int,
        min_h: int,
        blur_thr: float,
        low_ram: bool,
        threads: int,
    ) -> None:
        super().__init__()
        self.image = image
        self.min_w = min_w
        self.min_h = min_h
        self.blur_thr = blur_thr
        self.low_ram = low_ram
        self.threads = threads

    def run(self) -> None:
        report = analyze_image_quality(
            self.image,
            min_width=self.min_w,
            min_height=self.min_h,
            blur_threshold=self.blur_thr,
            low_ram_mode=self.low_ram,
            max_inference_threads=self.threads,
        )
        self.finished_report.emit(report)


class _BenchmarkWorker(QThread):
    finished_benchmark = Signal(object)

    def __init__(self, image: Image.Image | None, low_ram: bool, threads: int) -> None:
        super().__init__()
        self.image = image
        self.low_ram = low_ram
        self.threads = threads

    def run(self) -> None:
        res = benchmark_local_ai(
            self.image,
            iterations=3,
            low_ram_mode=self.low_ram,
            max_inference_threads=self.threads,
        )
        self.finished_benchmark.emit(res)


class QualityAIPage(QWidget):
    """Local OpenCV/MediaPipe/ONNX CPU image quality advisor & benchmark."""

    def __init__(self, config_mgr: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.config_mgr = config_mgr
        self.log = get_log_manager().get_logger("ai")
        self._current_image: Image.Image | None = None
        self._worker: _QualityWorker | None = None
        self._bench_worker: _BenchmarkWorker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(14)

        top = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Image Quality AI (Offline CPU-Only)")
        title.setObjectName("PageTitle")
        sub = QLabel(
            "Runs locally on CPU (no GPU or internet required) with lazy model loading for low-RAM PCs"
        )
        sub.setObjectName("MutedLabel")
        title_box.addWidget(title)
        title_box.addWidget(sub)

        btn_open = QPushButton("Load Image to Analyze")
        btn_open.setObjectName("PrimaryButton")
        btn_open.clicked.connect(self._browse)

        self.btn_reanalyze = QPushButton("Re-run Analysis")
        self.btn_reanalyze.setEnabled(False)
        self.btn_reanalyze.clicked.connect(self._run_analysis)

        self.btn_benchmark = QPushButton("Benchmark CPU / RAM")
        self.btn_benchmark.clicked.connect(self._run_benchmark)

        btn_unload = QPushButton("Free AI RAM")
        btn_unload.clicked.connect(self._unload_models)

        top.addLayout(title_box)
        top.addStretch()
        top.addWidget(btn_open)
        top.addWidget(self.btn_reanalyze)
        top.addWidget(self.btn_benchmark)
        top.addWidget(btn_unload)
        root.addLayout(top)

        body = QHBoxLayout()
        body.setSpacing(16)

        preview_card = QFrame()
        preview_card.setObjectName("Card")
        pl = QVBoxLayout(preview_card)
        self.lbl_preview = QLabel("Load an image or send one from Image Studio.")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setMinimumSize(360, 360)
        self.lbl_preview.setStyleSheet("background-color: #090e1a; border-radius: 8px; color: #94a3b8;")
        pl.addWidget(self.lbl_preview)
        body.addWidget(preview_card, 2)

        metrics_card = QFrame()
        metrics_card.setObjectName("Card")
        ml = QVBoxLayout(metrics_card)
        ml.setContentsMargins(16, 16, 16, 16)
        ml.setSpacing(10)

        self.lbl_score = QLabel("Quality Score: —")
        self.lbl_score.setStyleSheet("font-size: 18pt; font-weight: 700; color: #38bdf8;")
        ml.addWidget(self.lbl_score)

        self.lbl_details = QLabel("Run an analysis to view blur, lighting, resolution, and face guidance metrics.")
        self.lbl_details.setWordWrap(True)
        ml.addWidget(self.lbl_details)

        self.lbl_benchmark = QLabel("CPU/RAM Benchmark: Click 'Benchmark CPU / RAM' to measure local inference speed.")
        self.lbl_benchmark.setObjectName("MutedLabel")
        self.lbl_benchmark.setWordWrap(True)
        ml.addWidget(self.lbl_benchmark)

        rec_lbl = QLabel("Guidance & Recommendations")
        rec_lbl.setObjectName("SectionTitle")
        ml.addWidget(rec_lbl)

        self.rec_list = QListWidget()
        ml.addWidget(self.rec_list, 1)

        body.addWidget(metrics_card, 2)
        root.addLayout(body, 1)

    def _browse(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Image", str(Path.home()), "Images (*.jpg *.jpeg *.png)")
        if not file_path:
            return
        try:
            with Image.open(file_path) as im:
                self.analyze_pil_image(im.convert("RGB"))
        except Exception as exc:
            QMessageBox.critical(self, "Open Image Error", str(exc))

    def analyze_pil_image(self, image: Image.Image) -> None:
        self._current_image = image.copy()
        self.btn_reanalyze.setEnabled(True)
        self._run_analysis()

    def _run_analysis(self) -> None:
        if self._current_image is None or (self._worker and self._worker.isRunning()):
            return
        self.lbl_score.setText("Analyzing locally (CPU)...")
        cfg = self.config_mgr.config
        self._worker = _QualityWorker(
            self._current_image,
            cfg.min_recommended_width,
            cfg.min_recommended_height,
            cfg.blur_threshold,
            cfg.low_ram_mode,
            cfg.max_inference_threads,
        )
        self._worker.finished_report.connect(self._display_report)
        self._worker.start()

    def _display_report(self, report: QualityReport) -> None:
        color = "#10b981" if report.overall_score >= 80 else ("#f59e0b" if report.overall_score >= 55 else "#ef4444")
        self.lbl_score.setStyleSheet(f"font-size: 18pt; font-weight: 700; color: {color};")
        self.lbl_score.setText(f"Score: {report.overall_score}/100 ({report.grade})")

        note_line = f"\nModel Note: {report.optional_model_note}" if report.optional_model_note else ""
        self.lbl_details.setText(
            f"Active Engines: {', '.join(report.active_backends)}  |  Speed: {report.processing_ms:.1f} ms\n"
            f"Resolution: {report.width} × {report.height} px ({report.megapixels:.2f} MP) — {report.resolution_status}\n"
            f"Sharpness (Laplacian Var): {report.blur_variance:.1f} — {'Blurry' if report.is_blurry else 'Sharp'}\n"
            f"Lighting: {report.lighting_status} (Mean Lum {report.mean_luminance:.1f}, Std {report.contrast_std:.1f})\n"
            f"Framing / Centering: {report.centering_status} (dx={report.centering_offset_x:+.2f}, dy={report.centering_offset_y:+.2f})\n"
            f"Face Guidance: {report.face_guidance}"
            f"{note_line}"
        )

        self.rec_list.clear()
        for rec in report.recommendations:
            self.rec_list.addItem(f"• {rec}")

        if self._current_image is not None:
            pix = pil_to_qpixmap(self._current_image)
            if report.face_box is not None:
                painter = QPainter(pix)
                pen = QPen(QColor("#38bdf8"), max(2, pix.width() // 180))
                painter.setPen(pen)
                bx = int(report.face_box.x * pix.width())
                by = int(report.face_box.y * pix.height())
                bw = int(report.face_box.width * pix.width())
                bh = int(report.face_box.height * pix.height())
                painter.drawRect(bx, by, bw, bh)
                painter.end()
            scaled = pix.scaled(
                max(180, self.lbl_preview.width() - 10),
                max(180, self.lbl_preview.height() - 10),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.lbl_preview.setPixmap(scaled)

        self.log.info(
            "Local quality analysis finished in %.1f ms: score=%d (%s)",
            report.processing_ms,
            report.overall_score,
            report.grade,
        )

    def _run_benchmark(self) -> None:
        if self._bench_worker and self._bench_worker.isRunning():
            return
        self.btn_benchmark.setEnabled(False)
        self.lbl_benchmark.setText("Running 3-iteration CPU & RAM benchmark...")
        cfg = self.config_mgr.config
        self._bench_worker = _BenchmarkWorker(
            self._current_image,
            cfg.low_ram_mode,
            cfg.max_inference_threads,
        )
        self._bench_worker.finished_benchmark.connect(self._on_benchmark_done)
        self._bench_worker.start()

    def _on_benchmark_done(self, res: BenchmarkResult) -> None:
        self.btn_benchmark.setEnabled(True)
        self.lbl_benchmark.setText(
            f"Benchmark ({res.iterations} runs, {res.execution_provider}):\n"
            f"Avg Latency: {res.avg_latency_ms:.1f} ms ({res.throughput_fps:.1f} img/s)  |  "
            f"Avg CPU: {res.cpu_percent_avg:.1f}%\n"
            f"Process RAM: {res.ram_after_mb:.1f} MB (+{res.ram_delta_mb:.1f} MB)  |  "
            f"Host RAM: {res.total_system_ram_mb / 1024:.1f} GB ({res.ram_tier})  |  "
            f"Lazy Models in RAM: {res.loaded_models_count}"
        )

    def _unload_models(self) -> None:
        freed = unload_cached_models()
        QMessageBox.information(
            self,
            "Memory Freed",
            f"Unloaded {freed} lazily cached AI model(s) from RAM.",
        )

    def shutdown(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.wait(5000)
        if self._bench_worker and self._bench_worker.isRunning():
            self._bench_worker.wait(5000)
