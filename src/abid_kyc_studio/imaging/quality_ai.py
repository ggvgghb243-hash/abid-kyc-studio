"""Local CPU-only AI image quality analysis engine with lazy model loading and benchmarking."""
from __future__ import annotations

import ctypes
import gc
import os
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from abid_kyc_studio.core.constants import get_bundle_dir, get_models_dir
from abid_kyc_studio.core.system_info import get_process_memory_mb, get_system_memory_status
from abid_kyc_studio.imaging.model_manager import LocalModelManager

_IMPORT_ERRORS: dict[str, str] = {}

try:
    import cv2  # type: ignore
except Exception as exc:
    cv2 = None
    _IMPORT_ERRORS["opencv"] = repr(exc)

try:
    import mediapipe as mp  # type: ignore
except Exception as exc:
    mp = None
    _IMPORT_ERRORS["mediapipe"] = repr(exc)

try:
    import onnxruntime as ort  # type: ignore
except Exception as exc:
    ort = None
    _IMPORT_ERRORS["onnxruntime"] = repr(exc)


@dataclass(frozen=True)
class FaceDetectionBox:
    """Normalized face bounding box [0..1]."""

    x: float
    y: float
    width: float
    height: float
    confidence: float
    backend: str


@dataclass
class QualityReport:
    """Comprehensive offline local quality assessment report."""

    overall_score: int
    grade: str
    width: int
    height: int
    megapixels: float
    blur_variance: float
    is_blurry: bool
    mean_luminance: float
    contrast_std: float
    underexposed_ratio: float
    overexposed_ratio: float
    lighting_status: str
    resolution_status: str
    centering_offset_x: float
    centering_offset_y: float
    centering_status: str
    face_detected: bool
    face_box: FaceDetectionBox | None
    face_guidance: str
    processing_ms: float = 0.0
    optional_model_note: str = ""
    active_backends: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class BenchmarkResult:
    """CPU, RAM, and speed benchmark snapshot for local AI inference."""

    iterations: int
    avg_latency_ms: float
    throughput_fps: float
    cpu_percent_avg: float
    ram_before_mb: float
    ram_after_mb: float
    ram_delta_mb: float
    total_system_ram_mb: int
    ram_tier: str
    execution_provider: str
    loaded_models_count: int
    active_backends: list[str]


class _LazyModelCache:
    """Thread-conscious lazy cache that keeps AI RAM usage at 0 MB until needed."""

    def __init__(self) -> None:
        self.onnx_sessions: dict[str, Any] = {}
        self.haar_classifier: Any | None = None
        self.mediapipe_detector: Any | None = None

    def get_haar_classifier(self) -> Any | None:
        if cv2 is None:
            return None
        if self.haar_classifier is None:
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if cascade_path.exists():
                clf = cv2.CascadeClassifier(str(cascade_path))
                if not clf.empty():
                    self.haar_classifier = clf
        return self.haar_classifier

    def get_mediapipe_detector(self) -> Any | None:
        if mp is None:
            return None
        if self.mediapipe_detector is not None:
            return self.mediapipe_detector

        # Modern MediaPipe Tasks FaceLandmarker (mediapipe >= 0.10.30 / 1.x)
        task_candidates = [
            get_models_dir() / "face_landmarker.task",
            get_bundle_dir() / "assets" / "models" / "face_landmarker.task",
        ]
        task_file = next((p for p in task_candidates if p.exists()), None)
        if task_file is not None and hasattr(mp, "tasks"):
            try:
                from mediapipe.tasks import python as mp_python  # type: ignore
                from mediapipe.tasks.python import vision as mp_vision  # type: ignore

                opts = mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(task_file)),
                    num_faces=1,
                )
                self.mediapipe_detector = ("tasks", mp_vision.FaceLandmarker.create_from_options(opts))
                return self.mediapipe_detector
            except Exception:
                pass

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
            self.mediapipe_detector = (
                "solutions",
                mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5),
            )
            return self.mediapipe_detector
        return None

    def get_onnx_session(self, model_path: Path, max_threads: int = 2) -> Any | None:
        if ort is None or not model_path.exists():
            return None
        key = str(model_path)
        if key not in self.onnx_sessions:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, min(4, max_threads))
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.onnx_sessions[key] = ort.InferenceSession(
                key,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        return self.onnx_sessions[key]

    def loaded_count(self) -> int:
        return (
            len(self.onnx_sessions)
            + (1 if self.haar_classifier is not None else 0)
            + (1 if self.mediapipe_detector is not None else 0)
        )

    def unload_all(self) -> int:
        count = self.loaded_count()
        self.onnx_sessions.clear()
        self.haar_classifier = None
        if self.mediapipe_detector is not None:
            try:
                det_obj = self.mediapipe_detector[1] if isinstance(self.mediapipe_detector, tuple) else self.mediapipe_detector
                det_obj.close()
            except Exception:
                pass
            self.mediapipe_detector = None
        gc.collect()
        return count


_MODEL_CACHE = _LazyModelCache()


def get_loaded_model_count() -> int:
    """Return number of lazily loaded local AI models currently in RAM."""
    return _MODEL_CACHE.loaded_count()


def unload_cached_models() -> int:
    """Release lazily loaded AI models from memory (helpful on 4 GB RAM PCs)."""
    try:
        from abid_kyc_studio.portrait_studio.liveportrait_engine import get_liveportrait_engine

        get_liveportrait_engine().clear_cache()
    except Exception:
        pass
    try:
        from abid_kyc_studio.portrait_studio.animator import _SEG_CACHE

        _SEG_CACHE.clear()
    except Exception:
        pass
    return _MODEL_CACHE.unload_all()


def get_ai_engine_status() -> dict[str, bool]:
    """Return availability flags for local AI/CV components."""
    return {
        "opencv": cv2 is not None,
        "mediapipe": mp is not None,
        "onnxruntime": ort is not None,
    }


def get_ai_import_errors() -> dict[str, str]:
    """Return diagnostic import error details for any unavailable AI module."""
    return dict(_IMPORT_ERRORS)


def _compute_laplacian_variance(gray: np.ndarray) -> float:
    if cv2 is not None:
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    padded = np.pad(gray.astype(np.float64), 1, mode="edge")
    lap = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * padded[1:-1, 1:-1]
    )
    return float(np.var(lap))


def _detect_face_mediapipe(rgb: np.ndarray) -> FaceDetectionBox | None:
    detector = _MODEL_CACHE.get_mediapipe_detector()
    if detector is None:
        return None
    try:
        kind, det_obj = detector if isinstance(detector, tuple) else ("solutions", detector)
        if kind == "tasks":
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = det_obj.detect(mp_img)
            if not res or not res.face_landmarks:
                return None
            lms = res.face_landmarks[0]
            xs = [float(p.x) for p in lms]
            ys = [float(p.y) for p in lms]
            min_x, max_x = max(0.0, min(xs)), min(1.0, max(xs))
            min_y, max_y = max(0.0, min(ys)), min(1.0, max(ys))
            return FaceDetectionBox(
                x=min_x,
                y=min_y,
                width=max(0.02, max_x - min_x),
                height=max(0.02, max_y - min_y),
                confidence=0.92,
                backend="MediaPipe 3D CPU",
            )

        res = det_obj.process(rgb)
        if not res or not res.detections:
            return None
        det = max(res.detections, key=lambda d: d.score[0] if d.score else 0.0)
        box = det.location_data.relative_bounding_box
        conf = float(det.score[0]) if det.score else 0.5
        return FaceDetectionBox(
            x=max(0.0, float(box.xmin)),
            y=max(0.0, float(box.ymin)),
            width=min(1.0, float(box.width)),
            height=min(1.0, float(box.height)),
            confidence=conf,
            backend="MediaPipe CPU",
        )
    except Exception:
        return None


def _detect_face_onnx(rgb: np.ndarray, max_threads: int = 2) -> tuple[FaceDetectionBox | None, str]:
    """Run local ONNX Runtime CPU face inference on cached models without downloading."""
    if ort is None or cv2 is None:
        return None, "ONNX Runtime CPU inactive; using bundled OpenCV/NumPy fallback."

    onnx_files = LocalModelManager().get_available_onnx_paths()
    if not onnx_files:
        return None, "Optional ONNX model not cached locally (using bundled CPU detector)."

    try:
        session = _MODEL_CACHE.get_onnx_session(onnx_files[0], max_threads=max_threads)
        if session is None:
            return None, "Unable to initialize ONNX CPU session."
        input_meta = session.get_inputs()[0]
        shape = input_meta.shape
        if len(shape) != 4:
            return None, f"Loaded custom ONNX model ({onnx_files[0].name})."
        target_h = int(shape[2]) if isinstance(shape[2], int) else 240
        target_w = int(shape[3]) if isinstance(shape[3], int) else 320
        resized = cv2.resize(rgb, (target_w, target_h)).astype(np.float32)
        blob = np.transpose((resized - 127.0) / 128.0, (2, 0, 1))[None, ...]
        outputs = session.run(None, {input_meta.name: blob})
        if len(outputs) >= 2:
            scores = np.squeeze(outputs[0])
            boxes = np.squeeze(outputs[1])
            if scores.ndim == 2 and boxes.ndim == 2 and scores.shape[1] >= 2:
                best_idx = int(np.argmax(scores[:, 1]))
                best_conf = float(scores[best_idx, 1])
                if best_conf >= 0.65:
                    x1, y1, x2, y2 = boxes[best_idx]
                    return (
                        FaceDetectionBox(
                            x=float(max(0.0, x1)),
                            y=float(max(0.0, y1)),
                            width=float(max(0.0, min(1.0, x2 - x1))),
                            height=float(max(0.0, min(1.0, y2 - y1))),
                            confidence=best_conf,
                            backend="ONNX Runtime CPU",
                        ),
                        f"ONNX Runtime CPU active ({onnx_files[0].name}).",
                    )
        return None, f"ONNX Runtime CPU checked ({onnx_files[0].name})."
    except Exception as exc:
        return None, f"Optional ONNX model skipped cleanly ({exc})."


def _detect_face_opencv_haar(gray: np.ndarray) -> FaceDetectionBox | None:
    classifier = _MODEL_CACHE.get_haar_classifier()
    if classifier is None:
        return None
    try:
        h, w = gray.shape[:2]
        min_dim = max(30, min(w, h) // 10)
        faces = classifier.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_dim, min_dim))
        if len(faces) == 0:
            return None
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        return FaceDetectionBox(
            x=float(x / w),
            y=float(y / h),
            width=float(fw / w),
            height=float(fh / h),
            confidence=0.75,
            backend="OpenCV Haar CPU",
        )
    except Exception:
        return None


def _downscale_for_low_ram(image: Image.Image, max_side: int = 960) -> Image.Image:
    w, h = image.size
    if max(w, h) <= max_side:
        return image
    scale = max_side / float(max(w, h))
    return image.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.Resampling.BILINEAR)


def analyze_image_quality(
    image: Image.Image,
    min_width: int = 800,
    min_height: int = 600,
    blur_threshold: float = 90.0,
    low_ram_mode: bool = True,
    max_inference_threads: int = 2,
) -> QualityReport:
    """Run deterministic offline CPU-only quality analysis on a PIL RGB image."""
    t_start = time.perf_counter()
    rgb_full = image.convert("RGB")
    orig_w, orig_h = rgb_full.size
    megapixels = (orig_w * orig_h) / 1_000_000.0

    work_img = _downscale_for_low_ram(rgb_full, max_side=960) if low_ram_mode else rgb_full
    rgb = np.asarray(work_img, dtype=np.uint8)
    h, w = rgb.shape[:2]

    if cv2 is not None:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = np.dot(rgb[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)

    # 1. Blur score
    blur_var = _compute_laplacian_variance(gray)
    is_blurry = blur_var < blur_threshold

    # 2. Lighting analysis
    mean_lum = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    under_ratio = float(np.mean(gray < 20))
    over_ratio = float(np.mean(gray > 240))

    recommendations: list[str] = []
    if mean_lum < 55:
        lighting_status = "Too Dark (Underexposed)"
        recommendations.append("Increase lighting or adjust exposure/brightness slightly upward.")
    elif mean_lum > 210 or over_ratio > 0.25:
        lighting_status = "Too Bright / Glare Detected"
        recommendations.append("Reduce direct glare or lower exposure to preserve document/subject detail.")
    elif contrast_std < 28:
        lighting_status = "Low Contrast / Flat"
        recommendations.append("Improve lighting contrast so text and edges remain crisp.")
    else:
        lighting_status = "Balanced"

    if is_blurry:
        recommendations.append(
            f"Image sharpness is low (Laplacian variance {blur_var:.1f} < {blur_threshold:.0f}). Use a sharper source photo."
        )

    # 3. Resolution check (evaluated against original image dimensions)
    if orig_w >= min_width and orig_h >= min_height:
        resolution_status = "Pass"
    elif orig_w >= 600 and orig_h >= 400:
        resolution_status = "Borderline (Below Recommended)"
        recommendations.append(
            f"Recommended minimum resolution is {min_width}×{min_height} px (current: {orig_w}×{orig_h})."
        )
    else:
        resolution_status = "Too Low"
        recommendations.append(
            f"Resolution {orig_w}×{orig_h} is too low; capture at least {min_width}×{min_height} px."
        )

    # 4. Lazy CPU-only local AI face guidance (MediaPipe -> ONNX CPU -> OpenCV Haar)
    active_backends: list[str] = []
    if cv2 is not None:
        active_backends.append("OpenCV CPU")
    if mp is not None:
        active_backends.append("MediaPipe CPU")
    if ort is not None:
        active_backends.append("ONNX Runtime CPU")
    if not active_backends:
        active_backends.append("NumPy CPU Core")

    face_box = _detect_face_mediapipe(rgb)
    optional_note = ""
    if face_box is None:
        onnx_box, optional_note = _detect_face_onnx(rgb, max_threads=max_inference_threads)
        face_box = onnx_box or _detect_face_opencv_haar(gray)

    if face_box is not None:
        cx = face_box.x + face_box.width / 2.0
        cy = face_box.y + face_box.height / 2.0
        dx = cx - 0.5
        dy = cy - 0.5
        area_ratio = face_box.width * face_box.height

        hints: list[str] = []
        if abs(dx) > 0.14:
            hints.append("shift framing right" if dx < 0 else "shift framing left")
        if abs(dy) > 0.16:
            hints.append("shift framing down" if dy < 0 else "shift framing up")
        if area_ratio < 0.04:
            hints.append("crop/zoom slightly closer for better visibility")
        elif area_ratio > 0.55:
            hints.append("leave more margin around the subject")

        if hints:
            face_guidance = f"Detected via {face_box.backend}: " + ", ".join(hints).capitalize() + "."
            recommendations.append(face_guidance)
        else:
            face_guidance = (
                f"Well-positioned and clearly visible ({face_box.backend}, {face_box.confidence * 100:.0f}% conf)."
            )
        centering_status = "Centered" if (abs(dx) <= 0.14 and abs(dy) <= 0.16) else "Off-Center"
    else:
        grad_x = np.abs(np.diff(gray.astype(np.float32), axis=1))
        total_energy = float(np.sum(grad_x))
        if total_energy > 1e-3:
            ys, xs = np.mgrid[0:h, 0 : w - 1]
            cx = float(np.sum(xs * grad_x) / total_energy) / max(1, w)
            cy = float(np.sum(ys * grad_x) / total_energy) / max(1, h)
            dx = cx - 0.5
            dy = cy - 0.5
        else:
            dx, dy = 0.0, 0.0

        centering_status = "Balanced Framing" if (abs(dx) <= 0.16 and abs(dy) <= 0.16) else "Content Off-Center"
        face_guidance = (
            "No face bounding box detected (expected for back-of-ID / pure document shots, or improve subject visibility)."
        )

    # 5. Composite Quality Score (0..100)
    score = 100.0
    if is_blurry:
        deficit = min(1.0, (blur_threshold - blur_var) / max(1.0, blur_threshold))
        score -= 35.0 * deficit
    if mean_lum < 55:
        score -= min(25.0, (55.0 - mean_lum) * 0.6)
    elif mean_lum > 210:
        score -= min(25.0, (mean_lum - 210.0) * 0.6)
    if contrast_std < 28:
        score -= 12.0
    if orig_w < min_width or orig_h < min_height:
        score -= 18.0 if (orig_w < 600 or orig_h < 400) else 8.0
    if abs(dx) > 0.16 or abs(dy) > 0.16:
        score -= 8.0

    final_score = int(max(0, min(100, round(score))))
    if final_score >= 85:
        grade = "Excellent"
    elif final_score >= 70:
        grade = "Good"
    elif final_score >= 50:
        grade = "Needs Adjustment"
    else:
        grade = "Poor"

    if not recommendations:
        recommendations.append("Image quality meets all local resolution, sharpness, and lighting checks.")

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return QualityReport(
        overall_score=final_score,
        grade=grade,
        width=orig_w,
        height=orig_h,
        megapixels=megapixels,
        blur_variance=blur_var,
        is_blurry=is_blurry,
        mean_luminance=mean_lum,
        contrast_std=contrast_std,
        underexposed_ratio=under_ratio,
        overexposed_ratio=over_ratio,
        lighting_status=lighting_status,
        resolution_status=resolution_status,
        centering_offset_x=dx,
        centering_offset_y=dy,
        centering_status=centering_status,
        face_detected=face_box is not None,
        face_box=face_box,
        face_guidance=face_guidance,
        processing_ms=elapsed_ms,
        optional_model_note=optional_note,
        active_backends=active_backends,
        recommendations=recommendations,
    )


def _get_process_cpu_seconds() -> float:
    """Return cumulative process user+kernel CPU seconds using Win32 GetProcessTimes or process_time."""
    if platform.system() == "Windows":
        try:
            class _FILETIME(ctypes.Structure):
                _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]

            c_t, e_t, k_t, u_t = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
            h_proc = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
            if ctypes.windll.kernel32.GetProcessTimes(  # type: ignore[attr-defined]
                h_proc, ctypes.byref(c_t), ctypes.byref(e_t), ctypes.byref(k_t), ctypes.byref(u_t)
            ):
                k_100ns = (k_t.dwHighDateTime << 32) | k_t.dwLowDateTime
                u_100ns = (u_t.dwHighDateTime << 32) | u_t.dwLowDateTime
                return (k_100ns + u_100ns) / 10_000_000.0
        except Exception:
            pass
    return time.process_time()


def benchmark_local_ai(
    image: Image.Image | None = None,
    iterations: int = 3,
    low_ram_mode: bool = True,
    max_inference_threads: int = 2,
) -> BenchmarkResult:
    """Benchmark CPU utilization, RAM footprint, and speed of local offline AI inference."""
    iters = max(1, min(10, iterations))
    if image is None:
        arr = np.full((720, 960, 3), 160, dtype=np.uint8)
        arr[120:600, 200:760] = 75
        sample = Image.fromarray(arr, mode="RGB")
    else:
        sample = image

    ram_before = get_process_memory_mb()
    cpu_before = _get_process_cpu_seconds()
    wall_start = time.perf_counter()

    last_report: QualityReport | None = None
    for _ in range(iters):
        last_report = analyze_image_quality(
            sample,
            low_ram_mode=low_ram_mode,
            max_inference_threads=max_inference_threads,
        )

    wall_elapsed = max(1e-6, time.perf_counter() - wall_start)
    cpu_elapsed = max(0.0, _get_process_cpu_seconds() - cpu_before)
    ram_after = get_process_memory_mb()
    cpus = max(1, os.cpu_count() or 2)
    cpu_pct = min(100.0, (cpu_elapsed / (wall_elapsed * cpus)) * 100.0)

    avg_ms = (wall_elapsed * 1000.0) / iters
    fps = iters / wall_elapsed
    mem_status = get_system_memory_status()

    return BenchmarkResult(
        iterations=iters,
        avg_latency_ms=avg_ms,
        throughput_fps=fps,
        cpu_percent_avg=cpu_pct,
        ram_before_mb=ram_before,
        ram_after_mb=ram_after,
        ram_delta_mb=max(0.0, ram_after - ram_before),
        total_system_ram_mb=mem_status.total_ram_mb,
        ram_tier=mem_status.tier_label,
        execution_provider="CPUExecutionProvider (No GPU Required)",
        loaded_models_count=get_loaded_model_count(),
        active_backends=last_report.active_backends if last_report else ["CPU"],
    )
