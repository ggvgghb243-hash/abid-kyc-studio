"""Local AI image quality analysis engine (OpenCV, MediaPipe, ONNX Runtime)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from abid_kyc_studio.core.constants import get_models_dir

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

try:
    import mediapipe as mp  # type: ignore
except ImportError:
    mp = None

try:
    import onnxruntime as ort  # type: ignore
except ImportError:
    ort = None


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
    """Comprehensive local quality assessment report."""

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
    active_backends: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)


def get_ai_engine_status() -> dict[str, bool]:
    """Return availability flags for local AI/CV components."""
    return {
        "opencv": cv2 is not None,
        "mediapipe": mp is not None,
        "onnxruntime": ort is not None,
    }


def _compute_laplacian_variance(gray: np.ndarray) -> float:
    if cv2 is not None:
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Pure NumPy 3x3 discrete Laplacian fallback when OpenCV is unavailable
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
    if mp is None or not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_detection"):
        return None
    try:
        with mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5) as detector:
            res = detector.process(rgb)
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
                backend="MediaPipe",
            )
    except Exception:
        return None


def _detect_face_onnx(rgb: np.ndarray) -> FaceDetectionBox | None:
    """Use a local ONNX face detector if present in the models folder (optional)."""
    if ort is None or cv2 is None:
        return None
    models_dir = get_models_dir()
    onnx_files = sorted(models_dir.glob("*.onnx"))
    if not onnx_files:
        return None
    try:
        session = ort.InferenceSession(str(onnx_files[0]), providers=["CPUExecutionProvider"])
        input_meta = session.get_inputs()[0]
        shape = input_meta.shape
        if len(shape) != 4:
            return None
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
                    return FaceDetectionBox(
                        x=float(max(0.0, x1)),
                        y=float(max(0.0, y1)),
                        width=float(max(0.0, min(1.0, x2 - x1))),
                        height=float(max(0.0, min(1.0, y2 - y1))),
                        confidence=best_conf,
                        backend="ONNX Runtime",
                    )
    except Exception:
        return None
    return None


def _detect_face_opencv_haar(gray: np.ndarray) -> FaceDetectionBox | None:
    if cv2 is None:
        return None
    try:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if not cascade_path.exists():
            return None
        classifier = cv2.CascadeClassifier(str(cascade_path))
        if classifier.empty():
            return None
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
            backend="OpenCV Haar",
        )
    except Exception:
        return None


def analyze_image_quality(
    image: Image.Image,
    min_width: int = 800,
    min_height: int = 600,
    blur_threshold: float = 90.0,
) -> QualityReport:
    """Run deterministic local quality analysis on a PIL RGB image."""
    rgb_img = image.convert("RGB")
    rgb = np.asarray(rgb_img, dtype=np.uint8)
    h, w = rgb.shape[:2]
    megapixels = (w * h) / 1_000_000.0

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

    # 3. Resolution check
    if w >= min_width and h >= min_height:
        resolution_status = "Pass"
    elif w >= 600 and h >= 400:
        resolution_status = "Borderline (Below Recommended)"
        recommendations.append(f"Recommended minimum resolution is {min_width}×{min_height} px (current: {w}×{h}).")
    else:
        resolution_status = "Too Low"
        recommendations.append(f"Resolution {w}×{h} is too low; capture at least {min_width}×{min_height} px.")

    # 4. Local AI face guidance (MediaPipe -> ONNX -> OpenCV Haar)
    active_backends: list[str] = []
    if cv2 is not None:
        active_backends.append("OpenCV")
    if mp is not None:
        active_backends.append("MediaPipe")
    if ort is not None:
        active_backends.append("ONNX Runtime")
    if not active_backends:
        active_backends.append("NumPy Core")

    face_box = _detect_face_mediapipe(rgb) or _detect_face_onnx(rgb) or _detect_face_opencv_haar(gray)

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
            face_guidance = f"Well-positioned and clearly visible ({face_box.backend}, {face_box.confidence * 100:.0f}% conf)."
        centering_status = "Centered" if (abs(dx) <= 0.14 and abs(dy) <= 0.16) else "Off-Center"
    else:
        # Image-level gradient/luminance centroid centering check for documents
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
        face_guidance = "No face bounding box detected (expected for back-of-ID / pure document shots, or improve subject visibility)."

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
    if w < min_width or h < min_height:
        score -= 18.0 if (w < 600 or h < 400) else 8.0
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

    return QualityReport(
        overall_score=final_score,
        grade=grade,
        width=w,
        height=h,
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
        active_backends=active_backends,
        recommendations=recommendations,
    )
