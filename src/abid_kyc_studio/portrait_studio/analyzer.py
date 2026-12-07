"""Single-image portrait detection, 478-landmark 3D extraction, head orientation, and readiness analysis."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from abid_kyc_studio.core.constants import get_bundle_dir, get_models_dir
from abid_kyc_studio.imaging.quality_ai import QualityReport, analyze_image_quality

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

try:
    import mediapipe as mp  # type: ignore
    from mediapipe.tasks import python as mp_python  # type: ignore
    from mediapipe.tasks.python import vision as mp_vision  # type: ignore
except Exception:
    mp = None
    mp_python = None
    mp_vision = None


SUPPORTED_PORTRAIT_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class PortraitRegions:
    """Normalized [0..1] facial regions, 478 3D landmarks, and orientation estimates."""

    face_box: tuple[float, float, float, float]          # x, y, w, h
    left_eye: tuple[float, float, float, float]          # cx, cy, rx, ry
    right_eye: tuple[float, float, float, float]         # cx, cy, rx, ry
    mouth: tuple[float, float, float, float]             # cx, cy, rx, ry
    boundary_polygon: list[tuple[float, float]]          # normalized face contour
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    landmark_count: int
    backend_used: str
    landmarks_3d: tuple[tuple[float, float, float], ...] = ()


@dataclass
class PortraitAnalysis:
    """Complete single-image portrait inspection result."""

    image_path: Path | None
    width: int
    height: int
    face_detected: bool
    regions: PortraitRegions
    quality_report: QualityReport
    notes: list[str] = field(default_factory=list)


def _ellipse_boundary(cx: float, cy: float, rx: float, ry: float, points: int = 24) -> list[tuple[float, float]]:
    angles = np.linspace(0, 2 * np.pi, points, endpoint=False)
    return [
        (float(np.clip(cx + rx * np.cos(a), 0.02, 0.98)), float(np.clip(cy + ry * np.sin(a), 0.02, 0.98)))
        for a in angles
    ]


def _find_face_landmarker_task() -> Path | None:
    candidates = [
        get_models_dir() / "face_landmarker.task",
        get_bundle_dir() / "assets" / "models" / "face_landmarker.task",
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    return None


def _rotation_matrix_to_euler_deg(mat: np.ndarray) -> tuple[float, float, float]:
    """Extract (yaw, pitch, roll) in degrees from a 4x4 or 3x3 facial transformation matrix."""
    r = mat[:3, :3].astype(np.float64)
    sy = math.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(-r[2, 0], sy)
        roll = math.atan2(r[1, 0], r[0, 0])
    else:
        pitch = math.atan2(-r[1, 2], r[1, 1])
        yaw = math.atan2(-r[2, 0], sy)
        roll = 0.0
    return float(np.degrees(yaw)), float(np.degrees(pitch)), float(np.degrees(roll))


def _regions_from_landmarks(lms_xyz: list[tuple[float, float, float]], backend: str, mat: np.ndarray | None = None) -> PortraitRegions:
    xs = [p[0] for p in lms_xyz]
    ys = [p[1] for p in lms_xyz]
    min_x, max_x = max(0.0, min(xs)), min(1.0, max(xs))
    min_y, max_y = max(0.0, min(ys)), min(1.0, max(ys))
    fw = max(0.05, max_x - min_x)
    fh = max(0.05, max_y - min_y)

    # Canonical MediaPipe FaceLandmarker indices
    le_cx = (lms_xyz[33][0] + lms_xyz[133][0]) / 2.0
    le_cy = (lms_xyz[159][1] + lms_xyz[145][1]) / 2.0
    le_rx = max(0.018, abs(lms_xyz[133][0] - lms_xyz[33][0]) * 0.60)
    le_ry = max(0.012, abs(lms_xyz[145][1] - lms_xyz[159][1]) * 1.45)

    re_cx = (lms_xyz[362][0] + lms_xyz[263][0]) / 2.0
    re_cy = (lms_xyz[386][1] + lms_xyz[374][1]) / 2.0
    re_rx = max(0.018, abs(lms_xyz[263][0] - lms_xyz[362][0]) * 0.60)
    re_ry = max(0.012, abs(lms_xyz[374][1] - lms_xyz[386][1]) * 1.45)

    m_cx = (lms_xyz[61][0] + lms_xyz[291][0]) / 2.0
    m_cy = (lms_xyz[13][1] + lms_xyz[14][1]) / 2.0
    m_rx = max(0.03, abs(lms_xyz[291][0] - lms_xyz[61][0]) * 0.62)
    m_ry = max(0.02, max(abs(lms_xyz[14][1] - lms_xyz[13][1]), fw * 0.14))

    if mat is not None:
        yaw_deg, pitch_deg, roll_deg = _rotation_matrix_to_euler_deg(mat)
        # Normalize pitch around 0 (OpenGL camera faces -Z)
        if abs(pitch_deg) > 90:
            pitch_deg = math.copysign(180.0 - abs(pitch_deg), -pitch_deg)
    else:
        dx_eyes = re_cx - le_cx
        dy_eyes = re_cy - le_cy
        roll_deg = float(np.degrees(np.arctan2(dy_eyes, max(1e-5, dx_eyes))))
        eye_mid_x = (le_cx + re_cx) / 2.0
        eye_mid_y = (le_cy + re_cy) / 2.0
        yaw_deg = float(np.clip((lms_xyz[1][0] - eye_mid_x) / max(0.05, fw) * 70.0, -45.0, 45.0))
        pitch_deg = float(np.clip(((lms_xyz[1][1] - eye_mid_y) / max(0.05, fh) - 0.25) * 65.0, -35.0, 35.0))

    face_oval_idx = (
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
        378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
        162, 21, 54, 103, 67, 109,
    )
    boundary = [
        (float(np.clip(lms_xyz[i][0], 0.01, 0.99)), float(np.clip(lms_xyz[i][1], 0.01, 0.99)))
        for i in face_oval_idx
    ]

    return PortraitRegions(
        face_box=(min_x, min_y, fw, fh),
        left_eye=(float(le_cx), float(le_cy), float(le_rx), float(le_ry)),
        right_eye=(float(re_cx), float(re_cy), float(re_rx), float(re_ry)),
        mouth=(float(m_cx), float(m_cy), float(m_rx), float(m_ry)),
        boundary_polygon=boundary,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        landmark_count=len(lms_xyz),
        backend_used=backend,
        landmarks_3d=tuple(lms_xyz),
    )


def _analyze_with_mediapipe_3d(rgb: np.ndarray) -> PortraitRegions | None:
    # 1. Modern MediaPipe Tasks FaceLandmarker (478 3D landmarks + transformation matrix)
    task_path = _find_face_landmarker_task()
    if mp is not None and mp_python is not None and mp_vision is not None and task_path is not None:
        try:
            opts = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=True,
                num_faces=1,
            )
            with mp_vision.FaceLandmarker.create_from_options(opts) as landmarker:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                res = landmarker.detect(mp_img)
                if res and res.face_landmarks:
                    lms = [(float(p.x), float(p.y), float(p.z)) for p in res.face_landmarks[0]]
                    mat = (
                        np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
                        if res.facial_transformation_matrixes
                        else None
                    )
                    return _regions_from_landmarks(lms, f"MediaPipe 3D FaceLandmarker ({len(lms)} Landmarks)", mat)
        except Exception:
            pass

    # 2. Legacy MediaPipe solutions fallback if present
    if mp is not None and hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
        try:
            with mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
            ) as mesh:
                res = mesh.process(rgb)
                if res and res.multi_face_landmarks:
                    lms = [(float(p.x), float(p.y), float(p.z)) for p in res.multi_face_landmarks[0].landmark]
                    return _regions_from_landmarks(lms, f"MediaPipe FaceMesh ({len(lms)} Landmarks)")
        except Exception:
            pass

    return None


def analyze_portrait_image(image_or_path: Path | Image.Image) -> PortraitAnalysis:
    """Load a single portrait and extract 3D landmarks, face boundaries, orientation, and quality metrics."""
    img_path: Path | None = None
    if isinstance(image_or_path, (str, Path)):
        p = Path(image_or_path)
        if not p.exists():
            raise FileNotFoundError(f"Portrait image not found: {p}")
        if p.suffix.lower() not in SUPPORTED_PORTRAIT_EXTS:
            raise ValueError(f"Unsupported portrait format '{p.suffix}'. Allowed: JPG, JPEG, PNG.")
        img_path = p
        with Image.open(p) as raw:
            pil_img = ImageOps.exif_transpose(raw).convert("RGB")
    else:
        pil_img = image_or_path.convert("RGB")

    quality = analyze_image_quality(pil_img, min_width=512, min_height=512, blur_threshold=65.0)
    rgb = np.asarray(pil_img, dtype=np.uint8)
    regions = _analyze_with_mediapipe_3d(rgb)
    face_detected = regions is not None

    if regions is None and quality.face_box is not None:
        fb = quality.face_box
        face_detected = True
        cx = fb.x + fb.width * 0.5
        cy = fb.y + fb.height * 0.5
        regions = PortraitRegions(
            face_box=(fb.x, fb.y, fb.width, fb.height),
            left_eye=(cx - fb.width * 0.20, fb.y + fb.height * 0.36, fb.width * 0.11, fb.height * 0.06),
            right_eye=(cx + fb.width * 0.20, fb.y + fb.height * 0.36, fb.width * 0.11, fb.height * 0.06),
            mouth=(cx, fb.y + fb.height * 0.72, fb.width * 0.18, fb.height * 0.08),
            boundary_polygon=_ellipse_boundary(cx, cy, fb.width * 0.52, fb.height * 0.56),
            yaw_deg=0.0,
            pitch_deg=0.0,
            roll_deg=0.0,
            landmark_count=5,
            backend_used=fb.backend,
        )

    notes: list[str] = []
    if regions is None:
        regions = PortraitRegions(
            face_box=(0.28, 0.18, 0.44, 0.58),
            left_eye=(0.41, 0.39, 0.05, 0.03),
            right_eye=(0.59, 0.39, 0.05, 0.03),
            mouth=(0.50, 0.60, 0.08, 0.045),
            boundary_polygon=_ellipse_boundary(0.50, 0.47, 0.23, 0.31),
            yaw_deg=0.0,
            pitch_deg=0.0,
            roll_deg=0.0,
            landmark_count=0,
            backend_used="Geometric Portrait Bounds Fallback",
        )
        notes.append(
            "No automatic face landmarks detected; using centered portrait region bounds. "
            "For best 3D mesh results use a clear front-facing portrait."
        )
    else:
        notes.append(
            f"Detected {regions.landmark_count} 3D landmarks via {regions.backend_used} "
            f"(Yaw {regions.yaw_deg:+.1f}°, Pitch {regions.pitch_deg:+.1f}°, Roll {regions.roll_deg:+.1f}°)."
        )

    return PortraitAnalysis(
        image_path=img_path,
        width=pil_img.width,
        height=pil_img.height,
        face_detected=face_detected,
        regions=regions,
        quality_report=quality,
        notes=notes,
    )
