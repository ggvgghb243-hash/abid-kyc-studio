"""Single-image portrait detection, landmark extraction, head orientation, and readiness analysis."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from abid_kyc_studio.imaging.quality_ai import QualityReport, analyze_image_quality

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

try:
    import mediapipe as mp  # type: ignore
except ImportError:
    mp = None


SUPPORTED_PORTRAIT_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class PortraitRegions:
    """Normalized [0..1] facial regions and orientation estimates for animation."""

    face_box: tuple[float, float, float, float]       # x, y, w, h
    left_eye: tuple[float, float, float, float]       # cx, cy, rx, ry
    right_eye: tuple[float, float, float, float]      # cx, cy, rx, ry
    mouth: tuple[float, float, float, float]          # cx, cy, rx, ry
    boundary_polygon: list[tuple[float, float]]       # normalized contour points
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    landmark_count: int
    backend_used: str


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


def _analyze_with_mediapipe_facemesh(rgb: np.ndarray) -> PortraitRegions | None:
    if mp is None or not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_mesh"):
        return None
    try:
        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        ) as mesh:
            res = mesh.process(rgb)
            if not res or not res.multi_face_landmarks:
                return None
            lms = res.multi_face_landmarks[0].landmark
            xs = [float(p.x) for p in lms]
            ys = [float(p.y) for p in lms]
            min_x, max_x = max(0.0, min(xs)), min(1.0, max(xs))
            min_y, max_y = max(0.0, min(ys)), min(1.0, max(ys))
            fw = max(0.05, max_x - min_x)
            fh = max(0.05, max_y - min_y)

            # MediaPipe canonical indices: left eye (33, 133, 159, 145), right eye (362, 263, 386, 374), mouth (61, 291, 13, 14)
            le_cx = (lms[33].x + lms[133].x) / 2.0
            le_cy = (lms[159].y + lms[145].y) / 2.0
            le_rx = max(0.02, abs(lms[133].x - lms[33].x) * 0.65)
            le_ry = max(0.015, abs(lms[145].y - lms[159].y) * 1.4)

            re_cx = (lms[362].x + lms[263].x) / 2.0
            re_cy = (lms[386].y + lms[374].y) / 2.0
            re_rx = max(0.02, abs(lms[263].x - lms[362].x) * 0.65)
            re_ry = max(0.015, abs(lms[374].y - lms[386].y) * 1.4)

            m_cx = (lms[61].x + lms[291].x) / 2.0
            m_cy = (lms[13].y + lms[14].y) / 2.0
            m_rx = max(0.03, abs(lms[291].x - lms[61].x) * 0.65)
            m_ry = max(0.02, max(abs(lms[14].y - lms[13].y), fw * 0.14))

            # Estimate head orientation geometrically from eye line + nose tip (index 1)
            dx_eyes = re_cx - le_cx
            dy_eyes = re_cy - le_cy
            roll_deg = float(np.degrees(np.arctan2(dy_eyes, max(1e-5, dx_eyes))))
            eye_mid_x = (le_cx + re_cx) / 2.0
            eye_mid_y = (le_cy + re_cy) / 2.0
            yaw_deg = float(np.clip((lms[1].x - eye_mid_x) / max(0.05, fw) * 70.0, -45.0, 45.0))
            pitch_deg = float(np.clip(((lms[1].y - eye_mid_y) / max(0.05, fh) - 0.25) * 65.0, -35.0, 35.0))

            face_oval_idx = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
            boundary = [(float(np.clip(lms[i].x, 0.01, 0.99)), float(np.clip(lms[i].y, 0.01, 0.99))) for i in face_oval_idx]

            return PortraitRegions(
                face_box=(min_x, min_y, fw, fh),
                left_eye=(float(le_cx), float(le_cy), float(le_rx), float(le_ry)),
                right_eye=(float(re_cx), float(re_cy), float(re_rx), float(re_ry)),
                mouth=(float(m_cx), float(m_cy), float(m_rx), float(m_ry)),
                boundary_polygon=boundary,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                roll_deg=roll_deg,
                landmark_count=len(lms),
                backend_used="MediaPipe FaceMesh (468 Landmarks)",
            )
    except Exception:
        return None


def analyze_portrait_image(image_or_path: Path | Image.Image) -> PortraitAnalysis:
    """Load a single portrait and extract face box, landmarks, orientation, and quality metrics."""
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
    regions = _analyze_with_mediapipe_facemesh(rgb)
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
        # Center-portrait fallback bounds so user can still test timeline editor gracefully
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
            "For best results use a clear front-facing portrait."
        )
    else:
        notes.append(
            f"Detected {regions.landmark_count} facial landmarks via {regions.backend_used} "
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
