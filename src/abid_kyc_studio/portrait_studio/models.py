"""Lightweight portrait animation backend evaluation & CPU/optional GPU provider selection."""
from __future__ import annotations

from dataclasses import dataclass

from abid_kyc_studio.core.constants import get_bundle_dir, get_models_dir

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

try:
    import mediapipe as mp  # type: ignore
    from mediapipe.tasks.python import vision as mp_vision  # type: ignore
except Exception:
    mp = None
    mp_vision = None

try:
    import onnxruntime as ort  # type: ignore
except ImportError:
    ort = None


@dataclass(frozen=True)
class PortraitBackendEvaluation:
    """Evaluation summary for local portrait animation capabilities."""

    name: str
    engine: str
    available: bool
    role: str
    notes: str


def get_available_ort_providers(prefer_gpu: bool = False) -> list[str]:
    """Return CPU-first execution providers, enabling optional GPU only if requested and present."""
    if ort is None:
        return ["CPU (NumPy/OpenCV Fallback)"]
    available = list(ort.get_available_providers())
    if prefer_gpu:
        ordered = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in available]
        if "CPUExecutionProvider" in available:
            ordered.append("CPUExecutionProvider")
        return ordered or available
    return ["CPUExecutionProvider"] if "CPUExecutionProvider" in available else available


def evaluate_portrait_backends() -> list[PortraitBackendEvaluation]:
    """Evaluate lightweight open-source models and backends for local 3D portrait animation."""
    has_task = (
        (get_models_dir() / "face_landmarker.task").exists()
        or (get_bundle_dir() / "assets" / "models" / "face_landmarker.task").exists()
    )
    has_landmarker = bool(mp_vision is not None and hasattr(mp_vision, "FaceLandmarker") and has_task)
    has_legacy_mesh = bool(mp is not None and hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"))
    ort_providers = ort.get_available_providers() if ort is not None else []
    has_gpu_ep = any(p in ort_providers for p in ("DmlExecutionProvider", "CUDAExecutionProvider"))

    return [
        PortraitBackendEvaluation(
            name="MediaPipe 3D FaceLandmarker (478 Landmarks)",
            engine="CPU (XNNPACK TFLite)",
            available=has_landmarker or has_legacy_mesh,
            role="478-point 3D facial mesh, iris tracking, eyelid/lip contours, and 3D pose matrix",
            notes="Active (478-landmark 3D)" if has_landmarker else ("Legacy FaceMesh active" if has_legacy_mesh else "FaceLandmarker model/package missing"),
        ),
        PortraitBackendEvaluation(
            name="OpenCV Delaunay 3D Perspective Mesh Warp",
            engine="CPU (Vectorized)",
            available=True,
            role="3D-projected piecewise-affine head/hair/neck mesh + 3D directional micro-shading",
            notes="OpenCV Delaunay 3D active" if cv2 is not None else "NumPy/PIL fallback active",
        ),
        PortraitBackendEvaluation(
            name="ONNX Runtime Execution Engine",
            engine="CPU Default / Optional GPU",
            available=ort is not None,
            role="Optional lightweight neural portrait/landmark inference",
            notes=(
                f"Providers: {', '.join(ort_providers)} (Optional GPU={'Available' if has_gpu_ep else 'Not Present'})"
                if ort is not None
                else "ONNX Runtime not installed"
            ),
        ),
    ]
