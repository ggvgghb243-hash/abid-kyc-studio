"""Lightweight portrait animation backend evaluation & CPU/optional GPU provider selection."""
from __future__ import annotations

from dataclasses import dataclass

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
    """Evaluate lightweight open-source models and backends for local portrait animation."""
    has_facemesh = bool(mp is not None and hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"))
    has_facedet = bool(mp is not None and hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"))
    ort_providers = ort.get_available_providers() if ort is not None else []
    has_gpu_ep = any(p in ort_providers for p in ("DmlExecutionProvider", "CUDAExecutionProvider"))

    return [
        PortraitBackendEvaluation(
            name="MediaPipe FaceMesh / FaceDetection",
            engine="CPU (TFLite)",
            available=has_facemesh or has_facedet,
            role="468-landmark face boundary, eyes, mouth, and head pose estimation",
            notes="Active" if has_facemesh else ("FaceDetection active" if has_facedet else "MediaPipe not installed"),
        ),
        PortraitBackendEvaluation(
            name="OpenCV + NumPy Mesh Warp Renderer",
            engine="CPU (Vectorized)",
            available=True,
            role="Smooth piecewise face-boundary-preserving expression & head-motion synthesis",
            notes="OpenCV accelerated" if cv2 is not None else "NumPy/PIL fallback active",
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
