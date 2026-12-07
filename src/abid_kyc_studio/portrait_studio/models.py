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
    has_seg = (
        (get_models_dir() / "selfie_multiclass_256x256.tflite").exists()
        or (get_bundle_dir() / "assets" / "models" / "selfie_multiclass_256x256.tflite").exists()
    )
    lp_dir = get_models_dir() / "liveportrait"
    has_lp = (lp_dir / "warping_spade.onnx").exists() and (lp_dir / "motion_extractor.onnx").exists()
    has_landmarker = bool(mp_vision is not None and hasattr(mp_vision, "FaceLandmarker") and has_task)
    has_legacy_mesh = bool(mp is not None and hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"))
    ort_providers = ort.get_available_providers() if ort is not None else []
    has_gpu_ep = any(p in ort_providers for p in ("DmlExecutionProvider", "CUDAExecutionProvider"))

    return [
        PortraitBackendEvaluation(
            name="Neural LivePortrait Video Engine (ONNX)",
            engine="CPU Default / Optional GPU",
            available=bool(ort is not None and has_lp),
            role="Full 3D neural head rotation, natural eye blinks, lip/teeth speech & facial synthesis",
            notes="Active (Neural Video Synthesis Ready)" if (ort is not None and has_lp) else "Optional (~514 MB one-click install for neural realism)",
        ),
        PortraitBackendEvaluation(
            name="MediaPipe 3D FaceLandmarker + Multiclass Segmenter",
            engine="CPU (XNNPACK TFLite)",
            available=has_landmarker or has_legacy_mesh,
            role="478-point 3D facial mesh + hair/face/clothes background lock matte",
            notes=(
                f"Active (478 3D + {'Multiclass Seg' if has_seg else 'Geom Seg'})"
                if has_landmarker
                else ("Legacy FaceMesh active" if has_legacy_mesh else "FaceLandmarker model/package missing")
            ),
        ),
        PortraitBackendEvaluation(
            name="ONNX Runtime Execution Engine",
            engine="CPU Default / Optional GPU",
            available=ort is not None,
            role="Local CPU / optional DirectML or CUDA acceleration",
            notes=(
                f"Providers: {', '.join(ort_providers)} (Optional GPU={'Available' if has_gpu_ep else 'Not Present'})"
                if ort is not None
                else "ONNX Runtime not installed"
            ),
        ),
    ]
