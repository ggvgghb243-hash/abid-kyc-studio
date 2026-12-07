"""Foreground person / hair / torso segmentation and static background plate extraction."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from abid_kyc_studio.core.constants import get_bundle_dir, get_models_dir
from abid_kyc_studio.portrait_studio.analyzer import PortraitRegions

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


@dataclass
class PortraitSegmentationData:
    """Cached foreground mattes and clean static background plate for an image size."""

    width: int
    height: int
    person_alpha: np.ndarray     # (H, W) float32 [0..1] all person pixels (hair + skin + clothes)
    head_alpha: np.ndarray       # (H, W) float32 [0..1] hair + face + upper neck
    torso_alpha: np.ndarray      # (H, W) float32 [0..1] clothes + lower shoulders
    background_plate: np.ndarray # (H, W, 3) uint8 static wall/background with foreground edges inpainted
    backend: str


def find_segmenter_model() -> Path | None:
    """Locate bundled or locally downloaded MediaPipe multiclass selfie segmenter model."""
    for filename in ("selfie_multiclass_256x256.tflite", "selfie_segmenter.tflite"):
        candidates = (
            get_models_dir() / filename,
            get_bundle_dir() / "assets" / "models" / filename,
        )
        for cand in candidates:
            if cand.exists() and cand.is_file():
                return cand
    return None


def _geometric_masks(
    h: int,
    w: int,
    regions: PortraitRegions,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth elliptical silhouette fallback when MediaPipe segmenter is unavailable."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fx, fy, fw, fh = regions.face_box
    fcx = (fx + fw * 0.5) * w
    fcy = (fy + fh * 0.5) * h
    frx = max(24.0, fw * 0.72 * w)
    fry = max(28.0, fh * 0.85 * h)

    head_d2 = ((xx - fcx) / frx) ** 2 + ((yy - (fcy - fh * h * 0.08)) / (fry * 1.05)) ** 2
    head_alpha = np.clip(1.0 - np.maximum(0.0, head_d2 - 0.55) / 0.65, 0.0, 1.0).astype(np.float32)

    shoulder_cy = min(h - 1.0, (fy + fh * 1.45) * h)
    torso_d2 = ((xx - fcx) / max(40.0, fw * 1.45 * w)) ** 2 + ((yy - shoulder_cy) / max(40.0, fh * 1.25 * h)) ** 2
    torso_alpha = np.clip(1.0 - np.maximum(0.0, torso_d2 - 0.45) / 0.75, 0.0, 1.0).astype(np.float32)
    person_alpha = np.maximum(head_alpha, torso_alpha).astype(np.float32)
    return person_alpha, head_alpha, torso_alpha


def extract_portrait_segmentation(
    rgb: np.ndarray,
    regions: PortraitRegions,
) -> PortraitSegmentationData:
    """Segment hair, face/skin, and clothes from static background and build an inpainted background plate."""
    h, w = rgb.shape[:2]
    model_path = find_segmenter_model()
    backend = "Geometric Fallback Matte"

    person_alpha: np.ndarray | None = None
    head_alpha: np.ndarray | None = None
    torso_alpha: np.ndarray | None = None

    if mp is not None and mp_python is not None and mp_vision is not None and model_path is not None:
        try:
            opts = mp_vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                output_category_mask=False,
                output_confidence_masks=True,
            )
            with mp_vision.ImageSegmenter.create_from_options(opts) as seg:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                res = seg.segment(mp_img)
                masks = res.confidence_masks
                if masks and len(masks) >= 5:
                    # Multiclass: 0=bg, 1=hair, 2=body-skin, 3=face-skin, 4=clothes, 5=accessories
                    bg_conf = masks[0].numpy_view().astype(np.float32)
                    hair_conf = masks[1].numpy_view().astype(np.float32)
                    body_conf = masks[2].numpy_view().astype(np.float32)
                    face_conf = masks[3].numpy_view().astype(np.float32)
                    clothes_conf = masks[4].numpy_view().astype(np.float32)
                    acc_conf = masks[5].numpy_view().astype(np.float32) if len(masks) > 5 else np.zeros_like(bg_conf)

                    person_alpha = np.clip(1.0 - bg_conf, 0.0, 1.0)
                    head_alpha = np.clip(hair_conf + face_conf + body_conf * 0.45 + acc_conf * 0.4, 0.0, 1.0)
                    torso_alpha = np.clip(clothes_conf + body_conf * 0.55, 0.0, 1.0)
                    backend = f"MediaPipe Multiclass Segmenter ({model_path.name})"
                elif masks and len(masks) >= 1:
                    fg = masks[0].numpy_view().astype(np.float32)
                    person_alpha = np.clip(fg, 0.0, 1.0)
                    _, g_head, g_torso = _geometric_masks(h, w, regions)
                    head_alpha = person_alpha * g_head
                    torso_alpha = person_alpha * g_torso
                    backend = f"MediaPipe Selfie Segmenter ({model_path.name})"
        except Exception:
            person_alpha = None

    if person_alpha is None or head_alpha is None or torso_alpha is None:
        person_alpha, head_alpha, torso_alpha = _geometric_masks(h, w, regions)

    if cv2 is not None:
        # Smooth matte edges to eliminate stair-stepping while keeping crisp core opacity
        person_alpha = cv2.GaussianBlur(person_alpha, (0, 0), sigmaX=1.6)
        head_alpha = cv2.GaussianBlur(head_alpha, (0, 0), sigmaX=1.8)
        torso_alpha = cv2.GaussianBlur(torso_alpha, (0, 0), sigmaX=2.2)

        # Build static studio background plate by inpainting ONLY the person silhouette band
        # so slight head turns / shoulder breathing never reveal ghost doubles of the subject.
        fg_binary = (person_alpha > 0.22).astype(np.uint8) * 255
        k = max(5, int(round(max(w, h) * 0.018)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        inpaint_mask = cv2.dilate(fg_binary, kernel, iterations=1)
        bg_plate = cv2.inpaint(rgb, inpaint_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
        # Keep genuine unmasked background 100% exact pixel-for-pixel
        keep_orig = (inpaint_mask == 0)[..., None]
        bg_plate = np.where(keep_orig, rgb, bg_plate)
    else:
        bg_plate = rgb.copy()

    return PortraitSegmentationData(
        width=w,
        height=h,
        person_alpha=np.clip(person_alpha, 0.0, 1.0).astype(np.float32),
        head_alpha=np.clip(head_alpha, 0.0, 1.0).astype(np.float32),
        torso_alpha=np.clip(torso_alpha, 0.0, 1.0).astype(np.float32),
        background_plate=bg_plate,
        backend=backend,
    )
