"""Timeline-based local AI creative portrait animation renderer & quality evaluator."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, PngImagePlugin

from abid_kyc_studio.core.logger import get_log_manager
from abid_kyc_studio.portrait_studio.analyzer import PortraitRegions

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None


@dataclass
class AnimationKeyframe:
    """Single timeline keyframe for creative portrait expression and pose."""

    time_sec: float
    head_turn_deg: float = 0.0      # -15 .. +15
    head_tilt_deg: float = 0.0      # -12 .. +12
    eye_gaze_x: float = 0.0         # -1 .. +1
    eye_gaze_y: float = 0.0         # -1 .. +1
    blink: float = 0.0              # 0 .. 1
    smile: float = 0.0              # 0 .. 1
    mouth_open: float = 0.0         # 0 .. 1
    expression_warmth: float = 0.0  # -0.5 .. +0.5

    def clamped(self) -> "AnimationKeyframe":
        return AnimationKeyframe(
            time_sec=max(0.0, self.time_sec),
            head_turn_deg=max(-15.0, min(15.0, self.head_turn_deg)),
            head_tilt_deg=max(-12.0, min(12.0, self.head_tilt_deg)),
            eye_gaze_x=max(-1.0, min(1.0, self.eye_gaze_x)),
            eye_gaze_y=max(-1.0, min(1.0, self.eye_gaze_y)),
            blink=max(0.0, min(1.0, self.blink)),
            smile=max(0.0, min(1.0, self.smile)),
            mouth_open=max(0.0, min(1.0, self.mouth_open)),
            expression_warmth=max(-0.5, min(0.5, self.expression_warmth)),
        )


@dataclass
class AnimationQualityReport:
    """Temporal smoothness, boundary preservation, background consistency, and artifact metrics."""

    overall_score: int
    temporal_consistency_score: float
    background_consistency_score: float
    boundary_preservation_score: float
    frame_count: int
    mean_frame_delta: float
    max_frame_delta: float
    warnings: list[str] = field(default_factory=list)


ANIMATION_PRESETS: dict[str, list[AnimationKeyframe]] = {
    "Gentle Idle & Blink": [
        AnimationKeyframe(0.0, head_turn_deg=0.0, head_tilt_deg=0.0, blink=0.0, smile=0.1),
        AnimationKeyframe(0.8, head_turn_deg=3.0, head_tilt_deg=1.5, eye_gaze_x=0.25, blink=0.0, smile=0.15),
        AnimationKeyframe(1.2, head_turn_deg=3.5, head_tilt_deg=1.5, eye_gaze_x=0.2, blink=1.0, smile=0.15),
        AnimationKeyframe(1.5, head_turn_deg=2.0, head_tilt_deg=0.5, eye_gaze_x=0.0, blink=0.0, smile=0.2),
        AnimationKeyframe(2.5, head_turn_deg=-3.0, head_tilt_deg=-1.5, eye_gaze_x=-0.25, blink=0.0, smile=0.15),
        AnimationKeyframe(3.0, head_turn_deg=0.0, head_tilt_deg=0.0, blink=0.0, smile=0.1),
    ],
    "Warm Smile & Head Nod": [
        AnimationKeyframe(0.0, head_turn_deg=0.0, head_tilt_deg=0.0, smile=0.05),
        AnimationKeyframe(1.0, head_turn_deg=2.0, head_tilt_deg=3.5, smile=0.65, expression_warmth=0.2),
        AnimationKeyframe(1.8, head_turn_deg=0.0, head_tilt_deg=-2.0, blink=0.9, smile=0.8, expression_warmth=0.25),
        AnimationKeyframe(2.2, head_turn_deg=-1.5, head_tilt_deg=1.0, blink=0.0, smile=0.7, expression_warmth=0.2),
        AnimationKeyframe(3.0, head_turn_deg=0.0, head_tilt_deg=0.0, smile=0.1),
    ],
    "Creative Speech Demo": [
        AnimationKeyframe(0.0, head_turn_deg=0.0, mouth_open=0.0, smile=0.15),
        AnimationKeyframe(0.5, head_turn_deg=2.5, head_tilt_deg=1.5, mouth_open=0.55, smile=0.25),
        AnimationKeyframe(1.0, head_turn_deg=1.0, head_tilt_deg=-1.0, mouth_open=0.15, smile=0.2),
        AnimationKeyframe(1.5, head_turn_deg=-2.5, head_tilt_deg=1.5, mouth_open=0.70, blink=0.95, smile=0.25),
        AnimationKeyframe(2.0, head_turn_deg=-1.0, head_tilt_deg=0.0, mouth_open=0.25, blink=0.0, smile=0.3),
        AnimationKeyframe(2.5, head_turn_deg=1.5, head_tilt_deg=1.0, mouth_open=0.50, smile=0.25),
        AnimationKeyframe(3.0, head_turn_deg=0.0, head_tilt_deg=0.0, mouth_open=0.0, smile=0.15),
    ],
    "Natural Head Turn & Tilt": [
        AnimationKeyframe(0.0, head_turn_deg=0.0, head_tilt_deg=0.0, eye_gaze_x=0.0),
        AnimationKeyframe(1.0, head_turn_deg=9.0, head_tilt_deg=4.5, eye_gaze_x=-0.35),
        AnimationKeyframe(2.0, head_turn_deg=-9.0, head_tilt_deg=-4.5, eye_gaze_x=0.35, blink=0.85),
        AnimationKeyframe(3.0, head_turn_deg=0.0, head_tilt_deg=0.0, eye_gaze_x=0.0),
    ],
}


def _ease_cosine(t: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, t)))


def interpolate_keyframes(
    keyframes: list[AnimationKeyframe],
    duration_sec: float,
    fps: int,
) -> list[AnimationKeyframe]:
    """Generate smooth eased per-frame parameters across the requested timeline duration."""
    if not keyframes:
        keyframes = list(ANIMATION_PRESETS["Gentle Idle & Blink"])

    sorted_kf = sorted((k.clamped() for k in keyframes), key=lambda k: k.time_sec)
    dur = max(0.5, float(duration_sec))
    total_frames = max(2, int(round(dur * max(8, fps))))
    max_kf_t = max(1e-4, sorted_kf[-1].time_sec)

    # Rescale keyframe times proportionally if user adjusted timeline duration
    scaled = [
        AnimationKeyframe(
            time_sec=(k.time_sec / max_kf_t) * dur if len(sorted_kf) > 1 else 0.0,
            head_turn_deg=k.head_turn_deg,
            head_tilt_deg=k.head_tilt_deg,
            eye_gaze_x=k.eye_gaze_x,
            eye_gaze_y=k.eye_gaze_y,
            blink=k.blink,
            smile=k.smile,
            mouth_open=k.mouth_open,
            expression_warmth=k.expression_warmth,
        )
        for k in sorted_kf
    ]

    out: list[AnimationKeyframe] = []
    for i in range(total_frames):
        t = (i / (total_frames - 1)) * dur
        if len(scaled) == 1 or t <= scaled[0].time_sec:
            out.append(AnimationKeyframe(time_sec=t, **{f: getattr(scaled[0], f) for f in ("head_turn_deg", "head_tilt_deg", "eye_gaze_x", "eye_gaze_y", "blink", "smile", "mouth_open", "expression_warmth")}))
            continue
        if t >= scaled[-1].time_sec:
            out.append(AnimationKeyframe(time_sec=t, **{f: getattr(scaled[-1], f) for f in ("head_turn_deg", "head_tilt_deg", "eye_gaze_x", "eye_gaze_y", "blink", "smile", "mouth_open", "expression_warmth")}))
            continue

        k0, k1 = scaled[0], scaled[-1]
        for idx in range(len(scaled) - 1):
            if scaled[idx].time_sec <= t <= scaled[idx + 1].time_sec:
                k0, k1 = scaled[idx], scaled[idx + 1]
                break

        span = max(1e-5, k1.time_sec - k0.time_sec)
        alpha = _ease_cosine((t - k0.time_sec) / span)
        out.append(
            AnimationKeyframe(
                time_sec=t,
                head_turn_deg=k0.head_turn_deg + (k1.head_turn_deg - k0.head_turn_deg) * alpha,
                head_tilt_deg=k0.head_tilt_deg + (k1.head_tilt_deg - k0.head_tilt_deg) * alpha,
                eye_gaze_x=k0.eye_gaze_x + (k1.eye_gaze_x - k0.eye_gaze_x) * alpha,
                eye_gaze_y=k0.eye_gaze_y + (k1.eye_gaze_y - k0.eye_gaze_y) * alpha,
                blink=k0.blink + (k1.blink - k0.blink) * alpha,
                smile=k0.smile + (k1.smile - k0.smile) * alpha,
                mouth_open=k0.mouth_open + (k1.mouth_open - k0.mouth_open) * alpha,
                expression_warmth=k0.expression_warmth + (k1.expression_warmth - k0.expression_warmth) * alpha,
            )
        )
    return out


def _apply_ai_watermark(pil_img: Image.Image) -> Image.Image:
    """Overlay a visible, non-removable AI-generated creative animation label."""
    out = pil_img.convert("RGBA")
    overlay = Image.new("RGBA", out.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    label = "AI-GENERATED CREATIVE ANIMATION"
    margin = max(8, out.width // 60)
    box_w = min(out.width - margin * 2, max(210, len(label) * 7 + 18))
    box_h = 22
    x0 = margin
    y0 = out.height - box_h - margin
    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=6, fill=(11, 17, 32, 195), outline=(56, 189, 248, 210), width=1)
    draw.text((x0 + 8, y0 + 5), label, fill=(224, 242, 254, 240))
    return Image.alpha_composite(out, overlay).convert("RGB")


def _remap_rgb(rgb: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        return cv2.remap(
            rgb,
            map_x.astype(np.float32),
            map_y.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    # Vectorized NumPy bilinear interpolation fallback when OpenCV is absent
    h, w = rgb.shape[:2]
    x = np.clip(map_x, 0.0, w - 1.001)
    y = np.clip(map_y, 0.0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (x - x0)[..., None]
    wy = (y - y0)[..., None]

    top = rgb[y0, x0] * (1.0 - wx) + rgb[y0, x1] * wx
    bot = rgb[y1, x0] * (1.0 - wx) + rgb[y1, x1] * wx
    return np.clip(top * (1.0 - wy) + bot * wy, 0, 255).astype(np.uint8)


def render_portrait_frame(
    base_image: Image.Image,
    regions: PortraitRegions,
    frame_params: AnimationKeyframe,
    max_side: int = 720,
    add_watermark: bool = True,
) -> Image.Image:
    """Render a single smooth animated portrait frame preserving outer boundaries & background."""
    img = base_image.convert("RGB")
    if max(img.size) > max_side:
        scale = max_side / float(max(img.size))
        img = img.resize((max(64, int(img.width * scale)), max(64, int(img.height * scale))), Image.Resampling.BILINEAR)

    rgb = np.asarray(img, dtype=np.uint8)
    h, w = rgb.shape[:2]
    kf = frame_params.clamped()

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    fx, fy, fw, fh = regions.face_box
    fcx = (fx + fw * 0.5) * w
    fcy = (fy + fh * 0.5) * h
    frx = max(16.0, fw * 0.56 * w)
    fry = max(16.0, fh * 0.60 * h)

    # Smooth radial face envelope that reaches 0 cleanly at the boundary to preserve background
    dist2 = ((xx - fcx) / frx) ** 2 + ((yy - fcy) / fry) ** 2
    face_mask = np.exp(-2.2 * np.maximum(0.0, dist2))
    face_mask = np.where(dist2 >= 1.35, 0.0, face_mask).astype(np.float32)

    dx = np.zeros_like(xx)
    dy = np.zeros_like(yy)

    # 1. Head Turn (yaw) & Head Tilt (roll) localized within face envelope
    if abs(kf.head_turn_deg) > 1e-3:
        shift_x = (kf.head_turn_deg / 15.0) * (fw * w * 0.085)
        dx -= shift_x * face_mask
        # Subtle vertical foreshortening near cheeks
        dy += (kf.head_turn_deg / 15.0) * ((xx - fcx) / frx) * (fh * h * 0.015) * face_mask

    if abs(kf.head_tilt_deg) > 1e-3:
        theta = math.radians(kf.head_tilt_deg) * face_mask
        rx = xx - fcx
        ry = yy - (fcy + fry * 0.25)
        rot_x = rx * np.cos(theta) + ry * np.sin(theta)
        rot_y = -rx * np.sin(theta) + ry * np.cos(theta)
        dx += (rot_x - rx) * 0.85
        dy += (rot_y - ry) * 0.85

    # 2. Eye Direction & Blinking inside left/right eye regions
    for eye in (regions.left_eye, regions.right_eye):
        ecx, ecy, erx, ery = eye[0] * w, eye[1] * h, max(6.0, eye[2] * w), max(4.0, eye[3] * h)
        ed2 = ((xx - ecx) / (erx * 1.25)) ** 2 + ((yy - ecy) / (ery * 1.35)) ** 2
        eye_mask = np.exp(-2.5 * ed2).astype(np.float32)

        if abs(kf.eye_gaze_x) > 1e-3 or abs(kf.eye_gaze_y) > 1e-3:
            gaze_mask = np.exp(-3.8 * (((xx - ecx) / (erx * 0.75)) ** 2 + ((yy - ecy) / (ery * 0.9)) ** 2))
            dx -= kf.eye_gaze_x * erx * 0.22 * gaze_mask
            dy -= kf.eye_gaze_y * ery * 0.22 * gaze_mask

        if kf.blink > 1e-3:
            # Pull upper and lower eyelid toward eye center line
            dy -= kf.blink * (yy - ecy) * 0.65 * eye_mask

    # 3. Smile & Mouth Speech Movement inside mouth region
    mcx, mcy, mrx, mry = (
        regions.mouth[0] * w,
        regions.mouth[1] * h,
        max(10.0, regions.mouth[2] * w),
        max(6.0, regions.mouth[3] * h),
    )
    md2 = ((xx - mcx) / (mrx * 1.35)) ** 2 + ((yy - mcy) / (mry * 1.6)) ** 2
    mouth_mask = np.exp(-2.2 * md2).astype(np.float32)

    if abs(kf.smile) > 1e-3:
        corner_factor = np.minimum(1.2, np.abs(xx - mcx) / mrx)
        dy += kf.smile * (mry * 0.48) * (corner_factor ** 1.3) * mouth_mask
        dx -= kf.smile * np.sign(xx - mcx) * (mrx * 0.08) * corner_factor * mouth_mask

    if kf.mouth_open > 1e-3:
        # Inverse-map mouth opening: pull pixels from lip center outward vertically
        lower_bias = np.where(yy >= mcy, 1.0, 0.35)
        dy -= kf.mouth_open * np.sign(yy - mcy) * (mry * 0.55) * lower_bias * mouth_mask

    warped = _remap_rgb(rgb, xx + dx, yy + dy)

    # Subtle creative warmth adjustment inside face region only
    if abs(kf.expression_warmth) > 1e-3:
        arr_f = warped.astype(np.float32)
        arr_f[..., 0] += kf.expression_warmth * 16.0 * face_mask
        arr_f[..., 2] -= kf.expression_warmth * 8.0 * face_mask
        warped = np.clip(arr_f, 0, 255).astype(np.uint8)

    out_img = Image.fromarray(warped, mode="RGB")
    return _apply_ai_watermark(out_img) if add_watermark else out_img


def evaluate_animation_quality(
    frames: list[Image.Image],
    regions: PortraitRegions,
) -> AnimationQualityReport:
    """Measure temporal smoothness, background stability, and face boundary preservation."""
    if len(frames) < 2:
        return AnimationQualityReport(
            overall_score=100,
            temporal_consistency_score=100.0,
            background_consistency_score=100.0,
            boundary_preservation_score=100.0,
            frame_count=len(frames),
            mean_frame_delta=0.0,
            max_frame_delta=0.0,
            warnings=["Need at least 2 frames to measure temporal consistency."],
        )

    arrays = [np.asarray(f.convert("RGB"), dtype=np.float32) for f in frames]
    h, w = arrays[0].shape[:2]

    # Outer background mask (outside 1.35x face boundary radius & above watermark strip)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fx, fy, fw, fh = regions.face_box
    fcx, fcy = (fx + fw * 0.5) * w, (fy + fh * 0.5) * h
    frx, fry = max(16.0, fw * 0.56 * w), max(16.0, fh * 0.60 * h)
    dist2 = ((xx - fcx) / frx) ** 2 + ((yy - fcy) / fry) ** 2
    bg_mask = (dist2 > 1.45) & (yy < h - 36)
    ring_mask = (dist2 >= 1.15) & (dist2 <= 1.45) & (yy < h - 36)

    deltas: list[float] = []
    bg_diffs: list[float] = []
    ring_diffs: list[float] = []

    ref = arrays[0]
    for i in range(1, len(arrays)):
        diff = np.abs(arrays[i] - arrays[i - 1])
        deltas.append(float(np.mean(diff)))
        if np.any(bg_mask):
            bg_diffs.append(float(np.mean(np.abs(arrays[i][bg_mask] - ref[bg_mask]))))
        if np.any(ring_mask):
            ring_diffs.append(float(np.mean(np.abs(arrays[i][ring_mask] - ref[ring_mask]))))

    mean_delta = float(np.mean(deltas))
    max_delta = float(np.max(deltas))
    temporal_jitter = float(np.std(deltas))

    temporal_score = max(0.0, min(100.0, 100.0 - temporal_jitter * 8.0 - max(0.0, max_delta - 10.0) * 2.5))
    bg_diff_mean = float(np.mean(bg_diffs)) if bg_diffs else 0.0
    bg_score = max(0.0, min(100.0, 100.0 - bg_diff_mean * 6.0))
    ring_diff_mean = float(np.mean(ring_diffs)) if ring_diffs else 0.0
    boundary_score = max(0.0, min(100.0, 100.0 - ring_diff_mean * 3.0))

    overall = int(round(temporal_score * 0.45 + bg_score * 0.30 + boundary_score * 0.25))
    warnings: list[str] = []
    if max_delta > 12.0:
        warnings.append("Detected abrupt motion spike between keyframes; consider longer duration or smaller pose jumps.")
    if bg_score < 85.0:
        warnings.append("Minor background distortion detected near outer frame.")
    if not warnings:
        warnings.append("Smooth temporal interpolation with stable background and preserved face boundary.")

    return AnimationQualityReport(
        overall_score=overall,
        temporal_consistency_score=temporal_score,
        background_consistency_score=bg_score,
        boundary_preservation_score=boundary_score,
        frame_count=len(frames),
        mean_frame_delta=mean_delta,
        max_frame_delta=max_delta,
        warnings=warnings,
    )


def render_timeline(
    base_image: Image.Image,
    regions: PortraitRegions,
    keyframes: list[AnimationKeyframe],
    duration_sec: float = 3.0,
    fps: int = 20,
    max_side: int = 720,
    progress_cb: Callable[[int, int], None] | None = None,
) -> list[Image.Image]:
    """Render all timeline frames locally."""
    timeline = interpolate_keyframes(keyframes, duration_sec, fps)
    frames: list[Image.Image] = []
    total = len(timeline)
    for idx, kf in enumerate(timeline, start=1):
        frames.append(render_portrait_frame(base_image, regions, kf, max_side=max_side, add_watermark=True))
        if progress_cb:
            progress_cb(idx, total)
    return frames


def export_animation(
    frames: list[Image.Image],
    destination: Path,
    fps: int = 20,
    export_format: str = "GIF",
    consent_confirmed: bool = False,
) -> Path:
    """Export consent-confirmed AI creative animation with visible watermark & AI metadata."""
    if not consent_confirmed:
        raise PermissionError("User consent confirmation is required before exporting AI-generated portrait animations.")
    if not frames:
        raise ValueError("No animation frames rendered to export.")

    log = get_log_manager().get_logger("ai")
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fmt = export_format.upper()

    if fmt == "MP4":
        if cv2 is None:
            raise RuntimeError("OpenCV VideoWriter is required for MP4 export; export as GIF or PNG Sequence instead.")
        h, w = frames[0].height, frames[0].width
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(dest), fourcc, float(fps), (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open MP4 VideoWriter at {dest}")
        try:
            for fr in frames:
                bgr = cv2.cvtColor(np.asarray(fr.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2BGR)
                writer.write(bgr)
        finally:
            writer.release()
        # Write companion metadata sidecar JSON identifying AI-generated content
        sidecar = dest.with_suffix(".ai_metadata.json")
        sidecar.write_text(
            '{\n  "software": "ABID AI Portrait Studio",\n  "ai_generated": true,\n'
            '  "creative_consent_confirmed": true,\n  "intended_use": "Creative animation only; not for identity verification"\n}\n',
            encoding="utf-8",
        )
    elif fmt == "PNG_SEQUENCE":
        dest.mkdir(parents=True, exist_ok=True)
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Software", "ABID AI Portrait Studio")
        meta.add_text("AI-Generated", "true")
        meta.add_text("Creative-Consent-Confirmed", "true")
        for idx, fr in enumerate(frames):
            fr.save(dest / f"frame_{idx:04d}.png", format="PNG", pnginfo=meta)
    else:
        duration_ms = max(20, int(round(1000.0 / max(1, fps))))
        frames[0].save(
            dest,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
            comment=b"AI-Generated Creative Animation | Software=ABID AI Portrait Studio | ConsentConfirmed=true",
        )

    log.info("Exported consented creative portrait animation (%s, %d frames) -> %s", fmt, len(frames), dest)
    return dest
