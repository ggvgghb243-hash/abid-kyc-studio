"""Timeline-based 3D perspective mesh & realistic expression portrait animation renderer."""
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
    """Single timeline keyframe for creative portrait expression and 3D head pose."""

    time_sec: float
    head_turn_deg: float = 0.0      # -15 .. +15 (3D Yaw)
    head_tilt_deg: float = 0.0      # -12 .. +12 (3D Roll/Pitch)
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
        AnimationKeyframe(0.0, head_turn_deg=0.0, head_tilt_deg=0.0, blink=0.0, smile=0.14),
        AnimationKeyframe(0.85, head_turn_deg=4.2, head_tilt_deg=1.8, eye_gaze_x=0.28, blink=0.0, smile=0.22),
        AnimationKeyframe(1.20, head_turn_deg=4.8, head_tilt_deg=2.0, eye_gaze_x=0.20, blink=1.0, smile=0.22),
        AnimationKeyframe(1.45, head_turn_deg=3.2, head_tilt_deg=1.0, eye_gaze_x=0.0, blink=0.0, smile=0.25),
        AnimationKeyframe(2.35, head_turn_deg=-3.8, head_tilt_deg=-1.6, eye_gaze_x=-0.26, blink=0.0, smile=0.18),
        AnimationKeyframe(3.0, head_turn_deg=0.0, head_tilt_deg=0.0, blink=0.0, smile=0.14),
    ],
    "Warm Smile & Head Nod": [
        AnimationKeyframe(0.0, head_turn_deg=0.0, head_tilt_deg=0.0, smile=0.10),
        AnimationKeyframe(0.95, head_turn_deg=3.2, head_tilt_deg=3.5, smile=0.72, expression_warmth=0.14),
        AnimationKeyframe(1.75, head_turn_deg=0.4, head_tilt_deg=-2.2, blink=1.0, smile=0.86, expression_warmth=0.18),
        AnimationKeyframe(2.15, head_turn_deg=-2.2, head_tilt_deg=1.4, blink=0.0, smile=0.78, expression_warmth=0.14),
        AnimationKeyframe(3.0, head_turn_deg=0.0, head_tilt_deg=0.0, smile=0.12),
    ],
    "Creative Speech Demo": [
        AnimationKeyframe(0.0, head_turn_deg=0.0, mouth_open=0.0, smile=0.15),
        AnimationKeyframe(0.45, head_turn_deg=3.0, head_tilt_deg=1.8, mouth_open=0.58, smile=0.24),
        AnimationKeyframe(0.95, head_turn_deg=1.2, head_tilt_deg=-1.4, mouth_open=0.16, smile=0.20),
        AnimationKeyframe(1.45, head_turn_deg=-3.2, head_tilt_deg=1.8, mouth_open=0.75, blink=0.95, smile=0.24),
        AnimationKeyframe(1.95, head_turn_deg=-1.4, head_tilt_deg=0.2, mouth_open=0.26, blink=0.0, smile=0.30),
        AnimationKeyframe(2.45, head_turn_deg=1.8, head_tilt_deg=1.4, mouth_open=0.52, smile=0.24),
        AnimationKeyframe(3.0, head_turn_deg=0.0, head_tilt_deg=0.0, mouth_open=0.0, smile=0.15),
    ],
    "Natural 3D Head Turn": [
        AnimationKeyframe(0.0, head_turn_deg=0.0, head_tilt_deg=0.0, eye_gaze_x=0.0, smile=0.10),
        AnimationKeyframe(0.95, head_turn_deg=10.5, head_tilt_deg=4.2, eye_gaze_x=-0.30, smile=0.16),
        AnimationKeyframe(1.95, head_turn_deg=-10.0, head_tilt_deg=-4.0, eye_gaze_x=0.30, blink=0.95, smile=0.18),
        AnimationKeyframe(3.0, head_turn_deg=0.0, head_tilt_deg=0.0, eye_gaze_x=0.0, smile=0.10),
    ],
}


def _ease_cosine(t: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, t)))


def _apply_organic_life_motion(timeline: list[AnimationKeyframe], duration_sec: float) -> list[AnimationKeyframe]:
    """Inject realistic micro-head poise, natural crisp blinks, and anticipatory eye gaze."""
    if len(timeline) < 3:
        return timeline
    out: list[AnimationKeyframe] = []
    n = len(timeline)
    for i, kf in enumerate(timeline):
        t = kf.time_sec
        loop_env = math.sin(math.pi * (i / max(1, n - 1)))
        micro_yaw = loop_env * (0.65 * math.sin(2.0 * math.pi * t * 0.42) + 0.30 * math.sin(2.0 * math.pi * t * 0.87))
        micro_tilt = loop_env * (0.45 * math.cos(2.0 * math.pi * t * 0.35))
        micro_gaze_x = loop_env * (0.06 * math.sin(2.0 * math.pi * t * 0.65))
        micro_gaze_y = loop_env * (0.04 * math.cos(2.0 * math.pi * t * 0.50))
        crisp_blink = float(pow(max(0.0, kf.blink), 1.55)) if kf.blink < 0.99 else kf.blink
        if i + 1 < n:
            next_yaw = timeline[i + 1].head_turn_deg
            anticip_gaze = float(np.clip((next_yaw - kf.head_turn_deg) * 0.14, -0.25, 0.25))
        else:
            anticip_gaze = 0.0
        out.append(
            AnimationKeyframe(
                time_sec=kf.time_sec,
                head_turn_deg=kf.head_turn_deg + micro_yaw,
                head_tilt_deg=kf.head_tilt_deg + micro_tilt,
                eye_gaze_x=kf.eye_gaze_x + micro_gaze_x + anticip_gaze,
                eye_gaze_y=kf.eye_gaze_y + micro_gaze_y,
                blink=crisp_blink,
                smile=kf.smile,
                mouth_open=kf.mouth_open,
                expression_warmth=kf.expression_warmth,
            ).clamped()
        )
    return out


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
    fields = ("head_turn_deg", "head_tilt_deg", "eye_gaze_x", "eye_gaze_y", "blink", "smile", "mouth_open", "expression_warmth")
    for i in range(total_frames):
        t = (i / (total_frames - 1)) * dur
        if len(scaled) == 1 or t <= scaled[0].time_sec:
            out.append(AnimationKeyframe(time_sec=t, **{f: getattr(scaled[0], f) for f in fields}))
            continue
        if t >= scaled[-1].time_sec:
            out.append(AnimationKeyframe(time_sec=t, **{f: getattr(scaled[-1], f) for f in fields}))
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
                **{f: getattr(k0, f) + (getattr(k1, f) - getattr(k0, f)) * alpha for f in fields},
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


# Well-spaced subset of MediaPipe 478 canonical 3D landmarks (prevents degenerate zero-area triangles)
_OVAL_INDICES = (10, 338, 284, 389, 454, 361, 397, 378, 152, 148, 149, 172, 234, 127, 54, 67)
_BROW_INDICES = (70, 105, 107, 336, 334, 300)
_LEFT_EYE_UPPER = (160, 158)
_LEFT_EYE_LOWER = (144, 153)
_LEFT_EYE_CORNERS = (33, 133)
_RIGHT_EYE_UPPER = (385, 387)
_RIGHT_EYE_LOWER = (380, 373)
_RIGHT_EYE_CORNERS = (362, 263)
_NOSE_INDICES = (6, 197, 1, 98, 327, 2)
_CHEEK_INDICES = (50, 280, 205, 425)
_MOUTH_OUTER_UPPER = (40, 0, 270)
_MOUTH_OUTER_LOWER = (91, 17, 321)
_MOUTH_CORNERS = (61, 291)
_MOUTH_INNER_UPPER = (81, 13, 311)
_MOUTH_INNER_LOWER = (178, 14, 402)
_MOUTH_INNER_CORNERS = (78, 308)
_JAW_HINGE_INDICES = (397, 378, 152, 148, 149, 172)


def _build_mesh_vertices(
    regions: PortraitRegions,
    w: int,
    h: int,
    kf: AnimationKeyframe,
) -> tuple[np.ndarray, np.ndarray, dict[str, list[int]]]:
    """Build 3D source & deformed target mesh vertices (face + hair dome + neck taper + pinned background)."""
    fx, fy, fw, fh = regions.face_box
    fcx = (fx + fw * 0.5) * w
    fcy = (fy + fh * 0.5) * h
    face_w_px = max(32.0, fw * w)
    face_h_px = max(32.0, fh * h)

    src_pts: list[tuple[float, float, float]] = []
    dst_pts: list[tuple[float, float, float]] = []
    weights: list[float] = []
    tags: dict[str, list[int]] = {
        "left_eye_poly": [],
        "right_eye_poly": [],
        "inner_mouth_poly": [],
    }

    has_3d = len(regions.landmarks_3d) >= 468
    if has_3d:
        lms = regions.landmarks_3d
        # Normalize MediaPipe z (roughly [-0.15..+0.15] scaled by face width) into pixel depth
        z_scale = face_w_px * 1.15
        idx_to_mesh: dict[int, int] = {}

        def add_mp_landmark(mp_idx: int, weight: float = 1.0) -> int:
            if mp_idx in idx_to_mesh:
                return idx_to_mesh[mp_idx]
            lx, ly, lz = lms[mp_idx]
            pt = (
                float(np.clip(lx * w, 1.0, w - 2.0)),
                float(np.clip(ly * h, 1.0, h - 2.0)),
                float(lz * z_scale),
            )
            m_idx = len(src_pts)
            src_pts.append(pt)
            dst_pts.append(pt)
            weights.append(weight)
            idx_to_mesh[mp_idx] = m_idx
            return m_idx

        for idx in _OVAL_INDICES:
            add_mp_landmark(idx, 1.0)
        for idx in _BROW_INDICES:
            add_mp_landmark(idx, 1.0)
        for idx in _NOSE_INDICES:
            add_mp_landmark(idx, 1.0)
        for idx in _CHEEK_INDICES:
            add_mp_landmark(idx, 1.0)

        le_ring = (33, 160, 158, 133, 153, 144)
        re_ring = (362, 385, 387, 263, 373, 380)
        tags["left_eye_poly"] = [add_mp_landmark(i, 1.0) for i in le_ring]
        tags["right_eye_poly"] = [add_mp_landmark(i, 1.0) for i in re_ring]

        for idx in _MOUTH_CORNERS + _MOUTH_OUTER_UPPER + _MOUTH_OUTER_LOWER:
            add_mp_landmark(idx, 1.0)
        im_ring = (78, 81, 13, 311, 308, 402, 14, 178)
        tags["inner_mouth_poly"] = [add_mp_landmark(i, 1.0) for i in im_ring]

        # Anatomical deformations in 3D BEFORE 3D head rotation
        # 1. Blinking (upper lids 82% down, lower lids 18% up)
        if kf.blink > 1e-3:
            for u_idx, l_idx in zip(_LEFT_EYE_UPPER + _RIGHT_EYE_UPPER, _LEFT_EYE_LOWER + _RIGHT_EYE_LOWER):
                mu = idx_to_mesh[u_idx]
                ml = idx_to_mesh[l_idx]
                ux, uy, uz = dst_pts[mu]
                lx, ly, lz = dst_pts[ml]
                mid_y = uy * 0.22 + ly * 0.78
                dst_pts[mu] = (ux, uy + (mid_y - uy) * kf.blink * 0.92, uz)
                dst_pts[ml] = (lx, ly + (mid_y - ly) * kf.blink * 0.30, lz)

        # 2. Duchenne Smile (mouth corners lift + cheek puff + subtle lower lid raise)
        if abs(kf.smile) > 1e-3:
            for c_idx, sign in ((61, -1.0), (291, 1.0), (78, -1.0), (308, 1.0)):
                mc = idx_to_mesh[c_idx]
                cx, cy, cz = dst_pts[mc]
                dst_pts[mc] = (
                    cx + sign * face_w_px * 0.032 * kf.smile,
                    cy - face_h_px * 0.028 * kf.smile,
                    cz + face_w_px * 0.015 * kf.smile,
                )
            for ch_idx in (50, 280):
                mch = idx_to_mesh[ch_idx]
                x, y, z = dst_pts[mch]
                dst_pts[mch] = (x, y - face_h_px * 0.016 * kf.smile, z - face_w_px * 0.01 * kf.smile)
            for l_idx in _LEFT_EYE_LOWER + _RIGHT_EYE_LOWER:
                ml = idx_to_mesh[l_idx]
                x, y, z = dst_pts[ml]
                dst_pts[ml] = (x, y - face_h_px * 0.009 * kf.smile, z)

        # 3. Speech / Mouth Open (hinge lower lip & chin/jaw downward)
        if kf.mouth_open > 1e-3:
            for u_idx in (81, 13, 311, 40, 0, 270):
                mu = idx_to_mesh[u_idx]
                x, y, z = dst_pts[mu]
                dst_pts[mu] = (x, y - face_h_px * 0.014 * kf.mouth_open, z)
            for l_idx in (178, 14, 402, 91, 17, 321):
                ml = idx_to_mesh[l_idx]
                x, y, z = dst_pts[ml]
                dst_pts[ml] = (x, y + face_h_px * 0.068 * kf.mouth_open, z + face_w_px * 0.012 * kf.mouth_open)
            jaw_weights = {152: 0.052, 148: 0.045, 378: 0.045, 149: 0.032, 397: 0.032, 172: 0.018}
            for j_idx, j_amp in jaw_weights.items():
                mj = idx_to_mesh[j_idx]
                x, y, z = dst_pts[mj]
                dst_pts[mj] = (x, y + face_h_px * j_amp * kf.mouth_open, z)

        top_head_y = lms[10][1] * h
        chin_y = lms[152][1] * h
        head_pivot_x = lms[1][0] * w
        head_pivot_y = (lms[1][1] * 0.6 + lms[6][1] * 0.4) * h
        head_pivot_z = (lms[234][2] + lms[454][2]) * 0.5 * z_scale + face_w_px * 0.12
    else:
        # Clean synthetic 3D dome fallback when landmarks < 468
        head_pivot_x, head_pivot_y = fcx, fcy
        head_pivot_z = face_w_px * 0.35
        top_head_y = fy * h
        chin_y = (fy + fh) * h
        grid_pts = [
            (fcx, fcy - face_h_px * 0.48, face_w_px * 0.05),
            (fcx - face_w_px * 0.42, fcy - face_h_px * 0.32, face_w_px * 0.22),
            (fcx + face_w_px * 0.42, fcy - face_h_px * 0.32, face_w_px * 0.22),
            (fcx - face_w_px * 0.46, fcy, face_w_px * 0.28),
            (fcx + face_w_px * 0.46, fcy, face_w_px * 0.28),
            (fcx - face_w_px * 0.35, fcy + face_h_px * 0.36, face_w_px * 0.24),
            (fcx + face_w_px * 0.35, fcy + face_h_px * 0.36, face_w_px * 0.24),
            (fcx, chin_y, face_w_px * 0.08),
            (fcx, fcy + face_h_px * 0.04, -face_w_px * 0.10),  # Nose tip forward
            (regions.left_eye[0] * w, regions.left_eye[1] * h, 0.0),
            (regions.right_eye[0] * w, regions.right_eye[1] * h, 0.0),
            (regions.mouth[0] * w, regions.mouth[1] * h, -face_w_px * 0.04),
        ]
        for pt in grid_pts:
            clamped = (float(np.clip(pt[0], 1.0, w - 2.0)), float(np.clip(pt[1], 1.0, h - 2.0)), float(pt[2]))
            src_pts.append(clamped)
            dst_pts.append(clamped)
            weights.append(1.0)

    # 4. Hair/Crown 3D Dome vertices (so hair moves solidly with the head)
    hair_top = max(2.0, top_head_y - face_h_px * 0.32)
    hair_mid_y = max(2.0, top_head_y - face_h_px * 0.12)
    hair_ring = [
        (fcx, hair_top, face_w_px * 0.14, 0.95),
        (fcx - face_w_px * 0.36, hair_top + face_h_px * 0.06, face_w_px * 0.22, 0.92),
        (fcx + face_w_px * 0.36, hair_top + face_h_px * 0.06, face_w_px * 0.22, 0.92),
        (fcx - face_w_px * 0.56, hair_mid_y, face_w_px * 0.32, 0.85),
        (fcx + face_w_px * 0.56, hair_mid_y, face_w_px * 0.32, 0.85),
        (fcx - face_w_px * 0.58, fcy, face_w_px * 0.35, 0.72),
        (fcx + face_w_px * 0.58, fcy, face_w_px * 0.35, 0.72),
    ]
    for hx, hy, hz, hw in hair_ring:
        if 2.0 <= hx <= w - 3.0 and 2.0 <= hy <= h - 3.0:
            pt = (float(hx), float(hy), float(hz))
            src_pts.append(pt)
            dst_pts.append(pt)
            weights.append(hw)

    # 5. Neck-to-Collar Taper vertices (smoothly anchors head motion onto suit/shoulders)
    neck_y = min(h - 4.0, chin_y + face_h_px * 0.22)
    collar_y = min(h - 3.0, chin_y + face_h_px * 0.45)
    neck_ring = [
        (fcx - face_w_px * 0.28, neck_y, face_w_px * 0.22, 0.45),
        (fcx, neck_y, face_w_px * 0.18, 0.45),
        (fcx + face_w_px * 0.28, neck_y, face_w_px * 0.22, 0.45),
        (fcx - face_w_px * 0.48, collar_y, face_w_px * 0.30, 0.08),
        (fcx, collar_y, face_w_px * 0.28, 0.08),
        (fcx + face_w_px * 0.48, collar_y, face_w_px * 0.30, 0.08),
    ]
    for nx, ny, nz, nw in neck_ring:
        if 2.0 <= nx <= w - 3.0 and 2.0 <= ny <= h - 3.0:
            pt = (float(nx), float(ny), float(nz))
            src_pts.append(pt)
            dst_pts.append(pt)
            weights.append(nw)

    # 6. Static Anchor Halo around outer head/shoulders + Frame Edges (keeps background 100% locked)
    halo_rx = face_w_px * 0.92
    halo_top = max(2.0, hair_top - face_h_px * 0.22)
    halo_bot = min(h - 2.0, collar_y + face_h_px * 0.28)
    halo_pts = [
        (fcx - halo_rx, halo_top),
        (fcx, halo_top),
        (fcx + halo_rx, halo_top),
        (fcx - halo_rx, fcy),
        (fcx + halo_rx, fcy),
        (fcx - halo_rx * 1.1, halo_bot),
        (fcx, halo_bot),
        (fcx + halo_rx * 1.1, halo_bot),
    ]
    for ax, ay in halo_pts:
        if 4.0 < ax < w - 5.0 and 4.0 < ay < h - 5.0:
            pt = (float(ax), float(ay), head_pivot_z)
            src_pts.append(pt)
            dst_pts.append(pt)
            weights.append(0.0)

    border_pts = [
        (0.0, 0.0), (w * 0.5, 0.0), (w - 1.0, 0.0),
        (w - 1.0, h * 0.5), (w - 1.0, h - 1.0),
        (w * 0.5, h - 1.0), (0.0, h - 1.0), (0.0, h * 0.5),
    ]
    for bx, by in border_pts:
        pt = (float(bx), float(by), head_pivot_z)
        src_pts.append(pt)
        dst_pts.append(pt)
        weights.append(0.0)

    # 7. True 3D Head Rotation + Perspective Projection
    yaw_rad = math.radians(kf.head_turn_deg)
    roll_rad = math.radians(kf.head_tilt_deg)
    pitch_rad = math.radians(-kf.head_tilt_deg * 0.28)
    focal = 1.65 * max(w, h)

    src_arr = np.asarray(src_pts, dtype=np.float32)
    dst_arr = np.asarray(dst_pts, dtype=np.float32)

    for i, wt in enumerate(weights):
        if wt <= 1e-4:
            continue
        x0, y0, z0 = dst_arr[i]
        vx = x0 - head_pivot_x
        vy = y0 - head_pivot_y
        vz = z0 - head_pivot_z

        y_w = yaw_rad * wt
        p_w = pitch_rad * wt
        r_w = roll_rad * wt

        # Rotate Yaw (Y-axis)
        cy, sy = math.cos(y_w), math.sin(y_w)
        x1 = vx * cy + vz * sy
        z1 = -vx * sy + vz * cy
        y1 = vy

        # Rotate Pitch (X-axis)
        cp, sp = math.cos(p_w), math.sin(p_w)
        y2 = y1 * cp - z1 * sp
        z2 = y1 * sp + z1 * cp
        x2 = x1

        # Rotate Roll (Z-axis)
        cr, sr = math.cos(r_w), math.sin(r_w)
        x3 = x2 * cr - y2 * sr
        y3 = x2 * sr + y2 * cr
        z3 = z2

        # Perspective projection
        denom = max(focal * 0.35, focal + z3)
        scale = focal / denom
        px = np.clip(head_pivot_x + x3 * scale, 0.0, w - 1.0)
        py = np.clip(head_pivot_y + y3 * scale, 0.0, h - 1.0)
        dst_arr[i] = (float(px), float(py), float(head_pivot_z + z3))

    return src_arr, dst_arr, tags


def _triangulate_and_build_maps(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    w: int,
    h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build seamless inverse-mapped (map_x, map_y) and 3D directional shading map via Delaunay triangles."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = xx.copy()
    map_y = yy.copy()
    shade_map = np.zeros((h, w), dtype=np.float32)

    if cv2 is None:
        return map_x, map_y, shade_map

    subdiv = cv2.Subdiv2D((0, 0, w, h))
    # Map rounded coordinates to point index (keep deterministic insertion)
    pt_lookup: dict[tuple[int, int], int] = {}
    for idx, (px, py, _pz) in enumerate(src_pts):
        cx = float(np.clip(px, 0.0, w - 1.001))
        cy = float(np.clip(py, 0.0, h - 1.001))
        key = (int(round(cx * 10)), int(round(cy * 10)))
        if key not in pt_lookup:
            pt_lookup[key] = idx
            subdiv.insert((cx, cy))

    tri_list = subdiv.getTriangleList()
    for t in tri_list:
        pts_tri = [(t[0], t[1]), (t[2], t[3]), (t[4], t[5])]
        indices: list[int] = []
        valid = True
        for tx, ty in pts_tri:
            key = (int(round(tx * 10)), int(round(ty * 10)))
            if key not in pt_lookup:
                valid = False
                break
            indices.append(pt_lookup[key])
        if not valid or len(set(indices)) < 3:
            continue

        i0, i1, i2 = indices
        s_tri = src_pts[[i0, i1, i2], :2]
        d_tri = dst_pts[[i0, i1, i2], :2]

        # Skip completely static triangles (keeps background 100% pixel-identical)
        if np.max(np.abs(s_tri - d_tri)) < 0.05:
            continue

        # 3D normal delta shading
        s3 = src_pts[[i0, i1, i2]]
        d3 = dst_pts[[i0, i1, i2]]
        n_src = np.cross(s3[1] - s3[0], s3[2] - s3[0])
        n_dst = np.cross(d3[1] - d3[0], d3[2] - d3[0])
        n_src_norm = float(np.linalg.norm(n_src)) + 1e-6
        n_dst_norm = float(np.linalg.norm(n_dst)) + 1e-6
        light_dir = np.array([-0.35, -0.30, -0.88], dtype=np.float32)
        dl = float(np.dot(n_dst / n_dst_norm, light_dir) - np.dot(n_src / n_src_norm, light_dir))
        tri_shade = float(np.clip(dl * 14.0, -10.0, 10.0))

        # Bounding box in destination frame
        min_x = max(0, int(math.floor(np.min(d_tri[:, 0]))))
        max_x = min(w - 1, int(math.ceil(np.max(d_tri[:, 0]))))
        min_y = max(0, int(math.floor(np.min(d_tri[:, 1]))))
        max_y = min(h - 1, int(math.ceil(np.max(d_tri[:, 1]))))
        if max_x <= min_x or max_y <= min_y:
            continue

        dx0, dy0 = d_tri[0]
        dx1, dy1 = d_tri[1]
        dx2, dy2 = d_tri[2]
        denom = (dy1 - dy2) * (dx0 - dx2) + (dx2 - dx1) * (dy0 - dy2)
        if abs(denom) < 1e-3:
            continue

        gx = xx[min_y : max_y + 1, min_x : max_x + 1]
        gy = yy[min_y : max_y + 1, min_x : max_x + 1]

        w0 = ((dy1 - dy2) * (gx - dx2) + (dx2 - dx1) * (gy - dy2)) / denom
        w1 = ((dy2 - dy0) * (gx - dx2) + (dx0 - dx2) * (gy - dy2)) / denom
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(inside):
            continue

        map_x[min_y : max_y + 1, min_x : max_x + 1][inside] = (
            w0[inside] * s_tri[0, 0] + w1[inside] * s_tri[1, 0] + w2[inside] * s_tri[2, 0]
        )
        map_y[min_y : max_y + 1, min_x : max_x + 1][inside] = (
            w0[inside] * s_tri[0, 1] + w1[inside] * s_tri[1, 1] + w2[inside] * s_tri[2, 1]
        )
        if abs(tri_shade) > 0.1:
            shade_map[min_y : max_y + 1, min_x : max_x + 1][inside] = tri_shade

    if cv2 is not None and np.any(shade_map != 0):
        shade_map = cv2.GaussianBlur(shade_map, (0, 0), sigmaX=7.0)

    return map_x, map_y, shade_map


_SEG_CACHE: dict[tuple[int, int, bytes], object] = {}


def _get_cached_segmentation(rgb: np.ndarray, regions: PortraitRegions):
    """Extract and cache foreground person/torso masks + static background plate per resized image."""
    from abid_kyc_studio.portrait_studio.segmentation import extract_portrait_segmentation

    h, w = rgb.shape[:2]
    sig = (w, h, rgb[:: max(1, h // 16), :: max(1, w // 16)].tobytes())
    cached = _SEG_CACHE.get(sig)
    if cached is not None:
        return cached
    seg = extract_portrait_segmentation(rgb, regions)
    if len(_SEG_CACHE) >= 4:
        _SEG_CACHE.clear()
    _SEG_CACHE[sig] = seg
    return seg


def _apply_torso_breathing_and_lock_bg(
    fg_rgb: np.ndarray,
    seg,
    regions: PortraitRegions,
    breath_phase: float,
    frame_index: int = 0,
) -> np.ndarray:
    """Apply subtle chest/shoulder breathing on foreground torso while locking studio background pixels."""
    h, w = fg_rgb.shape[:2]
    out = fg_rgb

    if cv2 is not None and abs(breath_phase) > 1e-4 and float(np.max(seg.torso_alpha)) > 0.1:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        fx, _fy, fw, _fh = regions.face_box
        fcx = (fx + fw * 0.5) * w
        lift_px = max(1.2, h * 0.0045) * breath_phase
        expand = 0.0045 * breath_phase
        torso = seg.torso_alpha
        dx = -expand * (xx - fcx) * torso
        dy = lift_px * torso
        mx = np.clip(xx + dx, 0.0, w - 1.001)
        my = np.clip(yy + dy, 0.0, h - 1.001)
        out = cv2.remap(out, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    alpha = seg.person_alpha[..., None]
    comp = out.astype(np.float32) * alpha + seg.background_plate.astype(np.float32) * (1.0 - alpha)

    if frame_index > 0 and float(np.max(seg.person_alpha)) > 0.1:
        rng = np.random.default_rng(10007 + frame_index)
        grain = rng.normal(0.0, 0.55, size=(h, w, 1)).astype(np.float32)
        comp = comp + grain * alpha

    return np.clip(comp, 0, 255).astype(np.uint8)


def _apply_realistic_eye_and_mouth_details(
    warped: np.ndarray,
    dst_pts: np.ndarray,
    tags: dict[str, list[int]],
    kf: AnimationKeyframe,
    regions: PortraitRegions,
) -> np.ndarray:
    """Apply localized iris gaze, skin-matched smooth eyelid blink gradient, and shaded inner mouth."""
    if cv2 is None:
        return warped

    out = warped.copy()
    h, w = out.shape[:2]

    for poly_key in ("left_eye_poly", "right_eye_poly"):
        idxs = tags.get(poly_key, [])
        if len(idxs) < 6:
            continue
        poly = dst_pts[idxs, :2]
        eye_mask = np.zeros((h, w), dtype=np.float32)
        cv2.fillConvexPoly(eye_mask, np.round(poly).astype(np.int32), 1.0)
        erx = max(5.0, float(np.max(poly[:, 0]) - np.min(poly[:, 0])) * 0.5)
        ery = max(3.0, float(np.max(poly[:, 1]) - np.min(poly[:, 1])) * 0.5)
        min_ey = float(np.min(poly[:, 1]))
        max_ey = float(np.max(poly[:, 1]))
        cx_e = float(np.mean(poly[:, 0]))

        if (abs(kf.eye_gaze_x) > 1e-3 or abs(kf.eye_gaze_y) > 1e-3) and kf.blink < 0.70:
            soft_eye = cv2.GaussianBlur(eye_mask, (0, 0), sigmaX=max(1.5, ery * 0.45))
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            gx = xx - kf.eye_gaze_x * erx * 0.24 * soft_eye
            gy = yy - kf.eye_gaze_y * ery * 0.20 * soft_eye
            gaze_img = cv2.remap(out, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            blend = soft_eye[..., None]
            out = np.clip(out * (1.0 - blend) + gaze_img * blend, 0, 255).astype(np.uint8)

        if kf.blink > 0.18:
            sx0 = max(0, int(round(cx_e - erx * 0.6)))
            sx1 = min(w, int(round(cx_e + erx * 0.6)))
            sy0 = max(0, int(round(min_ey - max(4.0, ery * 1.4))))
            sy1 = max(sy0 + 2, int(round(min_ey - max(1.0, ery * 0.2))))
            patch = out[sy0:sy1, sx0:sx1]
            skin_rgb = (
                np.median(patch, axis=(0, 1)).astype(np.float32)
                if patch.size > 0
                else np.array([155.0, 125.0, 108.0], dtype=np.float32)
            )
            soft_lid = cv2.GaussianBlur(eye_mask, (0, 0), sigmaX=max(1.2, ery * 0.35))
            yy_arr = np.arange(h, dtype=np.float32)[:, None]
            curtain_y = min_ey + (max_ey - min_ey) * min(1.0, kf.blink * 1.05)
            lid_coverage = np.clip((curtain_y - yy_arr + 2.0) / 3.0, 0.0, 1.0) * soft_lid
            dist_crease = np.abs(yy_arr - curtain_y)
            crease_shade = np.exp(-0.5 * (dist_crease / max(1.0, ery * 0.25)) ** 2) * 0.42 * soft_lid
            lid_color = skin_rgb[None, None, :] * (1.0 - crease_shade[..., None])
            la = np.clip(lid_coverage * min(0.95, kf.blink * 1.05), 0.0, 0.95)[..., None]
            out = np.clip(out.astype(np.float32) * (1.0 - la) + lid_color * la, 0, 255).astype(np.uint8)

    im_idxs = tags.get("inner_mouth_poly", [])
    if kf.mouth_open > 0.15 and len(im_idxs) >= 6:
        mpoly = dst_pts[im_idxs, :2]
        mouth_mask = np.zeros((h, w), dtype=np.float32)
        cv2.fillConvexPoly(mouth_mask, np.round(mpoly).astype(np.int32), 1.0)
        soft_m = cv2.GaussianBlur(mouth_mask, (0, 0), sigmaX=2.0)
        cavity_alpha = np.clip((kf.mouth_open - 0.15) * 0.85, 0.0, 0.75) * soft_m
        min_my = float(np.min(mpoly[:, 1]))
        max_my = max(min_my + 2.0, float(np.max(mpoly[:, 1])))
        rel_y = np.clip((np.arange(h, dtype=np.float32)[:, None] - min_my) / (max_my - min_my), 0.0, 1.0)
        bright_factor = np.where(rel_y < 0.22, 0.82, 0.22 + 0.10 * rel_y)[..., None]
        dark_cavity = out.astype(np.float32) * bright_factor
        a3 = cavity_alpha[..., None]
        out = np.clip(out.astype(np.float32) * (1.0 - a3) + dark_cavity * a3, 0, 255).astype(np.uint8)

    return out


def render_portrait_frame(
    base_image: Image.Image,
    regions: PortraitRegions,
    frame_params: AnimationKeyframe,
    max_side: int = 720,
    add_watermark: bool = True,
    prefer_neural: bool = True,
    prefer_gpu: bool = False,
    breath_phase: float = 0.0,
    frame_index: int = 0,
    source_cache_key: str | None = None,
) -> Image.Image:
    """Render a lifelike portrait video frame using Neural LivePortrait ONNX or segmentation-locked 3D mesh."""
    img = base_image.convert("RGB")
    if max(img.size) > max_side:
        scale = max_side / float(max(img.size))
        img = img.resize((max(64, int(img.width * scale)), max(64, int(img.height * scale))), Image.Resampling.BILINEAR)

    rgb = np.asarray(img, dtype=np.uint8)
    h, w = rgb.shape[:2]
    kf = frame_params.clamped()
    seg = _get_cached_segmentation(rgb, regions)

    warped: np.ndarray | None = None
    if prefer_neural and cv2 is not None:
        try:
            from abid_kyc_studio.portrait_studio.liveportrait_engine import (
                get_liveportrait_engine,
                is_liveportrait_installed,
            )

            if is_liveportrait_installed() and regions.landmark_count >= 5:
                engine = get_liveportrait_engine(prefer_gpu=prefer_gpu)
                ckey = source_cache_key or f"{w}x{h}:{hash(rgb[::max(1, h // 16), ::max(1, w // 16)].tobytes())}"
                prepared = engine.prepare_source(rgb, regions, ckey)
                warped = engine.synthesize_frame(
                    rgb,
                    prepared,
                    head_turn_deg=kf.head_turn_deg,
                    head_tilt_deg=kf.head_tilt_deg,
                    eye_gaze_x=kf.eye_gaze_x,
                    eye_gaze_y=kf.eye_gaze_y,
                    blink=kf.blink,
                    smile=kf.smile,
                    mouth_open=kf.mouth_open,
                    head_pitch_offset_deg=0.45 * breath_phase,
                )
        except Exception:
            warped = None

    if warped is None:
        if cv2 is not None:
            src_pts, dst_pts, tags = _build_mesh_vertices(regions, w, h, kf)
            map_x, map_y, shade_map = _triangulate_and_build_maps(src_pts, dst_pts, w, h)
            warped = cv2.remap(rgb, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
            if np.any(shade_map != 0):
                warped = np.clip(warped.astype(np.float32) + shade_map[..., None], 0, 255).astype(np.uint8)
            warped = _apply_realistic_eye_and_mouth_details(warped, dst_pts, tags, kf, regions)
        else:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            fx, fy, fw, fh = regions.face_box
            fcx, fcy = (fx + fw * 0.5) * w, (fy + fh * 0.5) * h
            frx, fry = max(16.0, fw * 0.65 * w), max(16.0, fh * 0.72 * h)
            dist2 = ((xx - fcx) / frx) ** 2 + ((yy - fcy) / fry) ** 2
            mask = np.where(dist2 >= 1.35, 0.0, np.exp(-2.0 * np.maximum(0.0, dist2))).astype(np.float32)
            dx = -(kf.head_turn_deg / 15.0) * (fw * w * 0.08) * mask
            dy = (kf.head_tilt_deg / 12.0) * ((xx - fcx) / frx) * (fh * h * 0.08) * mask
            mx = np.clip(xx + dx, 0.0, w - 1.001)
            my = np.clip(yy + dy, 0.0, h - 1.001)
            x0, y0 = np.floor(mx).astype(np.int32), np.floor(my).astype(np.int32)
            x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
            wx, wy = (mx - x0)[..., None], (my - y0)[..., None]
            top = rgb[y0, x0] * (1.0 - wx) + rgb[y0, x1] * wx
            bot = rgb[y1, x0] * (1.0 - wx) + rgb[y1, x1] * wx
            warped = np.clip(top * (1.0 - wy) + bot * wy, 0, 255).astype(np.uint8)

    warped = _apply_torso_breathing_and_lock_bg(warped, seg, regions, breath_phase=breath_phase, frame_index=frame_index)

    if abs(kf.expression_warmth) > 1e-3:
        fx, fy, fw, fh = regions.face_box
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        fcx, fcy = (fx + fw * 0.5) * w, (fy + fh * 0.5) * h
        frx, fry = max(16.0, fw * 0.60 * w), max(16.0, fh * 0.65 * h)
        wmask = np.exp(-2.0 * (((xx - fcx) / frx) ** 2 + ((yy - fcy) / fry) ** 2)).astype(np.float32) * seg.person_alpha
        arr_f = warped.astype(np.float32)
        arr_f[..., 0] += kf.expression_warmth * 14.0 * wmask
        arr_f[..., 2] -= kf.expression_warmth * 7.0 * wmask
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

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fx, fy, fw, fh = regions.face_box
    fcx, fcy = (fx + fw * 0.5) * w, (fy + fh * 0.5) * h
    frx, fry = max(16.0, fw * 0.85 * w), max(16.0, fh * 0.85 * h)
    dist2 = ((xx - fcx) / frx) ** 2 + ((yy - fcy) / fry) ** 2
    bg_mask = (dist2 > 1.45) & (yy < h - 36)
    ring_mask = (dist2 >= 1.05) & (dist2 <= 1.45) & (yy < h - 36)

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
        warnings.append("Smooth 3D mesh interpolation with stable background and preserved face/hair boundary.")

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
    prefer_neural: bool = True,
    prefer_gpu: bool = False,
    organic_life: bool = True,
) -> list[Image.Image]:
    """Render all timeline frames locally with optional neural LivePortrait synthesis & torso breathing."""
    timeline = interpolate_keyframes(keyframes, duration_sec, fps)
    if organic_life:
        timeline = _apply_organic_life_motion(timeline, duration_sec)
    frames: list[Image.Image] = []
    total = len(timeline)
    for idx, kf in enumerate(timeline, start=1):
        breath = math.sin(2.0 * math.pi * ((idx - 1) / max(1, total))) if organic_life else 0.0
        frames.append(
            render_portrait_frame(
                base_image,
                regions,
                kf,
                max_side=max_side,
                add_watermark=True,
                prefer_neural=prefer_neural,
                prefer_gpu=prefer_gpu,
                breath_phase=breath,
                frame_index=idx if organic_life else 0,
            )
        )
        if progress_cb:
            progress_cb(idx, total)
    return frames


def export_animation(
    frames: list[Image.Image],
    destination: Path,
    fps: int = 20,
    export_format: str = "MP4",
    consent_confirmed: bool = False,
) -> Path:
    """Export consent-confirmed AI creative portrait video/animation with visible watermark & AI metadata."""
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
        w = frames[0].width - (frames[0].width % 2)
        h = frames[0].height - (frames[0].height % 2)
        writer = None
        for codec in ("mp4v", "avc1", "H264"):
            cand = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*codec), float(fps), (w, h))
            if cand.isOpened():
                writer = cand
                break
            cand.release()
        if writer is None:
            raise RuntimeError(f"Failed to open MP4 VideoWriter at {dest}")
        try:
            for fr in frames:
                rgb_fr = fr.convert("RGB")
                if rgb_fr.width != w or rgb_fr.height != h:
                    rgb_fr = rgb_fr.resize((w, h), Image.Resampling.BILINEAR)
                bgr = cv2.cvtColor(np.asarray(rgb_fr, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                writer.write(bgr)
        finally:
            writer.release()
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
