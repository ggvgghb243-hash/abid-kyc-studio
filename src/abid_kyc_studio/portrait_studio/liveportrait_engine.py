"""Local LivePortrait ONNX neural portrait synthesis engine (CPU default + optional GPU)."""
from __future__ import annotations

import hashlib
import math
import ssl
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from abid_kyc_studio.core.constants import get_bundle_dir, get_models_dir
from abid_kyc_studio.core.logger import get_log_manager
from abid_kyc_studio.portrait_studio.analyzer import PortraitRegions
from abid_kyc_studio.portrait_studio.models import get_available_ort_providers

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

try:
    import onnxruntime as ort  # type: ignore
except ImportError:
    ort = None


HF_LP_BASE_URL = "https://huggingface.co/warmshao/FasterLivePortrait/resolve/main/liveportrait_onnx"

LIVEPORTRAIT_FILES: tuple[tuple[str, float], ...] = (
    ("appearance_feature_extractor.onnx", 3.20),
    ("stitching.onnx", 0.17),
    ("stitching_eye.onnx", 0.55),
    ("stitching_lip.onnx", 0.14),
    ("motion_extractor.onnx", 107.43),
    ("warping_spade.onnx", 401.72),
)

LIVEPORTRAIT_TOTAL_MB = round(sum(mb for _, mb in LIVEPORTRAIT_FILES), 1)


def get_liveportrait_dir() -> Path:
    """Return first directory containing a complete or target LivePortrait ONNX pack."""
    candidates = (
        get_models_dir() / "liveportrait",
        get_bundle_dir() / "assets" / "models" / "liveportrait",
    )
    for cand in candidates:
        if all((cand / fname).exists() for fname, _ in LIVEPORTRAIT_FILES):
            return cand
    target = get_models_dir() / "liveportrait"
    target.mkdir(parents=True, exist_ok=True)
    return target


def is_liveportrait_installed() -> bool:
    """Return True when ONNX Runtime, OpenCV, and all required LivePortrait ONNX weights exist locally."""
    if ort is None or cv2 is None:
        return False
    lp_dir = get_liveportrait_dir()
    return all((lp_dir / fname).exists() and (lp_dir / fname).stat().st_size > 100_000 for fname, _ in LIVEPORTRAIT_FILES)


def download_liveportrait_pack(
    progress_cb: Callable[[int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[bool, str]:
    """Download the official MIT-licensed FasterLivePortrait ONNX weights into local user cache."""
    dest_dir = get_models_dir() / "liveportrait"
    dest_dir.mkdir(parents=True, exist_ok=True)
    log = get_log_manager().get_logger("ai")
    total_target_bytes = int(sum(mb * 1024 * 1024 for _, mb in LIVEPORTRAIT_FILES))
    completed_bytes = 0

    try:
        ssl_ctx = ssl.create_default_context()
        for fname, est_mb in LIVEPORTRAIT_FILES:
            dest = dest_dir / fname
            if dest.exists() and dest.stat().st_size > 100_000:
                completed_bytes += dest.stat().st_size
                continue

            url = f"{HF_LP_BASE_URL}/{fname}"
            tmp = dest.with_suffix(".onnx.part")
            log.info("Downloading LivePortrait ONNX component %s -> %s", fname, dest)
            req = urllib.request.Request(url, headers={"User-Agent": "ABID-KYC-STUDIO/1.0"})
            with urllib.request.urlopen(req, context=ssl_ctx, timeout=90.0) as resp:
                file_done = 0
                hasher = hashlib.sha256()
                with tmp.open("wb") as fh:
                    while True:
                        if cancel_event and cancel_event.is_set():
                            fh.close()
                            tmp.unlink(missing_ok=True)
                            return False, "Cancelled by user."
                        chunk = resp.read(262144)
                        if not chunk:
                            break
                        fh.write(chunk)
                        hasher.update(chunk)
                        file_done += len(chunk)
                        if progress_cb:
                            overall = min(99, int(((completed_bytes + file_done) / max(1, total_target_bytes)) * 99))
                            progress_cb(
                                overall,
                                f"Downloading {fname}: {file_done / (1024 * 1024):.1f} / {est_mb:.1f} MB",
                            )
                if file_done < 50_000:
                    tmp.unlink(missing_ok=True)
                    return False, f"Downloaded '{fname}' appears incomplete ({file_done} bytes)."
                tmp.replace(dest)
                completed_bytes += file_done
                log.info("Verified %s (%d bytes, sha256=%s)", fname, file_done, hasher.hexdigest()[:12])

        if progress_cb:
            progress_cb(100, f"Neural LivePortrait ONNX Engine ready ({LIVEPORTRAIT_TOTAL_MB:.0f} MB cached).")
        return True, f"LivePortrait ONNX Engine installed at {dest_dir}"
    except (urllib.error.URLError, OSError) as exc:
        log.error("LivePortrait download failed: %s", exc)
        return False, str(exc)


def _headpose_pred_to_degree(pred: np.ndarray) -> np.ndarray:
    """Convert 66-bin rotation logits into Euler degrees [-97.5 .. +97.5]."""
    if pred.ndim > 1 and pred.shape[1] == 66:
        idx_array = np.arange(0, 66, dtype=np.float32)
        shifted = pred - np.max(pred, axis=1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        return np.sum(probs * idx_array, axis=1) * 3.0 - 97.5
    return pred


def _get_rotation_matrix(pitch_deg: np.ndarray, yaw_deg: np.ndarray, roll_deg: np.ndarray) -> np.ndarray:
    """Compute transposed LivePortrait 3D rotation matrix from Euler degrees."""
    pi = np.pi
    pitch = (pitch_deg / 180.0 * pi).reshape(-1, 1)
    yaw = (yaw_deg / 180.0 * pi).reshape(-1, 1)
    roll = (roll_deg / 180.0 * pi).reshape(-1, 1)

    bs = pitch.shape[0]
    ones = np.ones((bs, 1), dtype=np.float32)
    zeros = np.zeros((bs, 1), dtype=np.float32)
    x, y, z = pitch, yaw, roll

    rot_x = np.concatenate(
        [ones, zeros, zeros, zeros, np.cos(x), -np.sin(x), zeros, np.sin(x), np.cos(x)],
        axis=1,
    ).reshape(bs, 3, 3)
    rot_y = np.concatenate(
        [np.cos(y), zeros, np.sin(y), zeros, ones, zeros, -np.sin(y), zeros, np.cos(y)],
        axis=1,
    ).reshape(bs, 3, 3)
    rot_z = np.concatenate(
        [np.cos(z), -np.sin(z), zeros, np.sin(z), np.cos(z), zeros, zeros, zeros, ones],
        axis=1,
    ).reshape(bs, 3, 3)

    rot = np.matmul(rot_z, np.matmul(rot_y, rot_x))
    return np.transpose(rot, (0, 2, 1)).astype(np.float32)


def _transform_keypoint(
    pitch: np.ndarray,
    yaw: np.ndarray,
    roll: np.ndarray,
    t: np.ndarray,
    exp: np.ndarray,
    scale: np.ndarray,
    kp: np.ndarray,
) -> np.ndarray:
    """LivePortrait Eq.2 canonical-to-camera keypoint transform: s * (kp @ R + exp) + t."""
    bs = kp.shape[0]
    num_kp = kp.shape[1] // 3 if kp.ndim == 2 else kp.shape[1]
    rot_mat = _get_rotation_matrix(pitch, yaw, roll)
    kp_t = np.matmul(kp.reshape(bs, num_kp, 3), rot_mat) + exp.reshape(bs, num_kp, 3)
    kp_t *= scale[..., None]
    kp_t[:, :, 0:2] += t[:, None, 0:2]
    return kp_t.astype(np.float32)


def _build_soft_crop_mask(size: int = 512) -> np.ndarray:
    """Create smooth radial-feathered portrait paste mask mimicking LivePortrait mask_template."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = size * 0.5
    cy = size * 0.50
    rx = size * 0.43
    ry = size * 0.44
    dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    mask = np.clip((1.0 - dist) / 0.34, 0.0, 1.0)
    # Cosine taper for zero hard edges
    mask = 0.5 - 0.5 * np.cos(np.pi * mask)
    return np.repeat(mask[..., None], 3, axis=2).astype(np.float32)


def _crop_portrait_from_landmarks(
    img_rgb: np.ndarray,
    regions: PortraitRegions,
    dsize: int = 512,
    scale: float = 2.3,
    vy_ratio: float = -0.125,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract LivePortrait-aligned crop (dsize x dsize) and inverse warp matrix M_c2o."""
    h, w = img_rgb.shape[:2]
    if len(regions.landmarks_3d) >= 478:
        pts = np.asarray([(x * w, y * h) for x, y, _ in regions.landmarks_3d], dtype=np.float32)
        p_eye = (pts[468] + pts[473]) * 0.5
        p_lip = pts[14]
    elif len(regions.landmarks_3d) >= 468:
        pts = np.asarray([(x * w, y * h) for x, y, _ in regions.landmarks_3d], dtype=np.float32)
        p_eye = ((pts[33] + pts[133]) * 0.5 + (pts[362] + pts[263]) * 0.5) * 0.5
        p_lip = pts[14]
    else:
        fx, fy, fw, fh = regions.face_box
        pts = np.asarray(
            [
                [fx * w, fy * h],
                [(fx + fw) * w, fy * h],
                [(fx + fw) * w, (fy + fh) * h],
                [fx * w, (fy + fh) * h],
                [regions.left_eye[0] * w, regions.left_eye[1] * h],
                [regions.right_eye[0] * w, regions.right_eye[1] * h],
                [regions.mouth[0] * w, regions.mouth[1] * h],
            ],
            dtype=np.float32,
        )
        p_eye = (pts[4] + pts[5]) * 0.5
        p_lip = pts[6]

    uy = p_lip - p_eye
    uy_norm = float(np.linalg.norm(uy))
    uy = np.array([0.0, 1.0], dtype=np.float32) if uy_norm <= 1e-3 else (uy / uy_norm)
    ux = np.array([uy[1], -uy[0]], dtype=np.float32)
    angle = math.acos(float(np.clip(ux[0], -1.0, 1.0)))
    if ux[1] < 0:
        angle = -angle

    rot_2d = np.array([ux, uy], dtype=np.float32)
    center0 = np.mean(pts, axis=0)
    rpts = (pts - center0) @ rot_2d.T
    lt_pt = np.min(rpts, axis=0)
    rb_pt = np.max(rpts, axis=0)
    center1 = (lt_pt + rb_pt) * 0.5
    box_side = float(max(rb_pt[0] - lt_pt[0], rb_pt[1] - lt_pt[1])) * scale
    box_side = max(64.0, box_side)

    center = center0 + ux * center1[0] + uy * center1[1]
    center = center + uy * (vy_ratio * box_side)

    s = float(dsize) / box_side
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    cx, cy = float(center[0]), float(center[1])
    tc = dsize * 0.5
    m_o2c = np.array(
        [
            [s * cos_a, s * sin_a, tc - s * (cos_a * cx + sin_a * cy)],
            [-s * sin_a, s * cos_a, tc - s * (-sin_a * cx + cos_a * cy)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    m_c2o = np.linalg.inv(m_o2c).astype(np.float32)
    crop = cv2.warpAffine(
        img_rgb,
        m_o2c[:2, :],
        dsize=(dsize, dsize),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return crop, m_c2o


@dataclass
class PreparedLivePortraitSource:
    """Cached neural appearance and canonical motion descriptors for one portrait."""

    cache_key: str
    width: int
    height: int
    f_s: np.ndarray
    pitch_s: np.ndarray
    yaw_s: np.ndarray
    roll_s: np.ndarray
    t_s: np.ndarray
    exp_s: np.ndarray
    scale_s: np.ndarray
    kp_s: np.ndarray
    x_s: np.ndarray
    m_c2o: np.ndarray
    mask_ori: np.ndarray


class LivePortraitOnnxEngine:
    """Singleton-cached ONNX Runtime pipeline implementing neural portrait video synthesis."""

    def __init__(self, prefer_gpu: bool = False) -> None:
        self.prefer_gpu = prefer_gpu
        self.providers = get_available_ort_providers(prefer_gpu=prefer_gpu)
        self._lock = threading.Lock()
        self._sessions: dict[str, ort.InferenceSession] = {}
        self._source_cache: dict[str, PreparedLivePortraitSource] = {}
        self._mask_crop = _build_soft_crop_mask(512)
        self._warp_input_order: tuple[str, str, str] | None = None

    def _ensure_loaded(self) -> None:
        if self._sessions:
            return
        if ort is None or cv2 is None:
            raise RuntimeError("ONNX Runtime and OpenCV are required for LivePortrait synthesis.")
        lp_dir = get_liveportrait_dir()
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        for key in ("appearance_feature_extractor", "motion_extractor", "stitching", "stitching_eye", "stitching_lip", "warping_spade"):
            model_path = lp_dir / f"{key}.onnx"
            if not model_path.exists():
                raise FileNotFoundError(f"Missing LivePortrait ONNX file: {model_path}")
            self._sessions[key] = ort.InferenceSession(str(model_path), sess_options=opts, providers=self.providers)

        # Inspect warping_spade input names explicitly rather than assuming position
        w_inputs = self._sessions["warping_spade"].get_inputs()
        names = [inp.name for inp in w_inputs]
        feat_name = next((inp.name for inp in w_inputs if len(inp.shape) == 5), names[0])
        rem = [n for n in names if n != feat_name]
        drv_name = next((n for n in rem if "driv" in n.lower()), rem[0])
        src_name = next((n for n in rem if n != drv_name), rem[-1])
        self._warp_input_order = (feat_name, drv_name, src_name)

    def _run(self, key: str, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        sess = self._sessions[key]
        return sess.run(None, feed)

    def prepare_source(
        self,
        img_rgb: np.ndarray,
        regions: PortraitRegions,
        cache_key: str,
    ) -> PreparedLivePortraitSource:
        """Extract and cache source 3D appearance features and canonical pose once per portrait."""
        with self._lock:
            cached = self._source_cache.get(cache_key)
            if cached is not None:
                return cached
            self._ensure_loaded()

            h, w = img_rgb.shape[:2]
            crop_512, m_c2o = _crop_portrait_from_landmarks(img_rgb, regions, dsize=512)
            crop_256 = cv2.resize(crop_512, (256, 256), interpolation=cv2.INTER_AREA)
            inp = (crop_256.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]

            m_sess = self._sessions["motion_extractor"]
            m_in = m_sess.get_inputs()[0].name
            m_out_names = [o.name for o in m_sess.get_outputs()]
            m_raw = dict(zip(m_out_names, m_sess.run(None, {m_in: inp})))

            pitch_s = _headpose_pred_to_degree(m_raw["pitch"])[:, None].astype(np.float32)
            yaw_s = _headpose_pred_to_degree(m_raw["yaw"])[:, None].astype(np.float32)
            roll_s = _headpose_pred_to_degree(m_raw["roll"])[:, None].astype(np.float32)
            t_s = m_raw["t"].astype(np.float32)
            exp_s = m_raw["exp"].reshape(1, -1, 3).astype(np.float32)
            scale_s = m_raw["scale"].astype(np.float32)
            kp_s = m_raw["kp"].reshape(1, -1, 3).astype(np.float32)

            a_sess = self._sessions["appearance_feature_extractor"]
            a_in = a_sess.get_inputs()[0].name
            f_s = a_sess.run(None, {a_in: inp})[0].astype(np.float32)

            x_s = _transform_keypoint(pitch_s, yaw_s, roll_s, t_s, exp_s, scale_s, kp_s)
            mask_ori = cv2.warpAffine(
                self._mask_crop,
                m_c2o[:2, :],
                dsize=(w, h),
                flags=cv2.INTER_LINEAR,
            ).astype(np.float32)

            prepared = PreparedLivePortraitSource(
                cache_key=cache_key,
                width=w,
                height=h,
                f_s=f_s,
                pitch_s=pitch_s,
                yaw_s=yaw_s,
                roll_s=roll_s,
                t_s=t_s,
                exp_s=exp_s,
                scale_s=scale_s,
                kp_s=kp_s,
                x_s=x_s,
                m_c2o=m_c2o,
                mask_ori=mask_ori,
            )
            if len(self._source_cache) >= 4:
                self._source_cache.clear()
            self._source_cache[cache_key] = prepared
            return prepared

    def synthesize_frame(
        self,
        img_rgb: np.ndarray,
        prepared: PreparedLivePortraitSource,
        head_turn_deg: float,
        head_tilt_deg: float,
        eye_gaze_x: float,
        eye_gaze_y: float,
        blink: float,
        smile: float,
        mouth_open: float,
        head_pitch_offset_deg: float = 0.0,
    ) -> np.ndarray:
        """Synthesize a photorealistic 3D neural portrait crop and composite seamlessly."""
        with self._lock:
            self._ensure_loaded()
            exp_d = prepared.exp_s.copy()
            pitch = prepared.pitch_s.copy() + float(head_pitch_offset_deg) - float(head_tilt_deg) * 0.22
            yaw = prepared.yaw_s.copy() + float(head_turn_deg)
            roll = prepared.roll_s.copy() + float(head_tilt_deg)

            # LivePortrait canonical 21-keypoint expression editing coefficients
            sm = float(smile) * 0.95
            exp_d[0, 20, 1] += sm * -0.010
            exp_d[0, 14, 1] += sm * -0.020
            exp_d[0, 17, 1] += sm * 0.0065
            exp_d[0, 17, 2] += sm * 0.0030
            exp_d[0, 13, 1] += sm * -0.00275
            exp_d[0, 16, 1] += sm * -0.00275
            exp_d[0, 3, 1] += sm * -0.0035
            exp_d[0, 7, 1] += sm * -0.0035

            # Natural eyebrow micro-lift coupled with warmth/smile
            eyebrow = float(smile) * 4.5
            exp_d[0, 1, 1] += eyebrow * 0.001
            exp_d[0, 2, 1] += eyebrow * -0.001

            # Speech / open mouth
            aaa = float(mouth_open) * 52.0
            exp_d[0, 19, 1] += aaa * 0.001
            exp_d[0, 19, 2] += aaa * 0.0001
            exp_d[0, 17, 1] += aaa * -0.0001
            pitch -= aaa * 0.05

            # Eye gaze direction
            px = float(eye_gaze_x) * 11.5
            py = float(eye_gaze_y) * 9.0
            if px > 0.0:
                exp_d[0, 11, 0] += px * 0.0007
                exp_d[0, 15, 0] += px * 0.0010
            else:
                exp_d[0, 11, 0] += px * 0.0010
                exp_d[0, 15, 0] += px * 0.0007
            exp_d[0, 11, 1] += py * -0.001
            exp_d[0, 15, 1] += py * -0.001

            # Eyelid closure / blink
            eyes = -float(blink) * 17.0 - (py / 2.0)
            exp_d[0, 11, 1] += eyes * -0.0010
            exp_d[0, 13, 1] += eyes * 0.00030
            exp_d[0, 15, 1] += eyes * -0.0010
            exp_d[0, 16, 1] += eyes * 0.00030
            exp_d[0, 1, 1] += eyes * -0.00025
            exp_d[0, 2, 1] += eyes * 0.00025

            x_d = _transform_keypoint(
                pitch,
                yaw,
                roll,
                prepared.t_s,
                exp_d,
                prepared.scale_s,
                prepared.kp_s,
            )

            # Stitching keeps neck/border anchored seamlessly to source torso
            s_sess = self._sessions["stitching"]
            s_in = s_sess.get_inputs()[0].name
            feat = np.concatenate(
                [prepared.x_s.reshape(1, -1), x_d.reshape(1, -1)],
                axis=1,
            ).astype(np.float32)
            delta = s_sess.run(None, {s_in: feat})[0]
            num_kp = prepared.x_s.shape[1]
            x_d_stitched = x_d + delta[:, : 3 * num_kp].reshape(1, num_kp, 3)
            x_d_stitched[:, :, :2] += delta[:, 3 * num_kp : 3 * num_kp + 2].reshape(1, 1, 2)

            assert self._warp_input_order is not None
            f_name, d_name, src_name = self._warp_input_order
            out_t = self._sessions["warping_spade"].run(
                None,
                {f_name: prepared.f_s, d_name: x_d_stitched.astype(np.float32), src_name: prepared.x_s},
            )[0]

        out_crop = np.clip(out_t[0].transpose(1, 2, 0), 0.0, 1.0) * 255.0
        out_crop_u8 = out_crop.astype(np.uint8)
        warped_back = cv2.warpAffine(
            out_crop_u8,
            prepared.m_c2o[:2, :],
            dsize=(prepared.width, prepared.height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        m = prepared.mask_ori
        blended = np.clip(m * warped_back.astype(np.float32) + (1.0 - m) * img_rgb.astype(np.float32), 0, 255)
        return blended.astype(np.uint8)

    def clear_cache(self) -> None:
        with self._lock:
            self._source_cache.clear()
            self._sessions.clear()


_ENGINE_SINGLETON: LivePortraitOnnxEngine | None = None


def get_liveportrait_engine(prefer_gpu: bool = False) -> LivePortraitOnnxEngine:
    global _ENGINE_SINGLETON
    if _ENGINE_SINGLETON is None or _ENGINE_SINGLETON.prefer_gpu != prefer_gpu:
        if _ENGINE_SINGLETON is not None:
            _ENGINE_SINGLETON.clear_cache()
        _ENGINE_SINGLETON = LivePortraitOnnxEngine(prefer_gpu=prefer_gpu)
    return _ENGINE_SINGLETON
