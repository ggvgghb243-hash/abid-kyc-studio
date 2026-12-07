"""Local AI Model Manager: bundled models, manual optional ONNX downloads, and local cache."""
from __future__ import annotations

import hashlib
import json
import ssl
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from abid_kyc_studio.core.constants import get_bundle_dir, get_models_dir
from abid_kyc_studio.core.logger import get_log_manager

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

try:
    import mediapipe as mp  # type: ignore
except ImportError:
    mp = None


@dataclass(frozen=True)
class ModelSpec:
    """Definition of a lightweight local CPU AI model."""

    key: str
    name: str
    version: str
    engine: str
    license_name: str
    estimated_size_mb: float
    bundled: bool
    filename: str
    download_url: str = ""
    description: str = ""


@dataclass(frozen=True)
class LocalModelInfo:
    """Runtime status and disk footprint for a local AI model."""

    spec: ModelSpec
    installed: bool
    actual_size_bytes: int
    local_path: str
    source: str
    sha256_prefix: str = ""

    @property
    def size_label(self) -> str:
        if self.actual_size_bytes > 0:
            if self.actual_size_bytes >= 1024 * 1024:
                return f"{self.actual_size_bytes / (1024 * 1024):.2f} MB"
            return f"{self.actual_size_bytes / 1024:.0f} KB"
        if self.spec.estimated_size_mb >= 1.0:
            return f"~{self.spec.estimated_size_mb:.1f} MB"
        return f"~{int(self.spec.estimated_size_mb * 1024)} KB"


LIGHTWEIGHT_MODEL_CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="opencv_haar_frontal",
        name="OpenCV Haar Frontal Face Cascade",
        version="4.x",
        engine="OpenCV CPU",
        license_name="Apache-2.0",
        estimated_size_mb=0.9,
        bundled=True,
        filename="haarcascade_frontalface_default.xml",
        description="Lightweight bundled CPU face detector requiring ~5 MB RAM.",
    ),
    ModelSpec(
        key="mediapipe_blazeface",
        name="MediaPipe BlazeFace Short/Full Range",
        version="0.10",
        engine="MediaPipe TFLite CPU",
        license_name="Apache-2.0",
        estimated_size_mb=0.3,
        bundled=True,
        filename="face_detection_short_range.tflite",
        description="Ultra-fast bundled local face localization & landmark model.",
    ),
    ModelSpec(
        key="mediapipe_face_landmarker",
        name="MediaPipe 3D FaceLandmarker (478 Landmarks)",
        version="1.0",
        engine="MediaPipe XNNPACK CPU",
        license_name="Apache-2.0",
        estimated_size_mb=3.58,
        bundled=True,
        filename="face_landmarker.task",
        download_url="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        description="Official 478-landmark 3D face mesh, pose matrix, and iris tracking model.",
    ),
    ModelSpec(
        key="mediapipe_selfie_multiclass",
        name="MediaPipe Selfie Multiclass Segmenter",
        version="1.0",
        engine="MediaPipe XNNPACK CPU",
        license_name="Apache-2.0",
        estimated_size_mb=15.61,
        bundled=True,
        filename="selfie_multiclass_256x256.tflite",
        download_url="https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
        description="Separates background, hair, face skin, body skin, clothes, and accessories for rock-solid background locking.",
    ),
    ModelSpec(
        key="yunet_face_onnx",
        name="YuNet Lightweight Face Detector (ONNX)",
        version="2023.03",
        engine="ONNX Runtime CPU",
        license_name="MIT",
        estimated_size_mb=0.22,
        bundled=False,
        filename="face_detection_yunet_2023mar.onnx",
        download_url="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        description="Optional 227 KB MIT-licensed ONNX CPU face detector for enhanced framing guidance.",
    ),
    ModelSpec(
        key="ultraface_rfb_320",
        name="UltraFace RFB-320 (ONNX)",
        version="1.0",
        engine="ONNX Runtime CPU",
        license_name="MIT",
        estimated_size_mb=1.2,
        bundled=False,
        filename="version-RFB-320.onnx",
        download_url="https://github.com/onnx/models/raw/main/validated/vision/body_analysis/ultraface/models/version-RFB-320.onnx",
        description="Optional 1.2 MB lightweight CPU ONNX face box detector for low-end PCs.",
    ),
)


class LocalModelManager:
    """Inspect, cache, manually download/update, and remove local CPU AI models."""

    def __init__(self, models_dir: Path | None = None, bundle_models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or get_models_dir()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.bundle_models_dir = bundle_models_dir or (get_bundle_dir() / "assets" / "models")
        self.manifest_path = self.models_dir / "models_manifest.json"
        self.log = get_log_manager().get_logger("ai")

    def _load_manifest(self) -> dict[str, dict[str, str]]:
        if not self.manifest_path.exists():
            return {}
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_manifest(self, data: dict[str, dict[str, str]]) -> None:
        self.manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @staticmethod
    def _file_sha256_prefix(path: Path) -> str:
        try:
            h = hashlib.sha256()
            with path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            return h.hexdigest()[:12]
        except OSError:
            return ""

    def list_models(self) -> list[LocalModelInfo]:
        """Return status of bundled models, optional catalog models, and user-added .onnx files."""
        manifest = self._load_manifest()
        results: list[LocalModelInfo] = []
        known_filenames: set[str] = set()

        for spec in LIGHTWEIGHT_MODEL_CATALOG:
            known_filenames.add(spec.filename.lower())
            if spec.key == "opencv_haar_frontal":
                if cv2 is not None:
                    haar_path = Path(cv2.data.haarcascades) / spec.filename
                    if haar_path.exists():
                        results.append(
                            LocalModelInfo(
                                spec=spec,
                                installed=True,
                                actual_size_bytes=haar_path.stat().st_size,
                                local_path=str(haar_path),
                                source="Bundled (OpenCV)",
                            )
                        )
                        continue
                results.append(LocalModelInfo(spec, False, 0, "", "OpenCV Not Installed"))
                continue

            if spec.key == "mediapipe_blazeface":
                if mp is not None:
                    mp_dir = Path(mp.__file__).resolve().parent
                    matches = list(mp_dir.rglob("face_detection*.tflite"))
                    if matches:
                        results.append(LocalModelInfo(spec, True, matches[0].stat().st_size, str(matches[0]), "Bundled (MediaPipe)"))
                        continue
                # Fallback to bundled task model if MediaPipe 1.x removed legacy tflite
                bundled_task = self.bundle_models_dir / "face_landmarker.task"
                if bundled_task.exists():
                    results.append(LocalModelInfo(spec, True, bundled_task.stat().st_size, str(bundled_task), "MediaPipe Tasks Active"))
                else:
                    results.append(LocalModelInfo(spec, mp is not None, 0, "", "MediaPipe Tasks Runtime" if mp is not None else "MediaPipe Not Installed"))
                continue

            # Check local user cache first, then bundled assets/models
            cached = self.models_dir / spec.filename
            bundled_file = self.bundle_models_dir / spec.filename
            if cached.exists() and cached.is_file():
                sha = manifest.get(spec.key, {}).get("sha256_prefix") or self._file_sha256_prefix(cached)
                results.append(
                    LocalModelInfo(
                        spec=spec,
                        installed=True,
                        actual_size_bytes=cached.stat().st_size,
                        local_path=str(cached),
                        source="Local Cache",
                        sha256_prefix=sha,
                    )
                )
            elif bundled_file.exists() and bundled_file.is_file():
                results.append(
                    LocalModelInfo(
                        spec=spec,
                        installed=True,
                        actual_size_bytes=bundled_file.stat().st_size,
                        local_path=str(bundled_file),
                        source="Bundled (Installer)",
                        sha256_prefix=self._file_sha256_prefix(bundled_file),
                    )
                )
            else:
                results.append(LocalModelInfo(spec, False, 0, "", "Optional (Not Downloaded)"))

        # Discover any extra user-supplied .onnx models dropped into models_dir
        for extra in sorted(self.models_dir.glob("*.onnx")):
            if extra.name.lower() in known_filenames:
                continue
            custom_spec = ModelSpec(
                key=f"custom_{extra.stem}",
                name=f"Custom ONNX: {extra.stem}",
                version="Local",
                engine="ONNX Runtime CPU",
                license_name="User Provided",
                estimated_size_mb=round(extra.stat().st_size / (1024 * 1024), 2),
                bundled=False,
                filename=extra.name,
                description="User-added local ONNX model.",
            )
            results.append(
                LocalModelInfo(
                    spec=custom_spec,
                    installed=True,
                    actual_size_bytes=extra.stat().st_size,
                    local_path=str(extra),
                    source="User Custom Cache",
                    sha256_prefix=self._file_sha256_prefix(extra),
                )
            )
        return results

    def get_available_onnx_paths(self) -> list[Path]:
        """Return paths to all locally available ONNX models without triggering any download."""
        paths: list[Path] = []
        for folder in (self.models_dir, self.bundle_models_dir):
            if folder.exists():
                for f in sorted(folder.glob("*.onnx")):
                    if f not in paths:
                        paths.append(f)
        return paths

    def get_total_cached_size_mb(self) -> float:
        """Compute total size in MB of locally installed/cached AI models."""
        total = sum(m.actual_size_bytes for m in self.list_models() if m.installed)
        return total / (1024.0 * 1024.0)

    def download_model(
        self,
        model_key: str,
        progress_cb: Callable[[int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[bool, str]:
        """Manually download/update an optional ONNX model over HTTPS into the local cache."""
        spec = next((m for m in LIGHTWEIGHT_MODEL_CATALOG if m.key == model_key), None)
        if spec is None or not spec.download_url:
            return False, f"Model '{model_key}' has no downloadable URL."
        if not spec.download_url.startswith("https://"):
            return False, "Refusing insecure non-HTTPS model URL."

        dest = self.models_dir / spec.filename
        tmp_dest = dest.with_suffix(".onnx.part")
        self.log.info("Manual model download requested: %s from %s", spec.name, spec.download_url)

        try:
            ssl_ctx = ssl.create_default_context()
            req = urllib.request.Request(
                spec.download_url,
                headers={"User-Agent": "ABID-KYC-STUDIO/1.0"},
            )
            with urllib.request.urlopen(req, context=ssl_ctx, timeout=45.0) as resp:
                total_hdr = resp.headers.get("Content-Length")
                total_bytes = int(total_hdr) if total_hdr and total_hdr.isdigit() else 0
                hasher = hashlib.sha256()
                downloaded = 0
                with tmp_dest.open("wb") as fh:
                    while True:
                        if cancel_event and cancel_event.is_set():
                            fh.close()
                            tmp_dest.unlink(missing_ok=True)
                            return False, "Cancelled by user."
                        chunk = resp.read(32768)
                        if not chunk:
                            break
                        fh.write(chunk)
                        hasher.update(chunk)
                        downloaded += len(chunk)
                        if progress_cb:
                            pct = int(min(95, (downloaded * 95) / total_bytes)) if total_bytes > 0 else 0
                            progress_cb(pct, f"Downloaded {downloaded / 1024:.0f} KB...")

            if downloaded < 1024:
                tmp_dest.unlink(missing_ok=True)
                return False, "Downloaded file is unexpectedly small or invalid."

            tmp_dest.replace(dest)
            sha_prefix = hasher.hexdigest()[:12]
            manifest = self._load_manifest()
            manifest[spec.key] = {
                "filename": spec.filename,
                "version": spec.version,
                "sha256_prefix": sha_prefix,
            }
            self._save_manifest(manifest)
            if progress_cb:
                progress_cb(100, f"Cached locally ({downloaded / 1024:.0f} KB, SHA-256: {sha_prefix})")
            self.log.info("Cached local ONNX model %s -> %s (sha256=%s)", spec.key, dest, sha_prefix)
            return True, f"Downloaded and cached '{spec.name}' ({downloaded / 1024:.0f} KB)."
        except (urllib.error.URLError, OSError) as exc:
            tmp_dest.unlink(missing_ok=True)
            self.log.error("Model download failed (%s): %s", spec.key, exc)
            return False, str(exc)

    def remove_cached_model(self, model_key: str) -> tuple[bool, str]:
        """Remove an optional downloaded model from the local cache."""
        spec = next((m for m in LIGHTWEIGHT_MODEL_CATALOG if m.key == model_key), None)
        if spec is None:
            return False, "Unknown model key."
        if spec.bundled:
            return False, "Bundled models cannot be removed individually."
        cached = self.models_dir / spec.filename
        if not cached.exists():
            return False, "Model is not currently in the local cache."
        try:
            cached.unlink()
            manifest = self._load_manifest()
            manifest.pop(spec.key, None)
            self._save_manifest(manifest)
            return True, f"Removed cached model '{spec.name}'."
        except OSError as exc:
            return False, str(exc)
