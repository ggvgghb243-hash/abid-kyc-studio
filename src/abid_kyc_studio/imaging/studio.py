"""Non-destructive image preparation studio."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class ImageMetadata:
    """Read-only metadata extracted from the original uploaded image."""

    file_path: Path
    file_name: str
    image_format: str
    width: int
    height: int
    file_size_bytes: int
    color_mode: str
    dpi: Tuple[int, int] | None

    @property
    def resolution_label(self) -> str:
        return f"{self.width} × {self.height} px"

    @property
    def file_size_label(self) -> str:
        if self.file_size_bytes >= 1024 * 1024:
            return f"{self.file_size_bytes / (1024 * 1024):.2f} MB"
        if self.file_size_bytes >= 1024:
            return f"{self.file_size_bytes / 1024:.1f} KB"
        return f"{self.file_size_bytes} B"


@dataclass
class ImageEditParams:
    """Ordinary, non-destructive image adjustment parameters."""

    rotation_deg: float = 0.0
    crop_left: float = 0.0
    crop_top: float = 0.0
    crop_right: float = 1.0
    crop_bottom: float = 1.0
    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0
    brightness: float = 0.0   # -1.0 to +1.0
    contrast: float = 0.0     # -1.0 to +1.0
    exposure: float = 0.0     # -2.0 to +2.0 EV
    sharpness: float = 1.0    #  0.0 to  3.0

    def clamped(self) -> "ImageEditParams":
        left = max(0.0, min(0.95, self.crop_left))
        top = max(0.0, min(0.95, self.crop_top))
        right = max(left + 0.05, min(1.0, self.crop_right))
        bottom = max(top + 0.05, min(1.0, self.crop_bottom))
        return ImageEditParams(
            rotation_deg=max(-180.0, min(180.0, self.rotation_deg)),
            crop_left=left,
            crop_top=top,
            crop_right=right,
            crop_bottom=bottom,
            zoom=max(0.25, min(4.0, self.zoom)),
            pan_x=max(-0.5, min(0.5, self.pan_x)),
            pan_y=max(-0.5, min(0.5, self.pan_y)),
            brightness=max(-1.0, min(1.0, self.brightness)),
            contrast=max(-1.0, min(1.0, self.contrast)),
            exposure=max(-2.0, min(2.0, self.exposure)),
            sharpness=max(0.0, min(3.0, self.sharpness)),
        )


class ImageStudioSession:
    """Manages an immutable original image and non-destructive editing pipeline."""

    def __init__(self) -> None:
        self.original_image: Image.Image | None = None
        self.metadata: ImageMetadata | None = None

    def load_image(self, file_path: Path) -> ImageMetadata:
        """Load JPG, JPEG, or PNG safely without modifying the original file."""
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported image format '{path.suffix}'. Allowed: JPG, JPEG, PNG.")

        with Image.open(path) as img:
            raw_format = (img.format or path.suffix.lstrip(".")).upper()
            dpi_info = img.info.get("dpi")
            dpi = (int(dpi_info[0]), int(dpi_info[1])) if isinstance(dpi_info, tuple) and len(dpi_info) >= 2 else None
            oriented = ImageOps.exif_transpose(img)
            rgb = oriented.convert("RGB")

        self.original_image = rgb
        self.metadata = ImageMetadata(
            file_path=path,
            file_name=path.name,
            image_format=raw_format,
            width=rgb.width,
            height=rgb.height,
            file_size_bytes=path.stat().st_size,
            color_mode=rgb.mode,
            dpi=dpi,
        )
        return self.metadata

    def render_processed(self, params: ImageEditParams) -> Image.Image:
        """Apply non-destructive crop, rotate, zoom/pan, and tonal adjustments."""
        if self.original_image is None:
            raise RuntimeError("No image loaded in Image Studio.")

        p = params.clamped()
        img = self.original_image.copy()

        # 1. Normalized crop
        w, h = img.size
        x1 = int(round(p.crop_left * w))
        y1 = int(round(p.crop_top * h))
        x2 = int(round(p.crop_right * w))
        y2 = int(round(p.crop_bottom * h))
        if x2 > x1 + 4 and y2 > y1 + 4 and (x1 > 0 or y1 > 0 or x2 < w or y2 < h):
            img = img.crop((x1, y1, x2, y2))

        # 2. Rotation
        if abs(p.rotation_deg) > 1e-3:
            img = img.rotate(-p.rotation_deg, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(18, 22, 31))

        # 3. Framing zoom & pan (ordinary viewport positioning)
        if abs(p.zoom - 1.0) > 1e-3 or abs(p.pan_x) > 1e-3 or abs(p.pan_y) > 1e-3:
            cw, ch = img.size
            if p.zoom > 1.0:
                crop_w = max(16, int(round(cw / p.zoom)))
                crop_h = max(16, int(round(ch / p.zoom)))
                cx = (cw / 2.0) - (p.pan_x * cw * 0.5)
                cy = (ch / 2.0) - (p.pan_y * ch * 0.5)
                left = int(max(0, min(cw - crop_w, cx - crop_w / 2.0)))
                top = int(max(0, min(ch - crop_h, cy - crop_h / 2.0)))
                img = img.crop((left, top, left + crop_w, top + crop_h)).resize((cw, ch), Image.Resampling.LANCZOS)
            else:
                scaled_w = max(16, int(round(cw * p.zoom)))
                scaled_h = max(16, int(round(ch * p.zoom)))
                resized = img.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
                canvas = Image.new("RGB", (cw, ch), (18, 22, 31))
                paste_x = int(round((cw - scaled_w) / 2.0 + p.pan_x * cw * 0.35))
                paste_y = int(round((ch - scaled_h) / 2.0 + p.pan_y * ch * 0.35))
                canvas.paste(resized, (paste_x, paste_y))
                img = canvas

        # 4. Exposure & Brightness & Contrast via NumPy / OpenCV
        arr = np.asarray(img, dtype=np.float32)

        if abs(p.exposure) > 1e-3:
            arr *= float(2.0 ** p.exposure)

        if abs(p.brightness) > 1e-3:
            arr += p.brightness * 127.5

        if abs(p.contrast) > 1e-3:
            factor = 1.0 + p.contrast if p.contrast >= 0 else 1.0 / (1.0 - p.contrast * 0.85)
            arr = (arr - 127.5) * factor + 127.5

        arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)

        # 5. Sharpness
        if abs(p.sharpness - 1.0) > 1e-3:
            if cv2 is not None and p.sharpness > 1.0:
                blurred = cv2.GaussianBlur(arr_u8, (0, 0), sigmaX=1.2)
                amount = p.sharpness - 1.0
                sharpened = cv2.addWeighted(arr_u8, 1.0 + amount, blurred, -amount, 0)
                out_img = Image.fromarray(sharpened, mode="RGB")
            else:
                out_img = ImageEnhance.Sharpness(Image.fromarray(arr_u8, mode="RGB")).enhance(p.sharpness)
        else:
            out_img = Image.fromarray(arr_u8, mode="RGB")

        return out_img

    def export_image(
        self,
        destination: Path,
        params: ImageEditParams,
        export_format: str = "PNG",
        jpeg_quality: int = 95,
    ) -> tuple[Path, int, int, int]:
        """Export processed image to a new path; refuses to overwrite the original source."""
        if self.metadata is None:
            raise RuntimeError("No image loaded.")

        dest = Path(destination)
        if dest.resolve() == self.metadata.file_path.resolve():
            raise ValueError("Refusing to overwrite the original uploaded file. Choose a new export path.")

        rendered = self.render_processed(params)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fmt = export_format.upper()
        if fmt in {"JPG", "JPEG"}:
            rendered.save(dest, format="JPEG", quality=max(50, min(100, jpeg_quality)), optimize=True)
        else:
            rendered.save(dest, format="PNG", optimize=True)

        return dest, rendered.width, rendered.height, dest.stat().st_size
