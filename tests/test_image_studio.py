"""Tests for Image Studio loading, non-destructive processing, and export."""
from __future__ import annotations

from pathlib import Path

import pytest

from abid_kyc_studio.imaging.studio import ImageEditParams, ImageStudioSession


def test_image_upload_and_metadata(sample_png_path: Path, sample_jpg_path: Path, tmp_path: Path) -> None:
    session = ImageStudioSession()
    meta_png = session.load_image(sample_png_path)
    assert meta_png.width == 1000
    assert meta_png.height == 700
    assert meta_png.image_format == "PNG"

    meta_jpg = session.load_image(sample_jpg_path)
    assert meta_jpg.width == 860
    assert meta_jpg.height == 640
    assert meta_jpg.image_format == "JPEG"

    bad_file = tmp_path / "doc.bmp"
    bad_file.write_bytes(b"BM")
    with pytest.raises(ValueError):
        session.load_image(bad_file)


def test_non_destructive_transforms_and_export(sample_png_path: Path, tmp_path: Path) -> None:
    orig_bytes = sample_png_path.read_bytes()
    session = ImageStudioSession()
    session.load_image(sample_png_path)

    params = ImageEditParams(
        rotation_deg=90.0,
        crop_left=0.1,
        crop_top=0.1,
        crop_right=0.9,
        crop_bottom=0.9,
        zoom=1.2,
        pan_x=0.1,
        pan_y=-0.1,
        brightness=0.1,
        contrast=0.15,
        exposure=0.2,
        sharpness=1.4,
    )
    rendered = session.render_processed(params)
    # 1000x700 cropped 80% -> 800x560, rotated 90 deg -> 560x800
    assert rendered.width == 560
    assert rendered.height == 800

    with pytest.raises(ValueError):
        session.export_image(sample_png_path, params)

    out_path = tmp_path / "exported.jpg"
    saved_path, w, h, sz = session.export_image(out_path, params, export_format="JPEG", jpeg_quality=90)
    assert saved_path.exists()
    assert (w, h) == (560, 800)
    assert sz > 0
    assert sample_png_path.read_bytes() == orig_bytes
