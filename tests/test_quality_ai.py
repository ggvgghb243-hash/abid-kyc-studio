"""Tests for local Image Quality AI engine."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from abid_kyc_studio.imaging.quality_ai import analyze_image_quality


def test_quality_ai_sharp_vs_blurry_and_dark() -> None:
    # Sharp checkerboard-like document pattern
    arr = np.full((720, 960, 3), 170, dtype=np.uint8)
    for y in range(80, 640, 24):
        arr[y : y + 8, 120:840] = 35
    sharp_img = Image.fromarray(arr, mode="RGB")

    sharp_report = analyze_image_quality(sharp_img, min_width=800, min_height=600, blur_threshold=50.0)
    assert not sharp_report.is_blurry
    assert sharp_report.lighting_status == "Balanced"
    assert sharp_report.resolution_status == "Pass"
    assert sharp_report.overall_score >= 75

    # Heavily blurred dark low-res image
    blurry_dark = sharp_img.resize((320, 240)).filter(ImageFilter.GaussianBlur(radius=6))
    dark_arr = (np.asarray(blurry_dark, dtype=np.float32) * 0.2).astype(np.uint8)
    bad_img = Image.fromarray(dark_arr, mode="RGB")

    bad_report = analyze_image_quality(bad_img, min_width=800, min_height=600, blur_threshold=50.0)
    assert bad_report.is_blurry
    assert "Dark" in bad_report.lighting_status
    assert bad_report.resolution_status == "Too Low"
    assert bad_report.overall_score < sharp_report.overall_score
    assert len(bad_report.recommendations) >= 2
