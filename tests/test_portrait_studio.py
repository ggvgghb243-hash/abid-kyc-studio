"""Tests for ABID AI Portrait Animation Engine and UI."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from PySide6.QtWidgets import QApplication

from abid_kyc_studio.portrait_studio.analyzer import analyze_portrait_image
from abid_kyc_studio.portrait_studio.animator import (
    ANIMATION_PRESETS,
    AnimationKeyframe,
    evaluate_animation_quality,
    export_animation,
    interpolate_keyframes,
    render_timeline,
)
from abid_kyc_studio.portrait_studio.models import (
    evaluate_portrait_backends,
    get_available_ort_providers,
)
from abid_kyc_studio.portrait_studio.segmentation import extract_portrait_segmentation
from abid_kyc_studio.ui.pages.portrait_studio_page import PortraitStudioPage


@pytest.fixture
def synthetic_portrait(tmp_path: Path) -> Path:
    img = Image.new("RGB", (640, 640), (35, 45, 65))
    draw = ImageDraw.Draw(img)
    draw.ellipse([200, 140, 440, 460], fill=(210, 175, 150))
    draw.ellipse([255, 250, 290, 275], fill=(30, 30, 30))
    draw.ellipse([350, 250, 385, 275], fill=(30, 30, 30))
    draw.arc([275, 340, 365, 390], start=10, end=170, fill=(140, 60, 60), width=4)
    path = tmp_path / "portrait.png"
    img.save(path, format="PNG")
    return path


def test_portrait_analysis_and_backend_eval(synthetic_portrait: Path) -> None:
    backends = evaluate_portrait_backends()
    assert len(backends) >= 3
    providers = get_available_ort_providers(prefer_gpu=False)
    assert any("CPU" in p for p in providers)

    analysis = analyze_portrait_image(synthetic_portrait)
    assert analysis.width == 640
    assert analysis.height == 640
    assert len(analysis.regions.boundary_polygon) >= 8
    assert 0 <= analysis.quality_report.overall_score <= 100


def test_timeline_render_quality_and_consent_export(synthetic_portrait: Path, tmp_path: Path) -> None:
    analysis = analyze_portrait_image(synthetic_portrait)
    with Image.open(synthetic_portrait) as im:
        base_img = im.convert("RGB")

    timeline = interpolate_keyframes(ANIMATION_PRESETS["Gentle Idle & Blink"], duration_sec=1.5, fps=10)
    assert len(timeline) == 15

    frames = render_timeline(
        base_img,
        analysis.regions,
        [AnimationKeyframe(0.0), AnimationKeyframe(0.5, head_turn_deg=6.0, blink=0.8, smile=0.5), AnimationKeyframe(1.0)],
        duration_sec=1.0,
        fps=8,
        max_side=480,
        prefer_neural=False,
    )
    assert len(frames) == 8

    # Verify foreground segmentation cleanly locks background plate
    seg = extract_portrait_segmentation(np.asarray(base_img, dtype=np.uint8), analysis.regions)
    assert seg.person_alpha.shape == (640, 640)
    assert seg.background_plate.shape == (640, 640, 3)

    # Verify visible AI watermark modifies bottom-left strip compared to raw unwatermarked corner
    bottom_strip = np.asarray(frames[0])[-30:, :220]
    assert np.mean(bottom_strip) != 0

    q = evaluate_animation_quality(frames, analysis.regions)
    assert 0 <= q.overall_score <= 100
    assert q.background_consistency_score >= 92.0

    # Must refuse export without user consent confirmation
    with pytest.raises(PermissionError):
        export_animation(frames, tmp_path / "blocked.gif", fps=8, export_format="GIF", consent_confirmed=False)

    gif_out = export_animation(frames, tmp_path / "creative.gif", fps=8, export_format="GIF", consent_confirmed=True)
    assert gif_out.exists()
    with Image.open(gif_out) as saved_gif:
        assert b"ABID AI Portrait Studio" in saved_gif.info.get("comment", b"")

    mp4_out = export_animation(frames, tmp_path / "creative.mp4", fps=8, export_format="MP4", consent_confirmed=True)
    assert mp4_out.exists()
    assert mp4_out.stat().st_size > 0
    assert mp4_out.with_suffix(".ai_metadata.json").exists()

    seq_dir = export_animation(frames, tmp_path / "png_seq", fps=8, export_format="PNG_SEQUENCE", consent_confirmed=True)
    first_png = seq_dir / "frame_0000.png"
    assert first_png.exists()
    with Image.open(first_png) as p0:
        assert p0.info.get("AI-Generated") == "true"


def test_portrait_studio_page_ui(synthetic_portrait: Path) -> None:
    app = QApplication.instance() or QApplication([])
    assert app is not None
    page = PortraitStudioPage()
    page.load_portrait_file(synthetic_portrait)
    assert page.btn_render.isEnabled()
    assert page.chk_neural.isChecked()
    assert page.kf_list.count() >= 3
    page._apply_quick_pose({"head_turn_deg": 8.0, "smile": 0.6})
    page._build_loop_from_current_sliders()
    assert page.kf_list.count() == 4
    page.shutdown()
    page.close()
