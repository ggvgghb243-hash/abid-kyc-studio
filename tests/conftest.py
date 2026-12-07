"""Pytest configuration and shared fixtures."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture
def sample_png_path(tmp_path: Path) -> Path:
    """Create a crisp high-resolution test PNG image with geometric detail."""
    img = Image.new("RGB", (1000, 700), (140, 145, 150))
    draw = ImageDraw.Draw(img)
    for x in range(100, 900, 40):
        draw.rectangle([x, 120, x + 20, 580], fill=(30, 50, 90))
    draw.rectangle([200, 200, 800, 500], outline=(240, 240, 240), width=6)
    path = tmp_path / "sample_doc.png"
    img.save(path, format="PNG")
    return path


@pytest.fixture
def sample_jpg_path(tmp_path: Path) -> Path:
    """Create a sample JPEG image."""
    arr = np.full((640, 860, 3), 128, dtype=np.uint8)
    arr[100:540, 150:710] = [200, 200, 200]
    path = tmp_path / "sample_doc.jpg"
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=92)
    return path
