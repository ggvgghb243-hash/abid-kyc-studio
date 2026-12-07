# -*- mode: python ; coding: utf-8 -*-
import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).resolve().parent
SRC_DIR = ROOT / "src"

datas = [
    (str(ROOT / "assets" / "app.ico"), "assets"),
    (str(ROOT / "assets" / "logo.png"), "assets"),
    (str(ROOT / "README.md"), "."),
]
models_src = ROOT / "assets" / "models"
if models_src.exists():
    for pattern in ("*.onnx", "*.task", "*.tflite"):
        for mfile in models_src.glob(pattern):
            datas.append((str(mfile), "assets/models"))
binaries = []
hiddenimports = [
    "abid_kyc_studio",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "numpy",
    "PIL",
]

# Collect OpenCV, MediaPipe, and ONNX Runtime assets/DLLs cleanly without duplication
for pkg in ("cv2", "mediapipe", "onnxruntime"):
    try:
        pkg_datas, pkg_binaries, pkg_hidden = collect_all(pkg)
        datas.extend(pkg_datas)
        binaries.extend(pkg_binaries)
        hiddenimports.extend(pkg_hidden)
    except Exception:
        pass

# Bundle VC++ 2015-2022 runtime DLLs alongside the portable runtime when available
# so clean Windows 10/11 PCs can launch immediately without manual installs.
vc_dlls = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll")
search_dirs = [
    Path(sys.base_prefix),
    Path(sys.base_prefix) / "DLLs",
    Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32",
]
for dll_name in vc_dlls:
    for d in search_dirs:
        candidate = d / dll_name
        if candidate.exists():
            binaries.append((str(candidate), "."))
            break

# Deduplicate datas, binaries, and hiddenimports
def _dedup_pairs(items):
    seen = set()
    out = []
    for src, dst in items:
        key = (os.path.normcase(os.path.normpath(src)), os.path.normcase(os.path.normpath(dst)))
        if key not in seen:
            seen.add(key)
            out.append((src, dst))
    return out

datas = _dedup_pairs(datas)
binaries = _dedup_pairs(binaries)
hiddenimports = sorted(set(hiddenimports))

a = Analysis(
    [str(SRC_DIR / "abid_kyc_studio" / "main.py")],
    pathex=[str(SRC_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "PyQt5", "PyQt6", "IPython", "notebook"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ABID-KYC-STUDIO",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    icon=str(ROOT / "assets" / "app.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=["vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"],
    name="ABID-KYC-STUDIO-Portable",
)
