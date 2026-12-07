# ABID KYC STUDIO

Production-oriented Windows desktop environment for legitimate identity-document preparation, local image quality analysis, physical camera diagnostics, and LDPlayer/ADB diagnostics.

## Key Capabilities
- **Windows Installer (`ABID-KYC-STUDIO-Setup.exe`)**: Two-stage Inno Setup + PyInstaller architecture with Start Menu & optional Desktop shortcuts, Windows Installed Apps registration, and clean uninstaller (preserving user documents).
- **10-Step Live Bootstrap Setup**: Transparently inspects Windows compatibility, CPU architecture, storage, bundled runtime, PySide6/CV/AI dependencies, and optional Google Android Platform-Tools (`adb.exe`) over HTTPS with user confirmation.
- **Image Studio**: Non-destructive JPG/JPEG/PNG loading, drag-and-drop, crop, rotate, zoom, pan positioning, brightness, contrast, exposure, sharpness, before/after comparison, and metadata-preserving export.
- **Local Image Quality AI**: 100% offline blur detection, lighting analysis, resolution checks, centering check, and face-position guidance using OpenCV, MediaPipe, and ONNX Runtime.
- **LDPlayer & ADB Diagnostics**: Dynamic LDPlayer discovery, dynamic config/vbox port inspection (never hardcoded), manual ADB path selection, device properties, and screenshot capture.
- **Camera Diagnostics**: Honest USB & built-in webcam detection, Windows privacy permission check, FPS/resolution probing, and explicit `"NO PHYSICAL CAMERA DETECTED"` reporting without simulation.

## Documentation
- [Installation Guide](docs/INSTALLATION.md)
- [Build & GitHub Actions Guide](docs/BUILD.md)
- [Troubleshooting Guide](docs/TROUBLESHOOTING.md)
- [Virtual Camera Compatibility Guide](docs/VIRTUAL_CAMERA.md)
