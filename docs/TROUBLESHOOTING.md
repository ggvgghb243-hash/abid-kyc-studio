# Troubleshooting Guide — ABID KYC STUDIO

## Camera Diagnostics shows "NO PHYSICAL CAMERA DETECTED"
- This is expected if your desktop PC has no USB or integrated webcam attached.
- If a webcam is attached:
  1. Open **Device Manager > Cameras** and confirm the camera driver reports **OK**.
  2. Open **Windows Settings > Privacy & security > Camera** and enable **Camera access** and **Let desktop apps access your camera**.
  3. Close other apps that may lock the camera stream (browsers, Zoom, OBS, Teams).

## LDPlayer / ADB Connection Issues
- Enable ADB Debugging inside **LDPlayer Settings > Other Settings** (`Open local connection` or `Open remote connection`).
- Use **Emulator Manager -> Scan LDPlayer & ADB** to inspect the VM's configured endpoint instead of assuming port `5555`.
- If system `adb.exe` conflicts with LDPlayer's bundled `adb.exe`, click **Select adb.exe** and point directly to LDPlayer's `adb.exe`.

## Exporting Diagnostic Reports
- Open **Logs -> Export Diagnostic Report**.
- By default, usernames, home paths, and token-like patterns are automatically redacted, and private images are never included.
