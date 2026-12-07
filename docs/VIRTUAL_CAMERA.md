# Virtual Camera Integration & Compatibility Guide

ABID KYC STUDIO includes an optional **Virtual Camera Manager** that detects DirectShow virtual camera drivers, checks digital signatures, and reports verified compatibility per application.

## Evaluated Virtual Camera Solutions
| Component | Architecture | Digital Signature | Auto-Install Support |
|---|---|---|---|
| **OBS Virtual Camera** (OBS Studio) | DirectShow Filter (`{A3FCE0F5-3493-419F-958A-ABA1250EC20B}`) | **Signed** (Official OBS Project Installer) | **Supported** (User-confirmed HTTPS + Authenticode verified) |
| **Unity Capture** (`UnityCaptureFilter64.dll`) | DirectShow Filter | **Unsigned** by default | **Detection Only** (Blocked from auto-install per signed-driver policy) |

## Application Compatibility Matrix
| Application | Behavior | Notes |
|---|---|---|
| **Windows Camera (UWP)** | **Unsupported / Limited** | UWP Windows Camera enumerates Media Foundation / PnP devices, not DirectShow-only filters. |
| **Google Chrome** | **Conditional** | Start Virtual Camera in OBS Studio first, then select the camera in `chrome://settings/content/camera` and allow camera permissions. |
| **Microsoft Edge** | **Conditional** | Start Virtual Camera in OBS Studio first, then select the camera in `edge://settings/content/camera` and allow camera permissions. |
| **Android Studio Emulator** | **Conditional** | Requires `-camera-back webcam0` or AVD `config.ini` webcam mapping; verify with `emulator -webcam-list`. |
| **LDPlayer** | **Limited** | LDPlayer uses its own bridged Android camera HAL and does not automatically expose DirectShow-only virtual cameras. Verify with `adb shell dumpsys media.camera`. |
| **DirectShow Desktop Apps** | **Compatible** | Apps supporting DirectShow Video Capture (`{860BB310-5D01-11d0-BD3B-00A0C911CE86}`) detect registered virtual cameras when active. |

## Safety & Privacy Boundaries
- Never installs unsigned or modified camera drivers.
- Never silently replaces physical cameras.
- Never injects prerecorded/synthetic facial footage or spoofs biometric liveness.
