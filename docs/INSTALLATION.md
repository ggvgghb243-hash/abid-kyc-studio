# Installation Guide — ABID KYC STUDIO

## System Requirements
- **OS**: Windows 10 (64-bit) or Windows 11 (64-bit)
- **Architecture**: x64 (`AMD64`)
- **Disk Space**: Minimum 500 MB free space
- **Permissions**: Standard user install supported (`PrivilegesRequired=lowest`); Administrator prompt appears only if choosing system-wide installation.

## Installing with Setup.exe
1. Download `ABID-KYC-STUDIO-Setup.exe` from GitHub Releases or GitHub Actions Artifacts.
2. Run `ABID-KYC-STUDIO-Setup.exe`.
3. Select the installation folder and optionally check **Create a desktop shortcut**.
4. When installation completes, the **10-step Bootstrap & Dependency Setup** runs automatically to verify the bundled runtime and optionally download official Google Android Platform-Tools (`adb.exe`) over HTTPS if you confirm.
5. Launch **ABID KYC STUDIO** from the Start Menu or Desktop shortcut.

## Uninstalling
- Open **Windows Settings > Apps > Installed Apps**, search for **ABID KYC STUDIO**, and click **Uninstall** (or use the Start Menu uninstall shortcut).
- Application binaries, logs, and app-managed tools are removed while your exported files in `Documents\ABID KYC STUDIO` are preserved.
