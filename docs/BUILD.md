# Build Guide — ABID KYC STUDIO

## Automated Cloud Build (GitHub Actions)
1. Push this repository to GitHub (`main` or `master` branch, or tag `v1.0.0`).
2. GitHub Actions workflow `.github/workflows/build.yml` runs on `windows-latest` with Python 3.11:
   - Installs dependencies from `requirements.txt`
   - Runs `pytest -v` (`QT_QPA_PLATFORM=offscreen`)
   - Builds `dist/ABID-KYC-STUDIO-Portable/` using `packaging/abid_kyc_studio.spec`
   - Runs `--self-check` on the frozen executable
   - Builds `dist/ABID-KYC-STUDIO-Setup.exe` via Inno Setup 6 (`installer/abid_kyc_studio.iss`)
   - Uploads both artifacts (`ABID-KYC-STUDIO-Setup` and `ABID-KYC-STUDIO-Portable`).

## Local Build Commands (Windows)
```powershell
python -m pip install -r requirements.txt
python assets/generate_icon.py
pytest -v
pyinstaller --noconfirm packaging/abid_kyc_studio.spec
& "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" installer/abid_kyc_studio.iss
```
