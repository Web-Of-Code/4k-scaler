# 4K Scaler

Upscales video to 4K on your own GPU. Nothing leaves the machine.

**Download:** [latest release](https://github.com/Web-Of-Code/4k-scaler/releases/latest) · **Platform:** Windows · **Licence:** MIT · **More apps:** [Web of Code](https://github.com/Web-Of-Code)

> The Windows builds are not code-signed yet. If SmartScreen warns, choose **More info**, then **Run anyway**.

## Built with

Python 3.12, PySide6, PyTorch.

## Build from source

1. `python -m venv .venv` then `.venv\Scripts\pip install -r requirements.txt`
2. `.\build.ps1` builds the exe with PyInstaller; `installer\4kscaler.iss` builds the installer.

## Notes

- Model weights (Real-ESRGAN) download on first use, about 65 MB each.
- The release download is the CPU build: it runs on any PC but is slow. For NVIDIA GPU speed, build from source with CUDA PyTorch.
- Third-party projects and their licences: `THIRD-PARTY-NOTICES.md`.

## Licence

MIT. Free, as-is, no warranty.
