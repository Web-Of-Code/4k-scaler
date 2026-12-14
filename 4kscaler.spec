# PyInstaller spec. Build via build.ps1 (it stages build/bin/ffmpeg.exe + ffprobe.exe first).
from PyInstaller.utils.hooks import collect_submodules

ICON = "assets/logo.ico"
# spandrel loads every model architecture (O6); basicsr/realesrgan stay in the venv only as
# the test reference and are excluded from the bundle.
hidden = collect_submodules("spandrel")
datas = [
    ("assets/logo.png", "assets"),
    ("weights/realesr-general-x4v3.pth", "weights"),
    ("weights/RealESRGAN_x4plus.pth", "weights"),
    ("weights/RealESRGAN_x4plus_anime_6B.pth", "weights"),
    ("weights/realesr-general-wdn-x4v3.pth", "weights"),
    ("build/bin/ffmpeg.exe", "bin"),
    ("build/bin/ffprobe.exe", "bin"),
]
# onnxruntime/onnx: O7 DirectML backend is CLI-dev only, not bundled.
excludes = ["basicsr", "realesrgan", "onnxruntime", "onnx", "onnxscript", "onnx_ir", "ml_dtypes", "tkinter", "matplotlib", "pytest", "IPython", "notebook", "tensorboard",
            "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore",
            "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtPdf", "PySide6.QtMultimedia"]

def analysis(script):
    return Analysis([script], pathex=["."], datas=datas, hiddenimports=hidden,
                    excludes=excludes, noarchive=False)

a_gui = analysis("packaging/launch_gui.py")
a_cli = analysis("packaging/launch_cli.py")
MERGE((a_gui, "4kscaler", "4kscaler"), (a_cli, "4kscaler-cli", "4kscaler-cli"))

pyz_gui = PYZ(a_gui.pure)
pyz_cli = PYZ(a_cli.pure)
exe_gui = EXE(pyz_gui, a_gui.scripts, [], exclude_binaries=True, name="4kscaler",
              console=False, icon=ICON)
exe_cli = EXE(pyz_cli, a_cli.scripts, [], exclude_binaries=True, name="4kscaler-cli",
              console=True, icon=ICON)
coll = COLLECT(exe_gui, a_gui.binaries, a_gui.datas,
               exe_cli, a_cli.binaries, a_cli.datas,
               name="4kscaler")
