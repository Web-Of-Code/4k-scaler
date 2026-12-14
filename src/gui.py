"""PySide6 GUI for the 4K Scaler. Launch: venv\\Scripts\\python -m src.gui [video ...]"""
from __future__ import annotations

import ctypes
import os
import shutil
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QSettings, Qt, QThread, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import (QColor, QDesktopServices, QGuiApplication, QIcon, QImage, QPainter, QPen,
                           QPixmap)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QProgressBar, QPushButton, QSizePolicy, QSlider, QSpinBox,
                               QStackedWidget, QSystemTrayIcon, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from . import i18n
from .i18n import tr
from .hardware import HwInfo, default_tile, detect_fast, forced_mode, refine_with_torch
from .upscaler_engine import (DEFAULT_TILE, DENOISE_MODEL, EIGHT_BIT_ONLY, MODEL_EXTS, MODELS,
                              NVENC_CODECS, ROOT, Cancelled, EngineError, Upscaler, VideoInfo,
                              default_codec, denoise_available, inspect_model, list_user_models,
                              load_descriptor, model_available, preload, probe, target_size,
                              user_models_dir)

VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv", ".flv", ".ts")
INFO_KEYS = ("resolution", "fps", "frames", "duration", "audio", "output_size")
CODECS = [("HEVC (H.265) NVENC", "hevc_nvenc"), ("AV1 NVENC", "av1_nvenc"), ("H.264 NVENC", "h264_nvenc"),
          ("HEVC (H.265) x265", "libx265"), ("H.264 x264", "libx264")]
# RRDB models: too slow on CPU, disabled there (not offered with a warning)
CPU_BLOCKED_MODELS = ("x4plus", "x4plus-anime")
ETA_WARN_SEC = 1800
# Tests point this at an .ini file so they never touch the user's real settings (registry).
SETTINGS_ENV = "UP4K_SETTINGS_INI"

STYLE = """
QWidget { font-size: 13px; }
QGroupBox { font-weight: 600; border: 1px solid palette(mid); border-radius: 6px;
            margin-top: 10px; padding-top: 8px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
#drop { border: 2px dashed palette(mid); border-radius: 8px; padding: 14px; }
#drop[hover="true"] { border-color: palette(highlight); }
#preview { background: #111; border-radius: 6px; color: #888; }
QPushButton { padding: 6px 14px; }
#notice { background: #fff3cd; color: #5c4400; border: 1px solid #e0b84a;
          border-radius: 6px; padding: 6px 10px; }
#etawarn { color: #b45309; font-weight: 600; }
"""


def app_settings() -> QSettings:
    ini = os.environ.get(SETTINGS_ENV)
    return QSettings(ini, QSettings.IniFormat) if ini else QSettings("4KScaler", "4KScaler")


def fmt_time(sec: float) -> str:
    sec = int(max(sec, 0))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def to_u8(frame: np.ndarray) -> np.ndarray:
    return frame if frame.dtype == np.uint8 else (frame >> 8).astype(np.uint8)


def bgr_to_qimage(frame, max_w: int | None = 960) -> QImage:
    frame = to_u8(frame)
    h, w = frame.shape[:2]
    if max_w and w > max_w:
        frame = cv2.resize(frame, (max_w, round(h * max_w / w)), interpolation=cv2.INTER_AREA)
        h, w = frame.shape[:2]
    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()


# ---------------------------------------------------------------- hardware loading
class HwLoader(QObject):
    """Process-wide background hardware detection, so the window shows before torch loads.

    Stage 1 (~1 s): nvidia-smi + NVENC/AV1 probes -> `ready`. Stage 2: import torch and the model
    code (warm start for the first job); if torch then has no CUDA, `ready` fires again with cpu
    mode. Results are cached per UP4K_FORCE_MODE value; a forced cpu mode needs no probing."""
    ready = Signal(object, object)   # (force, HwInfo)
    _inst: "HwLoader | None" = None

    def __init__(self):
        super().__init__()
        self.cache: dict = {}
        self.running: set = set()

    @classmethod
    def get(cls) -> "HwLoader":
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def request(self, force) -> HwInfo | None:
        if force in self.cache:
            return self.cache[force]
        if force == "cpu":
            self.cache[force] = HwInfo("cpu", forced=True)
            return self.cache[force]
        if force not in self.running:
            self.running.add(force)
            threading.Thread(target=self._run, args=(force,), daemon=True, name="up4k-hw").start()
        return None

    def _run(self, force):
        try:
            hw = detect_fast(force)
        except Exception:  # noqa: BLE001
            hw = HwInfo("cpu")
        self._publish(force, hw)
        try:
            preload()
            hw2 = refine_with_torch(hw)
        except Exception:  # noqa: BLE001  torch broken: the job will report it
            hw2 = hw
        if hw2 != hw:
            self._publish(force, hw2)

    def _publish(self, force, hw):
        self.cache[force] = hw
        try:
            self.ready.emit(force, hw)
        except RuntimeError:   # app shutting down
            pass


# ---------------------------------------------------------------- workers
class Worker(QObject):
    """Runs Upscaler.process in a QThread; engine callbacks become Qt signals."""
    progress = Signal(int, int, float, float)
    preview = Signal(QImage)
    finished = Signal(dict)
    cancelled = Signal()
    failed = Signal(str, str, object, str)   # english text, key, params, detail
    event = Signal(str, object)              # (i18n key, params) engine notices

    def __init__(self, src: str, dst: str, **opts):
        super().__init__()
        self.src, self.dst = src, dst
        self.up = Upscaler(on_progress=self.progress.emit,
                           on_preview=lambda f: self.preview.emit(bgr_to_qimage(f)),
                           on_event=self.event.emit, **opts)

    @Slot()
    def run(self):
        try:
            self.finished.emit(self.up.process(self.src, self.dst))
        except Cancelled:
            self.cancelled.emit()
        except EngineError as e:
            self.failed.emit(e.message, e.key or "", e.params, e.detail)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}", "", {}, "")


class PreviewBridge(QObject):
    """Carries a before/after preview result from a plain thread to the GUI thread."""
    done = Signal(QImage, QImage)
    failed = Signal(str, str, object, str)


def run_preview(bridge: PreviewBridge, src: str, **opts) -> threading.Thread:
    """Upscale one frame off the GUI thread. Before = source scaled bicubic to the output size."""
    def work():
        try:
            frame, out = Upscaler(**opts).preview_frame(src)
            h, w = out.shape[:2]
            before = cv2.resize(to_u8(frame), (w, h), interpolation=cv2.INTER_CUBIC)
            bridge.done.emit(bgr_to_qimage(before, None), bgr_to_qimage(out, None))
        except EngineError as e:
            bridge.failed.emit(e.message, e.key or "", e.params, e.detail)
        except RuntimeError as e:
            if "already deleted" in str(e):   # window closed while the preview ran
                return
            bridge.failed.emit(f"{type(e).__name__}: {e}", "", {}, "")
        except Exception as e:  # noqa: BLE001
            try:
                bridge.failed.emit(f"{type(e).__name__}: {e}", "", {}, "")
            except RuntimeError:
                pass
    t = threading.Thread(target=work, daemon=True, name="up4k-preview")
    t.start()
    return t


# ---------------------------------------------------------------- widgets
class DropArea(QLabel):
    dropped = Signal(list)

    def __init__(self):
        super().__init__(tr("drop.hint"))
        self.setObjectName("drop")
        self.setAlignment(Qt.AlignCenter)
        self.setAcceptDrops(True)
        self.setMinimumHeight(70)

    def _hover(self, on: bool):
        self.setProperty("hover", on)
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self._hover(True)

    def dragLeaveEvent(self, e):
        self._hover(False)

    def dropEvent(self, e):
        self._hover(False)
        urls = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if urls:
            self.dropped.emit(urls)


class CompareView(QWidget):
    """Before/after split view. Left button drags the split, wheel zooms around the cursor,
    double-click resets. Both images have the same (output) size."""
    MAX_ZOOM = 16.0

    def __init__(self):
        super().__init__()
        self.before: QImage | None = None
        self.after: QImage | None = None
        self.split = 0.5
        self.zoom = 1.0
        self.center = QPointF(0, 0)   # image point shown at the widget centre
        self.labels = ("", "")
        self._cache = None            # (key, before layer, after layer)
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setCursor(Qt.SplitHCursor)

    def set_images(self, before: QImage, after: QImage):
        self.before, self.after = before, after
        self.reset_view()

    def reset_view(self):
        self.zoom, self.split = 1.0, 0.5
        if self.after is not None:
            self.center = QPointF(self.after.width() / 2, self.after.height() / 2)
        self._cache = None
        self.update()

    def _geom(self):
        """(scale, x offset, y offset) of the image in widget coordinates."""
        iw, ih = self.after.width(), self.after.height()
        W, H = self.width(), self.height()
        s = min(W / iw, H / ih) * self.zoom
        dw, dh = iw * s, ih * s
        ox = (W - dw) / 2 if dw <= W else min(0.0, max(W - dw, W / 2 - self.center.x() * s))
        oy = (H - dh) / 2 if dh <= H else min(0.0, max(H - dh, H / 2 - self.center.y() * s))
        return s, ox, oy

    def _layers(self):
        s, ox, oy = self._geom()
        key = (self.width(), self.height(), round(s, 6), round(ox, 2), round(oy, 2))
        if self._cache is None or self._cache[0] != key:
            target = QRectF(ox, oy, self.after.width() * s, self.after.height() * s)
            layers = []
            for img in (self.before, self.after):
                pm = QPixmap(self.size())
                pm.fill(QColor("#111"))
                p = QPainter(pm)
                p.setRenderHint(QPainter.SmoothPixmapTransform, self.zoom < 2)
                p.drawImage(target, img)
                p.end()
                layers.append(pm)
            self._cache = (key, *layers)
        return self._cache[1], self._cache[2]

    def split_x(self) -> float:
        return self.split * self.width()

    def paintEvent(self, _e):
        p = QPainter(self)
        if self.before is None or self.after is None:
            p.fillRect(self.rect(), QColor("#111"))
            return
        b, a = self._layers()
        x = self.split_x()
        p.drawPixmap(QRectF(0, 0, x, self.height()), b, QRectF(0, 0, x, self.height()))
        p.drawPixmap(QRectF(x, 0, self.width() - x, self.height()), a,
                     QRectF(x, 0, self.width() - x, self.height()))
        p.setPen(QPen(QColor("white"), 2))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        p.setPen(QColor("white"))
        p.drawText(QRectF(8, 6, max(x - 16, 0), 20), Qt.AlignLeft, self.labels[0])
        p.drawText(QRectF(x + 8, 6, max(self.width() - x - 16, 0), 20), Qt.AlignRight, self.labels[1])
        p.end()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._drag(e.position().x())

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self._drag(e.position().x())

    def _drag(self, x: float):
        self.split = min(max(x / max(self.width(), 1), 0.0), 1.0)
        self.update()

    def mouseDoubleClickEvent(self, _e):
        self.reset_view()

    def wheelEvent(self, e):
        if self.after is None:
            return
        self.zoom_at(e.position(), 1.25 ** (e.angleDelta().y() / 120))

    def zoom_at(self, pos: QPointF, factor: float):
        s, ox, oy = self._geom()
        ix, iy = (pos.x() - ox) / s, (pos.y() - oy) / s    # image point under the cursor
        self.zoom = min(max(self.zoom * factor, 1.0), self.MAX_ZOOM)
        s2 = self._geom()[0]
        # keep (ix, iy) under the cursor: centre = point that lands at the widget centre
        self.center = QPointF(ix + (self.width() / 2 - pos.x()) / s2,
                              iy + (self.height() / 2 - pos.y()) / s2)
        self.update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._cache = None


class TaskbarProgress:
    """Progress on the window's taskbar button via ITaskbarList3 (raw COM vtable calls through
    ctypes). Silently does nothing off Windows, offscreen, or if COM refuses."""
    NOPROGRESS, INDETERMINATE, NORMAL, ERROR, PAUSED = 0, 1, 2, 4, 8
    _CLSID = "{56FDF344-FD6D-11d0-958A-006097C9A090}"
    # ITaskbarList3, then ITaskbarList4 (derives from 3, same vtable slots): some Windows builds
    # (seen on 26300) answer only the newer IID with E_NOINTERFACE for ITaskbarList3.
    _IIDS = ("{ea1afb91-9e28-4b86-90e9-9e9f8a5eee84}", "{c43dc798-95d1-4bea-9030-bb99e2983a1a}")

    def __init__(self):
        self._p = None
        if os.name != "nt" or QGuiApplication.platformName() != "windows":
            return
        try:
            from ctypes import wintypes  # noqa: F401

            class GUID(ctypes.Structure):
                _fields_ = [("a", ctypes.c_ulong), ("b", ctypes.c_ushort), ("c", ctypes.c_ushort),
                            ("d", ctypes.c_ubyte * 8)]
            ole32 = ctypes.windll.ole32
            clsid = GUID()
            ole32.CLSIDFromString(ctypes.c_wchar_p(self._CLSID), ctypes.byref(clsid))
            for s in self._IIDS:
                iid, p = GUID(), ctypes.c_void_p()
                ole32.IIDFromString(ctypes.c_wchar_p(s), ctypes.byref(iid))
                if ole32.CoCreateInstance(ctypes.byref(clsid), None, 1, ctypes.byref(iid),
                                          ctypes.byref(p)) == 0 and p.value:
                    break
            else:
                return
            self._p = p
            self._call(3)   # HrInit
        except Exception:  # noqa: BLE001
            self._p = None

    def _call(self, idx: int, *args, argtypes=()):
        vtbl = ctypes.cast(self._p, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        fn = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtbl[idx])
        return fn(self._p, *args)

    @property
    def available(self) -> bool:
        return self._p is not None

    def set_state(self, hwnd: int, state: int):
        if self._p:
            try:
                self._call(10, hwnd, state, argtypes=(ctypes.c_void_p, ctypes.c_int))
            except Exception:  # noqa: BLE001
                pass

    def set_value(self, hwnd: int, done: int, total: int):
        if self._p:
            try:
                self._call(9, hwnd, done, max(total, 1),
                           argtypes=(ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_ulonglong))
            except Exception:  # noqa: BLE001
                pass


def fmt_bytes(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.0f} kB"


class ModelBrowser(QDialog):
    """Built-in and user models with architecture/scale/size; add (validated with spandrel, then
    copied into the user models folder) and remove user models. `changed` tells the caller to
    refresh its model list."""
    COLS = ("name", "arch", "scale", "size", "kind")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.changed = False
        self._cache: dict = {}   # (name, mtime, size) -> ModelInfo | error text
        self.setWindowTitle(tr("models.title"))
        self.resize(720, 360)
        v = QVBoxLayout(self)
        self.hint = QLabel(tr("models.hint", folder=str(user_models_dir())))
        self.hint.setWordWrap(True)
        v.addWidget(self.hint)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels([tr("models.col." + c) for c in self.COLS])
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        for c in range(1, len(self.COLS)):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.table.setWordWrap(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._on_sel)
        v.addWidget(self.table)
        row = QHBoxLayout()
        self.btn_add = QPushButton(tr("models.add"))
        self.btn_remove = QPushButton(tr("models.remove"))
        self.btn_folder = QPushButton(tr("models.folder"))
        self.btn_close = QPushButton(tr("models.close"))
        self.btn_add.clicked.connect(self._browse_add)
        self.btn_remove.clicked.connect(self._remove_selected)
        self.btn_folder.clicked.connect(self._open_folder)
        self.btn_close.clicked.connect(self.accept)
        for b in (self.btn_add, self.btn_remove, self.btn_folder):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(self.btn_close)
        v.addLayout(row)
        self.refresh()

    def names(self) -> list[str]:
        return list(MODELS) + list_user_models()

    def _info(self, name: str):
        from .upscaler_engine import model_path
        try:
            st = model_path(name).stat()
        except (EngineError, OSError):
            return tr("model.missing")
        key = (name, st.st_mtime, st.st_size)
        if key not in self._cache:
            try:
                self._cache[key] = inspect_model(name)
            except EngineError as e:
                self._cache[key] = MainWindow.error_text(e.message, e.key or "", e.params, "")
        return self._cache[key]

    def refresh(self):
        names = self.names()
        self.table.setRowCount(len(names))
        for r, name in enumerate(names):
            info = self._info(name)
            builtin = name in MODELS
            label = tr("model." + name) if builtin else Path(name).stem
            if isinstance(info, str):
                cells = (label, info, "", "", "")
            else:
                cells = (label, info.arch, f"{info.scale}x", fmt_bytes(info.size_bytes), "")
            cells = cells[:4] + (tr("models.builtin" if builtin else "models.user"),)
            for c, text in enumerate(cells):
                it = QTableWidgetItem(text)
                it.setData(Qt.UserRole, name)
                if c == 1 and isinstance(info, str):
                    it.setToolTip(info)
                self.table.setItem(r, c, it)
        self._on_sel()

    def selected(self) -> str | None:
        rows = self.table.selectionModel().selectedRows()
        return self.table.item(rows[0].row(), 0).data(Qt.UserRole) if rows else None

    def _on_sel(self):
        name = self.selected()
        self.btn_remove.setEnabled(bool(name) and name not in MODELS)

    def _browse_add(self):
        exts = " ".join("*" + e for e in MODEL_EXTS)
        paths, _ = QFileDialog.getOpenFileNames(self, tr("models.add"), "",
                                                f"{tr('models.filter')} ({exts})")
        if paths:
            self.add_files(paths)

    def add_files(self, paths: list) -> list[str]:
        """Validate each file with spandrel and copy it into the user models folder.
        Returns the names added; failures are reported in one warning."""
        preload()
        added, errors = [], []
        dest_dir = user_models_dir()
        for src in paths:
            src = Path(src)
            if src.suffix.lower() not in MODEL_EXTS:
                errors.append(f"{src.name}: {tr('models.bad_ext', exts=', '.join(MODEL_EXTS))}")
                continue
            try:
                load_descriptor(str(src.resolve()))
            except EngineError as e:
                errors.append(f"{src.name}: {MainWindow.error_text(e.message, e.key or '', e.params, '')}")
                continue
            dest = dest_dir / src.name
            if dest.exists() and dest.resolve() != src.resolve():
                r = QMessageBox.question(self, tr("models.title"), tr("models.replace_q", name=src.name))
                if r != QMessageBox.Yes:
                    continue
            try:
                dest_dir.mkdir(parents=True, exist_ok=True)
                if dest.resolve() != src.resolve():
                    tmp = dest.with_name(dest.name + ".partial")
                    shutil.copy2(src, tmp)
                    os.replace(tmp, dest)
            except OSError as e:
                errors.append(f"{src.name}: {e}")
                continue
            added.append(src.name)
        if added:
            self.changed = True
        self.refresh()
        if errors:
            QMessageBox.warning(self, tr("models.title"), tr("models.add_failed") + "\n\n" + "\n".join(errors))
        return added

    def _remove_selected(self):
        name = self.selected()
        if not name or name in MODELS:
            return
        r = QMessageBox.question(self, tr("models.title"), tr("models.remove_q", name=name))
        if r == QMessageBox.Yes:
            self.remove(name)

    def remove(self, name: str) -> bool:
        """Delete a user model's copy in the user models folder (never a built-in)."""
        if name in MODELS:
            return False
        try:
            (user_models_dir() / name).unlink()
        except OSError as e:
            QMessageBox.warning(self, tr("models.title"), str(e))
            return False
        self.changed = True
        self.refresh()
        return True

    def _open_folder(self):
        d = user_models_dir()
        d.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))


@dataclass
class QueueItem:
    src: str
    dst: str
    info: VideoInfo
    status: str = "pending"   # pending / running / done / failed / skipped / cancelled
    error: str = ""


# ---------------------------------------------------------------- main window
class MainWindow(QMainWindow):
    _note_src: tuple[str, dict] | None = None

    @property
    def _note(self) -> str:
        if not self._note_src:
            return ""
        return f"  ({tr(self._note_src[0], **self._note_src[1])})"

    def __init__(self, lang: str | None = None, hw: HwInfo | None = None):
        super().__init__()
        st = app_settings()
        if lang is None:
            saved = st.value("language", "", str)
            lang = saved if i18n.supported(saved) else i18n.system_lang()
        i18n.set_lang(lang)
        logo = ROOT / "assets" / "logo.png"
        if logo.exists():
            self.setWindowIcon(QIcon(str(logo)))
        self.resize(1000, 720)
        self.hw: HwInfo | None = None
        self.thread: QThread | None = None
        self.worker: Worker | None = None
        self.info = None
        self.paused = False
        self.last_output: str | None = None
        self.queue: list[QueueItem] = []
        self.cur = -1                  # queue index shown in the info panel / output field
        self.batch: list[int] = []     # queue indices of the running batch, in order
        self.batch_pos = -1
        self._advance = False
        self._skip = False
        self.previewing = False
        self._preview_thread = None
        self._tray: QSystemTrayIcon | None = None
        self.last_notify: tuple[str, str] | None = None
        self._done: tuple[int, str] = (0, "")
        self._status: tuple[str, str, dict] = ("status.detecting", "", {})
        self._stats = (0, 0, None, None)
        self._build()
        self._restore_settings(st)
        self.taskbar = TaskbarProgress()
        self._set_state("idle")
        self.retranslate()
        if hw is not None:
            self.set_hw(hw)
        else:
            self._force = forced_mode()
            loader = HwLoader.get()
            loader.ready.connect(self._on_hw_ready)
            got = loader.request(self._force)
            if got is not None:
                self.set_hw(got)

    # ---- UI ----
    def _build(self):
        c = QWidget()
        self.setCentralWidget(c)
        root = QHBoxLayout(c)
        left = QVBoxLayout()
        root.addLayout(left, 0)
        right = QVBoxLayout()
        root.addLayout(right, 1)

        self.notice = QLabel()
        self.notice.setObjectName("notice")
        self.notice.setWordWrap(True)
        self.notice.setVisible(False)
        right.addWidget(self.notice)

        # input
        lang_row = QHBoxLayout()
        self.lang_lbl = QLabel()
        self.lang_cb = QComboBox()
        for code, name in i18n.LANGUAGES:
            self.lang_cb.addItem(name, code)
        self.lang_cb.setCurrentIndex(self.lang_cb.findData(i18n.get_lang()))
        self.lang_cb.currentIndexChanged.connect(self._on_lang)
        lang_row.addStretch(1)
        lang_row.addWidget(self.lang_lbl)
        lang_row.addWidget(self.lang_cb)
        left.addLayout(lang_row)

        gi = QGroupBox()
        self.g_in = gi
        li = QVBoxLayout(gi)
        self.drop = DropArea()
        self.drop.dropped.connect(self.add_files)
        li.addWidget(self.drop)
        row = QHBoxLayout()
        self.in_edit = QLineEdit()
        self.in_edit.setReadOnly(True)
        self.btn_browse = QPushButton()
        self.btn_browse.clicked.connect(self._browse_in)
        row.addWidget(self.in_edit, 1)
        row.addWidget(self.btn_browse)
        li.addLayout(row)
        self.queue_list = QListWidget()
        self.queue_list.setMaximumHeight(110)
        self.queue_list.setSelectionMode(QListWidget.ExtendedSelection)
        self.queue_list.currentRowChanged.connect(self._on_queue_row)
        li.addWidget(self.queue_list)
        qrow = QHBoxLayout()
        self.btn_remove = QPushButton()
        self.btn_clear = QPushButton()
        self.btn_remove.clicked.connect(self.remove_selected)
        self.btn_clear.clicked.connect(self.clear_queue)
        qrow.addStretch(1)
        qrow.addWidget(self.btn_remove)
        qrow.addWidget(self.btn_clear)
        self.queue_btns = QWidget()
        self.queue_btns.setLayout(qrow)
        qrow.setContentsMargins(0, 0, 0, 0)
        li.addWidget(self.queue_btns)
        left.addWidget(gi)

        # info
        gn = QGroupBox()
        self.g_info = gn
        fn = QFormLayout(gn)
        self.info_lbl = {k: QLabel("—") for k in INFO_KEYS}
        self.info_cap = {k: QLabel() for k in INFO_KEYS}
        for k in INFO_KEYS:
            fn.addRow(self.info_cap[k], self.info_lbl[k])
        left.addWidget(gn)

        # output
        go = QGroupBox()
        self.g_out = go
        lo = QHBoxLayout(go)
        self.out_edit = QLineEdit()
        self.out_edit.textChanged.connect(self._on_out_edit)
        self.btn_out = QPushButton()
        self.btn_out.clicked.connect(self._browse_out)
        lo.addWidget(self.out_edit, 1)
        lo.addWidget(self.btn_out)
        left.addWidget(go)

        # settings
        gs = QGroupBox()
        self.g_set = gs
        fs = QFormLayout(gs)
        self.model_cb = QComboBox()
        self.model_cb.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._fill_models()
        self.model_cb.setCurrentIndex(self.model_cb.findData("general-x4v3"))
        self.model_cb.currentIndexChanged.connect(self._on_model)
        self.btn_models = QPushButton()
        self.btn_models.clicked.connect(self.open_models)
        model_row = QHBoxLayout()
        model_row.setContentsMargins(0, 0, 0, 0)
        model_row.addWidget(self.model_cb, 1)
        model_row.addWidget(self.btn_models)
        self.denoise = QSlider(Qt.Horizontal)
        self.denoise.setRange(0, 100)
        self.denoise.setSingleStep(5)
        self.denoise.setPageStep(10)
        self.denoise.setValue(100)
        self.denoise_val = QLabel()
        self.denoise_val.setMinimumWidth(36)
        self.denoise.valueChanged.connect(self._on_denoise)   # bound method: no lambda cycle on self
        self.denoise_val.setText("100%")
        self.denoise_row = denoise_row = QHBoxLayout()
        denoise_row.setContentsMargins(0, 0, 0, 0)
        denoise_row.addWidget(self.denoise, 1)
        denoise_row.addWidget(self.denoise_val)
        self.codec_cb = QComboBox()
        for label, key in CODECS:
            self.codec_cb.addItem(label, key)
        self.codec_cb.currentIndexChanged.connect(self._on_codec)
        self.tenbit = QCheckBox()
        self.tenbit.setChecked(True)
        self.cq = QSpinBox()
        self.cq.setRange(10, 40)
        self.cq.setValue(21)
        self.tile = QSpinBox()
        self.tile.setRange(0, 1600)
        self.tile.setSingleStep(50)
        self.tile.setValue(DEFAULT_TILE["general-x4v3"])
        self.tile.setSuffix(" px")
        self.mode_cb = QComboBox()
        for key in ("quality", "fast"):
            self.mode_cb.addItem(key, key)
        self.set_cap = {k: QLabel() for k in ("model", "denoise", "mode", "codec", "cq", "tile")}
        fs.addRow(self.set_cap["model"], model_row)
        fs.addRow(self.set_cap["denoise"], denoise_row)
        self.form_set = fs
        fs.addRow(self.set_cap["mode"], self.mode_cb)
        fs.addRow(self.set_cap["codec"], self.codec_cb)
        fs.addRow("", self.tenbit)
        fs.addRow(self.set_cap["cq"], self.cq)
        fs.addRow(self.set_cap["tile"], self.tile)
        left.addWidget(gs)
        left.addStretch(1)

        # right: live preview / before-after compare + progress
        self.preview_lbl = QLabel()
        self.preview_lbl.setObjectName("preview")
        self.preview_lbl.setAlignment(Qt.AlignCenter)
        self.preview_lbl.setMinimumSize(480, 270)
        self.preview_lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self._pix: QPixmap | None = None
        self.compare = CompareView()
        self.view_stack = QStackedWidget()
        self.view_stack.addWidget(self.preview_lbl)
        self.view_stack.addWidget(self.compare)
        right.addWidget(self.view_stack, 1)

        self.batch_lbl = QLabel()
        self.batch_lbl.setVisible(False)
        right.addWidget(self.batch_lbl)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        right.addWidget(self.bar)
        stats = QHBoxLayout()
        self.frames_lbl = QLabel()
        self.fps_lbl = QLabel()
        self.eta_lbl = QLabel()
        for w in (self.frames_lbl, self.fps_lbl, self.eta_lbl):
            stats.addWidget(w)
        stats.addStretch(1)
        right.addLayout(stats)
        self.eta_warn = QLabel()
        self.eta_warn.setObjectName("etawarn")
        self.eta_warn.setWordWrap(True)
        self.eta_warn.setVisible(False)
        right.addWidget(self.eta_warn)
        self.status = QLabel()
        self.status.setWordWrap(True)
        right.addWidget(self.status)

        btns = QHBoxLayout()
        self.btn_start = QPushButton()
        self.btn_pause = QPushButton()
        self.btn_cancel = QPushButton()
        self.btn_skip = QPushButton()
        self.btn_preview = QPushButton()
        self.btn_open = QPushButton()
        self.btn_start.clicked.connect(self.start)
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_cancel.clicked.connect(self.cancel)
        self.btn_skip.clicked.connect(self.skip_current)
        self.btn_preview.clicked.connect(self.preview)
        self.btn_open.clicked.connect(self.open_folder)
        for b in (self.btn_start, self.btn_pause, self.btn_cancel, self.btn_skip):
            btns.addWidget(b)
        btns.addStretch(1)
        btns.addWidget(self.btn_preview)
        btns.addWidget(self.btn_open)
        right.addLayout(btns)

    def _set_state(self, st: str):
        self.state = st
        busy = st in ("running", "paused")
        runnable = any(q.status != "running" for q in self.queue)
        self.btn_start.setEnabled(st in ("idle", "done", "error") and self.hw is not None
                                  and self.info is not None and runnable and not self.previewing)
        self.btn_pause.setEnabled(busy)
        self.btn_pause.setText(tr("btn.resume" if st == "paused" else "btn.pause"))
        self.btn_cancel.setEnabled(busy)
        self.btn_skip.setVisible(busy and len(self.batch) > 1)
        self.btn_skip.setEnabled(busy)
        self.btn_preview.setEnabled(not busy and not self.previewing and self.hw is not None
                                    and self.info is not None)
        self.btn_open.setVisible(st == "done")
        if not busy and hasattr(self, "eta_warn"):
            self.eta_warn.setVisible(False)
        for w in (self.btn_browse, self.btn_out, self.out_edit, self.model_cb, self.mode_cb,
                  self.codec_cb, self.tenbit, self.cq, self.tile, self.drop, self.lang_cb,
                  self.btn_clear, self.btn_models, self.denoise):
            w.setEnabled(not busy)
        self.btn_remove.setEnabled(bool(self.queue))
        self._refresh_queue_visibility()
        if not busy:
            self._on_codec()

    # ---- hardware ----
    @Slot(object, object)
    def _on_hw_ready(self, force, hw):
        if force == getattr(self, "_force", object()):
            self.set_hw(hw)

    def set_hw(self, hw: HwInfo):
        """Apply hardware gating (codecs, models, tile, notice). Called once the background
        detection finishes, and again if torch later turns out to have no CUDA."""
        if hw == self.hw:
            return
        first = self.hw is None
        self.hw = hw
        nvenc_ok = hw.has_cuda and hw.has_nvenc
        for i in range(self.codec_cb.count()):
            k = self.codec_cb.itemData(i)
            ok = k not in NVENC_CODECS or (nvenc_ok and (k != "av1_nvenc" or hw.has_av1_nvenc))
            self.codec_cb.model().item(i).setEnabled(ok)
        self._gate_models()
        self.notice.setVisible(hw.mode in ("cpu", "low-vram"))
        want = self._saved if first else {"model": self.model_cb.currentData(),
                                          "codec": self.codec_cb.currentData(),
                                          "tile": self.tile.value()}
        model_kept = self._pick(self.model_cb, want.get("model"), "general-x4v3")
        self._on_model()
        if model_kept and want.get("tile") is not None:
            self.tile.setValue(default_tile(hw, int(want["tile"])))
        self._pick(self.codec_cb, want.get("codec"), default_codec(hw))
        if self._status[0] == "status.detecting":
            self._status = ("status.ready" if self.info else "status.choose", "", {})
        self._set_state(self.state)
        self.retranslate()

    @staticmethod
    def _pick(cb: QComboBox, wanted, default) -> bool:
        """Select `wanted` if it exists and is enabled, else `default`, else the first enabled
        item. True when `wanted` was selected."""
        def ok(i):
            return i >= 0 and cb.model().item(i).isEnabled()
        i = cb.findData(wanted) if wanted else -1
        if ok(i):
            cb.setCurrentIndex(i)
            return True
        j = cb.findData(default)
        if not ok(j):
            j = next((k for k in range(cb.count()) if ok(k)), 0)
        cb.setCurrentIndex(j)
        return False

    # ---- settings ----
    def _restore_settings(self, st: QSettings):
        """Hardware-independent settings now; model/codec/tile wait for set_hw (fallbacks)."""
        def val(key, default, typ):
            try:
                v = st.value(key, default, typ)
                return default if v is None else v
            except (TypeError, ValueError):
                return default
        self._saved = {"model": val("model", "", str) or None,
                       "codec": val("codec", "", str) or None,
                       "tile": None}
        if st.contains("tile"):
            self._saved["tile"] = val("tile", None, int)
        self.cq.setValue(val("cq", 21, int))
        self.denoise.setValue(max(0, min(100, val("denoise", 100, int))))
        mode = self.mode_cb.findData(val("mode", "quality", str))
        if mode >= 0:
            self.mode_cb.setCurrentIndex(mode)
        self.tenbit.setChecked(val("ten_bit", True, bool))
        self.last_in_dir = val("last_in_dir", "", str)
        self.last_out_dir = val("last_out_dir", "", str)
        geo = st.value("geometry")
        if geo:
            self.restoreGeometry(geo)

    def save_settings(self):
        st = app_settings()
        if self.hw is not None:
            st.setValue("model", self.model_cb.currentData())
            st.setValue("codec", self.codec_cb.currentData())
            st.setValue("tile", self.tile.value())
        st.setValue("mode", self.mode_cb.currentData())
        st.setValue("ten_bit", bool(self.tenbit.isChecked() or getattr(self, "_tenbit_forced_off", False)))
        st.setValue("cq", self.cq.value())
        st.setValue("denoise", self.denoise.value())
        st.setValue("last_in_dir", self.last_in_dir)
        st.setValue("last_out_dir", self.last_out_dir)
        st.setValue("geometry", self.saveGeometry())
        st.sync()

    # ---- translation ----
    def _set_status(self, key: str, note: str = "", **kw):
        self._status = (key, note, kw)
        self.status.setText(tr(key, **kw) + note)

    def _on_lang(self):
        code = self.lang_cb.currentData()
        i18n.set_lang(code)
        app_settings().setValue("language", code)
        self.retranslate()

    def _on_codec(self):
        """10-bit is not offered for H.264; the user's choice comes back when leaving H.264."""
        if not hasattr(self, "tenbit"):
            return
        eight = self.codec_cb.currentData() in EIGHT_BIT_ONLY
        self.tenbit.setEnabled(not eight and getattr(self, "state", "idle") not in ("running", "paused"))
        if eight and self.tenbit.isChecked():
            self._tenbit_forced_off = True
            self.tenbit.setChecked(False)
        elif not eight and getattr(self, "_tenbit_forced_off", False):
            self._tenbit_forced_off = False
            self.tenbit.setChecked(True)

    def _on_model(self):
        """Tile follows the model default (whole frame for compact, 300 for RRDB/others, hw caps);
        the denoise row shows only for general-x4v3 with the wdn weights present."""
        k = self.model_cb.currentData()
        d = DEFAULT_TILE.get(k, 300)
        self.tile.setValue(default_tile(self.hw, d) if self.hw else d)
        self.form_set.setRowVisible(self.denoise_row, self.denoise_shown())

    @Slot(int)
    def _on_denoise(self, v: int):
        self.denoise_val.setText(f"{v}%")

    def denoise_shown(self) -> bool:
        return self.model_cb.currentData() == DENOISE_MODEL and denoise_available()

    # ---- models ----
    def _model_ok(self, k: str) -> bool:
        return model_available(k) and not (
            self.hw is not None and self.hw.mode == "cpu" and k in CPU_BLOCKED_MODELS)

    def _fill_models(self):
        """(Re)build the model list: built-ins, then user models (file names) by name."""
        cur = self.model_cb.currentData()
        self.model_cb.blockSignals(True)
        self.model_cb.clear()
        for key in list(MODELS) + list_user_models():
            self.model_cb.addItem(key, key)
        self.model_cb.blockSignals(False)
        if cur is not None:
            i = self.model_cb.findData(cur)
            if i >= 0:
                self.model_cb.setCurrentIndex(i)
        self._gate_models()

    def _gate_models(self):
        for i in range(self.model_cb.count()):
            self.model_cb.model().item(i).setEnabled(self._model_ok(self.model_cb.itemData(i)))

    def _model_label(self, k: str) -> str:
        hw = self.hw
        if k in MODELS:
            label = tr("model." + k)
        else:
            label = f"{Path(k).stem} ({tr('models.user').lower()})"
        if not model_available(k):
            label += f" ({tr('model.missing')})"
        elif hw and hw.mode == "cpu" and k in CPU_BLOCKED_MODELS:
            label += f" ({tr('model.cpu_slow')})"
        return label

    def open_models(self):
        dlg = ModelBrowser(self)
        self._models_dlg = dlg   # tests drive the open dialog
        dlg.exec()
        self._models_dlg = None
        if dlg.changed:
            self.refresh_models()

    def refresh_models(self):
        """After models were added/removed: rebuild the list, keep the choice when it still
        exists, else fall back to the default model."""
        cur = self.model_cb.currentData()
        self._fill_models()
        if not self._pick(self.model_cb, cur, "general-x4v3") or cur != self.model_cb.currentData():
            self._on_model()
        self.retranslate()

    def _refresh_info(self):
        if not self.info:
            for lbl in self.info_lbl.values():
                lbl.setText("—")
            return
        info = self.info
        tw, th = target_size(info.width, info.height)
        a = info.audio_streams
        audio = tr("info.none") if not a else f"{a[0].get('codec_name', '?')}" + (
            " (" + tr("info.more", n=len(a) - 1) + ")" if len(a) > 1 else "")
        vals = {
            "resolution": f"{info.width} × {info.height}" + (
                {"pq": " · HDR10", "hlg": " · HLG"}.get(info.hdr, "")),
            "fps": f"{float(info.fps):.3f} fps" + (f" ({tr('info.vfr')})" if info.vfr else ""),
            "frames": f"{info.frames}" + ("" if info.frames_exact else f" ({tr('info.est')})"),
            "duration": fmt_time(info.duration),
            "audio": audio,
            "output_size": f"{tw} × {th}",
        }
        for k, v in vals.items():
            self.info_lbl[k].setText(v)

    def _refresh_stats(self):
        cur, total, fps, eta = self._stats
        self.frames_lbl.setText(tr("stat.frames", cur=cur, total=total))
        self.fps_lbl.setText(tr("stat.fps", fps="—" if fps is None else f"{fps:.2f}"))
        self.eta_lbl.setText(tr("stat.eta", eta="—" if eta is None else fmt_time(eta)))
        long_run = (self.hw is not None and self.hw.mode == "cpu" and eta is not None
                    and eta > ETA_WARN_SEC and self.state in ("running", "paused"))
        self.eta_warn.setVisible(long_run)
        if long_run:
            self.eta_warn.setText(tr("warn.eta_long", eta=fmt_time(eta)))

    def retranslate(self):
        hw = self.hw
        self.setWindowTitle(tr("window.title"))
        self.lang_lbl.setText(tr("lang.label"))
        self.g_in.setTitle(tr("group.input"))
        self.g_info.setTitle(tr("group.info"))
        self.g_out.setTitle(tr("group.output"))
        self.g_set.setTitle(tr("group.settings"))
        self.drop.setText(tr("drop.hint"))
        self.btn_browse.setText(tr("btn.browse"))
        self.btn_out.setText(tr("btn.save_as"))
        self.btn_start.setText(tr("btn.start"))
        self.btn_cancel.setText(tr("btn.cancel"))
        self.btn_skip.setText(tr("btn.skip"))
        self.btn_preview.setText(tr("btn.preview"))
        self.btn_preview.setToolTip(tr("btn.preview.tip"))
        self.btn_remove.setText(tr("btn.remove"))
        self.btn_clear.setText(tr("btn.clear"))
        self.btn_open.setText(tr("btn.open_folder"))
        self.btn_pause.setText(tr("btn.resume" if self.state == "paused" else "btn.pause"))
        for k, lbl in self.info_cap.items():
            lbl.setText(tr("info." + k) + ":")
        for k, lbl in self.set_cap.items():
            lbl.setText(tr("set." + k) + ":")
        self.cq.setToolTip(tr("set.cq.tip"))
        self.tile.setToolTip(tr("set.tile.tip"))
        self.tile.setSpecialValueText(tr("set.tile.whole"))
        self.mode_cb.setToolTip(tr("set.mode.tip"))
        self.tenbit.setText(tr("set.tenbit"))
        self.tenbit.setToolTip(tr("set.tenbit.tip"))
        for i in range(self.codec_cb.count()):
            k = self.codec_cb.itemData(i)
            label = dict((v, l) for l, v in CODECS)[k]
            if (k == "av1_nvenc" and hw and hw.has_cuda and hw.has_nvenc
                    and not hw.has_av1_nvenc):
                label += f" ({tr('codec.av1_missing')})"
            self.codec_cb.setItemText(i, label)
        for i in range(self.mode_cb.count()):
            self.mode_cb.setItemText(i, tr("mode." + self.mode_cb.itemData(i)))
        for i in range(self.model_cb.count()):
            self.model_cb.setItemText(i, self._model_label(self.model_cb.itemData(i)))
        self.btn_models.setText(tr("btn.models"))
        self.btn_models.setToolTip(tr("btn.models.tip"))
        self.denoise.setToolTip(tr("set.denoise.tip"))
        if hw and hw.mode == "cpu":
            self.notice.setText(tr("notice.cpu"))
        elif hw and hw.mode == "low-vram":
            self.notice.setText(tr("notice.low_vram", tile=self.tile.value()))
        self.preview_lbl.setText(tr("preview.placeholder"))
        self.compare.labels = (tr("preview.before"), tr("preview.after"))
        self.compare.update()
        self._refresh_info()
        self._refresh_stats()
        self._refresh_queue()
        self._refresh_batch_lbl()
        key, note, kw = self._status
        if key == "status.processing":
            note = self._note
        elif key == "status.done":
            note = self._done_note()
        self.status.setText(tr(key, **kw) + note)

    # ---- queue ----
    def _refresh_queue_visibility(self):
        many = len(self.queue) > 1
        self.queue_list.setVisible(many)
        self.queue_btns.setVisible(many)

    def _refresh_queue(self):
        lw = self.queue_list
        lw.blockSignals(True)
        while lw.count() > len(self.queue):
            lw.takeItem(lw.count() - 1)
        while lw.count() < len(self.queue):
            lw.addItem(QListWidgetItem())
        for i, q in enumerate(self.queue):
            it = lw.item(i)
            it.setText(f"{tr('q.' + q.status)} — {Path(q.src).name}")
            it.setToolTip(f"{q.src}\n→ {q.dst}" + (f"\n{q.error}" if q.error else ""))
        if 0 <= self.cur < lw.count():
            lw.setCurrentRow(self.cur)
        lw.blockSignals(False)
        self._refresh_queue_visibility()

    def _show_item(self, idx: int):
        self.cur = idx
        if 0 <= idx < len(self.queue):
            q = self.queue[idx]
            self.info = q.info
            self.in_edit.setText(q.src)
            self.out_edit.blockSignals(True)
            self.out_edit.setText(q.dst)
            self.out_edit.blockSignals(False)
        else:
            self.info = None
            self.in_edit.clear()
            self.out_edit.blockSignals(True)
            self.out_edit.clear()
            self.out_edit.blockSignals(False)
        self._refresh_info()
        self._refresh_queue()

    def _on_queue_row(self, row: int):
        if row >= 0 and row != self.cur:
            self._show_item(row)
            if self.state not in ("running", "paused"):
                self._stats = (0, self.info.frames if self.info else 0, None, None)
                self._refresh_stats()

    def _on_out_edit(self, text: str):
        if 0 <= self.cur < len(self.queue) and self.queue[self.cur].status != "running":
            self.queue[self.cur].dst = text.strip()

    def _make_item(self, path: str) -> QueueItem:
        info = probe(path)
        p = Path(path)
        return QueueItem(str(path), str(p.with_name(p.stem + "_4k.mp4")), info)

    def set_input(self, path: str):
        """Single input: replaces the queue."""
        if self.state in ("running", "paused"):
            return
        try:
            item = self._make_item(path)
        except Exception as e:  # noqa: BLE001
            self.queue, self.info = [], None
            self._show_item(-1)
            self._set_state("idle")
            QMessageBox.critical(self, tr("dlg.cannot_read"), str(e))
            return
        self.queue = [item]
        self.last_in_dir = str(Path(path).parent)
        self._after_queue_change(0)

    def add_files(self, paths: list):
        """Drop / multi-select. One file with at most one queued item replaces it (classic
        single-file use); otherwise files are appended to the queue (duplicates ignored)."""
        if self.state in ("running", "paused") or not paths:
            return
        if len(paths) == 1 and len(self.queue) <= 1:
            self.set_input(paths[0])
            return
        known = {os.path.normcase(os.path.abspath(q.src)) for q in self.queue}
        bad, first = [], None
        for p in paths:
            if os.path.isdir(p):
                continue
            key = os.path.normcase(os.path.abspath(p))
            if key in known:
                continue
            try:
                self.queue.append(self._make_item(p))
            except Exception:  # noqa: BLE001
                bad.append(Path(p).name)
                continue
            known.add(key)
            first = len(self.queue) - 1 if first is None else first
            self.last_in_dir = str(Path(p).parent)
        if first is not None:
            self._after_queue_change(first)
        if bad:
            QMessageBox.warning(self, tr("dlg.cannot_read"),
                                tr("dlg.cannot_read_many") + "\n" + "\n".join(bad))

    def _after_queue_change(self, show: int):
        self._show_item(show)
        self.bar.setValue(0)
        self._stats = (0, self.info.frames if self.info else 0, None, None)
        self._refresh_stats()
        if self.hw is not None:
            self._set_status("status.ready" if self.info else "status.choose")
        self._set_state("idle")

    def remove_selected(self):
        rows = sorted({i.row() for i in self.queue_list.selectedIndexes()} | (
            {self.cur} if not self.queue_list.selectedIndexes() and self.cur >= 0 else set()),
            reverse=True)
        busy = self.state in ("running", "paused")
        running_idx = self.batch[self.batch_pos] if busy and 0 <= self.batch_pos < len(self.batch) else -1
        for r in rows:
            if r == running_idx or not (0 <= r < len(self.queue)):
                continue
            del self.queue[r]
            self.batch = [b - (b > r) for b in self.batch if b != r]
            if running_idx > r:
                running_idx -= 1
                self.batch_pos = self.batch.index(running_idx)
        self._after_remove(running_idx)

    def clear_queue(self):
        if self.state in ("running", "paused"):
            return
        self.queue = []
        self._after_remove(-1)

    def _after_remove(self, running_idx: int):
        if running_idx >= 0:
            self._show_item(running_idx)
        else:
            self._show_item(min(max(self.cur, 0), len(self.queue) - 1))
            if not self.queue:
                self._set_status("status.choose")
        self._refresh_batch_lbl()
        self._set_state(self.state)

    # ---- dialogs ----
    def _browse_in(self):
        exts = " ".join("*" + e for e in VIDEO_EXTS)
        ps, _ = QFileDialog.getOpenFileNames(
            self, tr("dlg.select_videos"), self.last_in_dir,
            f"{tr('dlg.video_filter')} ({exts});;{tr('dlg.all_files')} (*)")
        if ps:
            self.add_files(ps)

    def _browse_out(self):
        start = self.out_edit.text()
        if self.last_out_dir and start:
            alt = Path(self.last_out_dir) / Path(start).name
            start = str(alt) if Path(self.last_out_dir).is_dir() else start
        p, _ = QFileDialog.getSaveFileName(self, tr("dlg.output_file"), start,
                                           "MP4 (*.mp4);;MKV (*.mkv)")
        if p:
            self.out_edit.setText(p)
            self.last_out_dir = str(Path(p).parent)

    # ---- preview (before / after) ----
    def _opts(self) -> dict:
        return dict(model=self.model_cb.currentData(), codec=self.codec_cb.currentData(),
                    cq=self.cq.value(), tile=self.tile.value(), hw=self.hw,
                    fast=self.mode_cb.currentData() == "fast", ten_bit=self.tenbit.isChecked(),
                    denoise=self.denoise.value() / 100 if self.denoise_shown() else None)

    def preview(self):
        if not self.info or self.hw is None or self.previewing or self.state in ("running", "paused"):
            return
        self._bridge = PreviewBridge()
        self._bridge.done.connect(self.on_preview_done)
        self._bridge.failed.connect(self.on_preview_failed)
        self.previewing = True
        self._set_status("status.previewing")
        self._set_state(self.state)
        self._preview_thread = run_preview(self._bridge, self.in_edit.text(), **self._opts())

    @Slot(QImage, QImage)
    def on_preview_done(self, before: QImage, after: QImage):
        self.previewing = False
        self.compare.set_images(before, after)
        self.view_stack.setCurrentWidget(self.compare)
        self._set_status("status.preview_ready")
        self._set_state(self.state)

    @Slot(str, str, object, str)
    def on_preview_failed(self, msg, key="", params=None, detail=""):
        self.previewing = False
        self._set_status("status.ready" if self.info else "status.choose")
        self._set_state(self.state)
        QMessageBox.critical(self, tr("dlg.preview_failed"), self.error_text(msg, key, params, detail))

    # ---- run control ----
    def start(self):
        if not self.info or self.hw is None:
            return
        if 0 <= self.cur < len(self.queue):
            self.queue[self.cur].dst = self.out_edit.text().strip()
        todo = [i for i, q in enumerate(self.queue) if q.status != "done"] or list(range(len(self.queue)))
        seen = {}
        for i in todo:
            q = self.queue[i]
            if not q.dst:
                self._show_item(i)
                QMessageBox.warning(self, tr("dlg.output"), tr("dlg.choose_output"))
                return
            if os.path.abspath(q.src) == os.path.abspath(q.dst):
                self._show_item(i)
                QMessageBox.warning(self, tr("dlg.output"), tr("dlg.output_differs"))
                return
            key = os.path.normcase(os.path.abspath(q.dst))
            if key in seen:
                QMessageBox.warning(self, tr("dlg.output"), tr("dlg.duplicate_output", path=q.dst))
                return
            seen[key] = i
        exists = [self.queue[i].dst for i in todo if Path(self.queue[i].dst).exists()]
        if len(exists) == 1:
            r = QMessageBox.question(self, tr("dlg.overwrite"), tr("dlg.overwrite_q", path=exists[0]))
            if r != QMessageBox.Yes:
                return
        elif exists:
            r = QMessageBox.question(self, tr("dlg.overwrite"), tr("dlg.overwrite_many", n=len(exists)))
            if r != QMessageBox.Yes:
                return
        if self.hw.mode == "cpu":
            frames = sum(self.queue[i].info.frames for i in todo)
            r = QMessageBox.question(self, tr("dlg.cpu_title"), tr("dlg.cpu_confirm", frames=frames))
            if r != QMessageBox.Yes:
                return
        for i in todo:
            self.queue[i].status, self.queue[i].error = "pending", ""
        self.batch, self.batch_pos = todo, 0
        self._done = (0, "")
        self.save_settings()
        self._run_item()

    def _run_item(self):
        idx = self.batch[self.batch_pos]
        q = self.queue[idx]
        q.status = "running"
        self._show_item(idx)
        self.worker = Worker(q.src, q.dst, **self._opts())
        self.thread = QThread()
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.on_progress)
        self.worker.preview.connect(self.on_preview)
        self.worker.event.connect(self.on_engine_event)
        self.worker.finished.connect(self.on_finished)
        self.worker.cancelled.connect(self.on_cancelled)
        self.worker.failed.connect(self.on_failed)
        for s in (self.worker.finished, self.worker.cancelled, self.worker.failed):
            s.connect(self.thread.quit)
        # bind cleanup to this thread: its `finished` can arrive after a new run has started
        th, wk = self.thread, self.worker
        self.thread.finished.connect(lambda: self._cleanup_thread(th, wk))
        self.bar.setValue(0)
        self._stats = (0, q.info.frames, None, None)
        self._refresh_stats()
        self._note_src = None
        self._skip = False
        self.view_stack.setCurrentWidget(self.preview_lbl)
        self._set_status("status.loading")
        self._set_state("running")
        self._refresh_batch_lbl()
        self._taskbar(TaskbarProgress.NORMAL, 0.0)
        self.thread.start()

    def _refresh_batch_lbl(self):
        busy = self.state in ("running", "paused") if hasattr(self, "state") else False
        show = busy and len(self.batch) > 1 and 0 <= self.batch_pos < len(self.batch)
        self.batch_lbl.setVisible(show)
        if show:
            q = self.queue[self.batch[self.batch_pos]]
            self.batch_lbl.setText(tr("batch.item", i=self.batch_pos + 1, n=len(self.batch),
                                      name=Path(q.src).name))

    def _current_item(self) -> QueueItem | None:
        if 0 <= self.batch_pos < len(self.batch) and self.batch[self.batch_pos] < len(self.queue):
            return self.queue[self.batch[self.batch_pos]]
        return None

    def _has_next(self) -> bool:
        return self.batch_pos + 1 < len(self.batch)

    def toggle_pause(self):
        if not self.worker:
            return
        if self.state == "running":
            self.worker.up.pause()
            self._set_state("paused")
            self._set_status("status.paused")
            self._taskbar(TaskbarProgress.PAUSED)
        elif self.state == "paused":
            self.worker.up.resume()
            self._set_state("running")
            self._set_status("status.processing", self._note)
            self._taskbar(TaskbarProgress.NORMAL)

    def cancel(self):
        if self.worker and self.state in ("running", "paused"):
            self._skip = False
            self.worker.up.cancel()
            self.btn_cancel.setEnabled(False)
            self.btn_pause.setEnabled(False)
            self.btn_skip.setEnabled(False)
            self._set_status("status.cancelling")

    def skip_current(self):
        """Batch: cancel the current file, mark it skipped, continue with the next."""
        if self.worker and self.state in ("running", "paused"):
            self._skip = True
            self.worker.up.cancel()
            self.btn_skip.setEnabled(False)
            self._set_status("status.cancelling")

    def open_folder(self):
        if self.last_output:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.last_output).parent)))

    def _cleanup_thread(self, thread: QThread, worker: Worker):
        thread.deleteLater()
        worker.deleteLater()
        if self.thread is not thread:   # a newer run owns self.thread/self.worker
            return
        self.thread = self.worker = None
        if self._advance:
            self._advance = False
            self.batch_pos += 1
            self._run_item()

    # ---- worker slots ----
    @Slot(str, object)
    def on_engine_event(self, key: str, params):
        self._note_src = (key, params)
        self._set_status("status.processing", self._note)

    @Slot(int, int, float, float)
    def on_progress(self, cur, total, fps, eta):
        self.bar.setValue(int(cur * 100 / max(total, 1)))
        self._stats = (cur, total, fps, eta)
        self._refresh_stats()
        if self.state == "running":
            self._set_status("status.processing", self._note)
        n = max(len(self.batch), 1)
        self._taskbar(None, (max(self.batch_pos, 0) + cur / max(total, 1)) / n)

    @Slot(QImage)
    def on_preview(self, img: QImage):
        self._pix = QPixmap.fromImage(img)
        self._fit_preview()

    def _fit_preview(self):
        if self._pix:
            self.preview_lbl.setPixmap(self._pix.scaled(
                self.preview_lbl.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit_preview()

    def _done_note(self) -> str:
        skipped, output = self._done
        return ((" " + tr("status.skipped", n=skipped)) if skipped else "") + "\n" + output

    def _item_finished(self, status: str, error: str = "") -> bool:
        """Mark the running item; True when the batch continues with another file."""
        q = self._current_item()
        if q is not None:
            q.status, q.error = status, error
        self._refresh_queue()
        if q is not None and self._has_next():
            self._advance = True
            return True
        return False

    def _batch_counts(self) -> dict:
        items = [self.queue[i] for i in self.batch if i < len(self.queue)]
        return {s: sum(q.status == s for q in items) for s in ("done", "failed", "skipped")}

    @Slot(dict)
    def on_finished(self, res):
        self.last_output = res["output"]
        self.bar.setValue(100)
        w, h = res["size"]
        self._done = (res.get("skipped", 0), res["output"])
        if self._item_finished("done"):
            return
        if len(self.batch) > 1:
            self._end_batch()
            return
        self._set_status("status.done", self._done_note(), frames=res["frames"],
                         fps=f"{res['fps']:.2f}", w=w, h=h)
        self._set_state("done")
        self._taskbar(TaskbarProgress.NOPROGRESS)
        self._notify(tr("notify.done_title"), tr("notify.done", name=Path(res["output"]).name))

    @Slot()
    def on_cancelled(self):
        if self._skip:
            self._skip = False
            if self._item_finished("skipped"):
                return
            self._end_batch()
            return
        q = self._current_item()
        if q is not None:
            q.status = "cancelled"
        self._refresh_queue()
        self._set_status("status.cancelled")
        self.bar.setValue(0)
        self._set_state("idle")
        self._taskbar(TaskbarProgress.NOPROGRESS)

    @Slot(str, str, object, str)
    def on_failed(self, msg: str, key: str = "", params=None, detail: str = ""):
        text = self.error_text(msg, key, params, detail)
        if self._item_finished("failed", text):
            return
        if len(self.batch) > 1:
            self._end_batch()
            return
        self._set_status("status.failed")
        self._set_state("error")
        self._taskbar(TaskbarProgress.ERROR, 1.0)
        QMessageBox.critical(self, tr("dlg.failed"), text)
        self._taskbar(TaskbarProgress.NOPROGRESS)

    def _end_batch(self):
        c = self._batch_counts()
        n = len(self.batch)
        self._set_status("status.batch_done", ok=c["done"], failed=c["failed"], skipped=c["skipped"])
        self._set_state("done" if c["done"] else "error")
        self._refresh_batch_lbl()
        self._notify(tr("notify.done_title"), tr("notify.batch", ok=c["done"], n=n))
        failed = [self.queue[i] for i in self.batch if self.queue[i].status == "failed"]
        if failed:
            self._taskbar(TaskbarProgress.ERROR, 1.0)
            QMessageBox.warning(self, tr("dlg.batch_failed"), "\n\n".join(
                f"{Path(q.src).name}: {q.error}" for q in failed))
        self._taskbar(TaskbarProgress.NOPROGRESS)

    @staticmethod
    def error_text(msg: str, key: str = "", params=None, detail: str = "") -> str:
        """Engine error in the current language; raw tool output stays English."""
        text = tr(key, **(params or {})) if key else msg
        if detail:
            text += (" " if text.endswith((".", "!")) else ": ") + detail
        return text

    # ---- taskbar / notifications ----
    def _taskbar(self, state: int | None = None, frac: float | None = None):
        tb = getattr(self, "taskbar", None)
        if tb is None or not tb.available:
            return
        hwnd = int(self.winId())
        if state is not None:
            tb.set_state(hwnd, state)
        if frac is not None and state != TaskbarProgress.NOPROGRESS:
            tb.set_value(hwnd, int(frac * 1000), 1000)

    def _notify(self, title: str, msg: str):
        """Tray balloon / toast plus a taskbar flash; recorded in `last_notify` for tests."""
        self.last_notify = (title, msg)
        QApplication.alert(self)
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        if self._tray is None:
            self._tray = QSystemTrayIcon(self.windowIcon(), self)
            self._tray.setToolTip(tr("window.title"))
        self._tray.show()
        self._tray.showMessage(title, msg, QSystemTrayIcon.Information, 8000)

    def closeEvent(self, e):
        self.save_settings()
        if self.thread and self.worker:
            self._advance = False
            self.batch = self.batch[:self.batch_pos + 1]
            self.worker.up.cancel()
            self.thread.quit()
            self.thread.wait(15000)
        if self._tray is not None:
            self._tray.hide()
        super().closeEvent(e)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    w = MainWindow()
    w.show()
    files = [a for a in app.arguments()[1:] if Path(a).is_file()]
    if files:
        QTimer.singleShot(0, lambda: w.add_files(files))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
