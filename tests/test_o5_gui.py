"""O5: fast startup, settings persistence, batch queue, before/after preview, taskbar/notify."""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication, QMessageBox

from src import gui
from src.gui import HwLoader, MainWindow, TaskbarProgress
from src.hardware import HwInfo, detect
from src.upscaler_engine import Upscaler, probe

ROOT = Path(__file__).resolve().parent.parent
CUDA_HW = HwInfo("cuda", "RTX", 8192, True, has_av1_nvenc=True)
OLD_HW = HwInfo("cuda", "RTX 3060", 8192, True)            # no AV1
LOW_HW = HwInfo("low-vram", "GTX", 4096, True)
CPU_HW = HwInfo("cpu", forced=True)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def pump(app, cond, timeout=120):
    t0 = time.time()
    while not cond():
        app.processEvents()
        time.sleep(0.01)
        assert time.time() - t0 < timeout, "timeout"


def make_clip(path, size="160x90", rate=12, dur=0.5):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    f"testsrc2=size={size}:rate={rate}:duration={dur}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("o5clips")
    return [make_clip(d / f"c{i}.mp4") for i in range(3)]


@pytest.fixture(scope="module")
def hw():
    return detect()


# ---------------------------------------------------------------- fast startup
def test_gui_import_and_fast_detect_skip_torch():
    code = ("import sys; import src.gui; from src.hardware import detect_fast; detect_fast(); "
            "print('torch' in sys.modules)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "False"


def test_window_before_hardware(app, clips, monkeypatch):
    monkeypatch.delenv("UP4K_FORCE_MODE", raising=False)
    monkeypatch.setattr(HwLoader, "_inst", None)
    gate, loaded = threading.Event(), threading.Event()
    monkeypatch.setattr(gui, "detect_fast", lambda force=None: gate.wait(30) and CUDA_HW)
    monkeypatch.setattr(gui, "preload", lambda: loaded.set() or True)
    monkeypatch.setattr(gui, "refine_with_torch", lambda h: HwInfo("cpu"))   # torch without CUDA
    w = MainWindow(lang="en")
    w.show()
    assert w.hw is None and "Detecting hardware" in w.status.text()
    w.set_input(str(clips[0]))
    assert not w.btn_start.isEnabled() and not w.btn_preview.isEnabled()
    gate.set()
    pump(app, lambda: w.hw is not None)
    # stage 2: torch has no CUDA -> drops to cpu gating
    pump(app, lambda: w.hw == HwInfo("cpu"))
    assert loaded.is_set()
    assert w.codec_cb.currentData() == "libx265" and w.notice.isVisible()
    assert w.btn_start.isEnabled()
    # a second window reuses the cached result at once
    w2 = MainWindow(lang="en")
    assert w2.hw == HwInfo("cpu")
    w2.close()
    w.close()


# ---------------------------------------------------------------- settings
def test_settings_roundtrip(app, tmp_path):
    w = MainWindow(lang="en", hw=CUDA_HW)
    w.model_cb.setCurrentIndex(w.model_cb.findData("x4plus"))
    w.tile.setValue(200)
    w.codec_cb.setCurrentIndex(w.codec_cb.findData("av1_nvenc"))
    w.tenbit.setChecked(False)
    w.cq.setValue(27)
    w.mode_cb.setCurrentIndex(w.mode_cb.findData("fast"))
    w.last_in_dir, w.last_out_dir = str(tmp_path / "in"), str(tmp_path / "out")
    w.show()
    w.resize(1111, 777)
    app.processEvents()
    size = (w.width(), w.height())   # offscreen may enforce a larger layout minimum
    w.close()

    r = MainWindow(lang="en", hw=CUDA_HW)
    r.show()
    app.processEvents()
    assert r.model_cb.currentData() == "x4plus" and r.tile.value() == 200
    assert r.codec_cb.currentData() == "av1_nvenc" and not r.tenbit.isChecked()
    assert r.cq.value() == 27 and r.mode_cb.currentData() == "fast"
    assert r.last_in_dir.endswith("in") and r.last_out_dir.endswith("out")
    # offscreen restoreGeometry fakes a title bar and can lose a few px of height
    assert r.width() == size[0] and abs(r.height() - 777) <= 5
    r.close()


def test_settings_fallbacks(app):
    w = MainWindow(lang="en", hw=CUDA_HW)
    w.model_cb.setCurrentIndex(w.model_cb.findData("x4plus"))
    w.codec_cb.setCurrentIndex(w.codec_cb.findData("av1_nvenc"))
    w.close()
    old = MainWindow(lang="en", hw=OLD_HW)        # GPU without AV1: codec falls back, model kept
    assert old.codec_cb.currentData() == "hevc_nvenc" and old.model_cb.currentData() == "x4plus"
    old.close()
    w = MainWindow(lang="en", hw=CUDA_HW)
    w.model_cb.setCurrentIndex(w.model_cb.findData("x4plus"))
    w.codec_cb.setCurrentIndex(w.codec_cb.findData("av1_nvenc"))
    w.close()
    cpu = MainWindow(lang="en", hw=CPU_HW)        # RRDB blocked, NVENC gone
    assert cpu.model_cb.currentData() == "general-x4v3" and cpu.codec_cb.currentData() == "libx265"
    assert cpu.tile.value() == 300                # model default, not the saved RRDB tile
    cpu.close()
    w = MainWindow(lang="en", hw=CUDA_HW)
    w.model_cb.setCurrentIndex(w.model_cb.findData("x4plus"))
    w.model_cb.setCurrentIndex(w.model_cb.findData("general-x4v3"))
    assert w.tile.value() == 0
    w.close()
    low = MainWindow(lang="en", hw=LOW_HW)        # saved whole-frame tile is capped
    assert low.tile.value() == 128
    low.close()
    for bad in ("no-such-model", "gone.pth"):  # unknown / user model file deleted
        s = gui.app_settings()
        s.setValue("model", bad)
        s.sync()
        m = MainWindow(lang="en", hw=CUDA_HW)
        assert m.model_cb.currentData() == "general-x4v3"
        m.close()


def test_settings_h264_keeps_tenbit_choice(app):
    w = MainWindow(lang="en", hw=CUDA_HW)
    w.codec_cb.setCurrentIndex(w.codec_cb.findData("h264_nvenc"))
    assert not w.tenbit.isChecked()
    w.close()
    r = MainWindow(lang="en", hw=CUDA_HW)
    assert r.codec_cb.currentData() == "h264_nvenc" and not r.tenbit.isChecked()
    r.codec_cb.setCurrentIndex(r.codec_cb.findData("hevc_nvenc"))
    assert r.tenbit.isChecked()
    r.close()


# ---------------------------------------------------------------- batch queue
def test_queue_add_remove(app, clips, tmp_path, monkeypatch):
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warned.append(a[2]))
    w = MainWindow(lang="en", hw=CUDA_HW)
    w.show()
    w.add_files([str(clips[0])])                   # single file: classic input
    assert len(w.queue) == 1 and w.queue_list.isHidden()
    junk = tmp_path / "notes.txt"
    junk.write_text("not a video")
    w.add_files([str(c) for c in clips] + [str(junk)])
    assert [Path(q.src).name for q in w.queue] == ["c0.mp4", "c1.mp4", "c2.mp4"]   # dup ignored
    assert warned and "notes.txt" in warned[-1]
    assert w.queue_list.isVisible() and w.queue_list.count() == 3
    assert all(q.dst.endswith(Path(q.src).stem + "_4k.mp4") for q in w.queue)
    assert all(Path(q.dst).parent == Path(q.src).parent for q in w.queue)
    w.queue_list.setCurrentRow(2)
    assert w.in_edit.text().endswith("c2.mp4") and w.out_edit.text().endswith("c2_4k.mp4")
    w.out_edit.setText(str(tmp_path / "custom.mp4"))
    assert w.queue[2].dst == str(tmp_path / "custom.mp4")
    assert "Waiting" in w.queue_list.item(0).text()
    w.lang_cb.setCurrentIndex(w.lang_cb.findData("fr"))
    assert "En attente" in w.queue_list.item(0).text()
    w.lang_cb.setCurrentIndex(w.lang_cb.findData("en"))
    w.queue_list.clearSelection()
    w.queue_list.setCurrentRow(1)
    w.remove_selected()
    assert [Path(q.src).name for q in w.queue] == ["c0.mp4", "c2.mp4"]
    w.clear_queue()
    assert w.queue == [] and w.info is None and not w.btn_start.isEnabled()
    w.close()


def test_batch_continues_after_failure(app, clips, tmp_path, monkeypatch, hw):
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warned.append(a[2]))
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)
    w = MainWindow(lang="en", hw=hw)
    w.show()
    w.add_files([str(c) for c in clips])
    outs = [tmp_path / "a_4k.mp4", tmp_path / "no_such_dir" / "b_4k.mp4", tmp_path / "c_4k.mp4"]
    for i, o in enumerate(outs):
        w.queue_list.setCurrentRow(i)
        w.out_edit.setText(str(o))
    w.start()
    assert w.state == "running" and w.batch == [0, 1, 2]
    assert w.batch_lbl.isVisible() and "File 1 of 3" in w.batch_lbl.text()
    pump(app, lambda: w.state in ("done", "error"), timeout=300)
    assert [q.status for q in w.queue] == ["done", "failed", "done"]
    assert outs[0].exists() and outs[2].exists() and not outs[1].exists()
    assert probe(str(outs[2])).width == 3840
    assert w.status.text() == "Batch finished: 2 done, 1 failed, 0 skipped."
    assert warned and "c1.mp4" in warned[-1]
    assert w.last_notify == ("Upscale finished", "2 of 3 files done.")
    assert w.state == "done" and w.last_output == str(outs[2])
    # Start again re-runs only what did not finish
    w.queue[1].dst = str(tmp_path / "b_4k.mp4")
    w.start()
    assert w.batch == [1]
    pump(app, lambda: w.state in ("done", "error"), timeout=300)
    assert w.queue[1].status == "done" and "Done:" in w.status.text()
    assert w.last_notify == ("Upscale finished", "b_4k.mp4 is ready.")
    w.close()


def test_batch_skip(app, tmp_path, hw):
    long = make_clip(tmp_path / "long.mp4", "640x360", 24, 4)
    short = make_clip(tmp_path / "short.mp4")
    w = MainWindow(lang="en", hw=hw)
    w.show()
    w.add_files([str(long), str(short)])
    w.start()
    assert w.btn_skip.isVisible()
    n = []
    w.worker.progress.connect(lambda *a: n.append(1))
    pump(app, lambda: n)
    w.skip_current()
    pump(app, lambda: w.state in ("done", "error"), timeout=300)
    assert [q.status for q in w.queue] == ["skipped", "done"]
    assert not Path(w.queue[0].dst).exists() and Path(w.queue[1].dst).exists()
    assert "1 skipped" in w.status.text()
    w.close()


def test_batch_cancel_stops_all(app, tmp_path, hw):
    long = make_clip(tmp_path / "long.mp4", "640x360", 24, 4)
    short = make_clip(tmp_path / "short.mp4")
    w = MainWindow(lang="en", hw=hw)
    w.add_files([str(long), str(short)])
    w.start()
    n = []
    w.worker.progress.connect(lambda *a: n.append(1))
    pump(app, lambda: n)
    w.cancel()
    pump(app, lambda: w.state == "idle" and w.thread is None)
    assert [q.status for q in w.queue] == ["cancelled", "pending"]
    assert not Path(w.queue[1].dst).exists()
    w.close()


# ---------------------------------------------------------------- before / after preview
def test_preview_frame_engine(tmp_path, hw):
    src = make_clip(tmp_path / "p.mp4", "320x180", 12, 1)
    a, b = Upscaler(hw=hw, ten_bit=True).preview_frame(str(src))
    assert a.dtype == np.uint16 and a.shape == (180, 320, 3) and b.shape == (2160, 3840, 3)
    a8, b8 = Upscaler(hw=hw, ten_bit=False).preview_frame(str(src), at=99.0)   # past the end
    assert a8.dtype == np.uint8 and b8.dtype == np.uint8 and b8.shape == (2160, 3840, 3)
    _, b8a = Upscaler(hw=hw, ten_bit=False).preview_frame(str(src))
    diff = np.abs((b >> 8).astype(int) - b8a.astype(int)).mean()   # 10-bit vs 8-bit: same picture
    assert diff < 2.0


def test_preview_matches_output(tmp_path, hw):
    """The preview frame equals the same frame of a real job's output (after encode)."""
    src = make_clip(tmp_path / "m.mp4", "320x180", 12, 1)
    _, prev = Upscaler(hw=hw, ten_bit=False, fast=True, dedup=False, cq=12).preview_frame(
        str(src), at=0.5)                                         # frame 6
    out = tmp_path / "m_4k.mp4"
    Upscaler(hw=hw, ten_bit=False, fast=True, dedup=False, cq=12).process(str(src), str(out))
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-vf",
                        "select=eq(n\\,6),scale=in_color_matrix=bt709", "-frames:v", "1",
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True)
    ref = np.frombuffer(r.stdout, np.uint8).reshape(2160, 3840, 3)
    mse = np.mean((ref.astype(float) - prev.astype(float)) ** 2)
    psnr = 10 * np.log10(255 ** 2 / max(mse, 1e-9))
    assert psnr > 35, psnr


def test_gui_preview(app, tmp_path, hw):
    src = make_clip(tmp_path / "g.mp4", "320x180", 12, 1)
    w = MainWindow(lang="en", hw=hw)
    w.resize(1000, 720)
    w.show()
    w.set_input(str(src))
    assert w.btn_preview.isEnabled()
    w.preview()
    assert w.previewing and not w.btn_start.isEnabled() and not w.btn_preview.isEnabled()
    pump(app, lambda: not w.previewing, timeout=120)
    assert w.view_stack.currentWidget() is w.compare
    cv = w.compare
    assert (cv.before.width(), cv.after.width()) == (3840, 3840)
    assert "drag to compare" in w.status.text()
    assert cv.labels == ("Before (bicubic)", "After")
    cv._drag(cv.width() * 0.25)
    assert abs(cv.split - 0.25) < 0.01
    cv.zoom_at(QPointF(cv.width() / 2, cv.height() / 2), 4.0)
    assert cv.zoom == 4.0
    shot = os.environ.get("GUI_SHOT")
    if shot:
        w.grab().save(shot)
    assert cv.grab().toImage().width() == cv.width()
    cv.reset_view()
    assert cv.zoom == 1.0 and cv.split == 0.5
    w.lang_cb.setCurrentIndex(w.lang_cb.findData("es"))
    assert cv.labels[0] == "Antes (bicúbico)"
    assert w.btn_start.isEnabled()
    w.close()


def test_gui_preview_failure(app, tmp_path, monkeypatch, hw):
    shown = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: shown.append(a[2]))
    src = make_clip(tmp_path / "f.mp4", "320x180", 12, 1)
    w = MainWindow(lang="en", hw=hw)
    w.set_input(str(src))
    src.unlink()   # gone before the preview runs
    w.preview()
    pump(app, lambda: not w.previewing)
    assert shown and w.view_stack.currentWidget() is w.preview_lbl
    w.close()


# ---------------------------------------------------------------- taskbar / notify
def test_taskbar_noop_offscreen(app):
    tb = TaskbarProgress()
    assert not tb.available
    tb.set_state(0, TaskbarProgress.NORMAL)
    tb.set_value(0, 1, 2)
    w = MainWindow(lang="en", hw=CUDA_HW)
    w._taskbar(TaskbarProgress.NORMAL, 0.5)
    w._notify("t", "m")
    assert w.last_notify == ("t", "m")
    w.close()


TASKBAR_SCRIPT = r"""
import sys
from PySide6.QtWidgets import QApplication, QWidget
from src.gui import TaskbarProgress
app = QApplication(sys.argv + ["-platform", "windows"])
w = QWidget(); w.setWindowTitle("taskbar test"); w.setGeometry(1920 + 50, 50, 400, 200); w.show()
app.processEvents()
tb = TaskbarProgress()
assert tb.available, "COM object not created"
h = int(w.winId())
tb.set_state(h, TaskbarProgress.NORMAL); tb.set_value(h, 500, 1000)
tb.set_state(h, TaskbarProgress.PAUSED); tb.set_state(h, TaskbarProgress.NOPROGRESS)
print("ok")
"""


@pytest.mark.skipif(os.name != "nt", reason="Windows taskbar only")
def test_taskbar_real_windows():
    """ITaskbarList3 calls succeed on the real Windows platform (window on the tablet display)."""
    env = {k: v for k, v in os.environ.items() if k != "QT_QPA_PLATFORM"}
    r = subprocess.run([sys.executable, "-c", TASKBAR_SCRIPT], cwd=ROOT, capture_output=True,
                       text=True, env={**env, "PYTHONPATH": str(ROOT)}, timeout=60)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr
