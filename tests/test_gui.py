import os
import subprocess
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from src.gui import MainWindow
from src.upscaler_engine import probe


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    p = tmp_path_factory.mktemp("guiclip") / "test720.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
         "testsrc2=size=1280x720:rate=24:duration=2", "-f", "lavfi", "-i",
         "sine=frequency=440:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(p)], check=True)
    return p


def pump(app, cond, timeout=120):
    t0 = time.time()
    while not cond():
        app.processEvents()
        time.sleep(0.01)
        assert time.time() - t0 < timeout, "timeout"


def ready(app, w):
    """Wait for the background hardware detection (O5 fast startup)."""
    pump(app, lambda: w.hw is not None, timeout=60)


def test_gui_end_to_end(app, clip, tmp_path):
    w = MainWindow(lang="en")
    w.show()
    assert not w.btn_start.isEnabled()
    w.set_input(str(clip))
    ready(app, w)
    assert w.btn_start.isEnabled() and not w.btn_pause.isEnabled()
    assert w.out_edit.text().endswith("test720_4k.mp4")
    assert "1280" in w.info_lbl["resolution"].text()
    out = tmp_path / "gui_out.mp4"
    w.out_edit.setText(str(out))

    w.start()
    assert w.state == "running"
    assert w.btn_pause.isEnabled() and w.btn_cancel.isEnabled() and not w.btn_start.isEnabled()
    seen = []
    w.worker.progress.connect(lambda c, t, f, e: seen.append(c))
    pump(app, lambda: len(seen) >= 3 or w.state != "running")
    shot = os.environ.get("GUI_SHOT")
    if shot:
        w.grab().save(shot)
    # pause / resume
    w.toggle_pause()
    assert w.state == "paused" and w.btn_pause.text() == "Resume"
    w.toggle_pause()
    assert w.state == "running"
    pump(app, lambda: w.state in ("done", "error"))
    assert w.state == "done", w.status.text()
    assert seen[-1] == 48 and seen == sorted(seen)
    assert w.bar.value() == 100
    assert w.last_output == str(out)
    assert w._pix is not None
    d = probe(str(out))
    assert (d.width, d.height) == (3840, 2160)
    assert w.btn_start.isEnabled() and not w.btn_open.isHidden()
    w.close()


def test_gui_cancel(app, clip, tmp_path):
    w = MainWindow(lang="en")
    w.show()
    ready(app, w)
    w.set_input(str(clip))
    out = tmp_path / "c.mp4"
    w.out_edit.setText(str(out))
    w.start()
    n = []
    w.worker.progress.connect(lambda *a: n.append(1))
    pump(app, lambda: len(n) >= 1)
    w.cancel()
    pump(app, lambda: w.state == "idle")
    assert not out.exists()
    w.close()


# ---- hardware gating (H3) ----
from PySide6.QtWidgets import QMessageBox  # noqa: E402

from src.hardware import HwInfo  # noqa: E402

CPU_HW = HwInfo("cpu", forced=True)
CUDA_HW = HwInfo("cuda", "RTX", 8192, True, has_av1_nvenc=True)
LOW_HW = HwInfo("low-vram", "GTX", 4096, True)


def _enabled(cb):
    return {cb.itemData(i): cb.model().item(i).isEnabled() for i in range(cb.count())}


def test_gui_cpu_gating(app, monkeypatch):
    monkeypatch.setenv("UP4K_FORCE_MODE", "cpu")
    w = MainWindow(lang="en")          # hw from detect() + env override
    assert w.hw.mode == "cpu"
    codecs = _enabled(w.codec_cb)
    assert codecs == {"hevc_nvenc": False, "av1_nvenc": False, "h264_nvenc": False,
                      "libx265": True, "libx264": True}
    assert w.codec_cb.currentData() == "libx265"
    models = _enabled(w.model_cb)
    assert not models["x4plus"] and models["general-x4v3"]
    assert w.model_cb.currentData() == "general-x4v3"
    w.show()
    assert w.notice.isVisible() and "slow CPU mode" in w.notice.text()
    w.lang_cb.setCurrentIndex(w.lang_cb.findData("fr"))
    assert "mode CPU" in w.notice.text()
    w.lang_cb.setCurrentIndex(w.lang_cb.findData("es"))
    assert "modo CPU" in w.notice.text()
    w.lang_cb.setCurrentIndex(w.lang_cb.findData("en"))
    # ETA warning only for long cpu jobs
    w._set_state("running")
    w.on_progress(1, 100, 0.1, 60.0)
    assert not w.eta_warn.isVisible()
    w.on_progress(1, 100, 0.01, 7200.0)
    assert w.eta_warn.isVisible() and "2:00:00" in w.eta_warn.text()
    w._set_state("idle")
    assert not w.eta_warn.isVisible()
    w.close()


def test_gui_cpu_start_confirm(app, clip, tmp_path, monkeypatch):
    w = MainWindow(lang="en", hw=CPU_HW)
    w.set_input(str(clip))
    w.out_edit.setText(str(tmp_path / "x.mp4"))
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: asked.append(a[2]) or QMessageBox.No)
    w.start()
    assert asked and "many hours" in asked[0]
    assert w.state == "idle" and w.worker is None
    w.close()


def test_gui_cuda_unchanged(app):
    w = MainWindow(lang="en", hw=CUDA_HW)
    w.show()
    assert all(_enabled(w.codec_cb).values()) and all(
        v for k, v in _enabled(w.model_cb).items() if k != "x4plus-anime")
    assert w.codec_cb.currentData() == "hevc_nvenc"
    assert not w.notice.isVisible() and not w.eta_warn.isVisible()
    assert w.tile.value() == 0          # compact model: whole frame on cuda
    assert w.tile.text() == "Whole frame"
    w.model_cb.setCurrentIndex(w.model_cb.findData("x4plus"))
    assert w.tile.value() == 300        # RRDB never whole frame
    w.model_cb.setCurrentIndex(w.model_cb.findData("general-x4v3"))
    assert w.tile.value() == 0
    w.close()


def test_gui_low_vram(app):
    w = MainWindow(lang="en", hw=LOW_HW)
    w.show()
    assert w.notice.isVisible() and "128" in w.notice.text()
    assert w.tile.value() == 128
    assert w.codec_cb.currentData() == "hevc_nvenc"
    assert _enabled(w.model_cb)["x4plus"]
    w.close()


def test_gui_mode_combo(app):
    w = MainWindow(lang="en", hw=CUDA_HW)
    assert [w.mode_cb.itemData(i) for i in range(w.mode_cb.count())] == ["quality", "fast"]
    assert w.mode_cb.currentData() == "quality"
    assert w.mode_cb.itemText(1) == "Fast (less detail)"
    w.lang_cb.setCurrentIndex(w.lang_cb.findData("fr"))
    assert w.mode_cb.itemText(1) == "Rapide (moins de détail)"
    w._done = (12, "C:/x.mp4")
    w._set_status("status.done", w._done_note(), frames=48, fps="2.00", w=3840, h=2160)
    w.lang_cb.setCurrentIndex(w.lang_cb.findData("en"))
    assert "12 repeated frames reused." in w.status.text()
    w._set_state("running")
    assert not w.mode_cb.isEnabled()
    w.close()


def test_gui_tenbit_and_av1(app, tmp_path):
    w = MainWindow(lang="en", hw=CUDA_HW)
    assert w.tenbit.isChecked() and w.tenbit.isEnabled()
    w.codec_cb.setCurrentIndex(w.codec_cb.findData("h264_nvenc"))
    assert not w.tenbit.isChecked() and not w.tenbit.isEnabled()
    w.codec_cb.setCurrentIndex(w.codec_cb.findData("av1_nvenc"))
    assert w.tenbit.isChecked() and w.tenbit.isEnabled()      # choice restored
    w.close()
    old = MainWindow(lang="en", hw=HwInfo("cuda", "RTX 3060", 8192, True))   # no AV1
    assert not _enabled(old.codec_cb)["av1_nvenc"]
    assert "RTX 40" in old.codec_cb.itemText(old.codec_cb.findData("av1_nvenc"))
    old.close()
    src = tmp_path / "pq.mkv"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=160x90:rate=4:duration=0.5", "-vf",
                    "format=yuv420p10le,setparams=colorspace=bt2020nc:color_primaries=bt2020:"
                    "color_trc=smpte2084", "-c:v", "libx265", "-x265-params", "log-level=error",
                    str(src)], check=True)
    w = MainWindow(lang="en", hw=CUDA_HW)
    w.set_input(str(src))
    assert "HDR10" in w.info_lbl["resolution"].text()
    w.close()
