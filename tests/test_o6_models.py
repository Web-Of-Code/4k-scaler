"""O6: spandrel model loading, any-scale models, model browser, denoise strength."""
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import torch
from PySide6.QtWidgets import QApplication, QMessageBox

from src import gui
from src.gui import MainWindow, ModelBrowser
from src.hardware import HwInfo, detect
from src.upscaler_engine import (DENOISE_MODEL, MODELS, WDN_FILE, WEIGHTS_DIR, EngineError, Enhancer,
                                 Upscaler, _build_model, _denoise_state_dict, list_user_models,
                                 load_descriptor, model_path, prescale_size, probe)

CUDA_HW = HwInfo("cuda", "RTX", 8192, True, has_av1_nvenc=True)
CPU_HW = HwInfo("cpu", forced=True)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def hw():
    return detect()


@pytest.fixture(autouse=True)
def models_dir(tmp_path, monkeypatch):
    d = tmp_path / "models"
    monkeypatch.setenv("UP4K_MODELS_DIR", str(d))
    return d


def psnr(a, b):
    mse = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def frame(w=200, h=120):
    r = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}",
                        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                       capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.uint8).reshape(h, w, 3).copy()


def compact(path: Path, scale=2, cin=3, cout=3, seed=0):
    """Save a small random SRVGGNetCompact (spandrel's port) as a Real-ESRGAN style .pth."""
    from spandrel.architectures.Compact.__arch.SRVGG import SRVGGNetCompact
    torch.manual_seed(seed)
    net = SRVGGNetCompact(num_in_ch=cin, num_out_ch=cout, num_feat=16, num_conv=4, upscale=scale)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"params": net.state_dict()}, path)
    return path


# ---------------------------------------------------------------- A: spandrel loader
@pytest.mark.parametrize("name", ["general-x4v3", "x4plus-anime"])
def test_spandrel_matches_basicsr_arch(name):
    """spandrel's architectures give the same pictures as the basicsr/realesrgan ones O1-O5 used."""
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan.archs.srvgg_arch import SRVGGNetCompact
    sd = torch.load(str(WEIGHTS_DIR / MODELS[name]), map_location="cpu")
    sd = sd.get("params_ema", sd.get("params"))
    if name == "general-x4v3":
        ref = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4,
                              act_type="prelu")
    else:
        ref = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
    ref.load_state_dict(sd, strict=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img = frame()
    ours = _build_model(name, True, 0, 32, device=dev)
    theirs = Enhancer(ref, dev, ours.half, 0, 32)
    assert ours.scale == 4 and ours.size_req is not None
    assert psnr(ours.enhance(img), theirs.enhance(img)) > 50


def test_builtin_descriptors():
    for name in MODELS:
        d = load_descriptor(name)
        assert d.scale == 4 and d.input_channels == 3 and d.supports_half


# ---------------------------------------------------------------- model files and errors
def test_model_path_resolution(models_dir, tmp_path):
    assert model_path("general-x4v3") == WEIGHTS_DIR / "realesr-general-x4v3.pth"
    p = compact(models_dir / "My_2x.pth")
    assert model_path("My_2x.pth") == p and list_user_models() == ["My_2x.pth"]
    other = compact(tmp_path / "elsewhere" / "x.pth")
    assert model_path(str(other)) == other              # CLI: a path
    for bad in ("nope", "missing.pth", str(tmp_path / "gone.safetensors")):
        with pytest.raises(EngineError) as e:
            model_path(bad)
        assert e.value.key == "err.unknown_model"
    (models_dir / "script.pt").write_bytes(b"x")       # TorchScript is never offered
    assert "script.pt" not in list_user_models()
    with pytest.raises(EngineError):
        model_path("script.pt")


def test_bad_model_files(models_dir):
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "junk.pth").write_bytes(b"not a pickle at all")
    with pytest.raises(EngineError) as e:
        load_descriptor("junk.pth")
    assert e.value.key == "err.model_invalid" and e.value.params["name"] == "junk.pth"
    from safetensors.torch import save_file
    save_file({"foo.weight": torch.zeros(3, 3)}, str(models_dir / "odd.safetensors"))
    with pytest.raises(EngineError) as e:
        load_descriptor("odd.safetensors")
    assert e.value.key == "err.model_unsupported"
    compact(models_dir / "gray.pth", cin=1, cout=1)
    with pytest.raises(EngineError) as e:
        load_descriptor("gray.pth")
    assert e.value.key == "err.model_channels" and e.value.params["cin"] == 1


# ---------------------------------------------------------------- B: any scale
@pytest.mark.parametrize("scale", [1, 2, 3])
def test_any_scale_enhancer(models_dir, scale):
    compact(models_dir / f"m{scale}.pth", scale=scale)
    img = frame(150, 90)
    whole = _build_model(f"m{scale}.pth", False, 0, 16, device=torch.device("cpu"))
    tiled = _build_model(f"m{scale}.pth", False, 64, 16, device=torch.device("cpu"))
    assert whole.scale == scale
    a, b = whole.enhance(img), tiled.enhance(img)
    assert a.shape == (90 * scale, 150 * scale, 3)
    assert psnr(a, b) > 45          # compact receptive field (4 convs) fits inside pad 16
    assert whole.enhance(img, size=(400, 240)).shape == (240, 400, 3)


def test_prescale_uses_model_scale():
    assert prescale_size(1920, 1080, 3840, 2160, 2) is None          # 2x of 1080p is the target
    assert prescale_size(2560, 1440, 3840, 2160, 2) == (1920, 1080)
    assert prescale_size(1920, 1080, 3840, 2160, 4) == (960, 540)
    assert prescale_size(4000, 2250, 3840, 2160, 1) == (3840, 2160)


def test_size_requirements_padding():
    """Archs that need multiple-of-N inputs get padded per call and cropped back."""
    from spandrel import SizeRequirements

    class Needs8(torch.nn.Module):
        def forward(self, x):
            assert x.shape[2] % 8 == 0 and x.shape[3] % 8 == 0, x.shape
            return torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")

    img = frame(74, 46)
    e = Enhancer(Needs8(), torch.device("cpu"), False, 0, 8, scale=2,
                 size_req=SizeRequirements(multiple_of=8))
    out = e.enhance(img)
    assert out.shape == (92, 148, 3)
    assert np.array_equal(out, img.repeat(2, 0).repeat(2, 1))
    e.tile_size = 32                                      # tiles are padded too
    assert np.array_equal(e.enhance(img), out)


def test_user_model_end_to_end(models_dir, tmp_path, hw):
    """A 2x user model from the models folder, 1080p-shaped job lands on 4K; fast mode skips
    the pre-shrink because 2x of the source already reaches the target."""
    compact(models_dir / "u2x.pth", scale=2)
    src = tmp_path / "in.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=480x270:rate=12:duration=0.5", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(src)], check=True)
    up = Upscaler(model="u2x.pth", hw=hw, target=(960, 540), fast=True)
    assert up.tile == 300            # user models: generic default tile
    res = up.process(str(src), str(tmp_path / "out.mp4"))
    assert probe(str(tmp_path / "out.mp4")).width == 960 and res["prescale"] is None


# ---------------------------------------------------------------- D: denoise
def test_denoise_weights():
    a = load_descriptor(DENOISE_MODEL).model.state_dict()
    full = load_descriptor(DENOISE_MODEL, 1.0).model.state_dict()
    wdn = load_descriptor(DENOISE_MODEL, 0.0).model.state_dict()
    half = _denoise_state_dict(0.5)
    from spandrel import ModelLoader
    b = ModelLoader().load_state_dict_from_file(WEIGHTS_DIR / WDN_FILE)
    for k in a:
        assert torch.equal(a[k], full[k])
        assert torch.allclose(wdn[k], b[k])
        assert torch.allclose(half[k], (a[k] + b[k]) / 2, atol=1e-6)
    assert any(not torch.equal(a[k], b[k]) for k in a)


def test_denoise_changes_picture(hw):
    noisy = np.clip(frame().astype(np.int16) + np.random.default_rng(0).integers(-25, 26, (120, 200, 3)),
                    0, 255).astype(np.uint8)
    strong = _build_model(DENOISE_MODEL, True, 0, 32).enhance(noisy)
    weak = _build_model(DENOISE_MODEL, True, 0, 32, denoise=0.0).enhance(noisy)
    # weak denoise keeps more high-frequency energy (noise/grain)
    hf = lambda x: np.abs(np.diff(x.astype(np.float32), axis=1)).mean()  # noqa: E731
    assert hf(weak) > hf(strong) * 1.05
    assert Upscaler(model="general-x4v3", hw=hw, denoise=0.3).denoise == 0.3
    assert Upscaler(model="x4plus", hw=hw, denoise=0.3).denoise is None


# ---------------------------------------------------------------- C: GUI
def test_gui_denoise_row(app):
    w = MainWindow(lang="en", hw=CUDA_HW)
    w.show()
    app.processEvents()
    assert w.denoise.isVisible() and w.denoise.value() == 100 and w.denoise_val.text() == "100%"
    assert w._opts()["denoise"] == 1.0
    w.denoise.setValue(35)
    assert w.denoise_val.text() == "35%" and w._opts()["denoise"] == 0.35
    w.model_cb.setCurrentIndex(w.model_cb.findData("x4plus"))
    app.processEvents()
    assert not w.denoise.isVisible() and w._opts()["denoise"] is None
    w.model_cb.setCurrentIndex(w.model_cb.findData("general-x4v3"))
    w.lang_cb.setCurrentIndex(w.lang_cb.findData("fr"))
    assert w.set_cap["denoise"].text() == "Débruitage:" and w.btn_models.text() == "Modèles…"
    w.lang_cb.setCurrentIndex(w.lang_cb.findData("en"))
    w._set_state("running")
    assert not w.denoise.isEnabled() and not w.btn_models.isEnabled()
    w._set_state("idle")
    w.close()                                             # saves settings
    r = MainWindow(lang="en", hw=CUDA_HW)
    assert r.denoise.value() == 35
    r.close()


def test_model_browser(app, models_dir, tmp_path, monkeypatch):
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warned.append(a[2]))
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)
    good = compact(tmp_path / "src" / "Nice_2x.pth", scale=2)
    junk = tmp_path / "src" / "junk.pth"
    junk.write_bytes(b"garbage")
    gray = compact(tmp_path / "src" / "gray.pth", cin=1, cout=1)
    w = MainWindow(lang="en", hw=CUDA_HW)
    dlg = ModelBrowser(w)
    rows = {dlg.table.item(r, 0).data(0x0100): r for r in range(dlg.table.rowCount())}
    assert set(rows) == set(MODELS)
    r0 = rows["general-x4v3"]
    assert dlg.table.item(r0, 1).text() == "RealESRGAN Compact" and dlg.table.item(r0, 2).text() == "4x"
    assert dlg.table.item(r0, 4).text() == "Built-in"
    dlg.table.selectRow(r0)
    assert not dlg.btn_remove.isEnabled()                # built-ins cannot be removed
    added = dlg.add_files([str(good), str(junk), str(gray), str(tmp_path / "x.txt")])
    assert added == ["Nice_2x.pth"] and (models_dir / "Nice_2x.pth").exists()
    assert good.exists()                                  # copied, not moved
    assert not (models_dir / "junk.pth").exists() and not list(models_dir.glob("*.partial"))
    msg = warned[-1]
    assert "junk.pth" in msg and "gray.pth" in msg and "not an RGB model" in msg and "x.txt" in msg
    rows = {dlg.table.item(r, 0).data(0x0100): r for r in range(dlg.table.rowCount())}
    rn = rows["Nice_2x.pth"]
    assert dlg.table.item(rn, 0).text() == "Nice_2x" and dlg.table.item(rn, 2).text() == "2x"
    assert dlg.table.item(rn, 4).text() == "Added" and dlg.changed
    # main window picks it up
    w.refresh_models()
    i = w.model_cb.findData("Nice_2x.pth")
    assert i >= 0 and w.model_cb.itemText(i) == "Nice_2x (added)"
    w.model_cb.setCurrentIndex(i)
    assert w.tile.value() == 300 and not w.denoise_shown()
    # remove the selected user model: list falls back to the default
    dlg.table.selectRow(rn)
    assert dlg.btn_remove.isEnabled()
    dlg._remove_selected()
    assert not (models_dir / "Nice_2x.pth").exists()
    w.refresh_models()
    assert w.model_cb.findData("Nice_2x.pth") < 0 and w.model_cb.currentData() == "general-x4v3"
    dlg.close()
    w.close()


def test_saved_user_model_restored(app, models_dir):
    compact(models_dir / "keep.safetensors.pth", scale=2)
    w = MainWindow(lang="en", hw=CUDA_HW)
    w.model_cb.setCurrentIndex(w.model_cb.findData("keep.safetensors.pth"))
    w.close()
    r = MainWindow(lang="en", hw=CUDA_HW)
    assert r.model_cb.currentData() == "keep.safetensors.pth"
    r.close()
    (models_dir / "keep.safetensors.pth").unlink()
    g = MainWindow(lang="en", hw=CUDA_HW)
    assert g.model_cb.currentData() == "general-x4v3"
    g.close()


def test_cpu_allows_user_models(app, models_dir):
    compact(models_dir / "small.pth", scale=2)
    w = MainWindow(lang="en", hw=CPU_HW)
    i = w.model_cb.findData("small.pth")
    assert w.model_cb.model().item(i).isEnabled()
    assert not w.model_cb.model().item(w.model_cb.findData("x4plus")).isEnabled()
    w.close()
