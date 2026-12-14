"""O7: ONNX export + DirectML backend (skipped without onnxruntime-directml)."""
import os
import subprocess

import numpy as np
import pytest

ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")
if "DmlExecutionProvider" not in ort.get_available_providers():
    pytest.skip("no DirectML provider", allow_module_level=True)

from src import dml_backend as dml
from src.hardware import HwInfo
from src.upscaler_engine import EngineError, Upscaler, _build_model, prescale_size

HW = HwInfo("cuda", "RTX", 8192, True, has_av1_nvenc=True)


@pytest.fixture(autouse=True)
def onnx_cache(tmp_path_factory, monkeypatch):
    d = tmp_path_factory.getbasetemp() / "onnx_cache"   # shared: export once per session
    monkeypatch.setenv("UP4K_ONNX_DIR", str(d))
    return d


def psnr(a, b, peak):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(peak ** 2 / mse)


def frame(h=72, w=96, dt=np.uint8, seed=1):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([xx * 2, yy * 3, (xx + yy)], -1) % 256
    f = np.clip(base + rng.integers(0, 12, base.shape), 0, 255)
    return (f * 257).astype(np.uint16) if dt == np.uint16 else f.astype(np.uint8)


def test_export_cached_and_keyed(onnx_cache):
    a = dml.export_onnx("general-x4v3", False, True)
    m = a.stat().st_mtime_ns
    assert dml.export_onnx("general-x4v3", False, True) == a and a.stat().st_mtime_ns == m
    names = {dml.cache_name("general-x4v3", w, h, None) for w in (False, True) for h in (False, True)}
    assert len(names) == 4
    assert dml.cache_name("general-x4v3", False, True, 0.5) != dml.cache_name("general-x4v3", False, True, None)
    assert dml.cache_name("general-x4v3", False, True, 1.0) == dml.cache_name("general-x4v3", False, True, None)
    assert a.parent == onnx_cache


def test_graph_io_dtypes():
    import onnx
    for wide, ty in ((False, onnx.TensorProto.UINT8), (True, onnx.TensorProto.UINT16)):
        m = onnx.load(str(dml.export_onnx("general-x4v3", wide, False)))
        assert m.graph.input[0].type.tensor_type.elem_type == ty
        assert m.graph.output[0].type.tensor_type.elem_type == ty


@pytest.mark.parametrize("dt,peak", [(np.uint8, 255.0), (np.uint16, 65535.0)])
def test_matches_torch(dt, peak):
    f = frame(dt=dt)
    ref = _build_model("general-x4v3", False, 0, 32).enhance(f)
    out = dml.DmlEnhancer("general-x4v3", False, 0, 32).enhance(f)
    assert out.dtype == dt and out.shape == (288, 384, 3)
    assert psnr(out, ref, peak) > 60


def test_fp16_close_to_fp32():
    f = frame()
    a = dml.DmlEnhancer("general-x4v3", True, 0, 32).enhance(f)
    b = dml.DmlEnhancer("general-x4v3", False, 0, 32).enhance(f)
    assert psnr(a, b, 255.0) > 45


def test_tiled_matches_whole():
    f = frame(80, 100)
    whole = dml.DmlEnhancer("general-x4v3", False, 0, 32).enhance(f)
    tiled = dml.DmlEnhancer("general-x4v3", False, 40, 32).enhance(f)
    assert tiled.shape == whole.shape
    assert psnr(tiled, whole, 255.0) > 50


def test_pre_size_and_dedup():
    e = dml.DmlEnhancer("general-x4v3", False, 0, 32)
    f = frame(80, 120)
    pre = prescale_size(120, 80, 240, 160, 4)
    out = e.enhance(f, (240, 160), pre, dedup=True)
    assert out.shape == (160, 240, 3) and not e.last_skipped
    again = e.enhance(f.copy(), (240, 160), pre, dedup=True)
    assert e.last_skipped and again is out
    big = e.enhance(frame(80, 120, seed=9) // 2, (240, 160), pre, dedup=True)
    assert not e.last_skipped and big.shape == (160, 240, 3)


def test_size_requirement_padding(monkeypatch):
    class Req:
        def get_padding(self, w, h):
            return (-w) % 8, (-h) % 8

    e = dml.DmlEnhancer("general-x4v3", False, 0, 32)
    e.size_req = Req()
    f = frame(75, 93)
    out = e.enhance(f)
    assert out.shape == (300, 372, 3)
    ref = dml.DmlEnhancer("general-x4v3", False, 0, 32).enhance(f)
    assert psnr(out[:280, :340], ref[:280, :340], 255.0) > 40


def test_denoise_changes_graph():
    f = frame()
    a = dml.DmlEnhancer("general-x4v3", False, 0, 32, denoise=None).enhance(f)
    b = dml.DmlEnhancer("general-x4v3", False, 0, 32, denoise=0.0).enhance(f)
    assert psnr(a, b, 255.0) < 60


def test_upscaler_backend_validation():
    with pytest.raises(EngineError):
        Upscaler(backend="vulkan", hw=HW)
    assert Upscaler(hw=HW).backend == "torch"


def test_end_to_end_dml_vs_torch(tmp_path):
    src = tmp_path / "s.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=10",
                    "-frames:v", "6", "-pix_fmt", "yuv420p", str(src)], check=True)
    outs = {}
    for be in ("torch", "dml"):
        o = tmp_path / f"{be}.mp4"
        res = Upscaler(codec="hevc_nvenc", target=(640, 360), hw=HW, backend=be,
                       dml_fp16=False).process(str(src), str(o))
        assert res["frames"] == 6
        outs[be] = o
    r = subprocess.run(["ffmpeg", "-i", str(outs["dml"]), "-i", str(outs["torch"]), "-lavfi", "psnr",
                        "-f", "null", "-"], capture_output=True, text=True)
    avg = float(r.stderr.split("average:")[1].split()[0])
    assert avg > 45
