"""O7: ONNX Runtime + DirectML backend (prototype, opt-in).

`export_onnx()` turns a spandrel model into an ONNX file with dynamic H/W whose input and output
are integer BGR tiles (uint8 or uint16, NHWC): the uint->float normalize and the BGR<->RGB flip are
part of the graph, so only integer pixels cross PCIe. `DmlEnhancer` has the `Enhancer.enhance()`
contract of the torch engine and runs those graphs on any DirectX 12 GPU (NVIDIA, AMD, Intel).
Only `onnxruntime-directml` is needed at run time; torch + onnx are used once, to export.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional

import numpy as np

from . import upscaler_engine as eng
from .upscaler_engine import EngineError

ONNX_DIR = eng.WEIGHTS_DIR / "onnx"
EXPORT_VERSION = 1   # bump when the wrapper graph changes, so old caches are not reused


def onnx_dir() -> Path:
    env = os.environ.get("UP4K_ONNX_DIR")
    return Path(env) if env else ONNX_DIR


def available() -> bool:
    try:
        import onnxruntime  # noqa: F401
        return "DmlExecutionProvider" in onnxruntime.get_available_providers()
    except Exception:  # noqa: BLE001
        return False


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_name(model: str, wide: bool, half: bool, denoise: Optional[float]) -> str:
    """File name keyed by the weight-file hash (+ denoise strength, bit depth, precision)."""
    key = _file_hash(eng.model_path(model))[:16]
    if model == eng.DENOISE_MODEL and denoise is not None and denoise < 1.0:
        wdn = _file_hash(eng.WEIGHTS_DIR / eng.WDN_FILE)[:8]
        key += f"-dn{round(min(max(denoise, 0.0), 1.0), 3)}-{wdn}"
    stem = Path(eng.model_path(model)).stem
    return f"{stem}-{key}-v{EXPORT_VERSION}-{'u16' if wide else 'u8'}-{'fp16' if half else 'fp32'}.onnx"


def _wrapper(net, peak: float, half: bool, out_dtype):
    import torch

    class Wrapped(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x):   # (1,H,W,3) uint8/uint16 BGR
            x = x.permute(0, 3, 1, 2).to(torch.float32) / peak
            x = x.flip(1)   # BGR -> RGB
            y = self.net(x.to(torch.float16 if half else torch.float32))
            y = y.to(torch.float32).flip(1).clamp(0.0, 1.0)   # RGB -> BGR, fp32 so 16-bit stays exact
            y = (y * peak + 0.5).floor()
            return y.permute(0, 2, 3, 1).to(out_dtype)

    return Wrapped().eval()


def export_onnx(model: str, wide: bool, half: bool, denoise: Optional[float] = None,
                force: bool = False) -> Path:
    """ONNX file for `model` (cached in weights/onnx/). wide: uint16 pixels, else uint8."""
    import torch
    eng.preload()
    dst = onnx_dir() / cache_name(model, wide, half, denoise)
    if dst.exists() and not force:
        return dst
    desc = eng.load_descriptor(model, denoise)
    net = desc.model.eval()
    net = net.to(torch.float16 if half else torch.float32)
    dt_np = torch.int32 if wide else torch.uint8   # torch cannot export uint16; patched below
    w = _wrapper(net, 65535.0 if wide else 255.0, half, dt_np)
    n = 64
    dummy = torch.randint(0, 255, (1, n, n + 8, 3), dtype=dt_np)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".partial")
    try:
        with torch.inference_mode():
            torch.onnx.export(
                w, (dummy,), str(tmp), input_names=["x"], output_names=["y"], opset_version=17,
                dynamic_axes={"x": {1: "h", 2: "w"}, "y": {1: "oh", 2: "ow"}}, dynamo=False)
        if wide:
            _patch_u16(tmp)
        os.replace(tmp, dst)
    except Exception as e:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        raise EngineError(f"ONNX export of {model} failed: {e}", "err.onnx_export",
                          reason=str(e)) from e
    return dst


def _patch_u16(path: Path) -> None:
    """Turn the int32 input/output of an exported graph into uint16 (Cast nodes at both ends), so
    16-bit frames cross PCIe at 2 bytes per sample."""
    import onnx
    from onnx import TensorProto, helper
    m = onnx.load(str(path))
    g = m.graph
    inp, out = g.input[0], g.output[0]
    inner_in, inner_out = inp.name + "_i32", out.name + "_i32"
    for n in g.node:
        for i, nm in enumerate(n.input):
            if nm == inp.name:
                n.input[i] = inner_in
        for i, nm in enumerate(n.output):
            if nm == out.name:
                n.output[i] = inner_out
    inp.type.tensor_type.elem_type = TensorProto.UINT16
    out.type.tensor_type.elem_type = TensorProto.UINT16
    g.node.insert(0, helper.make_node("Cast", [inp.name], [inner_in], to=TensorProto.INT32))
    g.node.append(helper.make_node("Cast", [inner_out], [out.name], to=TensorProto.UINT16))
    onnx.save(m, str(path))


class DmlOOM(RuntimeError):
    """DirectML ran out of device memory (caught by the engine to halve the tile)."""


class DmlEnhancer:
    """`Enhancer`-compatible runner on ONNX Runtime + DirectML (see module docstring)."""

    def __init__(self, model: str, half: bool, tile: int, tile_pad: int, denoise=None,
                 device_id: int = 0):
        if not available():
            raise EngineError("onnxruntime-directml is not installed", "err.dml_missing")
        import onnxruntime as ort
        eng.preload()
        desc = eng.load_descriptor(model, denoise)
        self.scale = int(desc.scale)
        self.size_req = desc.size_requirements
        from spandrel import ModelTiling
        self.tile_size = 0 if desc.tiling == ModelTiling.INTERNAL else tile
        self.tile_pad = tile_pad
        self.half = half and desc.supports_half
        self.model, self.denoise, self.device_id = model, denoise, device_id
        self._ort = ort
        self._sessions: dict = {}   # wide -> InferenceSession
        self._ref_in = self._ref_out = None
        self.last_skipped = False

    def _session(self, wide: bool):
        s = self._sessions.get(wide)
        if s is None:
            path = export_onnx(self.model, wide, self.half, self.denoise)
            so = self._ort.SessionOptions()
            so.enable_mem_pattern = False   # DML EP requirement; also needed for dynamic shapes
            so.execution_mode = self._ort.ExecutionMode.ORT_SEQUENTIAL
            s = self._ort.InferenceSession(
                str(path), so, providers=[("DmlExecutionProvider", {"device_id": self.device_id})])
            self._sessions[wide] = s
        return s

    def _call(self, sess, tile: np.ndarray) -> np.ndarray:
        """One model call on an HxWx3 integer tile, padded to the arch's size requirements."""
        h, w = tile.shape[:2]
        pw = ph = 0
        if self.size_req is not None:
            pw, ph = self.size_req.get_padding(w, h)
        if pw or ph:
            mode = "reflect" if pw < w and ph < h else "edge"
            tile = np.pad(tile, ((0, ph), (0, pw), (0, 0)), mode=mode)
        try:
            y = sess.run(None, {"x": np.ascontiguousarray(tile)[None]})[0][0]
        except Exception as e:  # noqa: BLE001
            msg = str(e).lower()
            if "memory" in msg or "8007000e" in msg or "887a0005" in msg or "887a0006" in msg:
                raise DmlOOM(str(e)) from e
            raise
        return y[:h * self.scale, :w * self.scale] if (pw or ph) else y

    def _forward(self, sess, img: np.ndarray) -> np.ndarray:
        t, pad, s = self.tile_size, self.tile_pad, self.scale
        h, w = img.shape[:2]
        if not t or (t >= h and t >= w):
            return self._call(sess, img)
        out = np.empty((h * s, w * s, 3), img.dtype)
        for y0 in range(0, h, t):
            for x0 in range(0, w, t):
                y1, x1 = min(y0 + t, h), min(x0 + t, w)
                py0, px0 = max(y0 - pad, 0), max(x0 - pad, 0)
                py1, px1 = min(y1 + pad, h), min(x1 + pad, w)
                tile = self._call(sess, img[py0:py1, px0:px1])
                oy, ox = (y0 - py0) * s, (x0 - px0) * s
                out[y0 * s:y1 * s, x0 * s:x1 * s] = tile[oy:oy + (y1 - y0) * s,
                                                         ox:ox + (x1 - x0) * s]
        return out

    def enhance(self, frame: np.ndarray, size: Optional[tuple[int, int]] = None,
                pre: Optional[tuple[int, int]] = None, dedup: bool = False) -> np.ndarray:
        """Same contract as `Enhancer.enhance`: HxWx3 uint8/uint16 BGR in, same dtype out."""
        import cv2
        wide = frame.dtype == np.uint16
        self.last_skipped = False
        if dedup and self._ref_in is not None and self._ref_in.shape == frame.shape \
                and self._ref_in.dtype == frame.dtype:
            d = np.abs(frame.astype(np.int32) - self._ref_in.astype(np.int32))
            k = 255.0 / (65535.0 if wide else 255.0)
            if d.max() * k <= eng.DEDUP_MAX_DIFF and d.mean() * k <= eng.DEDUP_MEAN_DIFF:
                self.last_skipped = True
                return self._ref_out
        x = frame
        if pre is not None and tuple(pre) != (x.shape[1], x.shape[0]):
            x = cv2.resize(x, tuple(pre), interpolation=cv2.INTER_AREA)
        y = self._forward(self._session(wide), np.ascontiguousarray(x))
        if size is not None and (y.shape[1], y.shape[0]) != tuple(size):
            down = size[0] < y.shape[1]
            y = cv2.resize(y, tuple(size), interpolation=cv2.INTER_AREA if down else cv2.INTER_CUBIC)
        if dedup:
            self._ref_in, self._ref_out = frame.copy(), y
        return y

