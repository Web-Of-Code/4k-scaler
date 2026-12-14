"""Backend engine: FFmpeg decode pipe -> Real-ESRGAN (FP16 tiled on GPU, FP32 on CPU) -> FFmpeg
encode pipe (NVENC on GPU, libx265/libx264 in cpu mode).

No intermediate frame files. Audio is stream-copied through a temp container and muxed
in the same encode pass.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional

import numpy as np

FROZEN = bool(getattr(sys, "frozen", False))
# Frozen: bundle root (_internal/ for onedir); dev: repo root.
ROOT = (Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) if FROZEN
        else Path(__file__).resolve().parent.parent)
WEIGHTS_DIR = ROOT / "weights"


def tool_path(name: str) -> str:
    """Path to ffmpeg/ffprobe: bundled bin/ when frozen, else PATH (bare name)."""
    if FROZEN:
        for d in (ROOT / "bin", Path(sys.executable).parent / "bin"):
            exe = d / f"{name}.exe"
            if exe.exists():
                return str(exe)
    return name

# Built-in models: key -> weights file in weights/. Architecture, scale and fp16 support come from
# spandrel, which also loads user models (any .pth/.safetensors it recognizes).
MODELS = {
    "general-x4v3": "realesr-general-x4v3.pth",
    "x4plus": "RealESRGAN_x4plus.pth",
    "x4plus-anime": "RealESRGAN_x4plus_anime_6B.pth",
}
# Denoise strength for general-x4v3: weight interpolation with the "weak denoise" twin, as in
# Real-ESRGAN's --denoise_strength. 1.0 = plain general-x4v3 (default), 0.0 = pure wdn.
DENOISE_MODEL = "general-x4v3"
WDN_FILE = "realesr-general-wdn-x4v3.pth"
# .pt (TorchScript) is left out on purpose: loading it runs a serialized program.
MODEL_EXTS = (".pth", ".safetensors", ".ckpt")


def user_models_dir() -> Path:
    """Folder for user-added models (env UP4K_MODELS_DIR overrides; tests use it)."""
    env = os.environ.get("UP4K_MODELS_DIR")
    if env:
        return Path(env)
    base = os.environ.get("APPDATA") or str(Path.home())
    return Path(base) / "4KScaler" / "models"


def list_user_models() -> list[str]:
    """File names of the models in user_models_dir(), sorted case-insensitively."""
    d = user_models_dir()
    if not d.is_dir():
        return []
    return sorted((f.name for f in d.iterdir() if f.is_file() and f.suffix.lower() in MODEL_EXTS),
                  key=str.lower)


def model_path(name: str) -> Path:
    """Weights file for a model key: a built-in key, a file name in user_models_dir(), or a path."""
    if name in MODELS:
        return WEIGHTS_DIR / MODELS[name]
    p = Path(name)
    if p.suffix.lower() in MODEL_EXTS:
        if not p.is_absolute() and len(p.parts) == 1:
            p = user_models_dir() / p
        if p.exists():
            return p
    choices = ", ".join(list(MODELS) + list_user_models())
    raise EngineError(f"unknown model {name!r}; choose from {choices}",
                      "err.unknown_model", name=name, choices=choices)


def model_available(name: str) -> bool:
    try:
        return model_path(name).exists()
    except EngineError:
        return False


def denoise_available() -> bool:
    return (WEIGHTS_DIR / WDN_FILE).exists() and (WEIGHTS_DIR / MODELS[DENOISE_MODEL]).exists()

MIN_TILE = 64
# SRVGGNetCompact has a 32 px receptive-field radius; pad 16 left measurable seams
DEFAULT_TILE_PAD = 32
# Default tile per model (0 = whole frame). Compact: whole frame is ~30% faster end to end with
# the O2 path (tile 300 pays (364/300)^2 for pad 32); 1080p peak ~1.5 GB. RRDB: 300 (Phase 3).
# hardware.default_tile caps these on low-vram and cpu.
DEFAULT_TILE = {"general-x4v3": 0, "x4plus": 300, "x4plus-anime": 300}   # others: 300
# Duplicate-frame skip, vs the last *enhanced* frame (so slow changes cannot drift): skip when the
# max per-pixel difference (0-255) <= DEDUP_MAX_DIFF and the mean <= DEDUP_MEAN_DIFF. Measured on
# libx264: repeated pictures decode with max 2-8, mean <= 0.06; real motion has mean >= 4.
DEDUP_MAX_DIFF = 10
DEDUP_MEAN_DIFF = 0.25
# Frames buffered between decode -> infer -> encode threads
QUEUE_FRAMES = 4
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


class EngineError(RuntimeError):
    """str(e) is always the English text. `key`/`params` let a UI translate it (i18n `err.*`);
    `detail` is raw tool output (ffmpeg stderr), shown untranslated after the message."""

    def __init__(self, message: str, key: str | None = None, detail: str = "", **params):
        super().__init__(message + (": " + detail if detail else ""))
        self.message, self.key, self.detail, self.params = message, key, detail, params


class Cancelled(Exception):
    pass


class _Stop(Exception):
    """Internal: a pipeline thread saw the stop flag while blocked on a queue."""


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: Fraction            # r_frame_rate used for output
    avg_fps: Fraction
    frames: int              # best-known total (may be estimated)
    frames_exact: bool
    duration: float
    vfr: bool
    audio_streams: list = field(default_factory=list)
    video_codec: str = ""
    sub_streams: list = field(default_factory=list)
    rotation: int = 0        # display rotation in degrees (0/90/180/270); width/height are as displayed
    color_space: str = ""    # ffprobe color_space tag ("" when untagged)
    color_range: str = ""    # "tv" / "pc" / ""
    color_transfer: str = ""   # ffprobe color_transfer ("" when untagged)
    color_primaries: str = ""

    @property
    def hdr(self) -> str:
        """HDR kind from the transfer tag: "pq" (HDR10), "hlg", or "" (SDR)."""
        return {"smpte2084": "pq", "arib-std-b67": "hlg"}.get(self.color_transfer, "")


def _frac(s: str) -> Fraction:
    try:
        f = Fraction(s)
        return f if f > 0 else Fraction(0)
    except (ValueError, ZeroDivisionError):
        return Fraction(0)


def probe(path: str) -> VideoInfo:
    cmd = [tool_path("ffprobe"), "-v", "error", "-print_format", "json", "-show_streams",
           "-show_format", str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True, creationflags=CREATE_NO_WINDOW)
    if r.returncode != 0:
        raise EngineError("ffprobe failed", "err.ffprobe", detail=r.stderr.strip())
    data = json.loads(r.stdout)
    vs = [s for s in data["streams"] if s["codec_type"] == "video"
          and s.get("disposition", {}).get("attached_pic", 0) == 0]
    if not vs:
        raise EngineError("no video stream", "err.no_video")
    v = vs[0]
    audio = [s for s in data["streams"] if s["codec_type"] == "audio"]
    r_fps = _frac(v.get("r_frame_rate", "0"))
    avg_fps = _frac(v.get("avg_frame_rate", "0"))
    fps = r_fps or avg_fps
    if not fps:
        raise EngineError("cannot determine frame rate", "err.no_fps")
    # VFR: r_frame_rate (max/base rate) differs noticeably from the average rate
    vfr = bool(avg_fps) and abs(float(r_fps - avg_fps)) / float(r_fps) > 0.01 if r_fps else False
    duration = float(v.get("duration") or data.get("format", {}).get("duration") or 0)
    nb = v.get("nb_frames")
    if nb and str(nb).isdigit():
        frames, exact = int(nb), True
    else:
        frames, exact = int(round(duration * float(avg_fps or fps))), False
    rot = _rotation(v)
    w, h = int(v["width"]), int(v["height"])
    if rot in (90, 270):   # ffmpeg auto-rotates on decode, so frames arrive with swapped dims
        w, h = h, w
    cs = v.get("color_space", "")
    return VideoInfo(
        path=str(path), width=w, height=h, fps=fps,
        avg_fps=avg_fps or fps, frames=frames, frames_exact=exact, duration=duration,
        vfr=vfr, audio_streams=audio, video_codec=v.get("codec_name", ""),
        sub_streams=[s for s in data["streams"] if s["codec_type"] == "subtitle"],
        rotation=rot, color_space="" if cs in ("", "unknown") else cs,
        color_transfer=_tag(v.get("color_transfer")), color_primaries=_tag(v.get("color_primaries")),
        color_range=v.get("color_range", "") if v.get("color_range") in ("tv", "pc") else "",
    )


def _tag(x) -> str:
    return "" if x in (None, "", "unknown", "unspecified") else str(x)


def _rotation(v: dict) -> int:
    """Display rotation of a video stream, normalized to 0/90/180/270."""
    deg = 0.0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            deg = float(sd["rotation"])
            break
    else:
        try:
            deg = float(v.get("tags", {}).get("rotate", 0))
        except ValueError:
            deg = 0.0
    return int(round(deg / 90.0)) * 90 % 360


# ffprobe color_space -> swscale matrix name
_SWS_MATRIX = {"bt709": "bt709", "smpte170m": "smpte170m", "bt470bg": "bt470", "fcc": "fcc",
               "smpte240m": "smpte240m", "bt2020nc": "bt2020", "bt2020c": "bt2020"}


def input_matrix(info: VideoInfo) -> str:
    """YUV->RGB matrix for decoding: the source tag, else the usual guess (HD = BT.709, SD = BT.601)."""
    m = _SWS_MATRIX.get(info.color_space)
    if m:
        return m
    return "bt709" if min(info.width, info.height) >= 720 else "smpte170m"


# Output color. SDR (and HDR tone-mapped for 8-bit output): BT.709 limited range. HDR kept
# (10-bit output): BT.2020 matrix/primaries with the source transfer (PQ or HLG). ffmpeg 9 takes
# stream tags from frame properties, so `setparams` is needed; the -color_* options alone leave
# primaries/trc "unknown".
_TRC = {"pq": "smpte2084", "hlg": "arib-std-b67"}


def keeps_hdr(info: VideoInfo, bits: int) -> bool:
    return bool(info.hdr) and bits == 10


def output_color(info: VideoInfo, bits: int) -> tuple[str, str, str]:
    """(colorspace, primaries, trc) tags of the output."""
    if keeps_hdr(info, bits):
        return "bt2020nc", "bt2020", _TRC[info.hdr]
    return "bt709", "bt709", "bt709"


def enc_vf(info: VideoInfo, bits: int) -> str:
    cs, pri, trc = output_color(info, bits)
    sws = "bt2020" if cs == "bt2020nc" else "bt709"
    return (f"scale=out_color_matrix={sws}:out_range=tv,"
            f"setparams=colorspace={cs}:color_primaries={pri}:color_trc={trc}:range=tv")


def color_args(info: VideoInfo, bits: int) -> list[str]:
    cs, pri, trc = output_color(info, bits)
    return ["-colorspace", cs, "-color_primaries", pri, "-color_trc", trc, "-color_range", "tv"]


# HDR -> SDR BT.709 for 8-bit output (zscale/zimg; hable curve, 100 nit reference)
TONEMAP_VF = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,"
              "zscale=t=bt709:m=bt709:r=tv")


# Audio codecs MP4/MOV can hold by stream copy; anything else is re-encoded to AAC.
MP4_AUDIO_OK = {"aac", "mp3", "ac3", "eac3", "opus", "flac", "alac", "mp2"}
MP4_TEXT_SUBS = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}


def is_mp4(path: str) -> bool:
    return str(path).lower().endswith((".mp4", ".mov", ".m4v"))


def stream_args(info: VideoInfo, dst: str, input_idx: int = 1) -> list[str]:
    """Map audio, subtitles, chapters and global metadata from the source (ffmpeg input
    `input_idx`). MP4: non-MP4 audio -> AAC, text subs -> mov_text, bitmap subs dropped."""
    mp4 = is_mp4(dst)
    a: list[str] = []
    for i, s in enumerate(info.audio_streams):
        a += ["-map", f"{input_idx}:a:{i}"]
        if mp4 and s.get("codec_name") not in MP4_AUDIO_OK:
            a += [f"-c:a:{i}", "aac", f"-b:a:{i}", "320k"]
        else:
            a += [f"-c:a:{i}", "copy"]
    k = 0
    for i, s in enumerate(info.sub_streams):
        if mp4:
            if s.get("codec_name") not in MP4_TEXT_SUBS:
                continue
            a += ["-map", f"{input_idx}:s:{i}", f"-c:s:{k}", "mov_text"]
        else:
            a += ["-map", f"{input_idx}:s:{i}", f"-c:s:{k}", "copy"]
        k += 1
    if not mp4:
        a += ["-map", f"{input_idx}:t?", "-c:t", "copy"]   # MKV attachments (ASS fonts)
    a += ["-map_metadata", str(input_idx), "-map_chapters", str(input_idx)]
    return a


def partial_path(dst: str) -> Path:
    """Temp output next to dst, same extension so ffmpeg picks the same muxer."""
    d = Path(dst)
    return d.with_name(d.stem + ".partial" + d.suffix)


def target_size(src_w: int, src_h: int, tw: int = 3840, th: int = 2160) -> tuple[int, int]:
    """Fit inside (tw, th), keep aspect, even dimensions."""
    s = min(tw / src_w, th / src_h)
    w, h = round(src_w * s), round(src_h * s)
    return max(2, w - w % 2), max(2, h - h % 2)


class Enhancer:
    """Runs an SR network (any integer scale) on whole frames with all per-frame work on the
    device: uint8/uint16 upload, BGR->RGB, normalize, tiled inference (channels_last, FP16 on
    CUDA when the model supports it), resize to the target, back to BGR. Replaces RealESRGANer,
    whose numpy/float32 round trips cost ~4x throughput and which swallowed CUDA OOM in tiles.
    `size_req` (spandrel SizeRequirements) pads each model call to the sizes the arch needs."""

    def __init__(self, net, device, half: bool, tile: int, tile_pad: int, scale: int = 4,
                 size_req=None):
        import torch
        self.device, self.half = device, half
        self.scale, self.size_req = scale, size_req
        self.dtype = torch.float16 if half else torch.float32
        self.tile_size, self.tile_pad = tile, tile_pad
        self.model = net.eval().to(device=device, dtype=self.dtype,
                                    memory_format=torch.channels_last)
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        self._ref_in = self._ref_out = None   # last enhanced input (device uint8) and its output
        self.last_skipped = False

    def _call(self, x):
        """One model call, padded to the arch's size requirements and cropped back."""
        import torch.nn.functional as F
        req = self.size_req
        if req is None:
            return self.model(x)
        h, w = x.shape[2], x.shape[3]
        pw, ph = req.get_padding(w, h)
        if not (pw or ph):
            return self.model(x)
        mode = "reflect" if pw < w and ph < h else "replicate"
        y = self.model(F.pad(x, (0, pw, 0, ph), mode=mode))
        return y[:, :, :h * self.scale, :w * self.scale]

    def _forward(self, x):
        """x: (1,3,H,W) normalized; returns (1,3,sH,sW). Tiles with `tile_pad` context."""
        import torch
        t, pad, s = self.tile_size, self.tile_pad, self.scale
        _, c, h, w = x.shape
        if not t or (t >= h and t >= w):
            return self._call(x)
        out = x.new_empty((1, c, h * s, w * s))
        for y0 in range(0, h, t):
            for x0 in range(0, w, t):
                y1, x1 = min(y0 + t, h), min(x0 + t, w)
                py0, px0 = max(y0 - pad, 0), max(x0 - pad, 0)
                py1, px1 = min(y1 + pad, h), min(x1 + pad, w)
                tile = self._call(x[:, :, py0:py1, px0:px1].contiguous(
                    memory_format=torch.channels_last))
                oy, ox = (y0 - py0) * s, (x0 - px0) * s
                out[:, :, y0 * s:y1 * s, x0 * s:x1 * s] = (
                    tile[:, :, oy:oy + (y1 - y0) * s, ox:ox + (x1 - x0) * s])
        return out

    def enhance(self, frame: np.ndarray, size: Optional[tuple[int, int]] = None,
                pre: Optional[tuple[int, int]] = None, dedup: bool = False) -> np.ndarray:
        """frame: HxWx3 uint8 or uint16 BGR (result has the same dtype). size: (w, h) of the result, default model scale. pre: (w, h) to shrink
        the input to before the model (fast mode). dedup: if the frame is within DEDUP_MAX_DIFF/DEDUP_MEAN_DIFF
        of the last frame actually enhanced, return that frame's output (sets `last_skipped`).
        Returns uint8 BGR."""
        import torch
        import torch.nn.functional as F
        with torch.inference_mode():
            wide = frame.dtype == np.uint16
            peak = 65535.0 if wide else 255.0
            u8 = torch.from_numpy(frame).to(self.device, non_blocking=True)   # uint8 or uint16
            self.last_skipped = False
            if (dedup and self._ref_in is not None and self._ref_in.shape == u8.shape
                    and self._ref_in.dtype == u8.dtype):
                d = (u8.to(torch.int32) - self._ref_in.to(torch.int32)).abs_()
                k = 255.0 / peak   # thresholds are in 8-bit units
                mx, mean = d.max().item() * k, d.float().mean().item() * k
                if mx <= DEDUP_MAX_DIFF and mean <= DEDUP_MEAN_DIFF:
                    self.last_skipped = True
                    return self._ref_out
            # normalize in fp32: uint16 values above 65504 overflow fp16 to inf
            x = u8.permute(2, 0, 1).float().div_(peak).flip(0).unsqueeze(0).to(self.dtype)
            if pre is not None and (pre[0], pre[1]) != (x.shape[3], x.shape[2]):
                x = F.interpolate(x, size=(pre[1], pre[0]), mode="bilinear",
                                  antialias=True, align_corners=False)
            x = x.contiguous(memory_format=torch.channels_last)
            y = self._forward(x)
            if size is not None and (y.shape[3], y.shape[2]) != tuple(size):
                down = size[0] < y.shape[3]
                y = F.interpolate(y, size=(size[1], size[0]),
                                  mode="bilinear" if down else "bicubic", antialias=down,
                                  align_corners=False)
            y = y[0].flip(0)   # RGB -> BGR while still float (torch has no uint16 flip)
            if wide:   # fp16 tops out at 65504, so scale to 16 bits in fp32
                y = y.float().clamp_(0, 1).mul_(peak).round_().to(torch.uint16)
            else:
                y = y.clamp_(0, 1).mul_(peak).round_().to(torch.uint8)
            y = y.permute(1, 2, 0).contiguous()
            out = y.cpu().numpy()
            if dedup:
                self._ref_in, self._ref_out = u8, out
            return out


def prescale_size(src_w: int, src_h: int, tw: int, th: int, scale: int = 4) -> Optional[tuple[int, int]]:
    """Fast mode: model input size whose x`scale` output just covers (tw, th), or None when the
    source is already that small (no shrink)."""
    pw, ph = -(-tw // scale), -(-th // scale)   # ceil
    return (pw, ph) if pw < src_w and ph < src_h else None


_WDN_PAIR: dict = {}   # cached canonical state dicts of general-x4v3 and its wdn twin


def _state_dict(path: Path) -> dict:
    from spandrel import ModelLoader
    try:
        return ModelLoader().load_state_dict_from_file(path)
    except Exception as e:  # noqa: BLE001  bad pickle, truncated file, unsupported extension
        raise EngineError(f"cannot read model {path.name}: {e}", "err.model_invalid",
                          name=path.name, reason=str(e)) from e


def _denoise_state_dict(strength: float) -> dict:
    """general-x4v3 weights mixed with the wdn twin: strength * x4v3 + (1 - strength) * wdn."""
    if not denoise_available():
        raise EngineError(f"denoise weights missing: {WEIGHTS_DIR / WDN_FILE}", "err.weights_missing",
                          name=DENOISE_MODEL, path=str(WEIGHTS_DIR / WDN_FILE))
    if not _WDN_PAIR:
        _WDN_PAIR["a"] = _state_dict(WEIGHTS_DIR / MODELS[DENOISE_MODEL])
        _WDN_PAIR["b"] = _state_dict(WEIGHTS_DIR / WDN_FILE)
    a, b = _WDN_PAIR["a"], _WDN_PAIR["b"]
    return {k: a[k] * strength + b[k] * (1 - strength) for k in a}


def load_descriptor(name: str, denoise: Optional[float] = None):
    """spandrel ImageModelDescriptor for a model key / file. Raises EngineError for missing
    weights, unreadable or unsupported files, non-image or non-RGB models.
    denoise (general-x4v3 only): 0..1 strength; None or 1.0 = the plain weights."""
    from spandrel import ImageModelDescriptor, ModelLoader
    path = model_path(name)
    if not path.exists():
        raise EngineError(f"weights missing for {name!r}: {path}", "err.weights_missing",
                          name=name, path=str(path))
    if name == DENOISE_MODEL and denoise is not None and denoise < 1.0:
        sd = _denoise_state_dict(min(max(float(denoise), 0.0), 1.0))
    else:
        sd = _state_dict(path)
    try:
        desc = ModelLoader().load_from_state_dict(sd)
    except Exception as e:  # noqa: BLE001  spandrel UnsupportedModelError and arch load errors
        raise EngineError(f"unsupported model {path.name}: {e}", "err.model_unsupported",
                          name=path.name, reason=str(e)) from e
    if not isinstance(desc, ImageModelDescriptor) or desc.purpose not in ("SR", "Restoration"):
        raise EngineError(f"{path.name} is not an image upscaling model", "err.model_unsupported",
                          name=path.name, reason=f"purpose {getattr(desc, 'purpose', '?')}")
    if desc.input_channels != 3 or desc.output_channels != 3:
        raise EngineError(f"{path.name} is not an RGB model ({desc.input_channels} -> "
                          f"{desc.output_channels} channels)", "err.model_channels", name=path.name,
                          cin=desc.input_channels, cout=desc.output_channels)
    return desc


@dataclass
class ModelInfo:
    name: str
    arch: str
    scale: int
    size_bytes: int
    builtin: bool


def inspect_model(name: str) -> ModelInfo:
    """Architecture/scale/size for the model browser (loads the model on the CPU)."""
    preload()
    desc = load_descriptor(name)
    return ModelInfo(name, desc.architecture.name, int(desc.scale), model_path(name).stat().st_size,
                     name in MODELS)


def _load_net(name: str, denoise: Optional[float] = None):
    """The model's torch module (tests/tools; the engine uses _build_model)."""
    return load_descriptor(name, denoise).model


def _build_model(name: str, half: bool, tile: int, tile_pad: int, device=None,
                 denoise: Optional[float] = None) -> Enhancer:
    import torch
    from spandrel import ModelTiling
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    desc = load_descriptor(name, denoise)
    if desc.tiling == ModelTiling.INTERNAL:   # the arch tiles itself; outer tiles would seam
        tile = 0
    half = half and device.type == "cuda" and desc.supports_half
    return Enhancer(desc.model, device, half, tile, tile_pad, int(desc.scale), desc.size_requirements)


_IMPORT_LOCK = threading.Lock()


def preload() -> bool:
    """Import torch and the model code ahead of the first job (a UI calls this on a background
    thread so its window can show first). Returns torch.cuda.is_available().

    Serialized by a lock: a job may start while the UI's background preload is still importing,
    and importing torch/spandrel from two threads at once can abort the process."""
    with _IMPORT_LOCK:
        import torch
        import spandrel   # noqa: F401
        return torch.cuda.is_available()


NVENC_CODECS = ("hevc_nvenc", "h264_nvenc", "av1_nvenc")
SOFT_CODECS = ("libx265", "libx264")
CODECS = NVENC_CODECS + SOFT_CODECS


def default_codec(hw) -> str:
    return "hevc_nvenc" if hw.has_cuda and hw.has_nvenc else "libx265"


# AV1 NVENC cq that matches HEVC NVENC cq in VMAF: +5 (O4: real 4K clip, HEVC cq21 10-bit
# 95.77 VMAF @ 14965 kbps vs AV1 cq26 95.67 @ 11298 kbps, ~25% smaller).
AV1_CQ_OFFSET = 5
EIGHT_BIT_ONLY = ("h264_nvenc", "libx264")   # 10-bit H.264 is poorly supported by NVENC/players


def check_codec(codec: str, hw) -> None:
    if codec not in CODECS:
        raise EngineError("codec must be hevc_nvenc, h264_nvenc, av1_nvenc, libx265 or libx264",
                          "err.codec")
    if codec in NVENC_CODECS and not hw.has_cuda:
        raise EngineError(f"codec {codec} needs an NVIDIA GPU; use libx265 or libx264 in CPU mode",
                          "err.codec_cpu", codec=codec)
    if codec == "av1_nvenc" and not getattr(hw, "has_av1_nvenc", False):
        raise EngineError("AV1 NVENC needs an NVIDIA RTX 40-series or newer GPU", "err.codec_av1")


def out_bits(codec: str, ten_bit: bool = True) -> int:
    return 10 if ten_bit and codec not in EIGHT_BIT_ONLY else 8


def encoder_args(codec: str, cq: int, bits: int = 8) -> list[str]:
    """ffmpeg video-encoder args for `codec` (pix_fmt and hvc1 tag included). `cq` is on the HEVC
    scale; AV1 adds AV1_CQ_OFFSET. NVENC tuning (AQ, lookahead, multipass) measured in O4: +2-43%
    bitrate for <= +0.03 VMAF, so not used."""
    if codec in NVENC_CODECS:
        q = cq + AV1_CQ_OFFSET if codec == "av1_nvenc" else cq
        a = ["-c:v", codec, "-preset", "p5", "-rc", "vbr", "-cq", str(q), "-b:v", "0"]
    else:
        a = ["-c:v", codec, "-preset", "medium", "-crf", str(cq)]
    if bits == 10:
        a += ["-pix_fmt", "p010le" if codec in NVENC_CODECS else "yuv420p10le"]
    else:
        a += ["-pix_fmt", "yuv420p"]
    if codec in ("hevc_nvenc", "libx265"):
        a += ["-tag:v", "hvc1"]
    return a


ProgressCB = Callable[[int, int, float, float], None]   # current, total, fps, eta_seconds
PreviewCB = Callable[[np.ndarray], None]                # BGR uint8 frame (output size)


class Upscaler:
    def __init__(self, model: str = "general-x4v3", tile: Optional[int] = None, tile_pad: int = DEFAULT_TILE_PAD,
                 codec: Optional[str] = None, cq: int = 21, target: tuple[int, int] = (3840, 2160),
                 on_progress: Optional[ProgressCB] = None,
                 on_preview: Optional[PreviewCB] = None, preview_every: int = 10,
                 on_status: Optional[Callable[[str], None]] = None,
                 on_event: Optional[Callable[[str, dict], None]] = None, hw=None,
                 fast: bool = False, dedup: bool = True, ten_bit: bool = True,
                 denoise: Optional[float] = None, backend: str = "torch", adapter: int = 0,
                 dml_fp16: bool = True):
        if backend not in ("torch", "dml"):
            raise EngineError("backend must be torch or dml", "err.backend")
        from .hardware import default_tile, detect
        if hw is None:
            hw = detect()
        self.hw = hw
        if codec is None:
            codec = default_codec(hw)
        check_codec(codec, hw)
        if tile is None:
            tile = default_tile(hw, DEFAULT_TILE.get(model, 300))
        self.model, self.tile, self.tile_pad = model, tile, tile_pad
        self.codec, self.cq, self.target = codec, cq, target
        self.on_progress, self.on_preview, self.preview_every = on_progress, on_preview, preview_every
        self.on_status = on_status
        self.on_event = on_event   # (i18n key, params) twin of on_status, for translating UIs
        self.final_tile = tile
        self.fast, self.dedup = fast, dedup   # fast: shrink input so the model output lands on the target
        self.denoise = denoise if model == DENOISE_MODEL else None
        self.backend, self.adapter, self.dml_fp16 = backend, adapter, dml_fp16   # dml: ONNX Runtime + DirectML (O7, opt-in)
        # 10-bit output (HEVC/AV1): frames travel as 16-bit bgr48 so the model output is not
        # rounded to 8 bits first, and HDR sources keep PQ/HLG instead of being tone-mapped.
        self.bits = out_bits(codec, ten_bit)
        self.skipped = 0
        self._run = threading.Event()
        self._run.set()
        self._cancel = threading.Event()
        self.peak_vram_mb = 0.0
        self.avg_fps = 0.0

    # --- controls ---
    def pause(self): self._run.clear()
    def resume(self): self._run.set()

    def cancel(self):
        self._cancel.set()
        self._run.set()  # release a paused loop

    @property
    def paused(self) -> bool:
        return not self._run.is_set()

    # --- main ---
    # --- ffmpeg commands ---
    @property
    def pix(self) -> str:
        """Raw pipe pixel format: bgr48le for 10-bit output, else bgr24."""
        return "bgr48le" if self.bits == 10 else "bgr24"

    def _decoder_cmd(self, info: VideoInfo) -> list[str]:
        """Source -> raw frames on stdout. Autorotate stays on (frames come out as displayed);
        the YUV->RGB matrix is explicit so untagged HD is not decoded as BT.601. HDR with 8-bit
        output is tone-mapped to BT.709 SDR."""
        fps_s = f"{info.fps.numerator}/{info.fps.denominator}"
        vf = []
        if info.vfr:  # normalize to constant frame rate so audio stays in sync
            vf.append(f"fps={fps_s}")
        if info.hdr and not keeps_hdr(info, self.bits):
            vf.append(TONEMAP_VF)
        else:
            vf.append(f"scale=in_color_matrix={input_matrix(info)}")
        return [tool_path("ffmpeg"), "-v", "error", "-i", info.path, "-an", "-sn", "-dn",
                "-map", "0:v:0", "-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", self.pix, "-"]

    def _encoder_cmd(self, info: VideoInfo, tw: int, th: int, out: Path, dst: str) -> list[str]:
        """Raw frames on stdin + streams from the source -> `out` (color per output_color)."""
        fps_s = f"{info.fps.numerator}/{info.fps.denominator}"
        cmd = [tool_path("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", self.pix,
               "-s", f"{tw}x{th}", "-r", fps_s, "-i", "-", "-i", info.path, "-map", "0:v"]
        cmd += stream_args(info, dst, 1)
        cmd += (["-vf", enc_vf(info, self.bits)] + encoder_args(self.codec, self.cq, self.bits)
                + color_args(info, self.bits))
        if is_mp4(dst):
            cmd += ["-movflags", "+faststart"]
        return cmd + [str(out)]

    def _make_enhancer(self):
        """The frame enhancer for the chosen backend."""
        import torch
        if self.backend == "dml":
            from .dml_backend import DmlEnhancer
            return DmlEnhancer(self.model, self.dml_fp16, self.tile, self.tile_pad,
                               self.denoise, self.adapter)
        cpu = not self.hw.has_cuda
        return _build_model(self.model, not cpu, self.tile, self.tile_pad,
                            device=torch.device("cpu") if cpu else None, denoise=self.denoise)

    def preview_frame(self, src: str, at: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
        """(source frame, upscaled frame) for one frame at `at` seconds (default 1/3 in), decoded
        and enhanced exactly like process() would (color matrix, 16-bit pipe for 10-bit output,
        fast-mode pre-shrink, tone mapping). Both arrays share the pipe dtype (uint16 for 10-bit)."""
        preload()   # waits for a background preload still importing
        import torch
        info = probe(src)
        tw, th = target_size(info.width, info.height, *self.target)
        if at is None:
            at = info.duration / 3 if info.duration > 0 else 0.0
        dt = np.uint16 if self.bits == 10 else np.uint8
        fsize = info.width * info.height * 3 * np.dtype(dt).itemsize
        cmd = self._decoder_cmd(info)
        i = cmd.index("-i")
        cmd[i:i] = ["-ss", f"{max(at, 0.0):.3f}"]
        cmd[-1:-1] = ["-frames:v", "1"]
        r = subprocess.run(cmd, capture_output=True, creationflags=CREATE_NO_WINDOW)
        if r.returncode != 0 or len(r.stdout) < fsize:
            if at > 0:   # seek landed past the last frame (bad duration tag): use the first frame
                return self.preview_frame(src, 0.0)
            raise EngineError("decode failed", "err.decode_failed",
                              detail=r.stderr.decode(errors="replace").strip()[-800:])
        frame = np.frombuffer(r.stdout[:fsize], dt).reshape(info.height, info.width, 3).copy()
        model = self._make_enhancer()
        pre = prescale_size(info.width, info.height, tw, th, model.scale) if self.fast else None
        return frame, self._enhance_with_fallback(model, frame, info, (tw, th), pre)

    # --- main ---
    def process(self, src: str, dst: str) -> dict:
        """Upscale `src` into `dst`. Output is written to `<dst stem>.partial<ext>` and renamed
        on success, so an existing `dst` is only replaced by a complete file."""
        preload()   # waits for a background preload still importing
        import torch
        info = probe(src)
        tw, th = target_size(info.width, info.height, *self.target)
        pre = None
        # VFR is resampled to CFR at info.fps, so the output count follows duration*fps
        total = int(round(info.duration * float(info.fps))) if info.vfr and info.duration else info.frames
        tmp = Path(tempfile.mkdtemp(prefix="up4k_"))
        out = partial_path(dst)
        dec = enc = stop = None
        logs = []
        done = 0
        try:
            cpu = not self.hw.has_cuda
            upsampler = self._make_enhancer()
            if self.fast:
                pre = prescale_size(info.width, info.height, tw, th, upsampler.scale)
            cuda = not cpu and self.backend == "torch" and torch.cuda.is_available()
            if cuda:
                torch.cuda.reset_peak_memory_stats()

            declog = open(tmp / "dec.err", "wb")
            enclog = open(tmp / "enc.err", "wb")
            logs = [declog, enclog]
            dec = subprocess.Popen(self._decoder_cmd(info), stdout=subprocess.PIPE, stderr=declog,
                                   creationflags=CREATE_NO_WINDOW)
            enc = subprocess.Popen(self._encoder_cmd(info, tw, th, out, dst), stdin=subprocess.PIPE,
                                   stderr=enclog, creationflags=CREATE_NO_WINDOW)

            dt = np.uint16 if self.bits == 10 else np.uint8
            fsize = info.width * info.height * 3 * np.dtype(dt).itemsize
            q_in: queue.Queue = queue.Queue(maxsize=QUEUE_FRAMES)
            q_out: queue.Queue = queue.Queue(maxsize=QUEUE_FRAMES)
            stop = threading.Event()
            werr: list[BaseException] = []

            def reader():   # decoder stdout -> q_in; None marks end of stream
                try:
                    while not stop.is_set():
                        buf = bytearray(fsize)   # writable, so torch.from_numpy does not warn
                        view, got = memoryview(buf), 0
                        while got < fsize:
                            n = dec.stdout.readinto(view[got:])
                            if not n:
                                break
                            got += n
                        if got < fsize:
                            break
                        self._put(q_in, buf, stop)
                    self._put(q_in, None, stop)
                except (_Stop, OSError, ValueError):   # stopped, or pipe closed by _kill
                    pass

            def writer():   # q_out -> encoder stdin
                try:
                    while True:
                        item = self._get(q_out, stop)
                        if item is None:
                            return
                        enc.stdin.write(memoryview(item).cast("B"))
                except _Stop:
                    pass
                except BaseException as e:   # noqa: BLE001  (BrokenPipe when ffmpeg dies)
                    werr.append(e)
                    stop.set()

            threads = [threading.Thread(target=reader, daemon=True, name="up4k-read"),
                       threading.Thread(target=writer, daemon=True, name="up4k-write")]
            for t in threads:
                t.start()
            t0 = time.time()
            try:
                while True:
                    self._run.wait()
                    if self._cancel.is_set():
                        raise Cancelled()
                    buf = self._get(q_in, stop)
                    if buf is None:
                        break
                    frame = np.frombuffer(buf, dt).reshape(info.height, info.width, 3)
                    o = self._enhance_with_fallback(upsampler, frame, info, (tw, th), pre)
                    self.skipped += upsampler.last_skipped
                    self._put(q_out, o, stop)
                    done += 1
                    if self.on_preview and done % self.preview_every == 1:
                        self.on_preview(o if o.dtype == np.uint8 else (o >> 8).astype(np.uint8))
                    if self.on_progress:
                        el = max(time.time() - t0, 1e-6)
                        fps = done / el
                        eta = max(total - done, 0) / fps if fps else 0.0
                        self.on_progress(done, max(total, done), fps, eta)
                self._put(q_out, None, stop)
                threads[1].join()
            except _Stop:   # only the writer sets `stop` mid-run, after recording its error
                pass
            if werr:
                raise EngineError("encoder died", "err.encoder_died",
                                  detail=self._log_tail(enclog) or repr(werr[0]))
            threads[0].join(timeout=5)

            if dec.wait() != 0 or done == 0:
                raise EngineError("decode failed", "err.decode_failed",
                                  detail=self._log_tail(declog) or f"{done} frames decoded")
            enc.stdin.close()
            if enc.wait() != 0:
                raise EngineError("encode failed", "err.encode_failed",
                                  detail=self._log_tail(enclog))
            for f in logs:
                f.close()
            os.replace(out, dst)
            self.avg_fps = done / max(time.time() - t0, 1e-6)
            if cuda:
                self.peak_vram_mb = torch.cuda.max_memory_allocated() / 2**20
            return {"frames": done, "fps": self.avg_fps, "peak_vram_mb": self.peak_vram_mb,
                    "final_tile": self.final_tile, "skipped": self.skipped,
                    "prescale": pre, "bits": self.bits,
                    "hdr": info.hdr if keeps_hdr(info, self.bits) else "",
                    "output": str(dst), "size": (tw, th)}
        except BaseException:
            if stop is not None:
                stop.set()
            self._kill(dec, enc)
            out.unlink(missing_ok=True)
            raise
        finally:
            self._kill(dec, enc)
            for f in logs:
                f.close()
            shutil.rmtree(tmp, ignore_errors=True)

    @staticmethod
    def _kill(*procs):
        for p in procs:
            if p and p.poll() is None:
                p.kill()
        for p in procs:
            if p is None:
                continue
            for pipe in (p.stdin, p.stdout):
                if pipe:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            p.wait()

    @staticmethod
    def _put(q: queue.Queue, item, stop: threading.Event):
        while True:
            try:
                q.put(item, timeout=0.1)
                return
            except queue.Full:
                if stop.is_set():
                    raise _Stop()

    @staticmethod
    def _get(q: queue.Queue, stop: threading.Event):
        while True:
            try:
                return q.get(timeout=0.1)
            except queue.Empty:
                if stop.is_set():
                    raise _Stop()

    def _enhance_with_fallback(self, upsampler, frame, info, size=None, pre=None):
        """Enhance one frame; on CUDA OOM halve the tile (min 64) and retry the same frame."""
        import torch
        # cpu mode: never touch torch.cuda; an empty exception tuple catches nothing
        oom = (torch.cuda.OutOfMemoryError,) if self.hw.has_cuda else ()
        if self.backend == "dml":
            from .dml_backend import DmlOOM
            oom = (DmlOOM,)
        while True:
            try:
                return upsampler.enhance(frame, size, pre, self.dedup)
            except oom:
                if self.backend == "torch":
                    torch.cuda.empty_cache()
                cur = upsampler.tile_size or max(pre or (info.width, info.height))
                if cur <= MIN_TILE:
                    raise EngineError(f"out of GPU memory even at tile {cur}", "err.oom", tile=cur)
                new = max(MIN_TILE, cur // 2)
                upsampler.tile_size = new
                self.tile = self.final_tile = new
                if self.on_status:
                    self.on_status(f"Out of GPU memory: tile {cur} -> {new}, retrying frame")
                if self.on_event:
                    self.on_event("err.oom_retry", {"old": cur, "new": new})

    @staticmethod
    def _log_tail(f) -> str:
        """Last 800 chars of an ffmpeg stderr log file opened for writing."""
        try:
            f.flush()
            return Path(f.name).read_text(errors="replace").strip()[-800:]
        except (OSError, ValueError):
            return ""


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.upscaler_engine")
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--model", default="general-x4v3",
                    help=f"built-in ({', '.join(MODELS)}), a file in the user models folder, "
                         "or a path to a .pth/.safetensors model")
    ap.add_argument("--denoise", type=float, default=None,
                    help="general-x4v3 denoise strength 0..1 (default 1 = full)")
    ap.add_argument("--backend", choices=("torch", "dml"), default="torch",
                    help="torch (default, CUDA/CPU) or dml (ONNX Runtime + DirectML: any DX12 GPU)")
    ap.add_argument("--adapter", type=int, default=0, help="dml: GPU adapter index (default 0)")
    ap.add_argument("--dml-fp32", action="store_true", help="dml: run the model in fp32 (default fp16)")
    ap.add_argument("--tile", type=int, default=None, help="default: per-model")
    ap.add_argument("--tile-pad", type=int, default=DEFAULT_TILE_PAD)
    ap.add_argument("--codec", default=None, choices=list(CODECS), help="default: from hardware")
    ap.add_argument("--cpu", action="store_true", help="force CPU mode (same as UP4K_FORCE_MODE=cpu)")
    ap.add_argument("--cq", type=int, default=21)
    ap.add_argument("--fast", action="store_true",
                    help="shrink input so the 4x model output lands on the target (faster, less detail)")
    ap.add_argument("--no-dedup", action="store_true", help="enhance every frame, even repeats")
    ap.add_argument("--8bit", dest="eight_bit", action="store_true",
                    help="8-bit output (default 10-bit for HEVC/AV1; HDR is tone-mapped to SDR)")
    a = ap.parse_args(argv)

    def prog(cur, tot, fps, eta):
        print(f"\r{cur}/{tot}  {fps:.2f} fps  eta {eta:.0f}s", end="", flush=True)

    hw = None
    if a.cpu:
        from .hardware import detect
        hw = detect("cpu")
    up = Upscaler(model=a.model, tile=a.tile, tile_pad=a.tile_pad, codec=a.codec, cq=a.cq,
                  on_progress=prog, hw=hw, fast=a.fast, dedup=not a.no_dedup,
                  ten_bit=not a.eight_bit, denoise=a.denoise,
                  backend=a.backend, adapter=a.adapter, dml_fp16=not a.dml_fp32)
    res = up.process(a.input, a.output)
    print(f"\ndone: {res}")


if __name__ == "__main__":
    main()
