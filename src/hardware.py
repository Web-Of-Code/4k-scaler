"""Hardware detection: picks an engine mode from CUDA / VRAM / NVENC availability.

Modes:
  cuda      NVIDIA GPU with enough VRAM for the default tile sizes
  low-vram  NVIDIA GPU with < LOW_VRAM_MB; GPU path, smaller default tile
  cpu       no usable CUDA device; CPU inference and a software encoder
Env UP4K_FORCE_MODE=cuda|low-vram|cpu overrides detection (tests, user workaround).

`detect()` asks torch (slow import, ~5-10 s). `detect_fast()` asks `nvidia-smi` instead so the GUI
can show its window first; `refine_with_torch()` later drops to cpu mode when torch has no CUDA
(for example the CPU-only build on a machine with an NVIDIA GPU).
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass

from .upscaler_engine import CREATE_NO_WINDOW, tool_path

MODES = ("cuda", "low-vram", "cpu")
LOW_VRAM_MB = 6144
LOW_VRAM_TILE = 128
CPU_TILE = 300   # whole-frame fp32 on CPU needs GBs of RAM at 1080p


@dataclass(frozen=True)
class HwInfo:
    mode: str
    gpu_name: str = ""
    vram_mb: int = 0
    has_nvenc: bool = False
    forced: bool = False
    has_av1_nvenc: bool = False   # RTX 40-series+; checked with a 1-frame test encode

    @property
    def has_cuda(self) -> bool:
        return self.mode != "cpu"


def ffmpeg_has_encoder(name: str) -> bool:
    try:
        r = subprocess.run([tool_path("ffmpeg"), "-hide_banner", "-encoders"],
                           capture_output=True, text=True, creationflags=CREATE_NO_WINDOW)
    except OSError:
        return False
    return r.returncode == 0 and any(
        line.split()[1:2] == [name] for line in r.stdout.splitlines())


def nvenc_can_encode(codec: str) -> bool:
    """True when `codec` can encode one tiny frame on this GPU (the encoder list only says
    ffmpeg was built with it, not that the GPU supports it)."""
    try:
        r = subprocess.run([tool_path("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
                            "color=s=256x256:d=0.04", "-frames:v", "1", "-c:v", codec, "-f", "null", "-"],
                           capture_output=True, creationflags=CREATE_NO_WINDOW, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0


def _probe_cuda() -> tuple[str, int]:
    """(gpu name, VRAM MB); ("", 0) when torch is missing or has no CUDA device."""
    try:
        import torch
        if not torch.cuda.is_available():
            return "", 0
        p = torch.cuda.get_device_properties(0)
        return p.name, int(p.total_memory // 2**20)
    except Exception:
        return "", 0


def _probe_nvsmi() -> tuple[str, int]:
    """(gpu name, VRAM MB) from nvidia-smi, no torch; ("", 0) when there is no NVIDIA driver."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           creationflags=CREATE_NO_WINDOW, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return "", 0
    if r.returncode != 0:
        return "", 0
    return parse_nvsmi(r.stdout)


def parse_nvsmi(out: str) -> tuple[str, int]:
    """First GPU of `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits`."""
    for line in out.splitlines():
        name, _, mem = line.rpartition(",")
        try:
            return name.strip(), int(float(mem.strip().split()[0]))
        except (ValueError, IndexError):
            continue
    return "", 0


def forced_mode() -> str | None:
    force = os.environ.get("UP4K_FORCE_MODE") or None
    if force is not None and force not in MODES:
        raise ValueError(f"UP4K_FORCE_MODE must be one of {MODES}, got {force!r}")
    return force


def detect(force: str | None = None) -> HwInfo:
    return _detect(force, _probe_cuda)


def detect_fast(force: str | None = None) -> HwInfo:
    """Like detect() but without importing torch (GPU name/VRAM from nvidia-smi)."""
    return _detect(force, _probe_nvsmi)


def refine_with_torch(hw: HwInfo) -> HwInfo:
    """After torch is imported: an unforced GPU mode whose torch build has no CUDA becomes cpu."""
    if hw.forced or not hw.has_cuda:
        return hw
    name, _ = _probe_cuda()
    return hw if name else HwInfo("cpu")


def _detect(force: str | None, probe) -> HwInfo:
    force = force or forced_mode()
    if force is not None and force not in MODES:
        raise ValueError(f"UP4K_FORCE_MODE must be one of {MODES}, got {force!r}")
    if force == "cpu":
        return HwInfo("cpu", forced=True)
    name, vram = probe()
    if force is None and not name:
        return HwInfo("cpu")
    if force:
        mode = force
        name = name or "forced"
    else:
        mode = "low-vram" if vram < LOW_VRAM_MB else "cuda"
    nvenc = ffmpeg_has_encoder("hevc_nvenc")
    av1 = nvenc and ffmpeg_has_encoder("av1_nvenc") and nvenc_can_encode("av1_nvenc")
    return HwInfo(mode, name, vram, nvenc, forced=force is not None, has_av1_nvenc=av1)


def default_tile(hw: HwInfo, model_default: int) -> int:
    """Tile to start with (0 = whole frame): model default on cuda; capped at LOW_VRAM_TILE on
    low-vram and CPU_TILE on cpu, where 0 counts as unlimited."""
    cap = {"low-vram": LOW_VRAM_TILE, "cpu": CPU_TILE}.get(hw.mode)
    if cap is None:
        return model_default
    return cap if model_default == 0 else min(model_default, cap)
