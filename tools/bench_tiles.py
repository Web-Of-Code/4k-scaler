r"""Tile-size benchmark: fps and peak VRAM per (model, tile) on a short 720p clip.

Usage: venv\Scripts\python -m tools.bench_tiles [--frames 12] [--models general-x4v3 x4plus]
       [--tiles 200 300 400 512 0]
Runs the upscale step only (no encode) so numbers isolate the model.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from src.upscaler_engine import DEFAULT_TILE_PAD, MODELS, _build_model


def make_frames(n: int, w: int = 1280, h: int = 720):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                        f"testsrc2=size={w}x{h}:rate=24", "-frames:v", str(n),
                        "-pix_fmt", "yuv420p", str(p)], check=True)
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "rawvideo",
                            "-pix_fmt", "bgr24", "-"], capture_output=True, check=True)
    buf = np.frombuffer(r.stdout, np.uint8)
    return list(buf.reshape(-1, h, w, 3))


def bench(model: str, tile: int, frames) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    up = _build_model(model, True, tile, DEFAULT_TILE_PAD)
    up.enhance(frames[0])  # warmup
    torch.cuda.synchronize()
    t0 = time.time()
    try:
        for f in frames:
            up.enhance(f)
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        del up
        torch.cuda.empty_cache()
        return {"fps": None, "alloc": None, "reserved": None, "oom": True}
    fps = len(frames) / (time.time() - t0)
    r = {"fps": fps, "alloc": torch.cuda.max_memory_allocated() / 2**20,
         "reserved": torch.cuda.max_memory_reserved() / 2**20, "oom": False}
    del up
    torch.cuda.empty_cache()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--models", nargs="+", default=["general-x4v3", "x4plus"], choices=list(MODELS))
    ap.add_argument("--tiles", nargs="+", type=int, default=[200, 300, 400, 512, 0])
    a = ap.parse_args()
    frames = make_frames(a.frames)
    print(f"{len(frames)} frames 720p, GPU {torch.cuda.get_device_name(0)}")
    print("model          tile   fps    alloc_MB  reserved_MB")
    for m in a.models:
        for t in a.tiles:
            r = bench(m, t, frames)
            if r["oom"]:
                print(f"{m:14s} {t:5d}  OOM")
            else:
                print(f"{m:14s} {t:5d} {r['fps']:6.2f} {r['alloc']:9.0f} {r['reserved']:11.0f}", flush=True)


if __name__ == "__main__":
    main()
