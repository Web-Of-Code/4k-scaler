"""O3: fast pre-shrink mode and duplicate-frame skip."""
import subprocess

import numpy as np
import pytest

from src.upscaler_engine import DEDUP_MAX_DIFF, Upscaler, _build_model, prescale_size, probe


def ff(*args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True)


def test_prescale_size():
    assert prescale_size(1920, 1080, 3840, 2160) == (960, 540)
    assert prescale_size(1280, 720, 3840, 2160) == (960, 540)
    assert prescale_size(1080, 1920, 1214, 2160) == (304, 540)   # portrait, ceil
    assert prescale_size(640, 480, 2880, 2160) is None           # 4x does not exceed target
    assert prescale_size(960, 540, 3840, 2160) is None           # already exact


def test_fast_mode_end_to_end(tmp_path):
    src = tmp_path / "c.mp4"
    ff("-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=12:duration=0.5", "-c:v", "libx264",
       "-pix_fmt", "yuv420p", str(src))
    out = tmp_path / "o.mp4"
    res = Upscaler(fast=True).process(str(src), str(out))
    assert res["prescale"] == (960, 540) and res["frames"] == 6
    oi = probe(str(out))
    assert (oi.width, oi.height) == (3840, 2160)
    assert Upscaler().process(str(src), str(tmp_path / "q.mp4"))["prescale"] is None


@pytest.fixture(scope="module")
def repeated(tmp_path_factory):
    """24 fps clip where each picture repeats 6 times (4 fps content), plus a full-motion clip."""
    d = tmp_path_factory.mktemp("dup")
    rep, mot = d / "rep.mp4", d / "mot.mp4"
    ff("-f", "lavfi", "-i", "testsrc2=size=160x90:rate=4:duration=2", "-vf", "fps=24",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", str(rep))
    ff("-f", "lavfi", "-i", "testsrc2=size=160x90:rate=24:duration=1", "-c:v", "libx264",
       "-pix_fmt", "yuv420p", str(mot))
    return rep, mot


def test_dedup_skips_repeats(repeated, tmp_path):
    rep, mot = repeated
    r = Upscaler(target=(640, 360)).process(str(rep), str(tmp_path / "r.mp4"))
    assert r["frames"] == 48 and r["skipped"] >= 36          # 8 unique pictures x 6
    r2 = Upscaler(target=(640, 360), dedup=False).process(str(rep), str(tmp_path / "r2.mp4"))
    assert r2["skipped"] == 0 and r2["frames"] == 48
    m = Upscaler(target=(640, 360)).process(str(mot), str(tmp_path / "m.mp4"))
    assert m["skipped"] == 0                                 # real motion is never skipped


def test_dedup_compares_to_last_enhanced_frame():
    """A small patch brightening +4 per frame must not drift: frames are compared to the last
    *enhanced* frame, so once the patch is DEDUP_MAX_DIFF+ brighter a fresh frame is enhanced.
    A whole-frame +1 fade (mean 1 > DEDUP_MEAN_DIFF) is never skipped."""
    up = _build_model("general-x4v3", True, 0, 32)
    base = np.full((32, 32, 3), 100, np.uint8)
    pattern = []
    for k in range(6):
        f = base.copy()
        f[10:12, 10:12] += 4 * k
        up.enhance(f, dedup=True)
        pattern.append(up.last_skipped)
    step = DEDUP_MAX_DIFF // 4 + 1
    assert pattern == [k % step != 0 for k in range(6)]
    fade = []
    for k in range(4):
        up.enhance(base + k, dedup=True)
        fade.append(up.last_skipped)
    assert fade == [False] * 4
