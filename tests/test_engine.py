import subprocess
import threading
from pathlib import Path

import pytest

from src.upscaler_engine import Upscaler, probe, target_size


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    p = tmp_path_factory.mktemp("clip") / "test720.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
         "testsrc2=size=1280x720:rate=24:duration=2", "-f", "lavfi", "-i",
         "sine=frequency=440:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(p)], check=True)
    return p


def test_target_size():
    assert target_size(1280, 720) == (3840, 2160)
    assert target_size(1000, 1000) == (2160, 2160)
    w, h = target_size(853, 480)
    assert w % 2 == 0 and h % 2 == 0


def test_end_to_end(clip, tmp_path):
    out = tmp_path / "out.mp4"
    seen = []
    up = Upscaler(on_progress=lambda c, t, f, e: seen.append(c))
    res = up.process(str(clip), str(out))
    assert res["frames"] == 48 and seen[-1] == 48
    src, dst = probe(str(clip)), probe(str(out))
    assert (dst.width, dst.height) == (3840, 2160)
    assert dst.fps == src.fps
    assert len(dst.audio_streams) == 1
    assert abs(float(dst.audio_streams[0]["duration"]) - float(src.audio_streams[0]["duration"])) < 0.1
    assert not list(Path(__import__("tempfile").gettempdir()).glob("up4k_*"))


def test_cancel_cleans_up(clip, tmp_path):
    out = tmp_path / "c.mp4"
    up = Upscaler(on_progress=lambda c, t, f, e: up.cancel() if c >= 2 else None)
    with pytest.raises(Exception):
        up.process(str(clip), str(out))
    assert not out.exists()
