import subprocess
import tempfile
from pathlib import Path

import pytest

from src.hardware import HwInfo
from src.upscaler_engine import (EngineError, Upscaler, check_codec, default_codec,
                                 encoder_args, probe)

CPU = HwInfo("cpu", forced=True)
GPU = HwInfo("cuda", "x", 8000, True)


def test_default_codec():
    assert default_codec(CPU) == "libx265"
    assert default_codec(GPU) == "hevc_nvenc"
    assert default_codec(HwInfo("cuda", "x", 8000, False)) == "libx265"


def test_nvenc_rejected_in_cpu():
    with pytest.raises(EngineError) as e:
        Upscaler(codec="hevc_nvenc", hw=CPU)
    assert e.value.key == "err.codec_cpu" and e.value.params == {"codec": "hevc_nvenc"}
    assert "needs an NVIDIA GPU" in str(e.value)
    with pytest.raises(EngineError) as e:
        check_codec("vp9", GPU)
    assert e.value.key == "err.codec"
    check_codec("libx264", CPU)
    check_codec("h264_nvenc", GPU)


def test_encoder_args():
    nv = encoder_args("hevc_nvenc", 21)
    assert nv[:8] == ["-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "21"]
    assert nv[-2:] == ["-tag:v", "hvc1"]
    x5 = encoder_args("libx265", 23)
    assert x5 == ["-c:v", "libx265", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p",
                  "-tag:v", "hvc1"]
    x4 = encoder_args("libx264", 20)
    assert "-tag:v" not in x4 and "-crf" in x4 and "-cq" not in x4


def test_tile_defaults():
    assert Upscaler(hw=CPU).tile == 300
    assert Upscaler(hw=HwInfo("low-vram", "x", 4000, True)).tile == 128
    assert Upscaler(hw=CPU, tile=100).tile == 100


@pytest.mark.parametrize("codec", [None, "libx264"])
def test_cpu_end_to_end(tmp_path, codec):
    clip = tmp_path / "tiny.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=3:duration=1",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(clip)], check=True)
    out = tmp_path / "out.mp4"
    up = Upscaler(hw=CPU, codec=codec, target=(256, 256), tile=64)
    res = up.process(str(clip), str(out))
    src, dst = probe(str(clip)), probe(str(out))
    assert res["frames"] == src.frames == 3
    assert res["peak_vram_mb"] == 0.0
    assert (dst.width, dst.height) == (256, 256)
    assert dst.video_codec == ("hevc" if codec is None else "h264")
    assert len(dst.audio_streams) == 1
    assert not list(Path(tempfile.gettempdir()).glob("up4k_*"))
