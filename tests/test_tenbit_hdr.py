"""O4: 10-bit pipe, HDR keep / tone-map, AV1 NVENC, encoder args."""
import json
import subprocess

import numpy as np
import pytest

from src.hardware import HwInfo, detect
from src.upscaler_engine import (AV1_CQ_OFFSET, EngineError, Upscaler, _build_model, check_codec,
                                 encoder_args, out_bits, probe)

GPU = HwInfo("cuda", "x", 8000, True)
GPU_AV1 = HwInfo("cuda", "x", 8000, True, has_av1_nvenc=True)


def ff(*args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True)


def vstream(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-print_format", "json",
                        "-show_streams", str(path)], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)["streams"][0]


def tags(v):
    return v.get("color_space"), v.get("color_primaries"), v.get("color_transfer")


def rgb_frame(path, n=0):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", rf"select=eq(n\,{n})",
                        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                       capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.uint8).astype(np.float32)


def test_encoder_args_bits_and_av1():
    assert encoder_args("hevc_nvenc", 21, 10)[-4:] == ["-pix_fmt", "p010le", "-tag:v", "hvc1"]
    assert "yuv420p10le" in encoder_args("libx265", 21, 10)
    av1 = encoder_args("av1_nvenc", 21, 10)
    assert av1[av1.index("-cq") + 1] == str(21 + AV1_CQ_OFFSET) and "-tag:v" not in av1
    assert out_bits("hevc_nvenc") == 10 and out_bits("av1_nvenc") == 10
    assert out_bits("h264_nvenc") == 8 and out_bits("libx264") == 8
    assert out_bits("hevc_nvenc", ten_bit=False) == 8


def test_av1_needs_support():
    with pytest.raises(EngineError) as e:
        check_codec("av1_nvenc", GPU)
    assert e.value.key == "err.codec_av1"
    check_codec("av1_nvenc", GPU_AV1)


def test_enhancer_16bit_matches_8bit():
    rng = np.random.default_rng(3)
    f8 = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
    up = _build_model("general-x4v3", True, 0, 32)
    o8 = up.enhance(f8).astype(np.float32)
    f8[:4] = 255                                 # 255*257 = 65535 > fp16 max: must not overflow
    o8 = up.enhance(f8).astype(np.float32)
    o16 = up.enhance(f8.astype(np.uint16) * 257)
    assert o16.dtype == np.uint16 and o16.shape == o8.shape
    d = o16.astype(np.float32) / 257 - o8
    assert 10 * np.log10(255 ** 2 / np.mean(d ** 2)) > 40
    assert o16.max() > 255                       # really uses the 16-bit range
    assert np.abs(d).max() < 8                   # no inf/NaN regions


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    p = tmp_path_factory.mktemp("tb") / "c.mp4"
    ff("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=8:duration=0.5", "-c:v", "libx264",
       "-pix_fmt", "yuv420p", str(p))
    return p


def test_default_output_is_10bit_hevc(clip, tmp_path):
    out = tmp_path / "o.mp4"
    res = Upscaler(target=(1280, 720)).process(str(clip), str(out))
    v = vstream(out)
    assert res["bits"] == 10 and v["codec_name"] == "hevc" and v["pix_fmt"] == "yuv420p10le"
    assert tags(v) == ("bt709", "bt709", "bt709")
    res8 = Upscaler(target=(1280, 720), ten_bit=False).process(str(clip), str(tmp_path / "e.mp4"))
    assert res8["bits"] == 8 and vstream(tmp_path / "e.mp4")["pix_fmt"] == "yuv420p"
    # same picture both ways (catches overflow/black frames in the 16-bit path)
    a, b = rgb_frame(out, 2), rgb_frame(tmp_path / "e.mp4", 2)
    assert 10 * np.log10(255 ** 2 / np.mean((a - b) ** 2)) > 35


def test_10bit_keeps_more_levels(tmp_path):
    """A smooth 10-bit gradient keeps far more luma levels through the 16-bit pipe."""
    src = tmp_path / "grad.mkv"
    ff("-f", "lavfi", "-i", "gradients=s=256x144:c0=0x202020:c1=0x404040:x0=0:y0=0:x1=256:y1=0:"
       "nb_colors=2:speed=0:d=0.25:r=4", "-c:v", "libx265", "-pix_fmt", "yuv420p10le",
       "-x265-params", "log-level=error:lossless=1", str(src))
    levels = {}
    for bits in (8, 10):
        out = tmp_path / f"o{bits}.mkv"
        Upscaler(target=(1024, 576), ten_bit=bits == 10).process(str(src), str(out))
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-frames:v", "1", "-vf",
                            "format=yuv420p16le,extractplanes=y", "-f", "rawvideo", "-"],
                           capture_output=True, check=True)
        levels[bits] = len(np.unique(np.frombuffer(r.stdout, np.uint16)))
    assert levels[10] > 2.5 * levels[8], levels


@pytest.fixture(scope="module")
def pq_clip(tmp_path_factory):
    p = tmp_path_factory.mktemp("hdr") / "pq.mkv"
    ff("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=8:duration=0.5",
       "-vf", "format=yuv420p10le,setparams=colorspace=bt2020nc:color_primaries=bt2020:"
              "color_trc=smpte2084:range=tv",
       "-c:v", "libx265", "-x265-params", "log-level=error", "-pix_fmt", "yuv420p10le",
       "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc", str(p))
    return p


def test_hdr_kept_in_10bit(pq_clip, tmp_path):
    si = probe(str(pq_clip))
    assert si.hdr == "pq"
    out = tmp_path / "o.mp4"
    res = Upscaler(target=(1280, 720)).process(str(pq_clip), str(out))
    v = vstream(out)
    assert res["hdr"] == "pq" and v["pix_fmt"] == "yuv420p10le"
    assert tags(v) == ("bt2020nc", "bt2020", "smpte2084")
    assert probe(str(out)).hdr == "pq"


def test_hdr_tonemapped_for_8bit(pq_clip, tmp_path):
    out = tmp_path / "o.mp4"
    res = Upscaler(target=(1280, 720), codec="libx264").process(str(pq_clip), str(out))
    v = vstream(out)
    assert res["hdr"] == "" and res["bits"] == 8 and v["pix_fmt"] == "yuv420p"
    assert tags(v) == ("bt709", "bt709", "bt709")
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-frames:v", "1",
                        "-vf", "extractplanes=y", "-f", "rawvideo", "-"], capture_output=True,
                       check=True)
    y = np.frombuffer(r.stdout, np.uint8)
    assert 16 <= y.mean() <= 235 and y.std() > 10          # a real picture, not black/clipped


@pytest.mark.skipif(not detect().has_av1_nvenc, reason="GPU without AV1 NVENC")
def test_av1_end_to_end(clip, tmp_path):
    out = tmp_path / "o.mp4"
    res = Upscaler(target=(1280, 720), codec="av1_nvenc").process(str(clip), str(out))
    v = vstream(out)
    assert v["codec_name"] == "av1" and v["pix_fmt"] == "yuv420p10le" and res["bits"] == 10
    assert (v["width"], v["height"]) == (1280, 720)
    ref = tmp_path / "h.mp4"
    Upscaler(target=(1280, 720), ten_bit=False).process(str(clip), str(ref))
    a, b = rgb_frame(out, 2), rgb_frame(ref, 2)
    assert 10 * np.log10(255 ** 2 / np.mean((a - b) ** 2)) > 33
