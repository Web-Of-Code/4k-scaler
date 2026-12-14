"""O1 correctness: color matrix/tags, rotation, subtitles/chapters/metadata, MP4-safe audio,
atomic output, decoder failure. CPU mode on tiny clips so the suite stays fast."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.hardware import HwInfo
from src.upscaler_engine import (EngineError, Upscaler, VideoInfo, input_matrix, partial_path,
                                 probe)

CPU = HwInfo("cpu", forced=True)


def ff(*args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True)


def streams(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams",
                        "-show_chapters", "-show_format", str(path)],
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def up(**kw):
    return Upscaler(hw=CPU, codec="libx264", target=(256, 256), tile=0, **kw)


def mean_y(path):
    """Mean luma of the first frame, read as raw Y plane (no matrix conversion)."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1",
                        "-vf", "extractplanes=y", "-f", "rawvideo", "-"],
                       capture_output=True, check=True)
    return float(np.frombuffer(r.stdout, np.uint8).mean())


def test_input_matrix_guess():
    base = dict(path="x", fps=1, avg_fps=1, frames=1, frames_exact=True, duration=1, vfr=False)
    assert input_matrix(VideoInfo(width=1280, height=720, **base)) == "bt709"
    assert input_matrix(VideoInfo(width=640, height=480, **base)) == "smpte170m"
    assert input_matrix(VideoInfo(width=640, height=480, color_space="bt709", **base)) == "bt709"
    assert input_matrix(VideoInfo(width=1920, height=1080, color_space="bt470bg", **base)) == "bt470"


def test_output_is_bt709(tmp_path):
    src = tmp_path / "red.mp4"
    ff("-f", "lavfi", "-i", "color=c=red:size=64x64:rate=4:duration=0.5",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src))
    out = tmp_path / "o.mp4"
    up().process(str(src), str(out))
    v = streams(out)["streams"][0]
    assert (v["color_space"], v["color_primaries"], v["color_transfer"], v["color_range"]) == \
        ("bt709", "bt709", "bt709", "tv")
    # pure red: BT.709 limited Y = 16 + 219*0.2126 = 62.6 (BT.601 would give 81.5)
    assert abs(mean_y(out) - 62.6) < 4


def test_rotation(tmp_path):
    flat = tmp_path / "flat.mp4"
    ff("-f", "lavfi", "-i", "testsrc2=size=64x32:rate=4:duration=0.5", "-c:v", "libx264",
       "-pix_fmt", "yuv420p", str(flat))
    rot = tmp_path / "rot.mp4"
    ff("-display_rotation:v:0", "90", "-i", str(flat), "-c", "copy", str(rot))
    si = probe(str(rot))
    assert si.rotation in (90, 270) and (si.width, si.height) == (32, 64)
    out = tmp_path / "o.mp4"
    up().process(str(rot), str(out))
    oi = probe(str(out))
    assert (oi.width, oi.height) == (128, 256) and oi.rotation == 0


@pytest.fixture
def rich_mkv(tmp_path):
    """MKV with pcm audio, an SRT subtitle track, a chapter and a title tag."""
    srt = tmp_path / "s.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:00,900\nhello\n", encoding="utf-8")
    meta = tmp_path / "meta.txt"
    meta.write_text(";FFMETADATA1\ntitle=My Clip\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=500\n"
                    "title=Intro\n", encoding="utf-8")
    src = tmp_path / "rich.mkv"
    ff("-f", "lavfi", "-i", "testsrc2=size=64x64:rate=4:duration=1",
       "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-i", str(srt), "-i", str(meta),
       "-map", "0:v", "-map", "1:a", "-map", "2:s", "-map_metadata", "3", "-map_chapters", "3",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-c:s", "srt",
       "-metadata:s:a:0", "language=fra", str(src))
    return src


def test_streams_to_mp4(rich_mkv, tmp_path):
    out = tmp_path / "o.mp4"
    up().process(str(rich_mkv), str(out))
    d = streams(out)
    kinds = {s["codec_type"]: s for s in d["streams"]}
    assert kinds["audio"]["codec_name"] == "aac"            # pcm is not MP4-safe -> AAC
    assert kinds["audio"]["tags"].get("language") == "fra"
    assert kinds["subtitle"]["codec_name"] == "mov_text"
    assert d["format"]["tags"].get("title") == "My Clip"
    assert [c["tags"]["title"] for c in d["chapters"]] == ["Intro"]


def test_streams_to_mkv(rich_mkv, tmp_path):
    out = tmp_path / "o.mkv"
    up().process(str(rich_mkv), str(out))
    d = streams(out)
    kinds = {s["codec_type"]: s for s in d["streams"]}
    assert kinds["audio"]["codec_name"] == "pcm_s16le"      # copied untouched
    assert kinds["subtitle"]["codec_name"] == "subrip"
    assert len(d["chapters"]) == 1


def test_bitmap_subs_dropped_for_mp4():
    from src.upscaler_engine import stream_args
    info = VideoInfo(path="x", width=2, height=2, fps=1, avg_fps=1, frames=1, frames_exact=True,
                     duration=1, vfr=False, sub_streams=[{"codec_name": "hdmv_pgs_subtitle"},
                                                         {"codec_name": "subrip"}])
    a = stream_args(info, "o.mp4")
    assert "1:s:0" not in a and a[a.index("1:s:1") + 1:a.index("1:s:1") + 3] == ["-c:s:0", "mov_text"]
    assert "1:s:0" in stream_args(info, "o.mkv")


def test_existing_output_kept_on_cancel(tmp_path):
    src = tmp_path / "c.mp4"
    ff("-f", "lavfi", "-i", "testsrc2=size=64x64:rate=4:duration=2", "-c:v", "libx264",
       "-pix_fmt", "yuv420p", str(src))
    out = tmp_path / "o.mp4"
    out.write_bytes(b"previous result")
    u = up(on_progress=lambda c, t, f, e: u.cancel() if c >= 2 else None)
    with pytest.raises(Exception):
        u.process(str(src), str(out))
    assert out.read_bytes() == b"previous result"
    assert not partial_path(str(out)).exists()


def test_decoder_failure_raises(tmp_path, monkeypatch):
    src = tmp_path / "c.mp4"
    ff("-f", "lavfi", "-i", "testsrc2=size=64x64:rate=4:duration=1", "-c:v", "libx264",
       "-pix_fmt", "yuv420p", str(src))
    fail = [sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(1)"]
    monkeypatch.setattr(Upscaler, "_decoder_cmd", lambda self, info: fail)
    out = tmp_path / "o.mp4"
    with pytest.raises(EngineError) as e:
        up().process(str(src), str(out))
    assert e.value.key == "err.decode_failed" and "boom" in e.value.detail
    assert not out.exists() and not partial_path(str(out)).exists()
