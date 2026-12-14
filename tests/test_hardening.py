"""Phase 3 hardening tests: OOM fallback, VFR/CFR sync, edge-case inputs, tile seams."""
import subprocess

import cv2
import numpy as np
import pytest
import torch

from src.upscaler_engine import EngineError, Enhancer, Upscaler, _build_model, probe, target_size


def ff(*args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True)


def vdur(i):
    return float(i.duration)


def adur(i, n=0):
    return float(i.audio_streams[n]["duration"])


def count_frames(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True)
    return int(r.stdout.strip())


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    p = tmp_path_factory.mktemp("s") / "small.mp4"
    ff("-f", "lavfi", "-i", "testsrc2=size=640x360:rate=12:duration=1", "-pix_fmt", "yuv420p", str(p))
    return p


# ---- OOM fallback ----
def test_oom_fallback_halves_tile(small, tmp_path, monkeypatch):
    real = Enhancer.enhance
    state = {"n": 0}

    def flaky(self, img, *a):
        state["n"] += 1
        if state["n"] <= 2:           # first two attempts of frame 1 blow up
            raise torch.cuda.OutOfMemoryError("forced")
        return real(self, img, *a)

    monkeypatch.setattr(Enhancer, "enhance", flaky)
    msgs = []
    up = Upscaler(tile=400, on_status=msgs.append)
    res = up.process(str(small), str(tmp_path / "o.mp4"))
    assert res["frames"] == 12                      # same frame retried, none lost
    assert res["final_tile"] == 100                 # 400 -> 200 -> 100
    assert len(msgs) == 2 and "400 -> 200" in msgs[0] and "200 -> 100" in msgs[1]


def test_oom_gives_up_at_min_tile(small, tmp_path, monkeypatch):

    def always(self, img, *a):
        raise torch.cuda.OutOfMemoryError("forced")

    monkeypatch.setattr(Enhancer, "enhance", always)
    out = tmp_path / "o.mp4"
    with pytest.raises(EngineError, match="out of GPU memory"):
        Upscaler(tile=200).process(str(small), str(out))
    assert not out.exists()


def test_oom_tile_zero_starts_from_frame_size(small, tmp_path, monkeypatch):
    real = Enhancer.enhance
    state = {"n": 0}

    def flaky(self, img, *a):
        state["n"] += 1
        if state["n"] == 1:
            raise torch.cuda.OutOfMemoryError("forced")
        return real(self, img, *a)

    monkeypatch.setattr(Enhancer, "enhance", flaky)
    res = Upscaler(tile=0).process(str(small), str(tmp_path / "o.mp4"))
    assert res["final_tile"] == 320                 # max(640,360)//2


# ---- VFR ----
def test_vfr_becomes_cfr_in_sync(tmp_path):
    src = tmp_path / "vfr.mp4"
    # keep 3 of every 5 frames -> gaps, true VFR; 24 fps base, 3 s, with audio
    ff("-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=3",
       "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
       "-vf", "select='lt(mod(n,5),3)'", "-fps_mode", "vfr",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src))
    si = probe(str(src))
    assert si.vfr
    out = tmp_path / "o.mp4"
    res = Upscaler().process(str(src), str(out))
    oi = probe(str(out))
    assert oi.fps == si.fps and oi.avg_fps == oi.fps          # constant frame rate
    n = count_frames(out)
    assert n == res["frames"]
    assert abs(n / float(oi.fps) - adur(si)) < 0.1             # frames cover source duration
    assert abs(vdur(oi) - adur(oi)) < 0.1                      # no drift v/a


# ---- edge cases ----
def _roundtrip(tmp_path, w, h, pix="yuv420p", audio=1, vcodec="libx264", ext="mp4"):
    src = tmp_path / f"e.{ext}"
    args = ["-f", "lavfi", "-i", f"testsrc2=size={w + w % 2}x{h + h % 2}:rate=12:duration=1"]
    for k in range(audio):
        args += ["-f", "lavfi", "-i", f"sine=frequency={440 + 220 * k}:duration=1"]
    args += ["-map", "0:v"] + sum([["-map", f"{k + 1}:a"] for k in range(audio)], [])
    args += ["-vf", f"scale={w}:{h}", "-c:v", vcodec, "-pix_fmt", pix]
    if audio:
        args += ["-c:a", "aac"]
    ff(*args, str(src))
    out = tmp_path / "o.mp4"
    Upscaler().process(str(src), str(out))
    return probe(str(src)), probe(str(out))


def test_odd_resolution(tmp_path):
    si, oi = _roundtrip(tmp_path, 853, 480, pix="yuv420p", vcodec="ffv1", ext="mkv")
    assert (si.width, si.height) == (853, 480)
    assert (oi.width, oi.height) == target_size(853, 480)
    assert oi.width % 2 == 0 and oi.height % 2 == 0


def test_portrait(tmp_path):
    si, oi = _roundtrip(tmp_path, 360, 640)
    assert (oi.width, oi.height) == (1215 - 1, 2160)          # fit in 3840x2160, even dims
    assert oi.height > oi.width


def test_no_audio(tmp_path):
    si, oi = _roundtrip(tmp_path, 320, 240, audio=0)
    assert oi.audio_streams == [] and (oi.width, oi.height) == (2880, 2160)


def test_multiple_audio_tracks(tmp_path):
    si, oi = _roundtrip(tmp_path, 320, 240, audio=2)
    assert len(oi.audio_streams) == 2
    for k in range(2):
        assert abs(adur(oi, k) - adur(si, k)) < 0.1


# ---- seams ----
def test_tiled_matches_untiled():
    from src.upscaler_engine import DEFAULT_TILE_PAD
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.integers(0, 255, (360, 640, 3), dtype=np.uint8), (0, 0), 2)
    cv2.rectangle(base, (100, 80), (500, 280), (30, 200, 240), 3)
    ref = _build_model("general-x4v3", True, 0, DEFAULT_TILE_PAD).enhance(base).astype(np.float32)
    tile = 200
    til = _build_model("general-x4v3", True, tile, DEFAULT_TILE_PAD).enhance(base).astype(np.float32)
    d = np.abs(ref - til)
    psnr = 10 * np.log10(255 ** 2 / np.mean((ref - til) ** 2))
    seam = np.mean([d[:, c - 2:c + 2].mean() for c in range(tile * 4, ref.shape[1], tile * 4)])
    assert psnr > 60 and d.max() <= 4
    assert seam < 3 * d.mean() + 0.05          # no excess error along tile borders


# ---- O2: own inference path matches the reference RealESRGANer ----
@pytest.mark.parametrize("tile", [0, 200])
def test_enhancer_matches_realesrganer(tile):
    from src.upscaler_engine import DEFAULT_TILE_PAD, _load_net
    rng = np.random.default_rng(1)
    img = cv2.GaussianBlur(rng.integers(0, 255, (180, 320, 3), dtype=np.uint8), (0, 0), 1.5)
    ours = _build_model("general-x4v3", True, tile, DEFAULT_TILE_PAD).enhance(img).astype(np.float32)
    ref_up = RealESRGANer(scale=4, model_path="unused", model=_load_net("general-x4v3"), tile=tile,
                          tile_pad=DEFAULT_TILE_PAD, pre_pad=0, half=True) \
        if False else None
    net = _load_net("general-x4v3")
    import realesrgan.utils as ru
    ref_up = ru.RealESRGANer.__new__(ru.RealESRGANer)   # skip its file loader; same net weights
    ref_up.scale, ref_up.tile_size, ref_up.tile_pad, ref_up.pre_pad = 4, tile, DEFAULT_TILE_PAD, 0
    ref_up.mod_scale, ref_up.half = None, True
    ref_up.device = torch.device("cuda")
    ref_up.model = net.eval().to("cuda").half()
    ref = ref_up.enhance(img, outscale=4)[0].astype(np.float32)
    psnr = 10 * np.log10(255 ** 2 / max(np.mean((ref - ours) ** 2), 1e-9))
    assert ours.shape == ref.shape == (720, 1280, 3)
    assert psnr > 50


def test_enhancer_resizes_to_target():
    img = np.full((90, 160, 3), (0, 0, 255), np.uint8)     # pure red, BGR
    up = _build_model("general-x4v3", True, 0, 32)
    out = up.enhance(img, (480, 270))                      # downscale from 640x360
    assert out.shape == (270, 480, 3) and out.dtype == np.uint8
    b, g, r = out[100:170, 200:280].reshape(-1, 3).mean(0)
    assert r > 200 and b < 40 and g < 40                   # channel order kept
    assert up.enhance(img, (1280, 720)).shape == (720, 1280, 3)   # upscale path (bicubic)
