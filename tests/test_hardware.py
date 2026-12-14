import pytest

from src import hardware
from src.hardware import HwInfo, default_tile, detect


def fake_cuda(monkeypatch, name, vram):
    monkeypatch.setattr(hardware, "_probe_cuda", lambda: (name, vram))
    monkeypatch.setattr(hardware, "ffmpeg_has_encoder", lambda n: True)


def test_cpu_when_no_cuda(monkeypatch):
    monkeypatch.delenv("UP4K_FORCE_MODE", raising=False)
    fake_cuda(monkeypatch, "", 0)
    hw = detect()
    assert hw.mode == "cpu" and not hw.has_cuda and not hw.has_nvenc and not hw.forced


def test_cuda_and_low_vram(monkeypatch):
    monkeypatch.delenv("UP4K_FORCE_MODE", raising=False)
    fake_cuda(monkeypatch, "RTX 4060", 8188)
    hw = detect()
    assert hw.mode == "cuda" and hw.has_nvenc and hw.vram_mb == 8188
    fake_cuda(monkeypatch, "GTX 1650", 4096)
    assert detect().mode == "low-vram"


def test_force_mode(monkeypatch):
    fake_cuda(monkeypatch, "RTX 4060", 8188)
    assert detect("cpu").mode == "cpu" and detect("cpu").forced
    monkeypatch.setenv("UP4K_FORCE_MODE", "low-vram")
    assert detect().mode == "low-vram"
    with pytest.raises(ValueError):
        detect("bogus")


def test_force_gpu_without_cuda(monkeypatch):
    fake_cuda(monkeypatch, "", 0)
    hw = detect("cuda")
    assert hw.mode == "cuda" and hw.forced


def test_default_tile():
    assert default_tile(HwInfo("cuda"), 300) == 300
    assert default_tile(HwInfo("cpu"), 300) == 300
    assert default_tile(HwInfo("low-vram"), 300) == 128
    assert default_tile(HwInfo("low-vram"), 64) == 64
    assert default_tile(HwInfo("cuda"), 0) == 0             # whole frame
    assert default_tile(HwInfo("low-vram"), 0) == 128       # 0 = unlimited, so capped
    assert default_tile(HwInfo("cpu"), 0) == 300


@pytest.mark.parametrize("can", [True, False])
def test_av1_nvenc_needs_test_encode(monkeypatch, can):
    monkeypatch.delenv("UP4K_FORCE_MODE", raising=False)
    fake_cuda(monkeypatch, "RTX", 8188)
    calls = []
    monkeypatch.setattr(hardware, "nvenc_can_encode", lambda c: calls.append(c) or can)
    hw = detect()
    assert hw.has_av1_nvenc is can and calls == ["av1_nvenc"]
    monkeypatch.setattr(hardware, "ffmpeg_has_encoder", lambda n: False)   # no NVENC at all
    calls.clear()
    assert not detect().has_av1_nvenc and calls == []


# ---- O5: torch-free detection ----
def test_parse_nvsmi():
    from src.hardware import parse_nvsmi
    assert parse_nvsmi("NVIDIA GeForce RTX 4060 Laptop GPU, 8188\n") == (
        "NVIDIA GeForce RTX 4060 Laptop GPU", 8188)
    assert parse_nvsmi("Quadro, Inc. Weird, 4096\nRTX B, 8000\n") == ("Quadro, Inc. Weird", 4096)
    assert parse_nvsmi("") == ("", 0)
    assert parse_nvsmi("No devices were found") == ("", 0)


def test_detect_fast_uses_nvsmi_not_torch(monkeypatch):
    monkeypatch.delenv("UP4K_FORCE_MODE", raising=False)
    monkeypatch.setattr(hardware, "_probe_cuda", lambda: pytest.fail("torch probe called"))
    monkeypatch.setattr(hardware, "_probe_nvsmi", lambda: ("RTX 4060", 8188))
    monkeypatch.setattr(hardware, "ffmpeg_has_encoder", lambda n: True)
    monkeypatch.setattr(hardware, "nvenc_can_encode", lambda c: True)
    hw = hardware.detect_fast()
    assert hw.mode == "cuda" and hw.vram_mb == 8188 and hw.has_av1_nvenc
    monkeypatch.setattr(hardware, "_probe_nvsmi", lambda: ("", 0))
    assert hardware.detect_fast().mode == "cpu"
    monkeypatch.setenv("UP4K_FORCE_MODE", "cpu")
    assert hardware.detect_fast() == HwInfo("cpu", forced=True)


def test_refine_with_torch(monkeypatch):
    gpu = HwInfo("cuda", "RTX", 8188, True)
    monkeypatch.setattr(hardware, "_probe_cuda", lambda: ("", 0))     # CPU-only torch build
    assert hardware.refine_with_torch(gpu) == HwInfo("cpu")
    forced = HwInfo("cuda", "RTX", 8188, True, forced=True)
    assert hardware.refine_with_torch(forced) is forced
    monkeypatch.setattr(hardware, "_probe_cuda", lambda: ("RTX", 8188))
    assert hardware.refine_with_torch(gpu) is gpu


def test_real_nvsmi_matches_torch():
    """On this machine nvidia-smi and torch must agree on the GPU (skipped without NVIDIA)."""
    name, vram = hardware._probe_nvsmi()
    if not name:
        pytest.skip("no NVIDIA driver")
    tname, tvram = hardware._probe_cuda()
    assert name == tname and abs(vram - tvram) <= 64
