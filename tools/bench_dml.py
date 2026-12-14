"""O7 benchmark: torch CUDA vs DirectML (fp16/fp32, per adapter). Usage:
python tools/bench_dml.py <out_dir> [--frames N]
Writes <out_dir>/results.json. VRAM = peak nvidia-smi memory.used minus the idle baseline (NVIDIA only)."""
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
FF = "ffmpeg"


def nv_used() -> int:
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    return int(r.stdout.split()[0])


def run(src, dst, extra, label):
    base = nv_used()
    peak = [base]
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            peak[0] = max(peak[0], nv_used())
            time.sleep(0.25)
    t = threading.Thread(target=poll, daemon=True)
    t.start()
    t0 = time.time()
    r = subprocess.run([PY, "-m", "src.upscaler_engine", str(src), str(dst), "--codec", "hevc_nvenc",
                        "--cq", "21"] + extra, cwd=ROOT, capture_output=True, text=True)
    wall = time.time() - t0
    stop.set()
    t.join()
    m = re.search(r"'fps': ([\d.]+)", r.stdout)
    fr = re.search(r"'frames': (\d+)", r.stdout)
    res = {"label": label, "fps": float(m.group(1)) if m else None, "frames": int(fr.group(1)) if fr else None,
           "wall_s": round(wall, 1), "vram_mb": peak[0] - base, "ok": r.returncode == 0}
    if r.returncode:
        res["err"] = (r.stderr or r.stdout)[-400:]
    print(res, flush=True)
    return res


def psnr(a, b):
    r = subprocess.run([FF, "-i", str(a), "-i", str(b), "-lavfi", "psnr", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = re.search(r"average:([\d.inf]+)", r.stderr)
    return m.group(1) if m else None


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    n = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else 60
    clips = {}
    for name, size in (("test720", "1280x720"), ("test1080", "1920x1080")):
        p = out / f"{name}.mp4"
        if not p.exists():
            subprocess.run([FF, "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30",
                            "-frames:v", str(n), "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(p)],
                           check=True)
        clips[name] = p
    real = ROOT / "promo" / "work" / "before_480p.mp4"
    if "--real-frames" in sys.argv:   # trimmed copy for slow adapters
        k = sys.argv[sys.argv.index("--real-frames") + 1]
        real_t = out / "real480.mp4"
        subprocess.run([FF, "-y", "-v", "error", "-i", str(real), "-frames:v", k, "-c:v", "libx264",
                        "-crf", "12", "-an", str(real_t)], check=True)
        real = real_t
    clips["real480"] = real
    configs = [("torch", ["--backend", "torch"]),
               ("dml0-fp16", ["--backend", "dml", "--adapter", "0"]),
               ("dml0-fp32", ["--backend", "dml", "--adapter", "0", "--dml-fp32"]),
               ("dml1-fp16", ["--backend", "dml", "--adapter", "1"]),
               ("dml1-fp32", ["--backend", "dml", "--adapter", "1", "--dml-fp32"])]
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    results = []
    for cn, cp in clips.items():
        ref = out / f"{cn}_torch.mp4"
        for ln, extra in configs:
            if only and ln not in only:
                continue
            dst = out / f"{cn}_{ln}.mp4"
            r = run(cp, dst, extra, f"{cn}/{ln}")
            if r["ok"] and ln != "torch" and ref.exists():
                r["psnr_db"] = psnr(dst, ref)
            results.append(r)
            (out / "results.json").write_text(json.dumps(results, indent=1))


main()
