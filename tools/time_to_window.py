r"""Time from process launch to a visible "4K Scaler" top-level window.

Usage: venv\Scripts\python -m tools.time_to_window [--runs N] [--exe PATH]
Default launches the dev GUI through packaging/launch_gui.py (same import order as the frozen
exe). The window is placed on the tablet display with Qt's -qwindowgeometry.
"""
from __future__ import annotations

import argparse
import os
import ctypes
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEOM = ["-qwindowgeometry", "1371x857+1920+0"]
user32 = ctypes.windll.user32


def find_window(pid: int | None, title: str = "4K Scaler") -> bool:
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _):
        p = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(p))
        # pid None: any process (the venv python.exe is a redirector that spawns a child)
        if (pid is None or p.value == pid) and user32.IsWindowVisible(hwnd):
            buf = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(hwnd, buf, 256)
            if buf.value.startswith(title):
                found.append(hwnd)
        return True

    user32.EnumWindows(cb, 0)
    return bool(found)


def run_once(cmd: list[str], timeout: float = 60) -> float:
    if find_window(None):
        raise RuntimeError("close the open 4K Scaler window first")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)})
    try:
        while time.perf_counter() - t0 < timeout:
            if find_window(None):
                return time.perf_counter() - t0
            if p.poll() is not None:
                raise RuntimeError(f"exited with {p.returncode}")
            time.sleep(0.02)
        raise TimeoutError
    finally:
        # kill the tree: the venv redirector's child holds the window
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        p.wait()
        while find_window(None):
            time.sleep(0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--exe", default=None, help="frozen 4kscaler.exe instead of the dev launcher")
    a = ap.parse_args()
    cmd = ([a.exe] if a.exe else [sys.executable, str(ROOT / "packaging" / "launch_gui.py")]) + GEOM
    ts = [run_once(cmd) for _ in range(a.runs)]
    print("time to window: " + ", ".join(f"{t:.2f}" for t in ts) + f" s (min {min(ts):.2f})")


if __name__ == "__main__":
    main()
