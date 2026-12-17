"""The CLI on a video with each backend: wall time, CPU time of the workers, and whether the JSON is
byte-identical to the Python backend's.

usage: python rust/bench/video_check.py VIDEO [--frames 60] [--workers 3] [--backends python,exact,fast] [--out DIR]
Each backend runs `uv run shot2fov VIDEO --frames N --workers W --json` with SHOT2FOV_KERNELS set;
the JSON goes to DIR/video_BACKEND.json.
"""

import argparse
import os
import resource
import subprocess
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--frames", type=int, default=60)
ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--backends", default="python,exact,fast")
ap.add_argument("--out", type=Path, default=Path("."))
args = ap.parse_args()
outs = {}
for b in args.backends.split(","):
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t = time.perf_counter()
    p = subprocess.run(["uv", "run", "shot2fov", args.video, "--frames", str(args.frames), "--workers", str(args.workers),
                        "--json"], env={**os.environ, "SHOT2FOV_KERNELS": b}, capture_output=True, check=True)
    wall = time.perf_counter() - t
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    (args.out / f"video_{b}.json").write_bytes(p.stdout)
    outs[b] = p.stdout
    same = "" if b == "python" or "python" not in outs else (
        "  byte-identical to python" if p.stdout == outs["python"] else "  DIFFERS from python")
    print(f"{b:<7} wall {wall:6.1f} s  CPU {cpu:6.1f} s{same}", flush=True)
