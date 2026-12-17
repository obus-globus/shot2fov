"""The fixed benchmark inputs: 20 screenshots from the test sets and 4 frames of a video.

Pictures are chosen by a seeded draw per set, so every run (Python or Rust side) uses the same ones.
Video frames are decoded once and kept as PNG in SCRATCH/frames, so decoding is not timed and the
same pixels are used every time.

SHOT2FOV_BENCH_DATA: the directory holding the screenshot sets (fov030, cube_room_fov070, ...).
SHOT2FOV_BENCH_VIDEO: the video (a 4 Mbit/s walking clip at FOV 70 from the bitrate test).
SHOT2FOV_BENCH_SCRATCH: where the decoded frames go (default: a directory in the system's temp dir).
"""

import json
import os
import random
import tempfile
from pathlib import Path

import cv2
import numpy as np

DATA = Path(os.environ.get("SHOT2FOV_BENCH_DATA", "data"))
VIDEO = Path(os.environ.get("SHOT2FOV_BENCH_VIDEO", "walk70b_4000k.mp4"))
SCRATCH = Path(os.environ.get("SHOT2FOV_BENCH_SCRATCH", Path(tempfile.gettempdir()) / "shot2fov-bench"))

# set, how many
SETS = [("fov030", 2), ("fov070", 2), ("fov110", 2), ("fov070_grid", 3), ("res_fov070_1920x1080", 1),
        ("res_fov070_854x480", 1), ("res_fov100_1024x768", 1), ("fx_sprint", 2),
        ("cube_room_fov070", 2), ("cube_room_fov110", 1), ("cube_sky_fov050", 2), ("cube_sky_fov090", 1)]
FRAMES = 4


def items():
    """[(name, path, hud)] for all inputs."""
    out = []
    for name, k in SETS:
        man = json.loads((DATA / name / "manifest.json").read_text())
        for o in random.Random(f"{name}-11").sample(man, k):
            out.append((f"{name}/{o['file']}", str(DATA / name / o["file"]), bool(o["hud"])))
    fdir = SCRATCH / "frames"
    fdir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for fr in np.linspace(0, n - 1, FRAMES + 2)[1:-1].astype(int):
        p = fdir / f"walk70b_{fr:05d}.png"
        if not p.exists():
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fr))
            ok, img = cap.read()
            assert ok
            cv2.imwrite(str(p), img)
        out.append((f"video/{p.name}", str(p), True))
    return out


def load(path, hud):
    from shot2fov.cli import hud_mask

    img = cv2.imread(path)
    return img, (hud_mask(*img.shape[:2]) if hud else None)
