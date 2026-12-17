"""master's estimate() once on every fixed input, single process: the target for py-spy.

usage: py-spy record --native --format raw -o out.txt -- python rust/bench/run_all.py [--only NAME]
"""

import argparse
import os
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
from shot2fov import kernels  # noqa: E402
from shot2fov.estimate import estimate  # noqa: E402

kernels.set_backend(os.environ.get("SHOT2FOV_KERNELS", "python"))

ap = argparse.ArgumentParser()
ap.add_argument("--only")
ap.add_argument("--skip")
args = ap.parse_args()
cv2.setNumThreads(1)
for name, path, hud in common.items():
    if (args.only and args.only not in name) or (args.skip and args.skip in name):
        continue
    img, mask = common.load(path, hud)
    estimate(img, mask)
