"""OpenCV's LSD against the pure-Rust lsdetect crate on the picture find_segments makes (reduced, CLAHE,
blurred), on the fixed inputs (common.py). Run with RAYON_NUM_THREADS=1 (lsdetect uses rayon).

usage: RAYON_NUM_THREADS=1 python rust/bench/lsd_compare.py [--repeats 3]
Needs the kernels built with the lsd feature: maturin develop --release -F lsd (in rust/kernels).

Per picture: segments found by each (at least MIN_LEN of the width long, as find_segments keeps),
how many of OpenCV's have a counterpart in lsdetect's (both ends within 1.5 px at WORK_WIDTH, either
way round), CPU time of each.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import shot2fov_kernels as rk  # noqa: E402
from shot2fov import lines as ln  # noqa: E402

clock = time.process_time


def prepared(gray):
    h, w = gray.shape
    s = ln.WORK_WIDTH / w
    small = cv2.resize(gray, (ln.WORK_WIDTH, max(1, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return cv2.GaussianBlur(cv2.createCLAHE(4.0, (4, 4)).apply(np.ascontiguousarray(small)), (0, 0), ln.BLUR)


def long_enough(seg):
    return seg[np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]) >= ln.MIN_LEN * ln.WORK_WIDTH]


def matched(a, b, tol=1.5):
    """Share of a's segments with a counterpart in b."""
    if len(a) == 0:
        return np.nan
    if len(b) == 0:
        return 0.0
    d1 = np.maximum(np.hypot(*(a[:, None, :2] - b[None, :, :2]).transpose(2, 0, 1)),
                    np.hypot(*(a[:, None, 2:] - b[None, :, 2:]).transpose(2, 0, 1)))
    d2 = np.maximum(np.hypot(*(a[:, None, :2] - b[None, :, 2:]).transpose(2, 0, 1)),
                    np.hypot(*(a[:, None, 2:] - b[None, :, :2]).transpose(2, 0, 1)))
    return float((np.minimum(d1, d2).min(1) < tol).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    tot = {"cv": [], "rs": []}
    for name, path, hud in common.items():
        img, _ = common.load(path, hud)
        p = prepared(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        tc, tr = [], []
        for _ in range(args.repeats):
            t = clock()
            a = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(p)[0]
            tc.append(clock() - t)
            t = clock()
            b = rk.lsd(p, 0.8)
            tr.append(clock() - t)
        a = long_enough(np.zeros((0, 4)) if a is None else a.reshape(-1, 4).astype(float))
        b = long_enough(b)
        tot["cv"].append(min(tc))
        tot["rs"].append(min(tr))
        print(f"{name:<62} opencv {len(a):4d} in {min(tc) * 1e3:6.1f}-{max(tc) * 1e3:6.1f} ms   lsdetect {len(b):4d} in "
              f"{min(tr) * 1e3:6.1f}-{max(tr) * 1e3:6.1f} ms   opencv's found by lsdetect {matched(a, b):5.1%}, "
              f"lsdetect's found by opencv {matched(b, a):5.1%}", flush=True)
    print(f"sum of minimum CPU times: opencv {sum(tot['cv']):.2f} s, lsdetect {sum(tot['rs']):.2f} s")


if __name__ == "__main__":
    main()
