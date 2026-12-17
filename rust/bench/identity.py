"""Bit-identity of the exact hybrid (Rust kernels, scipy's TRF, Rust residuals for lines and cubes)
with master's estimate(), on the fixed inputs plus 50 pictures drawn as for the earlier speed-ups
(res_*, versions/*, cube_room_*; seed 7). Every field of Result, cube edges included.
The sets are found as in common.py; versions/* in data/versions of the repository.

usage: python rust/bench/identity.py [--fast-trf]
--fast-trf: compare the fast-score, Rust-TRF hybrid instead, and report differences.
"""

import argparse
import dataclasses
import glob
import importlib
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import hybrid  # noqa: E402
from shot2fov.cli import hud_mask  # noqa: E402

est = importlib.import_module("shot2fov.estimate")
VERSIONS = Path(__file__).resolve().parents[2] / "data" / "versions"


def pictures():
    random.seed(7)
    pics = sorted(glob.glob(f"{common.DATA}/res_*/*.png")) + sorted(glob.glob(f"{VERSIONS}/*/*.png")) + \
        sorted(glob.glob(f"{common.DATA}/cube_room*/*.png"))
    out = [(p, "_f1" not in p) for p in random.sample(pics, 50)]
    return out + [(p, hud) for _, p, hud in common.items()]


def same(a, b):
    if a is None or b is None:
        return a is None and b is None, []
    diff = []
    for f in dataclasses.fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if f.name == "cube_edges":
            ok = len(x) == len(y) and all(np.array_equal(p, q) for u, v in zip(x, y) for p, q in zip(u, v))
        else:
            ok = repr(x) == repr(y)
        if not ok:
            diff.append(f.name)
    return not diff, diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-trf", action="store_true")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    kw = {"fast": True, "trf": True} if args.fast_trf else {}
    n = ok = 0
    flips = 0
    worst = worst_range = 0.0
    source = 0
    for path, hud in pictures():
        img = cv2.imread(path)
        mask = hud_mask(*img.shape[:2]) if hud else None
        a = est.estimate(img, mask)
        b = hybrid.estimate_rs(img, mask, rust_cubes=True, **kw)
        good, diff = same(a, b)
        n += 1
        ok += good
        line = f"{Path(path).parent.name}/{Path(path).name}: {'identical' if good else 'differs in ' + ','.join(diff)}"
        if not good and a is not None and b is not None:
            flips += a.determined != b.determined
            source += a.source != b.source
            if a.determined:
                worst = max(worst, abs(a.fov - b.fov))
                worst_range = max(worst_range, abs(a.fov_low - b.fov_low), abs(a.fov_high - b.fov_high))
            line += f" (fov {a.fov:.6f} vs {b.fov:.6f}, determined {a.determined}/{b.determined})"
        print(line, flush=True)
    print(f"identical: {ok} of {n}; determined changed: {flips}; source changed: {source}; where master is determined, "
          f"largest |dfov| {worst:.2g}, largest change of a range end {worst_range:.2g}")


if __name__ == "__main__":
    main()
