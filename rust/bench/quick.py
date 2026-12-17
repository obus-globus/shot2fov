"""One-off check of a few pictures: master vs the hybrid variants, results and CPU time (one run each).

usage: python rust/bench/quick.py NAME_SUBSTRING [...]
"""

import dataclasses
import importlib
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import hybrid  # noqa: E402

est = importlib.import_module("shot2fov.estimate")
cubes = importlib.import_module("shot2fov.cubes")
cv2.setNumThreads(1)


def timed(fn):
    t = time.process_time()
    r = fn()
    return r, time.process_time() - t


for name, path, hud in common.items():
    if not any(s in name for s in sys.argv[1:]):
        continue
    img, mask = common.load(path, hud)
    lm, t0 = timed(lambda: est.from_lines(img, mask))
    lt, t1 = timed(lambda: hybrid.from_lines_rs(img, mask, fast=True, trf=True))
    print(f"{name}: lines {t0:.2f} -> fast+trf {t1:.2f} s", end="")
    if lm is not None and lt is not None:
        print(f"; fov {lm.fov:.6f} vs {lt.fov:.6f} (diff {abs(lm.fov - lt.fov):.1e}), range {lm.fov_low:.4f}-{lm.fov_high:.4f} vs "
              f"{lt.fov_low:.4f}-{lt.fov_high:.4f}, determined {lm.determined}/{lt.determined}")
    else:
        print(f"; {lm is None} {lt is None}")
    cm, t0 = timed(lambda: cubes.estimate(img, mask))
    ct, t1 = timed(lambda: hybrid.cubes_trf.estimate(img, mask))
    if cm is not None:
        print(f"   cubes {t0:.2f} -> trf {t1:.2f} s; fov {cm.fov:.6f} vs {ct.fov if ct else None}, "
              f"range {cm.fov_low:.4f}-{cm.fov_high:.4f} vs {ct.fov_low if ct else 0:.4f}-{ct.fov_high if ct else 0:.4f}, "
              f"score {cm.score:.4f} vs {ct.score if ct else 0:.4f}")
