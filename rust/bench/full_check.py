"""The whole estimate() of master against the all-Rust-numerics hybrid (fast score, Rust TRF for lines
and cubes), cube part included, on the fixed inputs whose cube part runs (one run each, no timing).

usage: python rust/bench/full_check.py [--all]
"""

import dataclasses
import importlib
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import hybrid  # noqa: E402

est = importlib.import_module("shot2fov.estimate")
cubes = importlib.import_module("shot2fov.cubes")
cv2.setNumThreads(1)
for name, path, hud in common.items():
    img, mask = common.load(path, hud)
    if "--all" not in sys.argv and not cubes.find_blobs(img, mask):
        continue
    cm = cubes.estimate(img, mask)
    ct = hybrid.cubes_trf.estimate(img, mask)
    m = est.estimate(img, mask)
    r = hybrid.estimate_rs(img, mask, fast=True, rust_cubes=True, trf=True)
    if cm is not None and ct is not None:
        print(f"{name}: cube part master {cm.fov:.4f} ({cm.fov_low:.3f}-{cm.fov_high:.3f}, sd_logf {cm.sd_logf:.3g}, score "
              f"{cm.score:.4f}) vs Rust {ct.fov:.4f} ({ct.fov_low:.3f}-{ct.fov_high:.3f}, sd_logf {ct.sd_logf:.3g}, score {ct.score:.4f})")
    f = [k.name for k in dataclasses.fields(m) if k.name not in ("cube_edges",) and repr(getattr(m, k.name)) != repr(getattr(r, k.name))]
    print(f"   whole estimate: master {m.fov:.4f} ({m.fov_low:.3f}-{m.fov_high:.3f}) {m.determined} {m.source} | Rust "
          f"{r.fov:.4f} ({r.fov_low:.3f}-{r.fov_high:.3f}) {r.determined} {r.source}; fields that differ: {f}", flush=True)
