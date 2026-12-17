"""What is left in the fastest hybrid (fast score, Rust TRF for lines and cubes): cProfile over all
fixed inputs, one run each, single process; time per function (exclusive of the ones below it in the
list), as shares. cProfile slows Python code more than C/Rust code, so the Python shares are upper
bounds.

usage: python rust/bench/hybrid_profile.py
"""

import cProfile
import pstats
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import hybrid  # noqa: E402

cv2.setNumThreads(1)
imgs = [common.load(p, hud) for _, p, hud in common.items()]
pr = cProfile.Profile()
pr.enable()
for img, mask in imgs:
    hybrid.estimate_rs(img, mask, fast=True, rust_cubes=True, trf=True)
pr.disable()
st = pstats.Stats(pr)
total = sum(v[2] for v in st.stats.values())  # sum of exclusive times
groups = {
    "Rust: refine": ["refine' of"],  # builtin function
    "Rust: line profile (fast)": ["method 'profile'"],
    "Rust: least_squares (lines and cubes)": ["method 'least_squares'"],
    "Rust: other calls": ["s2f_kernels", "builtins.Lines", "builtins.Cubes"],
    "OpenCV calls": ["cv2."],
    "numpy/scipy C calls": ["numpy", "method 'reduce'", "built-in method numpy", "of 'numpy", "scipy"],
}
by = {}
rows = []
for (file, line, func), (cc, nc, tt, ct, callers) in st.stats.items():
    key = f"{file}:{func}"
    g = next((name for name, pats in groups.items() if any(p in key for p in pats)), None)
    if g is None:
        g = "Python: " + (f"{Path(file).name}:{func}" if file != "~" else func)
    by[g] = by.get(g, 0.0) + tt
print(f"total {total:.1f} s (under cProfile) for {len(imgs)} pictures")
for g, t in sorted(by.items(), key=lambda x: -x[1])[:22]:
    print(f"  {g:<60} {t:7.2f} s {t / total:6.1%}")
