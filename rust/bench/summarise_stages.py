"""Tables from stages.py's JSON: per picture lines vs cubes, and stages grouped by kind of code.

usage: python rust/bench/summarise_stages.py stages.json
"""

import json
import sys

import numpy as np

per = json.load(open(sys.argv[1]))
print(f"{'picture':<64} {'plain s':>12} {'lines':>6} {'cubes':>6}")
lines_t, cubes_t, plain = [], [], []
for name, v in per.items():
    st = v["stages"]
    c = sum(t for s, t in st.items() if s.startswith("cubes"))
    lt = sum(t for s, t in st.items() if not s.startswith("cubes"))
    lines_t.append(lt)
    cubes_t.append(c)
    plain.append(min(v["plain"]))
    print(f"{name:<64} {min(v['plain']):5.2f}-{max(v['plain']):5.2f} {lt:6.2f} {c:6.2f}")
print(f"sum of plain minimum {sum(plain):.1f} s, median {np.median(plain):.2f} s; timed: lines {sum(lines_t):.1f} s, "
      f"cubes {sum(cubes_t):.1f} s; median per picture: lines {np.median(lines_t):.2f} s, cubes {np.median(cubes_t):.2f} s")
groups = {
    "Python residual/score functions (numpy on small arrays)": ["fit: coarse grid score", "fit: Nelder-Mead objective (score)",
                                                               "fit: least_squares residuals", "cubes: fine residuals",
                                                               "cubes: chamfer residuals"],
    "scipy optimiser own code (NM, TRF)": ["fit: Nelder-Mead (scipy own)", "fit: least_squares (scipy own, 3 params)",
                                           "fit: least_squares (scipy own, roll)", "cubes: least_squares (scipy own, fine)",
                                           "cubes: least_squares (scipy own, chamfer)"],
    "sub-pixel refine (numpy + one remap per segment)": ["lines: refine/_step", "lines: refine/_fit",
                                                         "lines: refine/_edge_points (remap profiles)", "lines: refine (python rest)"],
    "OpenCV image ops (LSD, blobs, edge points)": ["lines: find_segments (CLAHE, blur, LSD)", "cubes: find_blobs", "cubes: edge_points"],
}
tot = sum(sum(v["stages"].values()) for v in per.values())
print(f"\n{'kind':<58} {'s':>7} {'share':>6}")
seen = set()
for g, names in groups.items():
    t = sum(v["stages"].get(s, 0) for v in per.values() for s in names)
    seen |= set(names)
    print(f"{g:<58} {t:7.2f} {t / tot:6.1%}")
t = sum(t for v in per.values() for s, t in v["stages"].items() if s not in seen)
print(f"{'other (join, cube search, association, Python glue)':<58} {t:7.2f} {t / tot:6.1%}")
