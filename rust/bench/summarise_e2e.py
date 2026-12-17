"""Tables from e2e.py's JSON: CPU time of master and the hybrid variants, and how the answers agree.

usage: python rust/bench/summarise_e2e.py e2e.json

Times are the minimum over the repeats per picture (the least disturbed run on a busy machine);
"spread" is the largest (max - min) / min over the pictures, to show how noisy they were.
"""

import json
import sys

import numpy as np

rows = json.load(open(sys.argv[1]))


def t(r, k):
    return min(r[k])


def spread(k):
    return max((max(r[k]) - min(r[k])) / max(min(r[k]), 1e-9) for r in rows if min(r[k]) > 0.05)


# whole estimate = lines + cubes
combos = {
    "master": ("lines_master", "cubes"),
    "hybrid, bit-identical (exact kernels, scipy TRF)": ("lines_rs", "cubes_rs"),
    "hybrid, fast score, scipy TRF": ("lines_rs_fast", "cubes_rs"),
    "hybrid, fast score, Rust TRF": ("lines_rs_trf", "cubes_trf"),
}
print(f"{'variant':<52} {'sum s':>7} {'median s':>9} {'x vs master (sum)':>18} {'per picture x: median, min-max':>32}")
base = np.array([t(r, "lines_master") + t(r, "cubes") for r in rows])
for name, (lk, ck) in combos.items():
    v = np.array([t(r, lk) + t(r, ck) for r in rows])
    x = base / v
    print(f"{name:<52} {v.sum():7.1f} {np.median(v):9.2f} {base.sum() / v.sum():18.1f} "
          f"{np.median(x):14.1f}, {x.min():.1f}-{x.max():.1f}")
print("\nline path alone (from_lines):")
lb = np.array([t(r, "lines_master") for r in rows])
for k in ("lines_rs", "lines_rs_fast", "lines_rs_trf", "lines_rs_lsd"):
    v = np.array([t(r, k) for r in rows])
    m = lb > 0.1
    x = lb[m] / v[m]
    print(f"  {k:<16} sum {v.sum():6.1f} s (master {lb.sum():.1f})  x {lb.sum() / v.sum():4.1f}; per picture with lines "
          f"(n={m.sum()}): median x {np.median(x):.1f}, {x.min():.1f}-{x.max():.1f}")
print("cube part alone (cubes.estimate), pictures where it takes over 0.1 s:")
cb = np.array([t(r, "cubes") for r in rows])
m = cb > 0.1
for k in ("cubes_rs", "cubes_trf"):
    v = np.array([t(r, k) for r in rows])
    x = cb[m] / v[m]
    print(f"  {k:<16} sum {v.sum():6.1f} s (master {cb.sum():.1f})  x {cb.sum() / v.sum():4.1f}; per picture (n={m.sum()}): "
          f"median x {np.median(x):.1f}, {x.min():.1f}-{x.max():.1f}")
print(f"largest spread of repeats: lines master {spread('lines_master'):.0%}, lines_rs {spread('lines_rs'):.0%}, "
      f"lines_rs_trf {spread('lines_rs_trf'):.0%}")

print("\nagreement with master, whole estimate() (cube result of master reused):")
for v in ("rs", "rs_fast", "rs_trf", "rs_lsd"):
    d = [r["vs_master_" + v] for r in rows]
    ident = sum(x["identical"] for x in d)
    prof = sum((not x["identical"]) and x.get("fields") == ["profile"] for x in d)
    det = [x for x, r in zip(d, rows) if r["result"] and r["result"]["determined"] in (True, "True") and "fov" in x]
    dfov = max((x["fov"] for x in det), default=0.0)
    flips = sum(bool(x.get("decision_changed")) for x in d)
    lines_ch = sum(bool(x.get("lines_changed")) for x in d)
    outside = sum(not x.get("in_range", True) for x in det)
    print(f"  {v:<8} identical {ident}/{len(d)}, only the profile differs {prof}, largest |dfov| where master is "
          f"determined {dfov:.2g} deg (n={len(det)}), outside master's range {outside}, determined/source changed "
          f"{flips}, lines used changed {lines_ch}")
c_ident = sum(r["cubes_identical"] for r in rows)
trf = [r["cubes_trf_diff"] for r in rows if isinstance(r.get("cubes_trf_diff"), dict)]
print(f"  cubes rs: identical {c_ident}/{len(rows)}; cubes trf: largest |dfov| {max(x['fov'] for x in trf):.2g} deg, "
      f"|d range end| {max(max(x['fov_low'], x['fov_high']) for x in trf):.2g}, |d score| {max(x['score'] for x in trf):.2g} "
      f"(n={len(trf)}), cube count or at_bound changed {sum(not r.get('cubes_trf_same_count', True) for r in rows)}")
