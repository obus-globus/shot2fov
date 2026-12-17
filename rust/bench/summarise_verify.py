"""Tables from verify.py's verify.jsonl: bit-identity of the exact backend per set, CPU time per
backend, and how the fast backend's answers compare with the Python ones against the ground truth.

usage: python rust/bench/summarise_verify.py verify.jsonl
"""

import json
import sys
from collections import defaultdict

import numpy as np

rows = [json.loads(line) for line in open(sys.argv[1])]


def group(r):
    """the set's family: versions (v1.8.9, ...) or the 1.8.9 screenshot sets"""
    return "versions" if r["set"].startswith("v") else "screenshot sets"


fams = defaultdict(list)
for r in rows:
    fams[group(r)].append(r)
fams["all"] = rows

print("bit-identity of exact with python (every Result field, cube edges included):")
for fam, rs in fams.items():
    bad = [r for r in rs if r["exact_differs"]]
    print(f"  {fam:<16} {len(rs) - len(bad)} of {len(rs)} identical")
    for r in bad[:20]:
        print(f"    differs: {r['set']}/{r['path'].rsplit('/', 1)[-1]}: {','.join(r['exact_differs'])}")

print("\nCPU time per picture (time.process_time around estimate(), 3 worker processes):")
print(f"  {'':<16} {'backend':<8} {'sum s':>8} {'median s':>9} {'x sum':>6} {'x median':>9} {'x per picture: median, p10-p90':>32}")
for fam, rs in fams.items():
    base = np.array([r["cpu"]["python"] for r in rs])
    for m in ("python", "exact", "fast"):
        t = np.array([r["cpu"][m] for r in rs])
        x = base / t
        print(f"  {fam:<16} {m:<8} {t.sum():8.0f} {np.median(t):9.2f} {base.sum() / t.sum():6.2f} {np.median(base) / np.median(t):9.2f} "
              f"{np.median(x):16.2f}, {np.percentile(x, 10):.2f}-{np.percentile(x, 90):.2f}")


def ev(r, m):
    w = r["rows"][m]
    det = w["determined"] in (True, "True")
    t, lo, hi = float(w["true"]), float(w["low"]), float(w["high"])
    return det, float(w["fov"]), lo, hi, (lo <= t <= hi) if det else None, w["source"]


print("\nfast against python, per picture:")
for fam, rs in fams.items():
    flips = [r for r in rs if ev(r, "python")[0] != ev(r, "fast")[0]]
    src = [r for r in rs if ev(r, "python")[5] != ev(r, "fast")[5]]
    both = [r for r in rs if ev(r, "python")[0] and ev(r, "fast")[0]]
    d = np.array([[abs(ev(r, "python")[k] - ev(r, "fast")[k]) for k in (1, 2, 3)] for r in both]) if both else np.zeros((1, 3))
    inside_p = sum(bool(ev(r, "python")[4]) for r in rs if ev(r, "python")[0])
    inside_f = sum(bool(ev(r, "fast")[4]) for r in rs if ev(r, "fast")[0])
    det_p = sum(ev(r, "python")[0] for r in rs)
    det_f = sum(ev(r, "fast")[0] for r in rs)
    inside_changed = [r for r in both if ev(r, "python")[4] != ev(r, "fast")[4]]
    lines_changed = sum(1 for r in rs if "fast" in r and r["fast"]["per_axis"][0] != r["fast"]["per_axis"][1])
    ident = sum(not r["fast_differs"] for r in rs)
    print(f"  {fam}: {len(rs)} pictures, {ident} bit-identical; determined changed {len(flips)}, source changed {len(src)}, "
          f"lines per axis changed {lines_changed}")
    print(f"    answered: python {det_p}, fast {det_f}; truth in range: python {inside_p} of {det_p}, fast {inside_f} of {det_f}; "
          f"pictures where it changed {len(inside_changed)}")
    print(f"    where both answered (n={len(both)}): max |d fov| {d[:, 0].max():.2g}, |d low| {d[:, 1].max():.2g}, "
          f"|d high| {d[:, 2].max():.2g}; |d| > 1e-6 in fov {int((d[:, 0] > 1e-6).sum())}, in a range end "
          f"{int((d[:, 1:] > 1e-6).any(1).sum())}, > 0.01 in a range end {int((d[:, 1:] > 0.01).any(1).sum())}")
    for r in (flips + src)[:10]:
        p, f = ev(r, "python"), ev(r, "fast")
        print(f"    {r['set']}/{r['path'].rsplit('/', 1)[-1]}: python {p[1]:.3f} ({p[2]:.2f}-{p[3]:.2f}) {p[0]} {p[5]} | "
              f"fast {f[1]:.3f} ({f[2]:.2f}-{f[3]:.2f}) {f[0]} {f[5]}")
    big = sorted(both, key=lambda r: -max(abs(ev(r, "python")[k] - ev(r, "fast")[k]) for k in (2, 3)))[:5]
    for r in big:
        p, f = ev(r, "python"), ev(r, "fast")
        if max(abs(p[k] - f[k]) for k in (2, 3)) > 1e-6:
            print(f"    largest range change: {r['set']}/{r['path'].rsplit('/', 1)[-1]}: python {p[1]:.4f} ({p[2]:.4f}-{p[3]:.4f}) "
                  f"| fast {f[1]:.4f} ({f[2]:.4f}-{f[3]:.4f}); truth {r['rows']['python']['true']}")

ties = [r for r in rows if r["ties"]]
print(f"\ncoarse search: pictures where a stable argsort would choose other starts: {len(ties)} of {len(rows)}"
      f" ({sum(len(r['ties']) for r in ties)} FOVs)")
for r in ties[:30]:
    print(f"  {r['set']}/{r['path'].rsplit('/', 1)[-1]}: {len(r['ties'])} FOVs")
