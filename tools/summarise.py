"""Summarise a results CSV written by eval_shots.py.  usage: uv run python tools/summarise.py RESULTS.csv"""
import csv
import sys

import numpy as np

rows = list(csv.DictReader(open(sys.argv[1])))
def g(k):
    return np.array([float(r[k]) for r in rows])

t, f, lo, hi = g("true"), g("fov"), g("low"), g("high")
det = np.array([r["determined"] == "True" for r in rows])
e = np.abs(f - t)
inside = (t >= lo) & (t <= hi)
hud = np.array([r["hud"] == "True" for r in rows])
scene = np.array([r["scene"] for r in rows])
size = np.array([r["size"] for r in rows])
y, p = np.radians(g("yaw")), np.radians(g("pitch"))
d = np.abs(np.stack([np.cos(p) * np.sin(y), np.sin(p), np.cos(p) * np.cos(y)], -1))
off = np.degrees(np.arccos(np.clip(d.max(-1), 0, 1)))
print(f"{'':<26}{'n':>5}{'answered':>9}{'median':>8}{'p90':>7}{'p99':>7}{'worst':>7}{'>0.25':>6}{'>1':>4}{'>2':>4}{'in range':>9}{'width':>7}")


def line(name, s):
    dd = s & det
    if s.sum() == 0:
        return
    if not dd.any():
        print(f"{name:<26}{s.sum():5d}{0:8.0%}")
        return
    x = e[dd]
    print(f"{name:<26}{s.sum():5d}{dd.sum() / s.sum():8.0%} {np.median(x):7.3f}{np.percentile(x, 90):7.2f}{np.percentile(x, 99):7.2f}{x.max():7.2f}"
          f"{(x > 0.25).sum():6d}{(x > 1).sum():4d}{(x > 2).sum():4d}{inside[dd].mean():8.0%} {np.median((hi - lo)[dd]):6.2f}")


line("all", np.ones(len(rows), bool))
for sc in dict.fromkeys(scene):
    line(sc, scene == sc)
line("with HUD and hand", hud)
line("F1", ~hud)
for z in sorted(set(size), key=lambda v: int(v.split("x")[0])):
    line("picture " + z, size == z)
for a, b in ((0, 1), (1, 3), (3, 6), (6, 12), (12, 25), (25, 60)):
    line(f"{a}-{b} deg off an axis", (off >= a) & (off < b))
line("3 or more off an axis", off >= 3)
bad = np.flatnonzero(det & (e > 0.75))
print(f"\nanswered and off by more than 0.75 deg: {len(bad)}")
for i in bad[np.argsort(-e[bad])][:25]:
    r = rows[i]
    print(f"  {r['path'].split('/')[-1]:<46} true {t[i]:6.2f} est {f[i]:7.2f} ({f[i] - t[i]:+.2f}) range {lo[i]:.1f}-{hi[i]:.1f} yaw {r['yaw']} pitch {r['pitch']} "
          f"lines {r['segments']} per axis [{r['axis_x']}, {r['axis_y']}, {r['axis_z']}]")
