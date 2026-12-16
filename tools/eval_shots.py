"""Run the estimator on screenshot sets with known FOV and camera angles and report the errors.

usage: uv run python tools/eval_shots.py DIR [DIR ...] [--workers 6] [--csv out.csv]

Each DIR holds PNGs and a manifest.json: a list of {"file", "fov_effective", "yaw", "pitch", "scene",
"hud"} (yaw and pitch in degrees, as given to Minecraft's /tp).
"""

import argparse
import csv
import json
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np


def _task(item):
    cv2.setNumThreads(1)
    from shot2fov.cli import hud_mask
    from shot2fov.estimate import estimate

    img = cv2.imread(item["path"])
    r = estimate(img, hud_mask(*img.shape[:2]) if item["hud"] else None)
    if r is None:
        return {**item, "fov": np.nan, "low": np.nan, "high": np.nan, "est_yaw": np.nan, "est_pitch": np.nan,
                "determined": False, "segments": 0}
    return {**item, "fov": r.fov, "low": r.fov_low, "high": r.fov_high, "est_yaw": r.yaw, "est_pitch": r.pitch,
            "determined": r.determined, "segments": r.segments}


def off_axis(yaw, pitch):
    """Degrees between the view direction and the nearest block axis."""
    y, p = np.radians(yaw), np.radians(pitch)
    d = np.abs(np.stack([np.cos(p) * np.sin(y), np.sin(p), np.cos(p) * np.cos(y)], -1))
    return np.degrees(np.arccos(np.clip(d.max(-1), 0, 1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()
    items = []
    for d in args.dirs:
        for o in json.loads((d / "manifest.json").read_text()):
            items.append({"path": str(d / o["file"]), "true": float(o["fov_effective"]), "yaw": o["yaw"], "pitch": o["pitch"],
                          "scene": o["scene"], "hud": bool(o["hud"])})
    with get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_task, items, chunksize=2)
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    g = lambda k: np.array([r[k] for r in rows], float)
    err, det = g("fov") - g("true"), g("determined") > 0.5
    inside = (g("true") >= g("low")) & (g("true") <= g("high"))
    off = off_axis(g("yaw"), g("pitch"))
    scene = np.array([r["scene"] for r in rows])
    hud = g("hud") > 0.5

    def line(label, sel):
        n = int(sel.sum())
        d = sel & det
        if n == 0:
            return f"{label:<30} no pictures"
        s = f"{label:<30} n {n:4d}  determined {d.sum() / n:4.0%}"
        if d.any():
            e = err[d]
            s += (f"  | of those: median error {np.median(e):+5.2f}  median |error| {np.median(np.abs(e)):4.2f}  "
                  f"p90 {np.percentile(np.abs(e), 90):5.2f}  max {np.abs(e).max():5.2f}  truth in range {inside[d].mean():4.0%}")
        u = sel & ~det & np.isfinite(err)
        if u.any():
            s += f"  | not determined: median |error| of the guess {np.median(np.abs(err[u])):5.1f}"
        return s

    print(line("all", np.ones(len(rows), bool)))
    for t in sorted(set(g("true"))):
        print(line(f"true FOV {t:g}", g("true") == t))
    for sc in dict.fromkeys(scene):
        print(line(f"scene: {sc}", scene == sc))
    print(line("with HUD and hand", hud))
    print(line("HUD hidden (F1)", ~hud))
    for lo, hi in ((0, 3), (3, 12), (12, 25), (25, 60)):
        print(line(f"{lo}-{hi} deg off a block axis", (off >= lo) & (off < hi)))


if __name__ == "__main__":
    main()
