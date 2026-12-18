"""Run the estimator on screenshot sets with known FOV and camera angles and report the errors.

usage: uv run python tools/eval_shots.py DIR [DIR ...] [--workers 6] [--csv out.csv] [--grid]
                                       [--detector lsd|elsed|both]

Each DIR holds PNGs and a manifest.json: a list of {"file", "fov_effective", "yaw", "pitch", "scene",
"hud", optional "effect"} (yaw and pitch in degrees, as given to Minecraft's /tp).
--grid: also print, per scene, a table of the error by yaw and pitch (for sets that sweep both).
--detector: what finds the edges (lines.set_detector). The CSV's secs column is the CPU time of the
estimate, in the worker.
"""

import argparse
import csv
import json
import time
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np


def _init(detector):
    from shot2fov import lines

    lines.set_detector(detector)


def _task(item):
    cv2.setNumThreads(1)
    from shot2fov.cli import hud_mask
    from shot2fov.estimate import estimate

    img = cv2.imread(item["path"])
    item = {**item, "size": f"{img.shape[1]}x{img.shape[0]}"}
    t = time.process_time()
    r = estimate(img, hud_mask(*img.shape[:2]) if item["hud"] else None)
    item["secs"] = round(time.process_time() - t, 3)
    if r is None:
        return {**item, "fov": np.nan, "low": np.nan, "high": np.nan, "est_yaw": np.nan, "est_pitch": np.nan,
                "determined": False, "segments": 0, "score": np.nan, "source": "none", "cubes": 0, "axis_x": 0, "axis_y": 0, "axis_z": 0,
                "planes": ""}
    return {**item, "fov": r.fov, "low": r.fov_low, "high": r.fov_high, "est_yaw": r.yaw, "est_pitch": r.pitch,
            "determined": r.determined, "segments": r.segments, "score": r.score, "source": r.source, "cubes": r.cubes,
            "axis_x": r.per_axis[0],
            "axis_y": r.per_axis[1], "axis_z": r.per_axis[2],
            "planes": ";".join(f"{name}:{d:.4f}:{fv:.4f}" for name, d, fv in r.planes)}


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
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--detector", default="lsd")
    args = ap.parse_args()
    items = []
    for d in args.dirs:
        for o in json.loads((d / "manifest.json").read_text()):
            items.append({"path": str(d / o["file"]), "true": float(o["fov_effective"]), "setting": float(o.get("fov_setting", o["fov_effective"])), "yaw": o["yaw"], "pitch": o["pitch"],
                          "scene": o["scene"], "hud": bool(o["hud"]), "effect": o.get("effect", "none"), "set": d.name})
    with get_context("spawn").Pool(args.workers, _init, (args.detector,)) as pool:
        rows = pool.map(_task, items, chunksize=2)
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    def g(k):
        return np.array([r[k] for r in rows], float)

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
    size = np.array([r["size"] for r in rows])
    effect = np.array([r["effect"] for r in rows])
    if len(set(size)) > 1:
        for z in sorted(set(size), key=lambda v: int(v.split("x")[0])):
            print(line(f"picture {z}", size == z))
    if len(set(effect)) > 1:
        for e in dict.fromkeys(effect):
            sel = (effect == e) & det
            extra = "" if not sel.any() else f"  | measured / setting: median {np.median(g('fov')[sel] / np.array([r['setting'] for r in rows], float)[sel]):.3f}"
            print(line(f"effect: {e}", effect == e) + extra)
    for sc in dict.fromkeys(scene):
        print(line(f"scene: {sc}", scene == sc))
    print(line("with HUD and hand", hud))
    print(line("HUD hidden (F1)", ~hud))
    for lo, hi in ((0, 3), (3, 12), (12, 25), (25, 60)):
        print(line(f"{lo}-{hi} deg off a block axis", (off >= lo) & (off < hi)))
    if args.grid:
        for sc in dict.fromkeys(scene):
            sel = scene == sc
            ys, ps = sorted(set(g("yaw")[sel])), sorted(set(g("pitch")[sel]))
            print(f"\n{sc}: error in degrees by yaw (columns) and pitch (rows); a dot = not determined")
            print("pitch\\yaw " + "".join(f"{y:6g}" for y in ys))
            for p in ps:
                cells = []
                for y in ys:
                    k = np.flatnonzero(sel & (g("yaw") == y) & (g("pitch") == p))
                    cells.append("      " if len(k) == 0 else ("     ." if not det[k].any() else f"{np.mean(err[k][det[k]]):+6.1f}"))
                print(f"{p:9g} " + "".join(cells))


if __name__ == "__main__":
    main()
