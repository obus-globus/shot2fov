"""Every ground-truth picture with each backend (python, exact, fast): bit-identity of exact with
python, the evaluation rows of tools/eval_shots.py per backend, CPU time per picture, and where the
coarse search's argsort would pick other starts if it were stable.

usage: python rust/bench/verify.py DIR [DIR ...] --out OUTDIR [--workers 3]

DIR: picture sets with a manifest.json, as for tools/eval_shots.py. Writes, in OUTDIR:
- verify.jsonl: one line per picture (appended as they finish; a rerun skips pictures already there);
- eval_python.csv, eval_exact.csv, eval_fast.csv: the rows eval_shots.py writes, per backend,
  for tools/summarise.py and tools/eval_combine.py.
CPU time is time.process_time around estimate(), in the worker; the backends run one after another on
the same loaded picture.
"""

import argparse
import csv
import dataclasses
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

MODES = ("python", "exact", "fast")


def _row(item, img, r):
    """eval_shots._task's row, for an estimate r."""
    item = {**item, "size": f"{img.shape[1]}x{img.shape[0]}"}
    if r is None:
        return {**item, "fov": np.nan, "low": np.nan, "high": np.nan, "est_yaw": np.nan, "est_pitch": np.nan,
                "determined": False, "segments": 0, "score": np.nan, "source": "none", "cubes": 0, "axis_x": 0, "axis_y": 0,
                "axis_z": 0, "planes": ""}
    return {**item, "fov": r.fov, "low": r.fov_low, "high": r.fov_high, "est_yaw": r.yaw, "est_pitch": r.pitch,
            "determined": r.determined, "segments": r.segments, "score": r.score, "source": r.source, "cubes": r.cubes,
            "axis_x": r.per_axis[0], "axis_y": r.per_axis[1], "axis_z": r.per_axis[2],
            "planes": ";".join(f"{name}:{d:.4f}:{fv:.4f}" for name, d, fv in r.planes)}


def _differs(a, b):
    """The fields of two Results that are not bit-identical (cube edges compared as arrays)."""
    if a is None or b is None:
        return [] if a is None and b is None else ["None"]
    out = []
    for f in dataclasses.fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if f.name == "cube_edges":
            same = len(x) == len(y) and all(np.array_equal(p, q) for u, v in zip(x, y) for p, q in zip(u, v))
        else:
            same = repr(x) == repr(y)
        if not same:
            out.append(f.name)
    return out


def _task(item):
    import cv2

    cv2.setNumThreads(1)
    from shot2fov import kernels
    from shot2fov.cli import hud_mask
    import importlib

    est = importlib.import_module("shot2fov.estimate")

    img = cv2.imread(item["path"])
    mask = hud_mask(*img.shape[:2]) if item["hud"] else None
    # where a stable argsort would choose other starts than numpy's default one (python backend)
    ties = []
    score_axes = est.Lines.score_axes

    def watch(self, d, f, sigma=est.COARSE, block=128):
        out = score_axes(self, d, f, sigma, block)
        if len(d) > 1:
            a, b = np.argsort(-out)[:3], np.argsort(-out, kind="stable")[:3]
            if not np.array_equal(a, b):
                ties.append(float(f))
        return out

    res, cpu = {}, {}
    for mode in MODES:
        kernels.set_backend(mode)
        if mode == "python":
            est.Lines.score_axes = watch
        try:
            t = time.process_time()
            res[mode] = est.estimate(img, mask)
            cpu[mode] = time.process_time() - t
        finally:
            est.Lines.score_axes = score_axes
    kernels.set_backend(None)
    p = res["python"]
    out = {"path": item["path"], "set": item["set"], "cpu": cpu, "ties": ties,
           "exact_differs": _differs(p, res["exact"]), "fast_differs": _differs(p, res["fast"]),
           "rows": {m: _row(item, img, res[m]) for m in MODES}}
    if p is not None and res["fast"] is not None:
        q = res["fast"]
        out["fast"] = {"dfov": abs(p.fov - q.fov), "dlow": abs(p.fov_low - q.fov_low), "dhigh": abs(p.fov_high - q.fov_high),
                       "determined": [bool(p.determined), bool(q.determined)], "source": [p.source, q.source],
                       "per_axis": [list(p.per_axis), list(q.per_axis)]}
    return json.loads(json.dumps(out, default=lambda v: v.item() if hasattr(v, "item") else str(v)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "verify.jsonl"
    done = set()
    if log.exists():
        done = {json.loads(line)["path"] for line in log.open()}
    items = []
    for d in args.dirs:
        for o in json.loads((d / "manifest.json").read_text()):
            items.append({"path": str(d / o["file"]), "true": float(o["fov_effective"]),
                          "setting": float(o.get("fov_setting", o["fov_effective"])), "yaw": o["yaw"], "pitch": o["pitch"],
                          "scene": o["scene"], "hud": bool(o["hud"]), "effect": o.get("effect", "none"), "set": d.name})
    todo = [it for it in items if it["path"] not in done]
    print(f"{len(items)} pictures, {len(todo)} to do", flush=True)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with get_context("spawn").Pool(args.workers) as pool, log.open("a") as fh:
        for k, out in enumerate(pool.imap_unordered(_task, todo, chunksize=1)):
            fh.write(json.dumps(out) + "\n")
            fh.flush()
            if k % 50 == 0:
                print(f"{k + 1}/{len(todo)}", flush=True)
    order = {it["path"]: i for i, it in enumerate(items)}
    results = sorted((json.loads(line) for line in log.open()), key=lambda r: order.get(r["path"], 1e9))
    results = [r for r in results if r["path"] in order]
    for m in MODES:
        with open(args.out / f"eval_{m}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(results[0]["rows"][m]))
            w.writeheader()
            w.writerows(r["rows"][m] for r in results)
    print(f"wrote {len(results)} rows per backend to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
