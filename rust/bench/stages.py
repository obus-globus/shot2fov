"""CPU time per stage of shot2fov.estimate on the fixed inputs (common.py), single process.

usage: python rust/bench/stages.py [--repeats 3] [--json out.json]

Stages are timed by wrapping the functions in the shot2fov modules with a timer that keeps a stack, so
every stage's time is exclusive of the stages called inside it (scipy's least_squares minus the
residual function it calls, for instance). "rest" is what is left of the whole estimate() call. The
timers cost about a microsecond per call; "no timers" in the output is the plain estimate() time for
comparison.
"""

import argparse
import os
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

import importlib  # noqa: E402
from shot2fov import cubes, kernels, lines  # noqa: E402
est = importlib.import_module("shot2fov.estimate")
kernels.set_backend(os.environ.get("SHOT2FOV_KERNELS", "python"))  # profiles the Python code unless asked otherwise

clock = time.process_time
acc = defaultdict(float)
calls = defaultdict(int)
stack = []  # [label, start, child time]


def timed(label_of):
    def wrap(fn):
        def inner(*a, **k):
            label = label_of(*a, **k) if callable(label_of) else label_of
            stack.append([label, clock(), 0.0])
            try:
                return fn(*a, **k)
            finally:
                lab, t0, child = stack.pop()
                dt = clock() - t0
                acc[lab] += dt - child
                calls[lab] += 1
                if stack:
                    stack[-1][2] += dt
        return inner
    return wrap


def install():
    # lines
    est.find_segments = timed("lines: find_segments (CLAHE, blur, LSD)")(lines.find_segments)
    lines._edge_points = timed("lines: refine/_edge_points (remap profiles)")(lines._edge_points)
    lines._fit = timed("lines: refine/_fit")(lines._fit)
    lines._step = timed("lines: refine/_step")(lines._step)
    est.refine = timed("lines: refine (python rest)")(lines.refine)
    est.join = timed("lines: join")(lines.join)
    orig_score_axes = est.Lines.score_axes
    est.Lines.score_axes = timed(lambda self, d, *a, **k: "fit: coarse grid score" if len(d) > 1 else
                                 "fit: Nelder-Mead objective (score)")(orig_score_axes)
    est.Lines.score = timed("fit: Nelder-Mead objective (score)")(est.Lines.score)
    est.minimize = timed("fit: Nelder-Mead (scipy own)")(est.minimize)
    est.Lines.residuals = timed("fit: least_squares residuals")(est.Lines.residuals)

    def ls_label(fun, x0, *a, **k):
        return "fit: least_squares (scipy own, 3 params)" if len(x0) == 3 else "fit: least_squares (scipy own, roll)"
    est.least_squares = timed(ls_label)(est.least_squares)
    est.from_lines = timed("lines: from_lines rest")(est.from_lines)
    # cubes
    cubes.find_blobs = timed("cubes: find_blobs")(cubes.find_blobs)
    cubes.edge_points = timed("cubes: edge_points")(cubes.edge_points)
    cubes._iou = timed("cubes: search (_iou)")(cubes._iou)
    cubes._start = timed("cubes: search (_start)")(cubes._start)
    cubes._chamfer = timed("cubes: chamfer residuals")(cubes._chamfer)
    cubes._residuals = timed("cubes: fine residuals")(cubes._residuals)
    cubes._associate = timed("cubes: _associate")(cubes._associate)
    cubes._score = timed("cubes: _score")(cubes._score)
    cubes.covariance = timed("cubes: covariance")(cubes.covariance)

    def cls_label(fun, *a, **k):
        return "cubes: least_squares (scipy own, chamfer)" if fun.one is cubes._chamfer else \
            "cubes: least_squares (scipy own, fine)"
    cubes.least_squares = timed(cls_label)(cubes.least_squares)
    cubes._fit = timed("cubes: _fit rest (search loop etc.)")(cubes._fit)
    est.cubes_mod.estimate = timed("cubes: estimate rest")(cubes.estimate)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--only", help="substring of picture names")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    items = [it for it in common.items() if not args.only or args.only in it[0]]
    imgs = [(name, *common.load(p, hud)) for name, p, hud in items]
    plain = defaultdict(list)
    for _ in range(args.repeats):  # without timers first
        for name, img, mask in imgs:
            t = clock()
            est.estimate(img, mask)
            plain[name].append(clock() - t)
    install()
    per = {}
    for name, img, mask in imgs:
        runs = []
        for _ in range(args.repeats):
            acc.clear()
            calls.clear()
            t = clock()
            est.estimate(img, mask)
            tot = clock() - t
            runs.append((tot, dict(acc), dict(calls)))
        # the run with the median total
        runs.sort(key=lambda r: r[0])
        tot, a, c = runs[len(runs) // 2]
        a["rest"] = tot - sum(a.values())
        per[name] = {"total": tot, "totals": [r[0] for r in runs], "plain": plain[name], "stages": a, "calls": c}
        print(f"{name:<70} plain {min(plain[name]):6.2f}-{max(plain[name]):6.2f} s  timed {tot:6.2f} s", flush=True)
    stages = sorted({s for v in per.values() for s in v["stages"]})
    tot_all = sum(v["total"] for v in per.values())
    print(f"\n{'stage':<48} {'s (sum)':>9} {'share':>7} {'calls':>9}")
    for s in sorted(stages, key=lambda s: -sum(v["stages"].get(s, 0) for v in per.values())):
        t = sum(v["stages"].get(s, 0) for v in per.values())
        n = sum(v["calls"].get(s, 0) for v in per.values())
        print(f"{s:<48} {t:9.2f} {t / tot_all:7.1%} {n:9d}")
    print(f"{'total':<48} {tot_all:9.2f}")
    if args.json:
        args.json.write_text(json.dumps(per, indent=1))


if __name__ == "__main__":
    main()
