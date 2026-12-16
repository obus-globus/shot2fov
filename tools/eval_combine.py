"""How well the probabilities hold up: single pictures, and groups of pictures combined.

usage: uv run python tools/eval_combine.py RESULTS.csv [RESULTS.csv ...] [--group-by-prefix] [--k 1,3,10,40]
                                           [--draws 300]

RESULTS.csv: written by eval_shots.py. With --group-by-prefix, pictures whose file names start the same
up to the last "_" (one recording) are one player and FOV, and random groups of k of them are combined;
otherwise every picture counts alone. Reports how often the true effective FOV is inside the 95 %
interval, the error of the most likely FOV, and how often the most likely setting is the true one.
"""

import argparse
import csv
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

from shot2fov.probability import combine

EFFECT_NAMES = {"none": "no effect", "sprinting": "sprinting", "Speed_I": "Speed I or flying", "flying": "Speed I or flying",
                "Speed_II": "Speed II", "Slowness_I": "Slowness I", "Slowness_II": "Slowness II"}


def true_effect(r):
    e = r.get("effect", "none")
    if e == "unknown":
        return None
    if e == "none" and abs(float(r["true"]) / float(r["setting"]) - 1.2) < 1e-6:
        return "Speed II"
    return EFFECT_NAMES.get(e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--group-by-prefix", action="store_true")
    ap.add_argument("--k", default="1")
    ap.add_argument("--draws", type=int, default=300)
    args = ap.parse_args()
    rows = []
    for f in args.csvs:
        for r in csv.DictReader(open(f)):
            if "path" not in r:  # written by eval_frames.py: one clip per name, no settings known
                r = {"path": f"{r['name'].replace(' ', '-')}_{r['frame']}", "true": r["true_fov"], "fov": r["fov"],
                     "low": r["fov_low"], "high": r["fov_high"], "determined": str(r["determined"] in ("1.0", "True")),
                     "setting": "nan", "effect": "unknown"}
            rows.append(r)
    def as_result(r):
        return SimpleNamespace(fov=float(r["fov"]), fov_low=float(r["low"]), fov_high=float(r["high"]),
                               determined=r["determined"] == "True")

    groups = defaultdict(list)
    for r in rows:
        name = r["path"].split("/")[-1]
        groups[name.rsplit("_", 1)[0] if args.group_by_prefix else name].append(r)
    rng = np.random.default_rng(0)
    print(f"{'k':>4}{'groups':>8}{'truth in 95 %':>15}{'median err':>12}{'p90 err':>9}{'worst':>8}{'median width':>14}"
          f"{'setting right':>15}{'its prob.':>11}")
    for k in [int(v) for v in args.k.split(",")]:
        cover, err, width, right, prob = [], [], [], [], []
        for key, g in groups.items():
            if len(g) < k:
                continue
            draws = [g] if k == len(g) else ([[r] for r in g] if k == 1 else [list(rng.choice(g, k, replace=False)) for _ in range(args.draws // len(groups) + 1)])
            for sel in draws:
                c = combine([as_result(r) for r in sel])
                t = float(sel[0]["true"])
                cover.append(c.low <= t <= c.high)
                err.append(abs(c.fov - t))
                width.append(c.high - c.low)
                eff = true_effect(sel[0])
                if eff is not None:
                    w, s, name, _ = c.settings[0]
                    right.append(s == int(round(float(sel[0]["setting"]))) and name == eff)
                    prob.append(w)
        err, width = np.array(err), np.array(width)
        print(f"{k:4d}{len(cover):8d}{np.mean(cover):14.1%}{np.median(err):12.3f}{np.percentile(err, 90):9.3f}{err.max():8.2f}"
              f"{np.median(width):14.2f}{np.mean(right) if right else float('nan'):14.1%}{np.median(prob) if prob else float('nan'):11.2f}")


if __name__ == "__main__":
    main()
