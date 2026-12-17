"""End to end: master's estimate() against the hybrid (hybrid.py), exact and fast, on the fixed inputs.

usage: python rust/bench/e2e.py [--repeats 3] [--only NAME] [--json out.json]

Per picture: CPU time (time.process_time, min and max over the repeats, single process) of
- the cube part: master's cubes.estimate, and with Rust residuals and Jacobian (hybrid.cubes_rs),
  compared field by field (bit for bit);
- from_lines (the line path), for master and the hybrid variants: rs (exact kernels), rs_fast
  (vectorised score), rs_trf (vectorised score and least_squares in Rust), rs_lsd (exact kernels and
  the lsdetect crate instead of OpenCV's LSD); and the cube part with least_squares in Rust (trf);
and whether the whole estimate() agrees with master (with master's cube result reused, as the cube
part is compared on its own): every field of
Result bit for bit, else which fields differ, the largest difference in fov, and whether a decision
(determined, source) changed.
"""

import argparse
import dataclasses
import importlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import hybrid  # noqa: E402

est = importlib.import_module("shot2fov.estimate")
clock = time.process_time
FIELDS = ("fov", "fov_low", "fov_high", "yaw", "pitch", "roll", "score", "segments", "per_axis", "determined",
          "source", "cubes", "profile", "note")


def timeit(fn, repeats):
    ts, out = [], None
    for _ in range(repeats):
        t = clock()
        out = fn()
        ts.append(clock() - t)
    return out, ts


def key(r):
    return None if r is None else {k: getattr(r, k) for k in FIELDS}


def diff(a, b):
    """identical, or the differences."""
    if a is None or b is None:
        return {"identical": a is None and b is None}
    ka, kb = key(a), key(b)
    out = {"identical": repr(ka) == repr(kb), "fields": [k for k in FIELDS if repr(ka[k]) != repr(kb[k])]}
    for k in ("fov", "fov_low", "fov_high", "yaw", "pitch", "roll"):
        out[k] = abs(ka[k] - kb[k])
    out["decision_changed"] = (ka["determined"], ka["source"]) != (kb["determined"], kb["source"])
    out["lines_changed"] = (ka["segments"], ka["per_axis"]) != (kb["segments"], kb["per_axis"])
    out["in_range"] = bool(ka["fov_low"] <= kb["fov"] <= ka["fov_high"])
    return out


VARIANTS = {"rs": {}, "rs_fast": {"fast": True}, "rs_trf": {"fast": True, "trf": True}, "rs_lsd": {"rust_lsd": True}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cube-repeats", type=int, default=1)
    ap.add_argument("--only")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cubes_estimate = est.cubes_mod.estimate
    rows = []
    for name, path, hud in common.items():
        if args.only and args.only not in name:
            continue
        img, mask = common.load(path, hud)
        row = {"name": name}
        # the cube part is the same Python in every variant: timed once, then its result reused
        cube, row["cubes"] = timeit(lambda: cubes_estimate(img, mask), args.cube_repeats)
        cube_rs, row["cubes_rs"] = timeit(lambda: hybrid.cubes_rs.estimate(img, mask), args.cube_repeats)
        if cube is None or cube_rs is None:
            row["cubes_identical"] = cube is None and cube_rs is None
        else:
            row["cubes_identical"] = all(np.array_equal(getattr(cube, f.name), getattr(cube_rs, f.name))
                                         for f in dataclasses.fields(cube))
            row["cubes_fov_diff"] = abs(cube.fov - cube_rs.fov)
        cube_trf, row["cubes_trf"] = timeit(lambda: hybrid.cubes_trf.estimate(img, mask), args.cube_repeats)
        if cube is not None and cube_trf is not None:
            row["cubes_trf_diff"] = {k: abs(getattr(cube, k) - getattr(cube_trf, k)) for k in ("fov", "fov_low", "fov_high", "score")}
            row["cubes_trf_same_count"] = cube.cubes == cube_trf.cubes and cube.at_bound == cube_trf.at_bound
        else:
            row["cubes_trf_diff"] = None if (cube is None) == (cube_trf is None) else "one is None"
        lines = {"master": None}
        lines["master"], row["lines_master"] = timeit(lambda: est.from_lines(img, mask), args.repeats)
        for v, kw in VARIANTS.items():
            lines[v], row["lines_" + v] = timeit(lambda: hybrid.from_lines_rs(img, mask, **kw), args.repeats)
        est.cubes_mod.estimate = lambda *a, **k: cube
        try:
            full = {"master": est.estimate(img, mask)}
            for v, kw in VARIANTS.items():
                full[v] = hybrid.estimate_rs(img, mask, **kw)
        finally:
            est.cubes_mod.estimate = cubes_estimate
        for v in VARIANTS:
            row["lines_vs_master_" + v] = diff(lines["master"], lines[v])
            row["vs_master_" + v] = diff(full["master"], full[v])
        em = full["master"]
        row["result"] = None if em is None else {"fov": float(em.fov), "determined": bool(em.determined), "source": em.source}
        rows.append(row)
        mn = lambda k: min(row[k])  # noqa: E731

        def same(v):
            d = row["vs_master_" + v]
            if d["identical"]:
                return "="
            if "fields" not in d:
                return "one is None"
            if d["fields"] == ["profile"]:
                return "profile only"
            return f"dfov {d['fov']:.1e}{' DECISION' if d['decision_changed'] else ''}"
        ctd = row["cubes_trf_diff"]
        ctd = "-" if ctd is None else (ctd if isinstance(ctd, str) else f"dfov {ctd['fov']:.0e}")
        print(f"{name:<60} cubes {mn('cubes'):6.2f} -> {mn('cubes_rs'):5.2f} [{'=' if row['cubes_identical'] else 'DIFF'}]"
              f" trf {mn('cubes_trf'):5.2f} [{ctd}]  lines {mn('lines_master'):5.2f} -> {mn('lines_rs'):5.2f} [{same('rs')}]"
              f" fast {mn('lines_rs_fast'):5.2f} [{same('rs_fast')}] trf {mn('lines_rs_trf'):5.2f} [{same('rs_trf')}]"
              f" lsd {mn('lines_rs_lsd'):5.2f} [{same('rs_lsd')}]", flush=True)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()
