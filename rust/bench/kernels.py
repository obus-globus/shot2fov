"""Rust kernels against the Python stages they replace, on the fixed inputs (common.py): agreement and
CPU time, single process.

usage: python rust/bench/kernels.py [--repeats 5] [--only NAME] [--json out.json]

Per picture and kernel: the CPU time of the Python stage and of the Rust kernel (min and max over the
repeats, time.process_time), and how far the outputs differ:
- refine: same number of pieces, same points and weights (max abs difference);
- profile (coarse grid + Nelder-Mead for every FOV): max abs difference of yaw, pitch, score;
- least_squares (3 parameters, from every start, and the roll fit): scipy's least_squares with the
  residuals and the 2-point Jacobian from Rust instead of Python; max abs difference of the solution;
  and least_squares itself in Rust (trf.rs);
- the profile with the vectorised score (fast).
"""

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares, minimize

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

import shot2fov_kernels as rk  # noqa: E402
from shot2fov import kernels as _backend  # noqa: E402
from shot2fov import lines as ln  # noqa: E402
from shot2fov.geometry import axes_in_camera, f_of  # noqa: E402

est = importlib.import_module("shot2fov.estimate")
_backend.set_backend("python")  # the Python side of every comparison is the Python code
clock = time.process_time


def timeit(fn, repeats):
    ts, out = [], None
    for _ in range(repeats):
        t = clock()
        out = fn()
        ts.append(clock() - t)
    return out, ts


def grid():
    gy, gp = np.meshgrid(np.radians(np.arange(0, 90, 2.5)), np.radians(np.arange(-87.5, 88, 2.5)), indexing="ij")
    gy, gp = gy.ravel(), gp.ravel()
    return gy, gp, axes_in_camera(gy, gp)


def profile_py(L, h, gy, gp, g, fov_range=(20.0, 140.0)):
    """from_lines' coarse search, as on master."""
    prof = []
    for fov in np.arange(fov_range[0], fov_range[1] + 1e-9, 2.0):
        f = f_of(fov, h)
        coarse = L.score_axes(g, f, sigma=2 * est.COARSE)
        best = None
        for k in np.argsort(-coarse)[:3]:
            x0 = np.array([gy[k], gp[k]])
            r = minimize(lambda x: -float(L.score(x[0], x[1], f)[0]), x0, method="Nelder-Mead",
                         options={"xatol": 2e-4, "fatol": 1e-7, "initial_simplex": [x0, x0 + [0.01, 0], x0 + [0, 0.01]]})
            if best is None or -r.fun > best[2]:
                best = (float(r.x[0]), float(r.x[1]), float(-r.fun))
        prof.append((float(fov), *best))
    return np.array(prof)


def profile_rs(R, h, gy, gp, g, fov_range=(20.0, 140.0)):
    fovs = np.arange(fov_range[0], fov_range[1] + 1e-9, 2.0)
    fs = np.array([f_of(fov, h) for fov in fovs])
    out = R.profile(g, gy, gp, fs, 2 * est.COARSE, est.COARSE)
    return np.column_stack([fovs, out])


def fits_trf(pf, h, R, fov_range=(20.0, 140.0)):
    """The same fits with least_squares itself in Rust (trf.rs)."""
    lim = np.log([f_of(fov_range[1], h), f_of(fov_range[0], h)])
    lower, upper = np.array([-10, -np.pi / 2, lim[0] - 0.02]), np.array([10, np.pi / 2, lim[1] + 0.02])
    sols = []
    for k in range(0, len(pf), 4):
        k = k + int(np.argmax(pf[k:k + 4, 3]))
        x0 = np.clip([pf[k, 1], pf[k, 2], np.log(f_of(pf[k, 0], h))], lower + 1e-4, upper - 1e-4)
        sols.append(R.least_squares(list(x0), list(lower), list(upper), [0.01] * 3, "cauchy", 3.0))
    best = min(sols, key=lambda s: s[1])
    lo4, hi4 = np.append(lower, -est.ROLL_MAX), np.append(upper, est.ROLL_MAX)
    x0 = np.clip(np.append(best[0], 0.0), lo4 + 1e-4, hi4 - 1e-4)
    return sols + [R.least_squares(list(x0), list(lo4), list(hi4), [0.01] * 4, "cauchy", 3.0)]


def fits(pf, h, fun, jac, fov_range=(20.0, 140.0)):
    """from_lines' least_squares from every 4th FOV, and the roll fit from the best, as on master
    (fun, jac: residual function and jacobian ('2-point' or a callable taking x))."""
    lim = np.log([f_of(fov_range[1], h), f_of(fov_range[0], h)])
    lower, upper = np.array([-10, -np.pi / 2, lim[0] - 0.02]), np.array([10, np.pi / 2, lim[1] + 0.02])
    sols = []
    for k in range(0, len(pf), 4):
        k = k + int(np.argmax(pf[k:k + 4, 3]))
        x0 = np.clip([pf[k, 1], pf[k, 2], np.log(f_of(pf[k, 0], h))], lower + 1e-4, upper - 1e-4)
        j = jac if jac == "2-point" else (lambda x, lo=lower, hi=upper: jac(x, lo, hi))
        sols.append(least_squares(fun, x0, jac=j, loss="cauchy", f_scale=3.0, x_scale=[0.01, 0.01, 0.01],
                                  bounds=(lower, upper)))
    best = min(sols, key=lambda s: s.cost)
    lo4, hi4 = np.append(lower, -est.ROLL_MAX), np.append(upper, est.ROLL_MAX)
    j = jac if jac == "2-point" else (lambda x: jac(x, lo4, hi4))
    rolled = least_squares(fun, np.clip(np.append(best.x, 0.0), lo4 + 1e-4, hi4 - 1e-4), jac=j,
                           loss="cauchy", f_scale=3.0, x_scale=[0.01] * 4, bounds=(lo4, hi4))
    return sols + [rolled]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--only")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    gy, gp, g = grid()
    rows = []
    for name, path, hud in common.items():
        if args.only and args.only not in name:
            continue
        img, mask = common.load(path, hud)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        row = {"name": name}
        seg = ln.find_segments(gray, mask)
        # refine
        mp, row["refine_py"] = timeit(lambda: ln.refine(gray, seg), args.repeats)
        mr, row["refine_rs"] = timeit(lambda: rk.refine(gray, seg), args.repeats)
        row["refine_pieces"] = (len(mp), len(mr))
        same = len(mp) == len(mr) and all(len(a[1]) == len(b[1]) for a, b in zip(mp, mr))
        row["refine_same_shape"] = same
        if same:
            row["refine_points_maxdiff"] = max((float(np.abs(a[0] - b[0]).max()) for a, b in zip(mp, mr)), default=0.0)
            row["refine_weights_maxdiff"] = max((float(np.abs(a[1] - b[1]).max()) for a, b in zip(mp, mr)), default=0.0)
            row["refine_weights_dtype"] = (str(mp[0][1].dtype), str(mr[0][1].dtype)) if mp else None
        # the lines, from Python's refine (as master)
        lines = ln.join(mp, w, h)
        keep = [x for x in lines if np.isfinite(x.sd) and x.sd < np.radians(1.0)
                and min(abs(x.u[0]), abs(x.u[1])) > np.sin(max(est.LEVEL, 3 * x.sd))]
        row["lines"] = len(keep)
        if len(keep) < 6:
            rows.append(row)
            print(name, "too few lines", flush=True)
            continue
        L = est.Lines(keep)
        R = rk.Lines(L.m, L.u, L.sd, L.w)
        # the coarse grid alone
        sc_py, row["grid_py"] = timeit(lambda: L.score_axes(g, f_of(70.0, h), sigma=2 * est.COARSE), args.repeats)
        sc_rs, row["grid_rs"] = timeit(lambda: R.score_axes(g, f_of(70.0, h), 2 * est.COARSE), args.repeats)
        row["grid_maxdiff"] = float(np.abs(sc_py - sc_rs).max())
        row["grid_identical"] = bool(np.array_equal(sc_py, sc_rs))
        # coarse grid + Nelder-Mead for every FOV
        pf_py, row["profile_py"] = timeit(lambda: profile_py(L, h, gy, gp, g), max(1, args.repeats // 2))
        pf_rs, row["profile_rs"] = timeit(lambda: profile_rs(R, h, gy, gp, g), args.repeats)
        row["profile_maxdiff"] = [float(v) for v in np.abs(pf_py - pf_rs).max(0)[1:]]
        row["profile_identical"] = bool(np.array_equal(pf_py, pf_rs))
        # least_squares, from master's profile
        s_py, row["lsq_py"] = timeit(lambda: fits(pf_py, h, lambda x: L.residuals(x)[0], "2-point"), max(1, args.repeats // 2))
        s_rs, row["lsq_rs"] = timeit(lambda: fits(pf_py, h, R.fun, R.jac), args.repeats)
        row["lsq_x_maxdiff"] = max(float(np.abs(a.x - b.x).max()) for a, b in zip(s_py, s_rs))
        row["lsq_identical"] = all(np.array_equal(a.x, b.x) and np.array_equal(a.jac, b.jac) for a, b in zip(s_py, s_rs))
        row["lsq_nfev"] = sum(s.nfev for s in s_py)
        s_trf, row["lsq_trf"] = timeit(lambda: fits_trf(pf_py, h, R), args.repeats)
        row["lsq_trf_x_maxdiff"] = max(float(np.abs(a.x - b[0]).max()) for a, b in zip(s_py, s_trf))
        # the coarse search with the vectorised score
        pf_fast, row["profile_fast"] = timeit(lambda: np.column_stack([pf_py[:, 0], R.profile(
            g, gy, gp, np.array([f_of(v, h) for v in pf_py[:, 0]]), 2 * est.COARSE, est.COARSE, True)]), args.repeats)
        row["profile_fast_maxdiff"] = [float(v) for v in np.abs(pf_py - pf_fast).max(0)[1:]]
        rows.append(row)
        print(f"{name:<62} refine {min(row['refine_py']):.3f}/{min(row['refine_rs']):.4f} {'=' if same and row['refine_points_maxdiff'] == 0 else '~'}"
              f"  grid {min(row['grid_py']) * 1e3:.2f}/{min(row['grid_rs']) * 1e3:.2f} ms {'=' if row['grid_identical'] else row['grid_maxdiff']}"
              f"  profile {min(row['profile_py']):.3f}/{min(row['profile_rs']):.4f} {'=' if row['profile_identical'] else row['profile_maxdiff']}"
              f"  lsq {min(row['lsq_py']):.3f}/{min(row['lsq_rs']):.3f} {'=' if row['lsq_identical'] else row['lsq_x_maxdiff']}"
              f" trf {min(row['lsq_trf']):.4f} dx {row['lsq_trf_x_maxdiff']:.0e}  profile fast {min(row['profile_fast']):.3f}",
              flush=True)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()
