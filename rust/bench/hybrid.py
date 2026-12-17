"""shot2fov.estimate with the Rust kernels in the line fit (the hybrid of PLAN.md), for measuring.

estimate_rs(image, mask, fast=False) is master's estimate(), with master's from_lines and measure
taken from their source and only these parts replaced:
- lines.refine -> s2f_kernels.refine;
- the coarse grid and Nelder-Mead for every FOV -> Lines.score_axes and Lines.nelder_mead, with numpy's
  argsort choosing the starts in between (bit-identical); with fast=True Lines.profile (one call);
- least_squares gets its residuals and 2-point Jacobian from Rust (scipy's TRF itself still runs).
fast=True uses the vectorised score (atan/exp polynomials, not bit-identical) in the profile.
rust_lsd=True also replaces OpenCV's LSD in find_segments by the pure-Rust lsdetect crate.
rust_cubes=True also gives the cube fit's least_squares (chamfer and fine stage) its residuals and
2-point Jacobian from Rust; the cube search, association and scipy's TRF stay Python.
trf=True: least_squares itself in Rust too (trf.rs, scipy's TRF ported; not bit-identical), for the
lines and, with rust_cubes, the cubes.
Join, probability: unchanged Python.
"""

import importlib
import inspect
import textwrap
import types

import numpy as np
import s2f_kernels as rk

est = importlib.import_module("shot2fov.estimate")

PROFILE_PY = """    profile = []
    for fov in np.arange(fov_range[0], fov_range[1] + 1e-9, 2.0):
        f = f_of(fov, h)
        coarse = L.score_axes(grid, f, sigma=2 * COARSE)
        best = None
        for k in np.argsort(-coarse)[:3]:
            x0 = np.array([gy[k], gp[k]])
            r = minimize(lambda x: -float(L.score(x[0], x[1], f)[0]), x0, method="Nelder-Mead",
                         options={"xatol": 2e-4, "fatol": 1e-7, "initial_simplex": [x0, x0 + [0.01, 0], x0 + [0, 0.01]]})
            if best is None or -r.fun > best[2]:
                best = (float(r.x[0]), float(r.x[1]), float(-r.fun))
        profile.append((float(fov), *best))
    pf = np.array(profile)
"""
PROFILE_RS = """    R = _rk.Lines(L.m, L.u, L.sd, L.w)
    fovs = np.arange(fov_range[0], fov_range[1] + 1e-9, 2.0)
    fs = np.array([f_of(v, h) for v in fovs])
    if _FAST:
        pf = np.column_stack([fovs, R.profile(grid, gy, gp, fs, 2 * COARSE, COARSE, True)])
    else:  # numpy chooses the three starts, as on master: its argsort breaks ties its own way
        rows = []
        for f in fs:
            k = np.argsort(-R.score_axes(grid, f, 2 * COARSE))[:3]
            nm = R.nelder_mead(np.column_stack([gy[k], gp[k]]), f, COARSE)
            rows.append(nm[int(np.argmax(nm[:, 2]))])
        pf = np.column_stack([fovs, np.array(rows)])
    profile = [tuple(float(v) for v in p) for p in pf]
"""
LSQ_PY = "sol = least_squares(lambda x: L.residuals(x)[0], x0, "
LSQ_RS = "sol = least_squares(R.fun, x0, jac=lambda x: R.jac(x, lower, upper), "
ROLL_PY = "rolled = least_squares(lambda x: L.residuals(x)[0], np.clip("
ROLL_RS = "rolled = least_squares(R.fun, jac=lambda x: R.jac(x, lo4, hi4), x0=np.clip("
# trf: least_squares itself in Rust (trf.rs)
LSQ_TRF = "sol = _lsq(R, x0, "
ROLL_TRF = "rolled = _lsq(R, np.clip("


def _lsq(R, x0, loss, f_scale, x_scale, bounds, max_nfev=None, fine=None, workers=None):
    """least_squares in Rust, for Lines (fine None) or Cubes; returns what shot2fov uses of the result."""
    args = (np.asarray(x0, float).tolist(), np.asarray(bounds[0], float).tolist(), np.asarray(bounds[1], float).tolist(),
            np.asarray(x_scale, float).tolist(), loss, f_scale)
    out = R.least_squares(*args, max_nfev=max_nfev) if fine is None else R.least_squares(*args, fine, max_nfev=max_nfev)
    x, cost, fun, jac, nfev = out
    return types.SimpleNamespace(x=x, cost=cost, fun=fun, jac=jac, nfev=nfev)


LSD_CV = "lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(img)[0]"
LSD_RS = "lines = _rk.lsd(np.ascontiguousarray(img), 0.8).astype(np.float32)"


def _find_segments_rs():
    ns = dict(vars(importlib.import_module("shot2fov.lines")))
    ns["_rk"] = rk
    src = textwrap.dedent(inspect.getsource(ns["find_segments"]))
    assert src.count(LSD_CV) == 1
    exec(src.replace(LSD_CV, LSD_RS), ns)
    return ns["find_segments"]


CH_PY = ["coarse = _PerCube(_chamfer, blobs)",
         "x = least_squares(coarse, x, loss=\"soft_l1\", f_scale=2.0, bounds=(lower, upper), workers=coarse.map,",
         "fine = _PerCube(_residuals, blobs, _by_edge(blobs, assoc))",
         "sol = least_squares(fine, x, loss=\"soft_l1\", f_scale=3.0, workers=fine.map,"]
CH_RS = ["coarse = _rk.Cubes(_rk_blobs(blobs))",
         "x = least_squares(coarse.chamfer, x, jac=lambda x: coarse.jac(x, lower, upper, False), loss=\"soft_l1\", f_scale=2.0, bounds=(lower, upper),",
         "fine = coarse; fine.set_assoc([np.asarray(a, np.int64) for a in assoc])",
         "sol = least_squares(fine.fine, x, jac=lambda x: fine.jac(x, lower, upper, True), loss=\"soft_l1\", f_scale=3.0,"]


CH_TRF = ["coarse = _rk.Cubes(_rk_blobs(blobs))",
          "x = _lsq(coarse, x, fine=False, loss=\"soft_l1\", f_scale=2.0, bounds=(lower, upper),",
          "fine = coarse; fine.set_assoc([np.asarray(a, np.int64) for a in assoc])",
          "sol = _lsq(fine, x, fine=True, loss=\"soft_l1\", f_scale=3.0,"]


def _rk_blobs(blobs):
    return [(np.ascontiguousarray(b.points, np.float64), np.sqrt(b.weights).astype(np.float64),
             np.asarray(b.sample, np.int64), np.ascontiguousarray(b.dist, np.float32), np.asarray(b.dist_origin, np.float64))
            for b in blobs]


def _cubes_rs(trf=False):
    cubes = importlib.import_module("shot2fov.cubes")
    ns = dict(vars(cubes))
    ns.update(_rk=rk, _rk_blobs=_rk_blobs, _lsq=_lsq)
    src = textwrap.dedent(inspect.getsource(cubes._fit))
    for old, new in zip(CH_PY, CH_TRF if trf else CH_RS):
        assert src.count(old) == 1, f"master's cubes._fit changed near: {old}"
        src = src.replace(old, new)
    exec(src, ns)
    exec(textwrap.dedent(inspect.getsource(cubes.fit)), ns)
    exec(textwrap.dedent(inspect.getsource(cubes.estimate)), ns)
    return types.SimpleNamespace(estimate=ns["estimate"], project=cubes.project, TARGET_HSV=cubes.TARGET_HSV)


def _build(fast, rust_lsd=False, rust_cubes=False, trf=False):
    ns = dict(vars(est))
    ns.update(_rk=rk, _FAST=fast, _lsq=_lsq, refine=lambda gray, seg: rk.refine(np.ascontiguousarray(gray), seg))
    if rust_lsd:
        ns["find_segments"] = _find_segments_rs()
    if rust_cubes:
        ns["cubes_mod"] = _cubes_rs(trf)
    src = textwrap.dedent(inspect.getsource(est.from_lines))
    for old, new in ((PROFILE_PY, PROFILE_RS), (LSQ_PY, LSQ_TRF if trf else LSQ_RS), (ROLL_PY, ROLL_TRF if trf else ROLL_RS)):
        assert src.count(old) == 1, f"master's from_lines changed near: {old[:60]}"
        src = src.replace(old, new)
    exec(textwrap.dedent(inspect.getsource(est.measure)), ns)
    exec(src, ns)
    exec(textwrap.dedent(inspect.getsource(est.estimate)), ns)
    return ns["estimate"], ns["from_lines"]


_built = {}
cubes_rs = _cubes_rs()
cubes_trf = _cubes_rs(trf=True)


def _get(*key):
    if key not in _built:
        _built[key] = _build(*key)
    return _built[key]


def estimate_rs(image, mask=None, fast=False, rust_lsd=False, rust_cubes=False, trf=False, **kw):
    return _get(fast, rust_lsd, rust_cubes, trf)[0](image, mask, **kw)


def from_lines_rs(image, mask=None, fast=False, rust_lsd=False, trf=False, **kw):
    return _get(fast, rust_lsd, False, trf)[1](image, mask, **kw)
