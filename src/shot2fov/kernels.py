"""Optional Rust kernels for the slow inner loops (the shot2fov_kernels extension, built from rust/kernels).

Three backends:
- "python": the numpy/scipy code in lines.py, estimate.py and cubes.py, always available.
- "exact": Rust for the edge measurement (refine), the coarse search over yaw, pitch and FOV, and the
  residuals and Jacobians of the line and cube fits; scipy's least_squares still drives the fits.
  Every result is bit-identical to "python" (the arithmetic is done in numpy's order and precision).
- "fast": as "exact", plus a vectorised score in the coarse search and least_squares itself in Rust.
  Several times faster again, but not bit-identical: answers move by about 1e-7 degrees.

The default is "exact" when the extension can be imported, else "python". SHOT2FOV_KERNELS=python,
exact or fast forces one (exact and fast fail if the extension is missing); set_backend does the
same from Python, for this process only.

The extension also holds the ELSED line detector (elsed), which has no Python twin; lines.py uses it
when asked to (SHOT2FOV_DETECTOR=elsed or both), with any backend.
"""

import os
from types import SimpleNamespace

import numpy as np

try:
    import shot2fov_kernels as _rk
except ImportError:  # not built: the Python code is used
    _rk = None

BACKENDS = ("python", "exact", "fast")
backend = "python"


def set_backend(name=None):
    """Choose the backend: python, exact, fast, or None for the default (exact if the extension is
    there, else python)."""
    global backend
    if name in (None, "", "auto"):
        backend = "exact" if _rk is not None else "python"
        return backend
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}, use one of {', '.join(BACKENDS)}")
    if name != "python" and _rk is None:
        raise ImportError(f"backend {name!r} needs the Rust extension shot2fov_kernels (see README)")
    backend = name
    return backend


set_backend(os.environ.get("SHOT2FOV_KERNELS"))


def has_elsed():
    """Whether the extension has the ELSED line detector (lines.set_detector). It has no Python
    twin, so it is used whatever the backend."""
    return _rk is not None and hasattr(_rk, "elsed")


def elsed(img):
    """ELSED's segments (n, 4) of an 8-bit grey picture already blurred, as float32 rows (x0, y0, x1, y1)."""
    return _rk.elsed(np.ascontiguousarray(img, dtype=np.uint8))[0]


def refine(gray, seg):
    """lines.refine in Rust (8-bit pictures only; None means: use the Python code)."""
    if gray.dtype != np.uint8 or gray.ndim != 2:
        return None
    return _rk.refine(np.ascontiguousarray(gray), np.ascontiguousarray(seg, dtype=np.float64))


def lines(L):
    """The Rust counterpart of an estimate.Lines."""
    return _rk.Lines(L.m, L.u, L.sd, L.w)


def profile(R, grid, gy, gp, fs, sigma_coarse, sigma):
    """For every focal length in fs, the best (yaw, pitch, score) of Nelder-Mead from the three best
    points of the coarse grid, as from_lines works it out. In "exact", numpy's argsort chooses the
    three, as in the Python code (it orders tied scores its own way)."""
    if backend == "fast":
        return R.profile(grid, gy, gp, fs, sigma_coarse, sigma, True)
    rows = []
    for f in fs:
        k = np.argsort(-R.score_axes(grid, f, sigma_coarse))[:3]
        nm = R.nelder_mead(np.column_stack([gy[k], gp[k]]), f, sigma)
        best = None
        for row in nm:
            if best is None or row[2] > best[2]:
                best = row
        rows.append(best)
    return np.array(rows)


def _rust_lsq(obj, x0, bounds, x_scale, loss, f_scale, max_nfev=None, fine=None):
    args = ([float(v) for v in x0], [float(v) for v in bounds[0]], [float(v) for v in bounds[1]],
            [float(v) for v in x_scale], loss, float(f_scale))
    out = obj.least_squares(*args, max_nfev=max_nfev) if fine is None else obj.least_squares(*args, fine, max_nfev=max_nfev)
    x, cost, fun, jac, nfev, status = out
    return SimpleNamespace(x=x, cost=cost, fun=fun, jac=jac, nfev=nfev, status=status)


def least_squares_lines(R, x0, bounds, x_scale, loss, f_scale):
    """least_squares on the line residuals: scipy's with residuals and Jacobian from Rust ("exact"),
    or all in Rust ("fast")."""
    if backend == "fast":
        return _rust_lsq(R, x0, bounds, x_scale, loss, f_scale)
    from scipy.optimize import least_squares

    lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    return least_squares(R.fun, x0, jac=lambda x: R.jac(x, lo, hi), loss=loss, f_scale=f_scale, x_scale=x_scale,
                         bounds=bounds)


def cubes(blobs):
    """The Rust counterpart of the blobs of one cube fit (their edge points, weights, distance maps)."""
    return _rk.Cubes([(np.ascontiguousarray(b.points, np.float64), np.sqrt(b.weights).astype(np.float64),
                       np.asarray(b.sample, np.int64), np.ascontiguousarray(b.dist, np.float32),
                       np.asarray(b.dist_origin, np.float64)) for b in blobs])


def least_squares_cubes(C, fine, x0, bounds, x_scale, loss, f_scale, max_nfev):
    """least_squares on the cube residuals: the chamfer stage (fine False) or the fine one (after
    C.set_assoc); scipy's with residuals and Jacobian from Rust ("exact"), or all in Rust ("fast")."""
    if backend == "fast":
        return _rust_lsq(C, x0, bounds, x_scale, loss, f_scale, max_nfev, fine)
    from scipy.optimize import least_squares

    lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    return least_squares(C.fine if fine else C.chamfer, x0, jac=lambda x: C.jac(x, lo, hi, fine), loss=loss,
                         f_scale=f_scale, x_scale=x_scale, bounds=bounds, max_nfev=max_nfev)
