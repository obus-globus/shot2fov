"""Table from kernels.py's JSON: per kernel, the summed CPU time of Python and Rust (minimum of the
repeats per picture), the factor, its range over the pictures, and the agreement.

usage: python rust/bench/summarise_kernels.py kernels.json
"""

import json
import sys

import numpy as np

rows = [r for r in json.load(open(sys.argv[1])) if "profile_py" in r]
pairs = [("refine", "refine_py", "refine_rs"), ("coarse grid, one FOV", "grid_py", "grid_rs"),
         ("grid + Nelder-Mead, all FOVs (exact)", "profile_py", "profile_rs"),
         ("grid + Nelder-Mead, all FOVs (fast score)", "profile_py", "profile_fast"),
         ("least_squares, Rust residuals+Jacobian", "lsq_py", "lsq_rs"), ("least_squares, Rust TRF", "lsq_py", "lsq_trf")]
print(f"{len(rows)} pictures with enough lines")
print(f"{'kernel':<44} {'Python s':>9} {'Rust s':>8} {'x':>6} {'x per picture':>16}")
for name, a, b in pairs:
    pa = np.array([min(r[a]) for r in rows])
    pb = np.array([min(r[b]) for r in rows])
    x = pa / pb
    print(f"{name:<44} {pa.sum():9.3f} {pb.sum():8.3f} {pa.sum() / pb.sum():6.1f} {x.min():7.1f} - {x.max():5.1f}")
ref = sum(r.get("refine_same_shape", False) and r.get("refine_points_maxdiff", 1) == 0 and r.get("refine_weights_maxdiff", 1) == 0
          for r in rows)
print(f"refine bit-identical: {ref}/{len(rows)}")
print(f"grid bit-identical: {sum(r['grid_identical'] for r in rows)}/{len(rows)}")
print(f"profile (Rust picks the starts, stable order) bit-identical: {sum(r['profile_identical'] for r in rows)}/{len(rows)}; "
      f"largest difference otherwise (yaw, pitch, score): {np.max([r['profile_maxdiff'] for r in rows], 0)}")
print(f"profile fast: largest difference (yaw, pitch, score): {np.max([r['profile_fast_maxdiff'] for r in rows], 0)}")
print(f"least_squares with Rust residuals+Jacobian bit-identical (x and jac): {sum(r['lsq_identical'] for r in rows)}/{len(rows)}")
print(f"least_squares Rust TRF: largest |dx| over all starts {max(r['lsq_trf_x_maxdiff'] for r in rows):.2g}")
