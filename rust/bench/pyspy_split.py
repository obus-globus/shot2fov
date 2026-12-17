"""Where py-spy's native samples of master end: in the Python interpreter, or in numpy's, OpenCV's,
BLAS's or libm's C code; overall and per stage.

usage: python rust/bench/pyspy_split.py pyspy_raw.txt
(from: py-spy record --native --format raw -o pyspy_raw.txt -- python rust/bench/run_all.py)

The leaf frame (where the CPU was) is classified by its library. "interpreter" is the python3.14
binary itself: bytecode evaluation, object allocation, reference counting, calls into C. "libc" is
mostly malloc/free/memcpy on behalf of both. A stage is the innermost shot2fov or scipy function on
the stack that is in STAGES.
"""

import re
import sys
from collections import Counter, defaultdict

LIBS = [("interpreter", r"\(python3\.\d+\)$"), ("numpy C", r"_multiarray_umath|_umath_linalg|numpy/"),
        ("libc (malloc, memcpy)", r"libc\.so"), ("libm", r"libm\.so"), ("BLAS/LAPACK", r"openblas|libgfortran|scipy/linalg"),
        ("OpenCV", r"cv2"), ("scipy C", r"scipy/"), ("Python (no native leaf)", r"\.py:\d+\)$")]
STAGES = [("cube fine residuals", "_residuals (shot2fov/cubes.py"), ("cube chamfer residuals", "_chamfer (shot2fov/cubes.py"),
          ("cube search (_iou, _start)", "_iou (shot2fov/cubes.py"), ("cube search (_iou, _start)", "_start (shot2fov/cubes.py"),
          ("line score (grid and NM)", "score_axes (shot2fov/estimate.py"), ("line residuals", "residuals (shot2fov/estimate.py"),
          ("refine", "refine (shot2fov/lines.py"), ("join", "join (shot2fov/lines.py"),
          ("find_segments", "find_segments (shot2fov/lines.py"),
          ("scipy Nelder-Mead", "_minimize_neldermead"), ("scipy TRF", "trf_bounds (scipy"), ("scipy TRF", "least_squares (scipy"),
          ("cube blobs and edge points", "find_blobs"), ("cube blobs and edge points", "edge_points (shot2fov/cubes.py")]


def lib_of(frame):
    for name, pat in LIBS:
        if re.search(pat, frame):
            return name
    return "other"


def main():
    tot = Counter()
    per = defaultdict(Counter)
    for line in open(sys.argv[1]):
        stack, _, n = line.rstrip().rpartition(" ")
        if not n.isdigit():
            continue
        n = int(n)
        frames = stack.split(";")
        if "run_all.py" not in frames[0]:
            continue
        lib = lib_of(frames[-1])
        stage = "other"
        for f in reversed(frames):
            hit = next((s for s, key in STAGES if key in f), None)
            if hit:
                stage = hit
                break
        tot[lib] += n
        per[stage][lib] += n
    s = sum(tot.values())
    cols = [n for n, _ in LIBS] + ["other"]
    cols = [c for c in cols if tot[c] / s >= 0.001]
    print(f"{'stage':<30} {'share':>6}  " + "  ".join(f"{c[:12]:>12}" for c in cols))
    for stage, c in sorted(per.items(), key=lambda t: -sum(t[1].values())):
        k = sum(c.values())
        print(f"{stage:<30} {k / s:6.1%}  " + "  ".join(f"{c[x] / k:12.0%}" for x in cols))
    print(f"{'all':<30} {1:6.0%}  " + "  ".join(f"{tot[x] / s:12.0%}" for x in cols))
    print(f"samples: {s}")


if __name__ == "__main__":
    main()
