"""The Rust ELSED (rust/kernels/src/elsed.rs) against a build of the original C++ (pyelsed).

usage: python rust/bench/elsed_check.py DIR [DIR ...] [--every 5] [--frames FRAMES_DIR ...] [--out OUT.jsonl]

SHOT2FOV_ELSED_REF: the directory holding the pyelsed extension module built from
https://github.com/iago-suarez/ELSED (its setup.py, or g++ on src/*.cpp against OpenCV core and imgproc).

Every --every-th picture of each DIR (picture sets with a manifest.json, as for tools/eval_shots.py),
and every PNG in each FRAMES_DIR, as grey and as the contrast-raised copy lines.py gives ELSED. Three
comparisons per picture:
- core: the same blurred picture to both (pyelsed with sigma=0 does not blur); segments and salience
  must be equal to the bit;
- full: pyelsed blurring by itself (cv::GaussianBlur 7x7, sigma 1, in the OpenCV it was built
  against) and the Rust on cv2.GaussianBlur of the same picture, as lines.py does it;
- time: per picture, the original and the Rust (detection only, one thread).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.environ.get("SHOT2FOV_ELSED_REF", "."))
import pyelsed  # noqa: E402
import shot2fov_kernels as rk  # noqa: E402

from shot2fov import lines  # noqa: E402


def compare(a, b):
    """(equal to the bit, rows in a, rows in b, rows of a with an equal row in b)."""
    (sa, wa), (sb, wb) = a, b
    sa, sb = sa.reshape(-1, 4), sb.reshape(-1, 4)
    same = sa.shape == sb.shape and np.array_equal(sa, sb) and np.array_equal(wa, wb)
    rows_b = {r.tobytes() for r in sb}
    return same, len(sa), len(sb), sum(r.tobytes() in rows_b for r in sa)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="*", type=Path)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--frames", type=Path, action="append", default=[])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    paths = []
    for d in a.dirs:
        man = json.loads((d / "manifest.json").read_text())
        paths += [str(d / o["file"]) for o in man[::a.every]]
    for f in a.frames:
        paths += sorted(str(p) for p in f.glob("*.png"))
    out = open(a.out, "w") if a.out else None
    tot = {k: [0, 0, 0, 0] for k in ("core_grey", "core_clahe", "full_clahe")}
    t_ref, t_rs = [], []
    for p in paths:
        grey = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        clahe = lines.contrast(grey)
        row = {"picture": p}
        for name, img in (("grey", grey), ("clahe", clahe)):
            blur = cv2.GaussianBlur(img, (7, 7), 1.0)
            ref = pyelsed.detect(blur, sigma=0)
            t0 = time.process_time()
            mine = rk.elsed(blur)
            t1 = time.process_time()
            res = compare(ref, mine)
            row[f"core_{name}"] = res
            tot[f"core_{name}"] = [t + int(v) for t, v in zip(tot[f"core_{name}"], res)]
            if name == "clahe":
                t2 = time.process_time()
                full = pyelsed.detect(img, sigma=1)
                t3 = time.process_time()
                res = compare(full, mine)
                row["full_clahe"] = res
                tot["full_clahe"] = [t + int(v) for t, v in zip(tot["full_clahe"], res)]
                t_ref.append(t3 - t2)
                t_rs.append(t1 - t0)
        if out:
            out.write(json.dumps(row) + "\n")
    n = len(paths)
    print(f"{n} pictures")
    for k, (same, na, nb, matched) in tot.items():
        print(f"{k:<12} identical pictures {same}/{n}  segments: reference {na}, Rust {nb}, "
              f"reference rows found in Rust {matched} ({matched / max(na, 1):.4%})")
    print(f"time per picture (CPU, s): reference median {np.median(t_ref):.4f} (blur included), "
          f"Rust median {np.median(t_rs):.4f} (blur not included)")


if __name__ == "__main__":
    main()
