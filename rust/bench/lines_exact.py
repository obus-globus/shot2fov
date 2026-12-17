"""The line path of master against the bit-identical hybrid as it now is (numpy picks the Nelder-Mead
starts), timed interleaved (master, hybrid, master, hybrid, ...) in one process, with the results
compared field by field.

usage: python rust/bench/lines_exact.py [--repeats 3]
"""

import argparse
import importlib
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import hybrid  # noqa: E402
from e2e import key  # noqa: E402

est = importlib.import_module("shot2fov.estimate")
clock = time.process_time

ap = argparse.ArgumentParser()
ap.add_argument("--repeats", type=int, default=3)
args = ap.parse_args()
cv2.setNumThreads(1)
tm, tr, same = [], [], 0
for name, path, hud in common.items():
    img, mask = common.load(path, hud)
    a_t, b_t = [], []
    for _ in range(args.repeats):
        t = clock()
        a = est.from_lines(img, mask)
        a_t.append(clock() - t)
        t = clock()
        b = hybrid.from_lines_rs(img, mask)
        b_t.append(clock() - t)
    ok = repr(key(a)) == repr(key(b))
    same += ok
    tm.append(min(a_t))
    tr.append(min(b_t))
    print(f"{name:<62} master {min(a_t):5.2f}-{max(a_t):5.2f}  hybrid {min(b_t):5.2f}-{max(b_t):5.2f}  "
          f"{'identical' if ok else 'DIFFERENT'}", flush=True)
tm, tr = np.array(tm), np.array(tr)
m = tm > 0.1
print(f"sum: master {tm.sum():.1f} s, hybrid {tr.sum():.1f} s, x {tm.sum() / tr.sum():.2f}; per picture with lines "
      f"(n={m.sum()}) median x {np.median(tm[m] / tr[m]):.2f}, {np.min(tm[m] / tr[m]):.2f}-{np.max(tm[m] / tr[m]):.2f}; "
      f"identical {same}/{len(tm)}")
