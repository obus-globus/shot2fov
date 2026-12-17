"""Would a stable argsort in the coarse search (np.argsort(-coarse, kind="stable")) change any result?

usage: python rust/bench/stable_check.py verify.jsonl [--workers 3]

Takes the pictures where verify.py saw the stable and the default argsort choose different starts
(elsewhere they cannot differ), and estimates each twice with the exact backend (bit-identical to
the Python code): with numpy's default argsort, and with a stable one swapped in for the coarse
search only. Prints every picture whose Result differs in any field.
"""

import argparse
import importlib
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))


class _StableNumpy:
    """numpy, but argsort is stable (for the coarse search's np.argsort only)."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def argsort(a, *args, **kw):
        kw.setdefault("kind", "stable")
        return np.argsort(a, *args, **kw)


def _task(item):
    import cv2

    cv2.setNumThreads(1)
    from verify import _differs
    from shot2fov import kernels
    from shot2fov.cli import hud_mask

    est = importlib.import_module("shot2fov.estimate")
    kernels.set_backend(item["backend"])
    img = cv2.imread(item["path"])
    mask = hud_mask(*img.shape[:2]) if item["hud"] else None
    a = est.estimate(img, mask)
    est.np, kernels.np = _StableNumpy(), _StableNumpy()
    try:
        b = est.estimate(img, mask)
    finally:
        est.np, kernels.np = np, np
    out = {"path": item["path"], "differs": _differs(a, b)}
    if out["differs"] and a is not None and b is not None:
        out["a"] = [a.fov, a.fov_low, a.fov_high, bool(a.determined), a.source]
        out["b"] = [b.fov, b.fov_low, b.fov_high, bool(b.determined), b.source]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--backend", default="exact")
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.log.open()]
    items = [{"path": r["path"], "hud": r["rows"]["python"]["hud"] in (True, "True"), "backend": args.backend}
             for r in rows if r["ties"]]
    print(f"{len(items)} of {len(rows)} pictures have ties that a stable argsort would order differently", flush=True)
    n = 0
    with get_context("spawn").Pool(args.workers) as pool:
        for out in pool.imap_unordered(_task, items, chunksize=1):
            if out["differs"]:
                n += 1
                print(f"  {out['path'].rsplit('/', 2)[-2]}/{out['path'].rsplit('/', 1)[-1]}: {','.join(out['differs'])}"
                      + (f"  default {out['a']} | stable {out['b']}" if "a" in out else ""), flush=True)
    print(f"results that change with a stable argsort: {n} of {len(items)}")


if __name__ == "__main__":
    main()
