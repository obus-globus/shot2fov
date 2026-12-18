"""Compare evaluation runs picture by picture: the first CSV against each of the others.

usage: uv run python tools/compare_runs.py BASE.csv OTHER.csv [...] [--wrong 0.5] [--list]

The CSVs are written by tools/eval_shots.py (pictures, by set and file name) or tools/eval_frames.py (video
frames, by name and frame); runs are compared on the pictures they all have. Per group (all; for
screenshots the parent directory of the sets, the scene and how far the view is off a block axis; for frames the part of the name after
its first word, the bitrate in the bitrate test, and the scene) and run:

- answered: share of pictures with a determined answer; median, 90th percentile and worst |error|
  of those, and how often the truth lies in the stated range;
- gained / lost: answered by this run and not the first, and the other way round;
- wrong: answered with the truth outside the range and an error of more than --wrong degrees, and
  of those how many the first run did not have (new);
- CPU seconds per picture (median, mean), if the CSV has them;
- for frames, the combined answer of each video (probability.combine_frames, as shot2fov does for
  a video): median and worst |error| of the measured setting over the videos, and in how many the
  truth lies inside its 95 % interval.

--list prints every new wrong answer, and every gained and lost picture with both runs' answers.
"""

import argparse
import csv
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _f(v):
    return float(v) if v not in ("", None) else np.nan


def _view(yaw, pitch):
    """How far the view is off the nearest block axis, as a bin of degrees."""
    y, p = np.radians(yaw), np.radians(pitch)
    off = np.degrees(np.arccos(min(1.0, np.abs([np.cos(p) * np.sin(y), np.sin(p), np.cos(p) * np.cos(y)]).max())))
    return next(f"{lo:02d}-{hi} deg off" for lo, hi in ((0, 3), (3, 12), (12, 25), (25, 90)) if off < hi)


def load(path):
    """{key: row} with true, fov, low, high, det, secs, video, top, scene."""
    out = {}
    for r in csv.DictReader(open(path)):
        if "path" in r:
            key, video = "/".join(Path(r["path"]).parts[-2:]), ""  # set/file, wherever the data was
            row = dict(true=_f(r["true"]), fov=_f(r["fov"]), low=_f(r["low"]), high=_f(r["high"]),
                       det=r["determined"] == "True", top=Path(r["path"]).parent.parent.name, scene=r["scene"],
                       view=_view(_f(r["yaw"]), _f(r["pitch"])))
        else:
            key, video = f"{r['name']}#{r['frame']}", r["name"]
            row = dict(true=_f(r["true_fov"]), fov=_f(r["fov"]), low=_f(r["fov_low"]), high=_f(r["fov_high"]),
                       det=_f(r["determined"]) > 0.5, top=(r["name"].split(" ", 1) + [""])[1],
                       scene=re.match(r"[a-z]*", r["name"]).group(0), view="")
        row["video"] = video
        row["secs"] = _f(r.get("secs"))
        out[key] = row
    return out


class Run:
    def __init__(self, rows, keys):
        def col(k):
            return np.array([rows[key][k] for key in keys])

        self.true, self.fov, self.low, self.high = col("true"), col("fov"), col("low"), col("high")
        self.det, self.secs = col("det").astype(bool), col("secs").astype(float)
        self.video, self.top, self.scene, self.view = col("video"), col("top"), col("scene"), col("view")
        self.err = np.abs(self.fov - self.true)
        with np.errstate(invalid="ignore"):
            self.inside = (self.true >= self.low) & (self.true <= self.high)

    def wrong(self, limit):
        with np.errstate(invalid="ignore"):
            return self.det & ~self.inside & (self.err > limit)


def combined(r, sel):
    """Per video among sel: |error| of the combined setting and whether the truth is in its 95 % interval."""
    from shot2fov.probability import combine_frames

    out = []
    for v in dict.fromkeys(r.video[sel]):
        k = np.flatnonzero(sel & (r.video == v))
        res = [SimpleNamespace(fov=r.fov[i], fov_low=r.low[i], fov_high=r.high[i], determined=bool(r.det[i]))
               if np.isfinite(r.fov[i]) else None for i in k]
        b = combine_frames(res).base
        t = r.true[k[0]]
        out.append((abs(b.fov - t), b.low <= t <= b.high))
    return out


def _q(x, q):
    return np.quantile(x, q) if len(x) else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csvs", nargs="+", type=Path)
    ap.add_argument("--wrong", type=float, default=0.5)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    loaded = [load(p) for p in a.csvs]
    keys = [k for k in loaded[0] if all(k in r for r in loaded[1:])]
    runs = [Run(r, keys) for r in loaded]
    names = [p.stem for p in a.csvs]
    base = runs[0]
    frames = bool(len(keys)) and (base.video != "").all()
    groups = [("all", np.ones(len(keys), bool))]
    for attr in ("top", "scene", "view"):
        vals = sorted(set(getattr(base, attr)))
        if len(vals) > 1:
            groups += [(f"{attr} {v}", getattr(base, attr) == v) for v in vals]
    print(f"{len(keys)} pictures in every run; wrong: answered, truth outside the range, |error| > {a.wrong} deg")
    head = (f"{'group':<22}{'run':<16}{'n':>5}{'answered':>9}{'med|err|':>9}{'p90':>7}{'worst':>7}{'in range':>9}"
            f"{'gained':>7}{'lost':>5}{'wrong':>6}{'new':>4}{'s med':>7}{'s mean':>7}")
    if frames:
        head += f"{'comb med':>9}{'worst':>7}{'in 95%':>7}"
    print(head)
    bwrong = base.wrong(a.wrong)
    for label, sel in groups:
        for name, r in zip(names, runs):
            d = sel & r.det
            e = r.err[d]
            w = r.wrong(a.wrong) & sel
            line = (f"{label:<22}{name:<16}{int(sel.sum()):5d}{d.sum() / max(sel.sum(), 1):9.1%}{_q(e, .5):9.3f}{_q(e, .9):7.3f}"
                    f"{(e.max() if len(e) else np.nan):7.2f}{(r.inside[d].mean() if d.any() else np.nan):9.1%}"
                    f"{int((sel & r.det & ~base.det).sum()):7d}{int((sel & ~r.det & base.det).sum()):5d}"
                    f"{int(w.sum()):6d}{int((w & ~bwrong).sum()):4d}{np.nanmedian(r.secs[sel]) if np.isfinite(r.secs[sel]).any() else np.nan:7.2f}"
                    f"{np.nanmean(r.secs[sel]) if np.isfinite(r.secs[sel]).any() else np.nan:7.2f}")
            if frames:
                c = combined(r, sel)
                ce = np.array([x for x, _ in c])
                line += f"{np.median(ce):9.3f}{ce.max():7.3f}{sum(i for _, i in c):4d}/{len(c)}"
            print(line)
        print()
    if a.list:
        for name, r in zip(names[1:], runs[1:]):
            for title, sel in (("new wrong", r.wrong(a.wrong) & ~bwrong), ("gained", r.det & ~base.det),
                               ("lost", ~r.det & base.det)):
                print(f"{name}: {title} ({int(sel.sum())})")
                for i in np.flatnonzero(sel):
                    print(f"  {keys[i]}  true {base.true[i]:g}  {names[0]}: {base.fov[i]:.3f} [{base.low[i]:.2f}, "
                          f"{base.high[i]:.2f}] det {base.det[i]}  {name}: {r.fov[i]:.3f} [{r.low[i]:.2f}, {r.high[i]:.2f}] det {r.det[i]}")


if __name__ == "__main__":
    main()
