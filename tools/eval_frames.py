"""Run the estimator on frames of videos whose FOV is known and report the errors.

usage: uv run python tools/eval_frames.py SPEC.json [--frames 40] [--workers 6] [--csv out.csv] [--sharpest]
                                        [--detector lsd|elsed|both]

SPEC.json: a list of {"name": ..., "video": path, "fov": true effective vertical FOV,
"rotations": optional path to a csv with frame,yaw_deg,pitch_deg columns, the camera angles per frame}.
With rotations the errors are also listed by how far the camera is from looking straight along the
blocks, which is what decides how well the FOV can be seen.

The frames are evenly spaced from 8 % to 95 % of the video, or with --sharpest the sharpest frame of
each of --frames equal stretches, as shot2fov picks them. --detector: what finds the edges
(lines.set_detector). The CSV's secs column is the CPU time of each frame's estimate.
"""

import argparse
import csv
import json
import time
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np


def _task(args):
    cv2.setNumThreads(1)
    from shot2fov import lines
    from shot2fov.cli import hud_mask
    from shot2fov.estimate import estimate

    name, video, fov, frames, angles, detector = args
    lines.set_detector(detector)
    cap = cv2.VideoCapture(video)
    out = []
    for t in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
        ok, img = cap.read()
        if not ok:
            continue
        t0 = time.process_time()
        r = estimate(img, hud_mask(*img.shape[:2]))
        secs = round(time.process_time() - t0, 3)
        yaw, pitch = angles.get(int(t), (np.nan, np.nan))
        out.append((name, int(t), fov, yaw, pitch) + ((np.nan,) * 8 if r is None else
                   (r.fov, r.fov_low, r.fov_high, r.yaw, r.pitch, r.score, r.segments, float(r.determined))) + (secs,))
    return out


def off_axis(yaw, pitch):
    """Degrees between the view direction and the nearest block axis."""
    y, p = np.radians(yaw), np.radians(pitch)
    d = np.abs(np.stack([np.cos(p) * np.sin(y), np.sin(p), np.cos(p) * np.cos(y)], -1))
    return np.degrees(np.arccos(np.clip(d.max(-1), 0, 1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", type=Path)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--sharpest", action="store_true")
    ap.add_argument("--detector", default="lsd")
    args = ap.parse_args()
    tasks = []
    for s in json.loads(args.spec.read_text()):
        if args.sharpest:
            from shot2fov.cli import pick_frames

            frames = pick_frames(s["video"], args.frames)
        else:
            n = int(cv2.VideoCapture(s["video"]).get(cv2.CAP_PROP_FRAME_COUNT))
            frames = np.linspace(n * 0.08, n * 0.95, args.frames).astype(int)
        angles = {}
        if s.get("rotations"):
            rows = np.genfromtxt(s["rotations"], delimiter=",", names=True)
            angles = {int(f): (float(y), float(p)) for f, y, p in zip(rows["frame"], rows["yaw_deg"], rows["pitch_deg"])}
        for part in np.array_split(frames, max(1, args.workers // 2)):
            tasks.append((s["name"], s["video"], float(s["fov"]), part.tolist(), angles, args.detector))
    with get_context("spawn").Pool(args.workers) as pool:
        rows = [r for part in pool.map(_task, tasks) for r in part]
    cols = ["name", "frame", "true_fov", "yaw", "pitch", "fov", "fov_low", "fov_high", "est_yaw", "est_pitch", "score", "segments", "determined", "secs"]
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            csv.writer(fh).writerows([cols] + [list(r) for r in rows])
    a = np.array([r[2:-1] for r in rows], float)
    names = np.array([r[0] for r in rows])
    err = a[:, 3] - a[:, 0]
    width = a[:, 5] - a[:, 4]
    inside = (a[:, 0] >= a[:, 4]) & (a[:, 0] <= a[:, 5])

    def line(label, sel):
        e = err[sel & np.isfinite(err)]
        if len(e) == 0:
            return f"{label:<28} no frames"
        return (f"{label:<28} n {len(e):4d}  median error {np.median(e):+6.2f}  median |error| {np.median(np.abs(e)):5.2f}  "
                f"p90 |error| {np.percentile(np.abs(e), 90):5.2f}  within 2 deg {np.mean(np.abs(e) < 2):4.0%}  "
                f"range width median {np.median(width[sel & np.isfinite(err)]):5.1f}  truth in range {np.mean(inside[sel & np.isfinite(err)]):4.0%}")

    print(f"no estimate (too few edges): {int(np.isnan(err).sum())} of {len(err)} frames")
    for n in dict.fromkeys(names):
        print(line(f"{n} (true {a[names == n][0, 0]:g})", names == n))
    print(line("all", np.ones(len(err), bool)))
    det = a[:, 10] > 0.5
    print(line("marked as determined", det))
    print(line("marked as not determined", ~det))
    if np.isfinite(a[:, 1]).any():
        off = off_axis(a[:, 1], a[:, 2])
        for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 30), (30, 60)):
            sel = (off >= lo) & (off < hi)
            print(line(f"{lo}-{hi} deg off a block axis", sel) + f"  determined {np.mean(det[sel]) if sel.any() else 0:4.0%}")
            print(line("  of those, determined", sel & det))


if __name__ == "__main__":
    main()
