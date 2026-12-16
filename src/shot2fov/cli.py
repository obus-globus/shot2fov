"""shot2fov: the field of view of a Minecraft screenshot.

usage: shot2fov IMAGE [IMAGE ...] [--no-hud-mask] [--mask x0,y0,x1,y1] [--json] [--debug OUT.png]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .estimate import Edges, SIGMA, axes_in_camera, estimate, f_of, find_segments

# Effective FOV = setting x factor. Minecraft's factor is (movement speed / walking speed + 1) / 2, times 1.1
# while flying; all of these were measured on screenshots (see the README).
EFFECTS = (("no effect", 1.0), ("sprinting", 1.15), ("Speed I or flying", 1.1), ("Speed II", 1.2),
           ("Speed II and sprinting", 1.41), ("Slowness I", 0.925), ("Slowness II", 0.85))


def hud_mask(h, w):
    """True where the world is usually visible: not the hotbar strip nor the lower right, where the
    first-person hand or item is drawn."""
    m = np.ones((h, w), bool)
    m[int(0.45 * h):, int(0.55 * w):] = False
    m[int(0.86 * h):, int(0.3 * w):int(0.7 * w)] = False
    return m


def settings(fov):
    """FOV settings that would give this effective FOV, for the effects that fit the slider (30-110)."""
    return [(name, fov / k) for name, k in EFFECTS if 29.5 <= fov / k <= 110.5]


def draw(image, res, mask, path):
    """The segments coloured by the world axis they were matched to (grey: none), for a look at what
    the estimate rests on."""
    out = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h, w = out.shape[:2]
    seg = find_segments(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), mask)
    e = Edges(seg, w, h)
    a = e.angles(np.radians([res.yaw]), np.radians([res.pitch]), f_of(res.fov, h))[0]
    which = np.where(a.min(0) < 2 * SIGMA, a.argmin(0), -1)
    cols = {0: (60, 60, 255), 1: (60, 220, 60), 2: (255, 160, 40), -1: (150, 150, 150)}
    for s, k in zip(seg, which):
        cv2.line(out, (round(s[0]), round(s[1])), (round(s[2]), round(s[3])), cols[int(k)], max(1, w // 640), cv2.LINE_AA)
    cv2.imwrite(str(path), out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--no-hud-mask", action="store_true", help="use the whole picture (a screenshot taken with F1)")
    p.add_argument("--mask", action="append", default=[], metavar="x0,y0,x1,y1", help="ignore this rectangle (repeatable)")
    p.add_argument("--json", action="store_true")
    p.add_argument("--debug", type=Path, help="write the picture with the matched edges drawn in (one image only)")
    args = p.parse_args(argv)
    out = []
    for path in args.images:
        img = cv2.imread(str(path))
        if img is None:
            raise SystemExit(f"cannot read {path}")
        h, w = img.shape[:2]
        mask = np.ones((h, w), bool) if args.no_hud_mask else hud_mask(h, w)
        for x0, y0, x1, y1 in [tuple(int(v) for v in r.split(",")) for r in args.mask]:
            mask[y0:y1, x0:x1] = False
        res = estimate(img, mask)
        if res is None:
            out.append({"image": str(path), "error": "too few straight edges"})
            if not args.json:
                print(f"{path}: too few straight edges")
            continue
        d = {"image": str(path), "determined": res.determined, "fov": round(res.fov, 1), "fov_low": round(res.fov_low, 1),
             "fov_high": round(res.fov_high, 1), "yaw_mod_90": round(res.yaw, 1), "pitch": round(res.pitch, 1),
             "score": round(res.score, 3), "segments": res.segments, "segments_per_axis": res.per_axis, "note": res.note,
             "settings": {name: round(v, 1) for name, v in settings(res.fov)} if res.determined else {}}
        out.append(d)
        if not args.json:
            if res.determined:
                print(f"{path}: effective vertical FOV {res.fov:.1f} (range {res.fov_low:.1f} to {res.fov_high:.1f}); "
                      f"yaw {res.yaw:.1f} mod 90, pitch {res.pitch:+.1f}; {res.segments} edges, {res.score:.0%} of their length fits")
                print("  FOV setting if the player had: " + ", ".join(f"{name} {v:.0f}" for name, v in settings(res.fov)))
            else:
                print(f"{path}: not determined. {res.note} (best guess {res.fov:.0f}, range {res.fov_low:.0f} to "
                      f"{res.fov_high:.0f}; {res.segments} edges)")
        if args.debug:
            draw(img, res, mask, args.debug)
    if args.json:
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
