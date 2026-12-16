"""shot2fov: the field of view of a Minecraft screenshot.

usage: shot2fov IMAGE [IMAGE ...] [--no-hud-mask] [--mask x0,y0,x1,y1] [--cube-colour h0,h1,s,v] [--no-cubes]
                [--json] [--debug OUT.png]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .estimate import Lines, estimate, measure
from .geometry import f_of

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
    """The lines coloured by the world direction they fit (grey: none) and the fitted cubes in
    magenta, for a look at what the estimate rests on."""
    out = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h, w = out.shape[:2]
    found, _, _ = measure(out, mask)
    centre = np.array([(w - 1) / 2, (h - 1) / 2])
    cols = ((60, 60, 255), (60, 220, 60), (255, 160, 40))
    r, axis = (Lines(found).residuals(np.array([np.radians(res.yaw), np.radians(res.pitch), np.log(f_of(res.fov, h))]))
               if found and res.source != "cubes" else ([], []))
    for a, b in res.cube_edges:  # the fitted cubes, in magenta
        cv2.line(out, tuple(np.round(a + centre).astype(int)), tuple(np.round(b + centre).astype(int)), (255, 0, 255),
                 max(1, w // 640), cv2.LINE_AA)
    for l, ri, k in zip(found, r, axis):
        p1, p2 = centre + l.mid - l.u * l.extent / 2, centre + l.mid + l.u * l.extent / 2
        cv2.line(out, tuple(np.round(p1).astype(int)), tuple(np.round(p2).astype(int)),
                 cols[int(k)] if abs(ri) < 4 else (150, 150, 150), max(1, w // 640), cv2.LINE_AA)
    cv2.imwrite(str(path), out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--no-hud-mask", action="store_true", help="use the whole picture (a screenshot taken with F1)")
    p.add_argument("--mask", action="append", default=[], metavar="x0,y0,x1,y1", help="ignore this rectangle (repeatable)")
    p.add_argument("--cube-colour", default="12,35,120,80", metavar="h0,h1,s,v",
                   help="colour of whole cubes to measure, in OpenCV HSV: hue from, hue to, minimum saturation, minimum "
                        "value (default: the yellow and orange of aim-trainer targets)")
    p.add_argument("--no-cubes", action="store_true", help="use the edges only, not whole cubes")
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
        res = estimate(img, mask, cube_hsv=None if args.no_cubes else tuple(int(v) for v in args.cube_colour.split(",")))
        if res is None:
            out.append({"image": str(path), "error": "too few straight edges"})
            if not args.json:
                print(f"{path}: too few straight edges")
            continue
        d = {"image": str(path), "determined": res.determined, "fov": round(res.fov, 2), "fov_low": round(res.fov_low, 2),
             "fov_high": round(res.fov_high, 2), "yaw_mod_90": round(res.yaw, 1), "pitch": round(res.pitch, 1),
             "score": round(res.score, 3), "lines": res.segments, "lines_per_axis": res.per_axis, "cubes": res.cubes, "source": res.source, "note": res.note,
             "settings": {name: round(v, 1) for name, v in settings(res.fov)} if res.determined else {}}
        out.append(d)
        if not args.json:
            source = {"lines": f"{res.segments} lines", "cubes": f"{res.cubes} cube(s)",
                      "both": f"{res.segments} lines and {res.cubes} cube(s)"}[res.source]
            if res.determined:
                yaw = res.yaw % 90 if res.yaw % 90 < 89.95 else 0.0
                angles = "" if res.source == "cubes" else f"yaw {yaw:.1f} mod 90, pitch {res.pitch:+.1f}; "
                print(f"{path}: effective vertical FOV {res.fov:.2f} (range {res.fov_low:.2f} to {res.fov_high:.2f}); "
                      f"{angles}from {source}")
                print("  FOV setting if the player had: " + ", ".join(f"{name} {v:.0f}" for name, v in settings(res.fov)))
            else:
                print(f"{path}: not determined. {res.note} (best guess {res.fov:.0f}, range {res.fov_low:.0f} to "
                      f"{res.fov_high:.0f}; {source})")
        if args.debug:
            draw(img, res, mask, args.debug)
    if args.json:
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
