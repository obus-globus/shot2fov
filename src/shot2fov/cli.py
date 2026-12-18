"""shot2fov: the field of view of Minecraft screenshots and videos.

usage: shot2fov PICTURE_OR_VIDEO [...] [--combine] [--frames 20] [--even-frames] [--workers 4] [--verbose]
                [--no-hud-mask] [--mask x0,y0,x1,y1] [--cube-colour h0,h1,s,v] [--no-cubes] [--hud] [--json]
                [--detector lsd|elsed|both] [--debug OUT.png]

Every picture gets the most likely effective FOV, a 95 % interval and the most likely settings.
A video is cut into --frames equal stretches and the sharpest frame of each is measured (the encoder
smears some frames far more than others). The frames are combined: one player and one FOV setting,
while the effect (sprinting, flying, Speed, Slowness) may change from frame to frame. --combine does
the same for all pictures given.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from . import hud, lines
from .estimate import Lines, estimate, measure
from .geometry import f_of
from .probability import combine, combine_frames, describe_settings

VIDEO = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".flv", ".m4v", ".ts"}


def hud_mask(h, w):
    """True where the world is usually visible: not the hotbar strip nor the lower right, where the
    first-person hand or item is drawn."""
    m = np.ones((h, w), bool)
    m[int(0.45 * h):, int(0.55 * w):] = False
    m[int(0.86 * h):, int(0.3 * w):int(0.7 * w)] = False
    return m


def draw(image, res, mask, path, centre=None, height=None):
    """The lines coloured by the world direction they fit (grey: none) and the fitted cubes in
    magenta, for a look at what the estimate rests on. centre, height: as given to the estimate."""
    out = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h, w = out.shape[:2]
    found, _, _ = measure(out, mask, centre)
    centre = np.array([(w - 1) / 2, (h - 1) / 2]) if centre is None else np.asarray(centre, float)
    h = h if height is None else height
    cols = ((60, 60, 255), (60, 220, 60), (255, 160, 40))
    r, axis = (Lines(found).residuals(np.array([np.radians(res.yaw), np.radians(res.pitch), np.log(f_of(res.fov, h)),
                                                np.radians(res.roll)]))
               if found and res.source != "cubes" else ([], []))
    for a, b in res.cube_edges:  # the fitted cubes, in magenta
        cv2.line(out, tuple(np.round(a + centre).astype(int)), tuple(np.round(b + centre).astype(int)), (255, 0, 255),
                 max(1, w // 640), cv2.LINE_AA)
    for line, ri, k in zip(found, r, axis):
        p1, p2 = centre + line.mid - line.u * line.extent / 2, centre + line.mid + line.u * line.extent / 2
        cv2.line(out, tuple(np.round(p1).astype(int)), tuple(np.round(p2).astype(int)),
                 cols[int(k)] if abs(ri) < 4 else (150, 150, 150), max(1, w // 640), cv2.LINE_AA)
    cv2.imwrite(str(path), out)


def sharpness(image):
    """Mean brightness gradient of a picture at 640 pixels wide. An encoder at a low bitrate smears
    the edges of some frames far more than others (fast camera turns, frames given few bits); the
    sharper frames of a stretch of video are the ones whose edges can still be measured."""
    g = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (640, max(1, round(g.shape[0] * 640 / g.shape[1]))), interpolation=cv2.INTER_AREA).astype(np.float32)
    return float(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean())


def pick_frames(path, n, even=False):
    """n frame indices of a video: in each of n equal stretches, the sharpest frame (see sharpness),
    or with even=True the frames evenly spaced."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise SystemExit(f"cannot read {path}")
    if even or n >= total:
        return np.linspace(0, total - 1, min(n, total) + 2)[1:-1].astype(int)
    score = np.full(total, -np.inf)
    for i in range(total):
        if not cap.grab():
            break
        ok, img = cap.retrieve()
        if ok:
            score[i] = sharpness(img)
    edges = np.linspace(0, total, n + 1).astype(int)
    return np.array([a + int(np.argmax(score[a:b])) for a, b in zip(edges[:-1], edges[1:])])


def _mask(args, h, w, found=None):
    """The mask for a picture h by w. found: what hud.analyse said about it; if the picture was
    cropped, the HUD mask is placed in the window around it rather than in the picture."""
    if args["no_hud_mask"]:
        mask = np.ones((h, w), bool)
    elif found is not None and (found.cropped_x or found.cropped_y):
        W, H = (round(v) for v in found.window)
        cx, cy = found.centre[0], found.centre[1] if found.cropped_y else (h - 1) / 2
        ox, oy = round((W - 1) / 2 - cx), round((H - 1) / 2 - cy)  # the picture's corner in the window
        big = np.ones((max(H, oy + h), max(W, ox + w)), bool)
        big[:H, :W] = hud_mask(H, W)
        mask = big[max(oy, 0):max(oy, 0) + h, max(ox, 0):max(ox, 0) + w].copy()
    else:
        mask = hud_mask(h, w)
    for x0, y0, x1, y1 in args["rects"]:
        mask[y0:y1, x0:x1] = False
    return mask


def _prepare(img, args):
    """The picture, mask, optical axis and window height to draw with, and what the HUD said (None
    without --hud)."""
    if not args.get("hud"):
        return img, _mask(args, *img.shape[:2]), None, None, None
    found = hud.analyse(img)
    mask = _mask(args, *img.shape[:2], found)
    img2, centre, height = hud.straighten(img, found)
    if img2.shape != img.shape:
        mask = cv2.resize(mask.astype(np.uint8), (img2.shape[1], img2.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return img2, mask, centre, height, found


def _job(job):
    """Load one picture (a file, or a frame of a video) and estimate it."""
    cv2.setNumThreads(1)
    kind, path, frame, args = job
    lines.set_detector(args["detector"])
    if kind == "image":
        img = cv2.imread(path)
    else:
        cap = cv2.VideoCapture(path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, img = cap.read()
        img = img if ok else None
    if img is None:
        return None, "cannot read", None
    if args.get("hud"):
        found = hud.analyse(img)
        res, _, _ = hud.estimate_about(img, _mask(args, *img.shape[:2], found), found, cube_hsv=args["cube_hsv"])
    else:
        found, res = None, estimate(img, _mask(args, *img.shape[:2]), cube_hsv=args["cube_hsv"])
    return res, None if res is not None else "too few straight edges", found.note() if found else None


def _source(res):
    if res.source == "tiles":
        return "the block grid of the " + ", ".join(f"{name} ({d:.2f} blocks away)" for name, d, _ in res.planes)
    return {"lines": f"{res.segments} lines", "cubes": f"{res.cubes} cube(s)",
            "both": f"{res.segments} lines and {res.cubes} cube(s)"}[res.source]


def _summary(c):
    return {"fov": round(c.fov, 3), "low95": round(c.low, 3), "high95": round(c.high, 3), "pictures": c.pictures,
            "pictures_with_an_answer": c.used,
            "settings": [{"setting": s, "effect": name, "effective_fov": round(e, 3), "probability": round(w, 4)}
                         for w, s, name, e in c.settings[:8]]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path, metavar="PICTURE_OR_VIDEO")
    p.add_argument("--combine", action="store_true", help="combine all pictures given: one player, one FOV")
    p.add_argument("--frames", type=int, default=20, help="frames to sample from each video (default 20)")
    p.add_argument("--even-frames", action="store_true",
                   help="take evenly spaced frames instead of the sharpest frame of each stretch of the video")
    p.add_argument("--workers", type=int, default=4, help="pictures measured at the same time (default 4)")
    p.add_argument("--no-hud-mask", action="store_true", help="use the whole picture (a screenshot taken with F1)")
    p.add_argument("--mask", action="append", default=[], metavar="x0,y0,x1,y1", help="ignore this rectangle (repeatable)")
    p.add_argument("--cube-colour", default="12,35,120,80", metavar="h0,h1,s,v",
                   help="colour of whole cubes to measure, in OpenCV HSV: hue from, hue to, minimum saturation, minimum "
                        "value (default: the yellow and orange of aim-trainer targets)")
    p.add_argument("--no-cubes", action="store_true", help="use the edges only, not whole cubes")
    p.add_argument("--detector", choices=lines.DETECTORS, default=lines.detector,
                   help="what finds the edges: lsd (default), elsed or both; elsed needs the Rust kernels")
    p.add_argument("--hud", action="store_true",
                   help="find the crosshair and hotbar, and if the picture was cropped or stretched, measure about "
                        "the crosshair and in the original window (slower)")
    p.add_argument("--verbose", action="store_true", help="also print every frame of a video")
    p.add_argument("--json", action="store_true")
    p.add_argument("--debug", type=Path, help="write the picture with the matched edges drawn in (one image only)")
    a = p.parse_args(argv)
    jargs = {"no_hud_mask": a.no_hud_mask, "rects": [tuple(int(v) for v in r.split(",")) for r in a.mask],
             "cube_hsv": None if a.no_cubes else tuple(int(v) for v in a.cube_colour.split(",")), "hud": a.hud,
             "detector": a.detector}
    try:
        lines.set_detector(a.detector)
    except ImportError as e:
        p.error(str(e))
    jobs, labels, groups = [], [], []
    for path in a.inputs:
        if path.suffix.lower() in VIDEO:
            frames = pick_frames(path, a.frames, a.even_frames)
            fps = cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS) or 60
            for fr in frames:
                jobs.append(("video", str(path), int(fr), jargs))
                labels.append(f"{path} at {fr / fps:.2f} s")
                groups.append(str(path))
        else:
            jobs.append(("image", str(path), 0, jargs))
            labels.append(str(path))
            groups.append(str(path))
    if a.combine:
        groups = ["all pictures"] * len(jobs)
    if len(jobs) > 1 and a.workers > 1:
        with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
            done = list(ex.map(_job, jobs))
    else:
        done = [_job(j) for j in jobs]

    out = []
    for label, group, (res, err, note) in zip(labels, groups, done):
        single = groups.count(group) == 1
        shown = not a.json and (single or a.verbose or a.combine)
        if res is None:
            out.append({"picture": label, "error": err} | ({"hud": note} if note else {}))
            if shown:
                print(f"{label}: {err}" + (f"\n  HUD: {note}" if note else ""))
            continue
        c = combine([res])
        d = {"picture": label, "determined": bool(res.determined), "fov": round(res.fov, 3), "fov_low": round(res.fov_low, 3),
             "fov_high": round(res.fov_high, 3), "yaw_mod_90": round(res.yaw, 2), "pitch": round(res.pitch, 2), "roll": round(res.roll, 2),
             "lines": res.segments, "lines_per_axis": res.per_axis, "cubes": res.cubes, "source": res.source,
             "planes": [{"plane": name, "distance_blocks": round(d, 3), "fov": round(fv, 3)} for name, d, fv in res.planes],
             "note": res.note, "probability": _summary(c)} | ({"hud": note} if note else {})
        out.append(d)
        if not a.json and (single or a.verbose or a.combine):
            if res.determined:
                yaw = res.yaw % 90 if res.yaw % 90 < 89.95 else 0.0
                angles = "" if res.source == "cubes" else f"; yaw {yaw:.1f} mod 90, pitch {res.pitch:+.1f}"
                print(f"{label}: effective vertical FOV {c.fov:.2f} (95 %: {c.low:.2f} to {c.high:.2f}), "
                      f"from {_source(res)}{angles}")
                print(f"  most likely settings: {describe_settings(c)}")
            else:
                print(f"{label}: not determined, {res.note} (95 %: {c.low:.0f} to {c.high:.0f}; {_source(res)})")
            if note:
                print(f"  HUD: {note}")
        if a.debug and len(jobs) == 1 and Path(label).suffix.lower() not in VIDEO and " at " not in label:
            img, mask, centre, height, _ = _prepare(cv2.imread(label), jargs)
            draw(img, res, mask, a.debug, centre, height)
    combined = []
    for group in dict.fromkeys(groups):
        members = [res for g, (res, _, _) in zip(groups, done) if g == group]
        if len(members) < 2:
            continue
        fr = combine_frames(members)
        b = fr.base
        for d, eff in zip([d for d, g in zip(out, groups) if g == group], fr.picture_effects):
            d["effect_in_combination"] = eff
        combined.append({"group": group, "pictures": fr.pictures, "pictures_with_an_answer": fr.used,
                         "settings": [{"setting": s, "effects": list(e), "probability": round(w, 4)}
                                      for (w, s), e in zip(fr.settings[:8], fr.explained)],
                         "effects": fr.effects, "setting_measured": round(b.fov, 3), "setting_low95": round(b.low, 3),
                         "setting_high95": round(b.high, 3)})
        if not a.json:
            w, s = fr.settings[0]
            others = ", ".join(f"{s2} ({' + '.join(e2)}) {w2:.0%}" for (w2, s2), e2 in zip(fr.settings[1:4], fr.explained[1:4])
                               if w2 >= 0.01)
            effects = ", ".join(f"{name} in {n}" for name, n in sorted(fr.effects.items(), key=lambda t: -t[1]))
            print(f"{group}, {fr.pictures} pictures combined ({fr.used} with an answer): "
                  f"FOV setting {s} ({' + '.join(fr.explained[0])}) {w:.0%}"
                  + (f", then {others}" if others else ""))
            print(f"  measured as {b.fov:.2f} (95 %: {b.low:.2f} to {b.high:.2f}); effects: {effects or 'none told'}")
    if a.json:
        print(json.dumps({"pictures": out, "combined": combined}, indent=2))


if __name__ == "__main__":
    main()
