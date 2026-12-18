"""How well the HUD tells where a picture's middle was, and what that does for the FOV of cropped and
resized pictures.

usage: uv run python tools/eval_hud.py detect DIR [DIR ...] [--variants all|orig] [--every 1] --csv out.csv
       uv run python tools/eval_hud.py fov DIR [DIR ...] [--every 4] [--variants all] --csv out.csv
       uv run python tools/eval_hud.py summary detect.csv [fov.csv]

DIR: a screenshot set with a manifest.json (see eval_shots.py). Every picture is also cropped and
resized in the ways listed in VARIANTS, which says where its middle, window and GUI pixels went.
detect: runs hud.analyse on each. fov: estimates each four ways, with the same mask (the original
HUD mask, cut and resized like the picture): plain; about the crosshair as found (hud1);
hud.estimate_about (hud); about the true axis with the true window height (oracle).
--every N [--start K]: every Nth picture of each set only, from the Kth.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

# name: (left, top, right, bottom cut as shares of the picture, then resize factors across and down)
VARIANTS = {
    "orig": ((0, 0, 0, 0), (1, 1)),
    "cut_top_left": ((0.10, 0.15, 0, 0), (1, 1)),
    "cut_top_right": ((0, 0.30, 0.20, 0), (1, 1)),
    "cut_side": ((0.20, 0, 0, 0), (1, 1)),
    "cut_bottom": ((0, 0, 0.15, 0.25), (1, 1)),
    "cut_all": ((0.05, 0.10, 0.15, 0.20), (1, 1)),
    "small": ((0, 0, 0, 0), (0.75, 0.75)),
    "large": ((0, 0, 0, 0), (1.37, 1.37)),
    "narrow": ((0, 0, 0, 0), (0.8, 1)),
    "tall": ((0, 0, 0, 0), (1, 1.15)),
    "cut_small": ((0.10, 0.15, 0, 0), (0.6, 0.6)),
}


def transform(img, variant, interp=None):
    """The picture cut and resized as the variant says, and where the original's middle, window
    height and a GUI pixel of size 1 went: (picture, (cx, cy), H, (fx, fy))."""
    cut, (fx, fy) = VARIANTS[variant]
    h, w = img.shape[:2]
    L, T, R, B = (round(c * s) for c, s in zip(cut, (w, h, w, h)))
    out = img[T:h - B, L:w - R]
    cx, cy = (w - 1) / 2 - L, (h - 1) / 2 - T
    if (fx, fy) != (1, 1):
        nw, nh = round(out.shape[1] * fx), round(out.shape[0] * fy)
        fx, fy = nw / out.shape[1], nh / out.shape[0]
        if interp is None:
            interp = cv2.INTER_AREA if fx * fy < 1 else cv2.INTER_CUBIC
        out = cv2.resize(out, (nw, nh), interpolation=interp)
        cx, cy = (cx + 0.5) * fx - 0.5, (cy + 0.5) * fy - 0.5
    return out, (cx, cy), h * fy, (fx, fy)


def _items(dirs, every, start=0):
    items = []
    for d in dirs:
        for i, o in enumerate(json.loads((d / "manifest.json").read_text())):
            if i % every == start:
                items.append({"path": str(d / o["file"]), "set": d.name, "hud": bool(o["hud"]),
                              "true": float(o["fov_effective"]), "scene": o["scene"]})
    return items


def _detect(job):
    cv2.setNumThreads(1)
    from shot2fov import hud

    item, variant = job
    img, (cx, cy), H, (fx, fy) = transform(cv2.imread(item["path"]), variant)
    t = time.time()
    a = hud.analyse(img)
    row = {**item, "variant": variant, "w": img.shape[1], "h": img.shape[0], "true_cx": cx, "true_cy": cy,
           "true_H": H, "fx": fx, "fy": fy, "seconds": round(time.time() - t, 2),
           "hotbar": a.hotbar is not None, "crosshair": a.crosshair is not None,
           "hb_score": a.hotbar.score if a.hotbar else np.nan, "ch_score": a.crosshair.score if a.crosshair else np.nan,
           "px": a.px if a.px else np.nan, "py": a.py if a.py else np.nan, "p": a.p if a.p else np.nan,
           "ch_x": a.crosshair.x if a.crosshair else np.nan, "ch_y": a.crosshair.y if a.crosshair else np.nan,
           "hb_mid": a.hotbar.middle if a.hotbar else np.nan, "hb_bottom": a.hotbar.bottom if a.hotbar else np.nan,
           "cx": a.centre[0] if a.centre else np.nan,
           "cy": a.centre[1] if a.centre and a.centre[1] is not None else np.nan,
           "cropped_x": a.cropped_x, "cropped_y": a.cropped_y, "resized": a.resized, "scale": a.scale,
           "win_w": a.window[0] if a.window else np.nan, "win_h": a.window[1] if a.window else np.nan,
           "scales": " ".join(f"{s}:{r:.3f}" for s, r in a.scales)}
    return row


def _fov(job):
    cv2.setNumThreads(1)
    from shot2fov import hud
    from shot2fov.cli import hud_mask
    from shot2fov.estimate import estimate

    item, variant = job
    orig = cv2.imread(item["path"])
    img, (cx, cy), H, (fx, fy) = transform(orig, variant)
    mask = None
    if item["hud"]:
        m = hud_mask(*orig.shape[:2]).astype(np.uint8) * 255
        mask = transform(m, variant, cv2.INTER_NEAREST)[0] > 127
    row = {**item, "variant": variant, "w": img.shape[1], "h": img.shape[0], "true_cx": cx, "true_cy": cy,
           "true_H": H, "fx": fx, "fy": fy}
    r = estimate(img, mask)
    t = time.time()
    a = hud.analyse(img)
    row["hud_seconds"] = round(time.time() - t, 2)
    img2, centre, height = hud.straighten(img, a)
    mask2 = mask
    if mask is not None and img2.shape != img.shape:
        mask2 = cv2.resize(mask.astype(np.uint8), (img2.shape[1], img2.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    same = centre is None and img2 is img
    # one estimate about the crosshair as found, and estimate_about with its range for the axis's error
    r1 = r if same else estimate(img2, mask2, centre=centre, height=height)
    r2, _, axes = (r, mask, []) if same else hud.estimate_about(img, mask, a)
    # the true axis and window height, in the straightened picture
    k = img2.shape[1] / img.shape[1]
    ro = r if same else estimate(img2, mask2, centre=((cx + 0.5) * k - 0.5, cy), height=H)
    for tag, res in (("plain", r), ("hud1", r1), ("hud", r2), ("oracle", ro)):
        row[f"{tag}_fov"] = res.fov if res else np.nan
        row[f"{tag}_low"] = res.fov_low if res else np.nan
        row[f"{tag}_high"] = res.fov_high if res else np.nan
        row[f"{tag}_det"] = bool(res and res.determined)
    row.update({"corrected": not same, "cx": centre[0] if centre else np.nan, "cy": centre[1] if centre else np.nan,
                "height": height if height else np.nan, "stretch": a.stretch if a.stretch else np.nan,
                "hotbar": a.hotbar is not None, "crosshair": a.crosshair is not None, "newer": a.newer,
                "true_newer": item["set"].startswith(("v1.20", "v1.21", "v26")),
                "axes": ";".join(f"{c[1]:.2f}:{q.fov:.4f}:{q.score:.6f}" if q else f"{c[1]:.2f}:nan:nan" for c, q in axes)})
    return row


def _write(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def _f(rows, k):
    return np.array([float(r[k]) if r[k] not in ("", "None") else np.nan for r in rows])


def _b(rows, k):
    return np.array([r[k] == "True" for r in rows])


def summary_detect(rows):
    hud = _b(rows, "hud")
    var = np.array([r["variant"] for r in rows])
    sets = np.array([r["set"] for r in rows])
    hb, ch = _b(rows, "hotbar"), _b(rows, "crosshair")
    print("Detection on unmodified pictures (orig), by set:")
    print(f"  {'set':<24}{'HUD':>6}{'hotbar':>9}{'crosshair':>11}{'F1':>6}{'hotbar':>9}{'crosshair':>11}")
    for s in sorted(set(sets[var == "orig"])):
        a, f = (sets == s) & (var == "orig") & hud, (sets == s) & (var == "orig") & ~hud
        cells = [f"{a.sum():>6}", f"{hb[a].mean() if a.any() else np.nan:>9.0%}", f"{ch[a].mean() if a.any() else np.nan:>11.0%}",
                 f"{f.sum():>6}", f"{hb[f].mean() if f.any() else np.nan:>9.0%}", f"{ch[f].mean() if f.any() else np.nan:>11.0%}"]
        print(f"  {s:<24}" + "".join(cells))
    ex, ey = _f(rows, "cx") - _f(rows, "true_cx"), _f(rows, "cy") - _f(rows, "true_cy")
    p = _f(rows, "p")
    print("\nWith HUD, by variant: found, centre error (pixels; GUI pixels in brackets), crop and resize calls")
    print(f"  {'variant':<15}{'n':>5}{'hotbar':>8}{'cross':>7}{'|dx| med/max':>17}{'|dy| med/max':>17}"
          f"{'crop x':>8}{'crop y':>8}{'resized':>9}{'stretch':>9}")
    truth_crop = {v: (c[0][0] + c[0][2] > 0, c[0][1] + c[0][3] > 0) for v, c in VARIANTS.items()}
    for v in VARIANTS:
        sel = (var == v) & hud
        if not sel.any():
            continue
        dx, dy = np.abs(ex[sel]), np.abs(ey[sel])
        gx, gy = dx / p[sel], dy / p[sel]
        def mm(a, g):
            a, g = a[np.isfinite(a)], g[np.isfinite(g)]
            return f"{np.median(a):5.2f}/{a.max():5.1f} ({np.max(g):3.1f})" if a.size else "   -"
        cxs, cys = _b(rows, "cropped_x")[sel], _b(rows, "cropped_y")[sel]
        rs = _b(rows, "resized")[sel]
        st = np.abs(_f(rows, "px")[sel] / _f(rows, "py")[sel] - 1) > 0.005
        print(f"  {v:<15}{sel.sum():>5}{hb[sel].mean():>8.0%}{ch[sel].mean():>7.0%}{mm(dx, gx):>17}{mm(dy, gy):>17}"
              f"{cxs.mean():>8.0%}{cys.mean():>8.0%}{rs[hb[sel]].mean() if hb[sel].any() else np.nan:>9.0%}"
              f"{st[hb[sel]].mean() if hb[sel].any() else np.nan:>9.0%}")
    print("  (crop columns: share called cropped; truly cropped across/down: "
          + ", ".join(f"{v} {'y' if a else 'n'}{'y' if b else 'n'}" for v, (a, b) in truth_crop.items()) + ")")
    # GUI pixel size against truth (the unmodified picture's own measurement times the resize factor)
    base = {r["path"]: float(r["py"]) for r in rows if r["variant"] == "orig" and r["py"] not in ("", "nan")}
    print("\nGUI pixel size against the unmodified picture's (rounded) times the resize factor, where found:")
    for v in VARIANTS:
        sel = [(r, round(base[r["path"]])) for r in rows if r["variant"] == v and r["path"] in base
               and r["px"] not in ("", "nan")]
        if not sel:
            continue
        ex_ = np.array([float(r["px"]) / (s * float(r["fx"])) - 1 for r, s in sel])
        ey_ = np.array([float(r["py"]) / (s * float(r["fy"])) - 1 for r, s in sel])
        print(f"  {v:<15} n {len(sel):4d}  across: median {np.median(ex_):+.4%} max |{np.abs(ex_).max():.3%}|"
              f"  down: median {np.median(ey_):+.4%} max |{np.abs(ey_).max():.3%}|")
    wh = _f(rows, "win_h") - _f(rows, "true_H")
    print("\nWindow height (picture pixels) where the picture was cut down: error median / max |error|")
    for v in VARIANTS:
        sel = (var == v) & hud & np.isfinite(wh) & _b(rows, "cropped_y")
        if sel.any():
            print(f"  {v:<15} n {sel.sum():4d}  {np.median(wh[sel]):+6.2f} / {np.abs(wh[sel]).max():6.2f}")
    t = _f(rows, "seconds")
    print(f"\nTime per picture: median {np.median(t):.2f} s, 90th percentile {np.percentile(t, 90):.2f} s")


def summary_fov(rows):
    var = np.array([r["variant"] for r in rows])
    true = _f(rows, "true")
    print("FOV error (degrees) without and with the HUD correction; pictures determined both times:")
    print(f"  {'variant':<15}{'n':>4}{'corr.':>7}{'det plain':>10}{'det hud':>9}"
          f"{'plain med|e|':>13}{'max':>7}{'hud med|e|':>12}{'max':>7}{'in range p/h':>14}")
    for v in VARIANTS:
        sel = var == v
        if not sel.any():
            continue
        dp, dh = _b(rows, "plain_det")[sel], _b(rows, "hud_det")[sel]
        both = dp & dh
        ep, eh = (_f(rows, "plain_fov") - true)[sel], (_f(rows, "hud_fov") - true)[sel]
        inp = ((true >= _f(rows, "plain_low")) & (true <= _f(rows, "plain_high")))[sel]
        inh = ((true >= _f(rows, "hud_low")) & (true <= _f(rows, "hud_high")))[sel]
        c = _b(rows, "corrected")[sel]
        s = f"  {v:<15}{sel.sum():>4}{c.mean():>7.0%}{dp.mean():>10.0%}{dh.mean():>9.0%}"
        if both.any():
            s += (f"{np.median(np.abs(ep[both])):>13.3f}{np.abs(ep[both]).max():>7.2f}"
                  f"{np.median(np.abs(eh[both])):>12.3f}{np.abs(eh[both]).max():>7.2f}"
                  f"{inp[both].mean():>8.0%}/{inh[both].mean():.0%}")
        print(s)
    o = var == "orig"
    a, b = _f(rows, "plain_fov")[o], _f(rows, "hud_fov")[o]
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    print(f"\nUnmodified pictures: {int(same.sum())} of {int(o.sum())} identical with and without the HUD step; "
          f"{int(_b(rows, 'corrected')[o].sum())} were corrected")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["detect", "fov", "summary"])
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--variants", default="all")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--start", type=int, default=0, help="with --every N: take pictures start, start + N, ...")
    ap.add_argument("--hud-only", action="store_true", help="only pictures taken with the HUD")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--csv", type=Path)
    a = ap.parse_args()
    if a.mode == "summary":
        summary_detect(_read(a.paths[0]))
        if len(a.paths) > 1:
            print()
            summary_fov(_read(a.paths[1]))
        return
    variants = list(VARIANTS) if a.variants == "all" else a.variants.split(",")
    items = _items(a.paths, a.every, a.start)
    jobs = [(it, v) for it in items for v in variants if v == "orig" or it["hud"]]
    if a.hud_only:
        jobs = [(it, v) for it, v in jobs if it["hud"]]
    fn = _detect if a.mode == "detect" else _fov
    with get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(fn, jobs, chunksize=1)
    _write(rows, a.csv)
    rows = _read(a.csv)
    (summary_detect if a.mode == "detect" else summary_fov)(rows)


if __name__ == "__main__":
    main()
