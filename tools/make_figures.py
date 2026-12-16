"""The pictures in the README (docs/images/), made from test screenshots and results.

usage: uv run --with matplotlib python tools/make_figures.py DATA_DIR RESULTS.csv [RATE]

DATA_DIR holds the screenshot sets (manifest.json + PNGs) made with the capture tools: it needs
fov090/, fov070/ and cube_sky_fov070/. RESULTS.csv is eval_shots.py's output on frames of a
recording encoded at a low bitrate, RATE the label for it (default "1 Mbit/s") (the "Video frames and bitrate" test in docs/accuracy.md).
"""

import csv
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from shot2fov import cubes  # noqa: E402
from shot2fov.estimate import Lines, estimate, from_lines, measure  # noqa: E402
from shot2fov.geometry import axes_in_camera, f_of  # noqa: E402
from shot2fov.lines import find_segments, refine  # noqa: E402
from shot2fov.probability import GRID, combine, log_likelihood  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"
SURFACE, INK, INK2, GRIDC = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
AXIS_COLOURS = ("#2a78d6", "#eb6834", "#1baf7a")  # the three block directions
AXIS_NAMES = ("edges along one horizontal axis", "upright edges", "edges along the other horizontal axis")
RATE = "1 Mbit/s"

plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": GRIDC, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.8, "axes.axisbelow": True})


def shot(data, name):
    """A test screenshot by its name with a three-digit index (capture_shots.py), or the two-digit one
    of older sets."""
    path = data / name
    if not path.exists():
        label, idx, rest = name.split("/")[-1].split("_", 2)
        path = path.with_name(f"{label}_{int(idx):02d}_{rest}")
    return path


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def vanishing_points(data):
    """The example screenshot with its measured lines carried on to the vanishing points."""
    img = cv2.imread(str(shot(data, "fov090/fov090_027_building_f1.png")))
    h, w = img.shape[:2]
    res = estimate(img, None, cube_hsv=None)
    found, _, _ = measure(img, None)
    f = f_of(res.fov, h)
    yaw, pitch = np.radians(res.yaw), np.radians(res.pitch)
    r, axis = Lines(found).residuals(np.array([yaw, pitch, np.log(f)]))
    A = axes_in_camera(yaw, pitch)
    c = np.array([(w - 1) / 2, (h - 1) / 2])
    vps = [c + f * A[k, :2] / A[k, 2] if abs(A[k, 2]) > 1e-6 else None for k in range(3)]
    fig, ax = plt.subplots(figsize=(11, 6.6))
    ax.imshow(rgb(img), extent=(0, w, h, 0), alpha=0.5)
    x0, x1, y0, y1 = -430, w + 230, h + 330, -90
    longest = {k: sorted([i for i in range(len(found)) if axis[i] == k and abs(r[i]) < 4],
                         key=lambda i: -found[i].extent)[:10] for k in range(3)}
    for k in range(3):
        for i in longest[k]:  # carried on to the vanishing point
            p = c + found[i].mid
            q = vps[k] if vps[k] is not None else p + found[i].u * 5000
            ax.plot([p[0], q[0]], [p[1], q[1]], color=AXIS_COLOURS[k], lw=0.8, alpha=0.6)
    for line, ri, k in zip(found, r, axis):
        if abs(ri) >= 4:
            continue
        p = c + line.mid
        a, b = p - line.u * line.extent / 2, p + line.u * line.extent / 2
        ax.plot([a[0], b[0]], [a[1], b[1]], color=AXIS_COLOURS[k], lw=2, solid_capstyle="round")
    ax.add_patch(plt.Rectangle((0, 0), w, h, fill=False, ec=INK2, lw=1))
    for k, vp in enumerate(vps):
        if vp is None:
            continue
        if x0 <= vp[0] <= x1 and y1 <= vp[1] <= y0:
            ax.plot(*vp, "o", ms=11, mfc=AXIS_COLOURS[k], mec=SURFACE, mew=2.5, zorder=5)
            ax.annotate(f"vanishing point of the\n{AXIS_NAMES[k]}", vp, xytext=(0, 14), textcoords="offset points",
                        ha="center", va="bottom", color=INK, fontsize=10,
                        bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=GRIDC))
        else:
            d = (vp - c) / np.linalg.norm(vp - c)
            t = min((y0 - c[1]) / d[1] if d[1] > 0 else 1e9, (x1 - c[0]) / d[0] if d[0] > 0 else 1e9,
                    (x0 - c[0]) / d[0] if d[0] < 0 else 1e9, (y1 - c[1]) / d[1] if d[1] < 0 else 1e9) - 30
            e = c + d * t
            ax.annotate("", e, xytext=e - d * 120, arrowprops=dict(arrowstyle="-|>", color=AXIS_COLOURS[k], lw=2.5))
            ax.annotate(f"vanishing point of the {AXIS_NAMES[k]}:\n{np.hypot(*(vp - c)):.0f} pixels this way",
                        e, xytext=(14, 0), textcoords="offset points", ha="left", va="center", color=INK, fontsize=10,
                        bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=GRIDC))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.suptitle("Every block edge points at one of three vanishing points", x=0.02, ha="left", fontsize=14, color=INK)
    ax.set_title(f"Measured at FOV {res.fov:.2f} (true: 90). Thin lines carry each edge on to its point.",
                 loc="left", color=INK2, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "vanishing-points.png", dpi=110)
    plt.close(fig)


def fov_profile(data):
    """How well the edges fit at every FOV: a peak where the FOV shows, flat where it does not."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    cases = (("fov090/fov090_027_building_f1.png", "turned 65° to the house: a sharp peak at 90", AXIS_COLOURS[0]),
             ("fov070/fov070_000_terrain_hud.png", "looking straight along the blocks: flat, no answer", AXIS_COLOURS[1]))
    for name, label, colour in cases:
        img = cv2.imread(str(shot(data, name)))
        res = from_lines(img, None)
        pf = np.array(res.profile)
        ax.plot(pf[:, 0], pf[:, 1] * 100, color=colour, lw=2, solid_capstyle="round", label=label)
    ax.set_xlabel("FOV tried (degrees)")
    ax.set_ylabel("edge length that fits (%)")
    ax.set_xlim(20, 140)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="lower right")
    fig.suptitle("For each FOV, the best camera angle: how much of the edges then fit?", x=0.02, ha="left", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "fov-profile.png", dpi=110)
    plt.close(fig)


def edge_measurement(data):
    """Sub-pixel edge points on a block edge, and pieces of one block row joined into one line."""
    img = cv2.imread(str(shot(data, "fov090/fov090_027_building_f1.png")))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    pieces = refine(gray, find_segments(gray))
    # the brick row with the most pieces on one line
    best = None
    for i, (p, wt) in enumerate(pieces):
        if len(p) < 30:
            continue
        m = p.mean(0)
        d = np.linalg.svd(p - m)[2][0]
        n = np.array([-d[1], d[0]])
        same = [j for j, (q, _) in enumerate(pieces)
                if np.median(abs((q - m) @ n)) < 0.6 and abs(np.linalg.svd(q - q.mean(0))[2][0] @ n) < 0.02]
        if len(same) < 3:
            continue
        span = np.ptp(np.concatenate([pieces[j][0] @ d for j in same]))
        if len(same) >= 3 and (best is None or span > best[0]):
            best = (span, same, m, d)
    span, same, m, d = best
    fig = plt.figure(figsize=(11, 6.6))
    top = fig.add_axes([0.03, 0.42, 0.94, 0.48])
    top.imshow(rgb(img), alpha=0.6)
    pts = np.concatenate([pieces[j][0] for j in same])
    t = (pts - m) @ d
    a, b = m + d * (t.min() - 40), m + d * (t.max() + 40)
    top.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=1, ls=(0, (4, 3)), label="one line through all pieces")
    for k, j in enumerate(same):
        q = pieces[j][0]
        top.plot(q[:, 0], q[:, 1], color=AXIS_COLOURS[k % 3], lw=3, solid_capstyle="round")
    top.axis("off")
    top.set_title(f"{len(same)} pieces of one brick row, found separately, joined into one line {span:.0f} pixels long",
                  loc="left", color=INK2, fontsize=11)
    # zoom on one piece
    j = max(same, key=lambda j: len(pieces[j][0]))
    q = pieces[j][0]
    cx, cy = q[len(q) // 2]
    half_w, half_h = 22, 7
    x0, y0 = int(cx - half_w), int(cy - half_h)
    crop = img[y0:y0 + 2 * half_h, x0:x0 + 2 * half_w]
    zoom = fig.add_axes([0.03, 0.03, 0.94, 0.33])
    zoom.imshow(rgb(crop), extent=(x0 - 0.5, x0 + 2 * half_w - 0.5, y0 + 2 * half_h - 0.5, y0 - 0.5), interpolation="nearest")
    sel = (q[:, 0] > x0) & (q[:, 0] < x0 + 2 * half_w - 1)
    zoom.plot(q[sel, 0], q[sel, 1], "o", ms=5, mfc=AXIS_COLOURS[0], mec=SURFACE, mew=1, label="edge found at each pixel")
    za, zb = m + d * ((np.array([x0, y0]) - m) @ d - 5), m + d * ((np.array([x0 + 2 * half_w, y0]) - m) @ d + 5)
    zoom.plot([za[0], zb[0]], [za[1], zb[1]], color=INK, lw=1.5, label="the fitted line")
    zoom.set_xlim(x0 - 0.5, x0 + 2 * half_w - 0.5)
    zoom.set_ylim(y0 + 2 * half_h - 0.5, y0 - 0.5)
    zoom.set_xticks([])
    zoom.set_yticks([])
    zoom.legend(frameon=True, facecolor=SURFACE, edgecolor=GRIDC, loc="upper right", fontsize=9)
    zoom.set_title("close up: every pixel square is one screen pixel; the edge is located between them", loc="left",
                   color=INK2, fontsize=11)
    fig.suptitle("Measuring an edge to a fraction of a pixel", x=0.03, ha="left", fontsize=14)
    fig.savefig(OUT / "edge-measurement.png", dpi=110)
    plt.close(fig)


def cube(data):
    """A head-on cube: the near and far edges of its side face give the FOV."""
    import json

    d = data / "cube_sky_fov070"
    man = json.load(open(d / "manifest.json"))
    entry = next(e for e in man if e["yaw"] == 0 and e["pitch"] == 0 and e["cubes"][0] == [-3, 200, 4])
    img = cv2.imread(str(d / entry["file"]))
    h, w = img.shape[:2]
    fit = cubes.estimate(img)
    segs, vis = cubes.project(fit.params, 1)[0]
    c = np.array([(w - 1) / 2, (h - 1) / 2])
    edges = [(segs[e][0] + c, segs[e][1] + c) for e in sorted(vis)]
    upright = [(a, b) for a, b in edges if abs(b[1] - a[1]) > abs(b[0] - a[0])]
    near = max(upright, key=lambda e: abs(e[1][1] - e[0][1]))
    far = min(upright, key=lambda e: abs(e[1][1] - e[0][1]))
    allp = np.array([p for e in edges for p in e])
    x0, y0 = allp.min(0) - 60
    x1, y1 = allp.max(0) + 60
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.imshow(rgb(img), extent=(0, w, h, 0))
    for a, b in edges:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=1, alpha=0.6)
    for (a, b), colour, label, side in ((near, AXIS_COLOURS[0], "near edge  s1", 1), (far, AXIS_COLOURS[1], "far edge  s2", -1)):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=colour, lw=4, solid_capstyle="round")
        ax.annotate(f"{label} = {abs(b[1] - a[1]):.1f} px", ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2),
                    xytext=(side * 18, 0), textcoords="offset points", ha="left" if side > 0 else "right",
                    va="center", fontsize=11, color=INK, bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=GRIDC))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.axis("off")
    fig.suptitle("One cube is enough, even straight on", x=0.02, ha="left", fontsize=14)
    s1, s2 = abs(near[1][1] - near[0][1]), abs(far[1][1] - far[0][1])
    f = 1 / (1 / s2 - 1 / s1)
    fov = np.degrees(2 * np.arctan(h / 2 / f))
    ax.set_title("A cube is as deep as it is wide, so its far edge is exactly one cube further away.\n"
                 f"focal length = 1 / (1/s2 - 1/s1) = {f:.0f} px, which is FOV {fov:.1f}. The true FOV is 70.",
                 loc="left", color=INK2, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "cube.png", dpi=110)
    plt.close(fig)


def combining(results_csv):
    """Single frames of a low-bitrate video, and what they say together: the rows of RESULTS_CSV (from
    eval_shots.py on frames of the bitrate test) whose files start with "building70_", the recording of
    the house at FOV 70."""
    rows = [r for r in csv.DictReader(open(results_csv)) if Path(r["path"]).name.startswith("building70_")]
    rows = [r for r in rows if r["fov"] not in ("", "nan")][:12]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    sel = (GRID >= 62) & (GRID <= 78)
    for i, r in enumerate(rows):
        ll = log_likelihood(float(r["fov"]), float(r["low"]), float(r["high"]), r["determined"] == "True")
        p = np.exp(ll - ll.max())
        p /= p.sum() * (GRID[1] - GRID[0])
        ax.plot(GRID[sel], p[sel], color=AXIS_COLOURS[0], lw=1.2, alpha=0.55, label="one frame each" if i == 0 else None)
    from types import SimpleNamespace

    comb = combine([SimpleNamespace(fov=float(r["fov"]), fov_low=float(r["low"]), fov_high=float(r["high"]),
                                    determined=r["determined"] == "True") for r in rows])
    p = np.exp(comb.loglik - comb.loglik.max())
    p /= p.sum() * (GRID[1] - GRID[0])
    ax.fill_between(GRID[sel], p[sel], color=AXIS_COLOURS[1], alpha=0.12, lw=0)
    ax.plot(GRID[sel], p[sel], color=AXIS_COLOURS[1], lw=2, label=f"all {len(rows)} combined: {comb.fov:.2f} "
                                                                      f"(95 %: {comb.low:.2f} to {comb.high:.2f})")
    ax.axvline(70, color=INK, lw=1)
    ax.text(70.1, ax.get_ylim()[1] * 0.95, "true FOV 70", color=INK, fontsize=10, va="top")
    ax.set_xlabel("effective FOV (degrees)")
    ax.set_ylabel("probability density")
    ax.set_yticks([])
    ax.legend(frameon=False, loc="upper left")
    fig.suptitle(f"Twelve frames of a {RATE} video, and what they say together", x=0.02, ha="left", fontsize=14)
    ax.set_title("Some frames are sharp, some vague. The combined answer keeps a share of their error in common,\n"
                 "since frames of one video share the scene and the encoder.", loc="left", color=INK2, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "combining.png", dpi=110)
    plt.close(fig)


def main():
    global RATE
    data, results = Path(sys.argv[1]), Path(sys.argv[2])
    RATE = sys.argv[3] if len(sys.argv) > 3 else "1 Mbit/s"
    OUT.mkdir(parents=True, exist_ok=True)
    vanishing_points(data)
    fov_profile(data)
    edge_measurement(data)
    cube(data)
    combining(results)
    print("written to", OUT)


if __name__ == "__main__":
    main()
