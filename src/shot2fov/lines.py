"""Straight edges of a screenshot, measured at full resolution and joined into long lines.

find_segments finds where the edges are, by default with LSD on a reduced and smoothed copy of the
picture (set_detector: or with ELSED, or both). Then each
one is measured again on the picture itself, to a fraction of a pixel, and the pieces that
lie on one straight line (the same row of blocks, cut up by texture and by things in front) are
joined. One long line gives the direction to a far vanishing point many times better than its pieces:
two 50-pixel pieces 500 pixels apart pin a direction to a few hundredths of a degree, each alone to a
few tenths.
"""

import os
from dataclasses import dataclass

import cv2
import numpy as np

from . import kernels


WORK_WIDTH = 960  # the picture is brought to this width before looking for edges
MIN_LEN = 0.02  # shortest edge that counts, as a fraction of the picture's width
BLUR = 1.2  # smoothing before edge detection (pixels at WORK_WIDTH); more loses the short edges of terrain


DETECTORS = ("lsd", "elsed", "both")
detector = "lsd"


def set_detector(name=None):
    """Choose what finds the edges roughly (find_segments): "lsd" (OpenCV's LSD, the default), "elsed"
    (ELSED, in the Rust kernels) or "both" (LSD's segments and those of ELSED that LSD does not have).
    None or "" gives the default. SHOT2FOV_DETECTOR sets it for a process."""
    global detector
    name = name or "lsd"
    if name not in DETECTORS:
        raise ValueError(f"unknown detector {name!r}, use one of {', '.join(DETECTORS)}")
    if name != "lsd" and not kernels.has_elsed():
        raise ImportError(f"detector {name!r} needs the Rust kernels with ELSED (uv sync --extra rust, see README)")
    detector = name
    return detector


set_detector(os.environ.get("SHOT2FOV_DETECTOR"))


def contrast(gray):
    """The picture with its local contrast raised (CLAHE), which brings out the soft edges between
    blocks of the same kind that differ only in shading."""
    return cv2.createCLAHE(4.0, (4, 4)).apply(np.ascontiguousarray(gray))


def find_segments(gray: np.ndarray, mask: np.ndarray | None = None, min_len: float = MIN_LEN):
    """Where the straight edges of a grey picture are, roughly: rows (x1, y1, x2, y2) in the picture's
    own pixels. min_len is a fraction of the picture's width. Local contrast is raised first (contrast).
    The detector is the one set_detector chose."""
    if detector == "lsd":
        return _lsd(gray, mask, min_len)
    if detector == "elsed":
        return _elsed(gray, mask, min_len)
    seg = _lsd(gray, mask, min_len)
    return np.vstack([seg, _not_in(seg, _elsed(gray, mask, min_len))])


def _keep(seg, gray, mask, min_len):
    """The segments at least min_len of the picture's width long whose middle is inside the mask."""
    h, w = gray.shape
    keep = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]) >= min_len * w
    if mask is not None:
        mx = ((seg[:, 0] + seg[:, 2]) / 2).astype(int).clip(0, w - 1)
        my = ((seg[:, 1] + seg[:, 3]) / 2).astype(int).clip(0, h - 1)
        keep &= mask[my, mx]
    return seg[keep]


def _lsd(gray, mask, min_len):
    """OpenCV's LSD on a copy reduced to WORK_WIDTH, contrast raised and smoothed."""
    h, w = gray.shape
    s = WORK_WIDTH / w
    small = cv2.resize(gray, (WORK_WIDTH, max(1, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    img = cv2.GaussianBlur(contrast(small), (0, 0), BLUR)
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(img)[0]
    if lines is None:
        return np.zeros((0, 4))
    return _keep(lines.reshape(-1, 4).astype(float) / s, gray, mask, min_len)


def _elsed(gray, mask, min_len):
    """ELSED (Suarez et al. 2022) on the picture at its own size, contrast raised, with its own
    smoothing (7 by 7 pixels, sigma 1) and parameters. It draws edges along the gradient's ridge and
    follows a line across gaps and junctions where the gradient beyond goes on along it, so on
    compressed video frames it finds more of the block edges than LSD."""
    img = cv2.GaussianBlur(contrast(gray), (7, 7), 1.0)
    return _keep(kernels.elsed(img).astype(float), gray, mask, min_len)


def _not_in(base, extra, angle=np.radians(3.0), dist=2.0, cover=0.6):
    """The rows of extra that no row of base already has: none in about the same direction (angle)
    with both ends of the extra row within dist pixels of its line and covering more than cover of
    the extra row's length."""
    if len(base) == 0 or len(extra) == 0:
        return extra
    p = base[:, :2]
    d = base[:, 2:] - p
    lb = np.hypot(d[:, 0], d[:, 1])
    u = d / lb[:, None]
    n = np.stack([-u[:, 1], u[:, 0]], 1)
    keep = np.ones(len(extra), bool)
    for i, (x1, y1, x2, y2) in enumerate(extra):
        a, b = np.array([x1, y1]), np.array([x2, y2])
        le = np.hypot(*(b - a))
        par = np.abs(u @ ((b - a) / le)) > np.cos(angle)
        da, db = np.abs(((a - p) * n).sum(1)), np.abs(((b - p) * n).sum(1))
        ta, tb = ((a - p) * u).sum(1), ((b - p) * u).sum(1)
        over = (np.minimum(np.maximum(ta, tb), lb) - np.maximum(np.minimum(ta, tb), 0)).clip(0) / le
        keep[i] = not (par & (da < dist) & (db < dist) & (over > cover)).any()
    return extra[keep]


@dataclass
class Line:
    mid: np.ndarray  # a point on the line, pixels about the optical axis (the picture's middle by default)
    u: np.ndarray  # unit direction
    sd: float  # standard error of the direction, rad
    support: float  # pixels of edge the line rests on
    extent: float  # distance between its outermost points, pixels
    pieces: int


BLOCK = 8.0  # pixels along a line over which its measured offsets are taken to share their error


def _slope_error(along, across, weights):
    """Standard error of a line's direction (rad) from the scatter of its offsets ACROSS, averaged
    in stretches of BLOCK pixels ALONG. Neighbouring offsets are not independent: a texel is several
    pixels long and shifts all of them together, so counting every pixel as a measurement claims a
    precision several times too good."""
    b = np.floor((along - along.min()) / BLOCK).astype(int)
    nb = b.max() + 1
    W = np.bincount(b, weights, nb)
    ok = W > 0
    if ok.sum() < 3:
        return np.inf
    tm = np.bincount(b, weights * along, nb)[ok] / W[ok]
    sm = np.bincount(b, weights * across, nb)[ok] / W[ok]
    sig = max(1.4826 * np.median(np.abs(sm - np.median(sm))), 0.05)
    return float(sig / np.sqrt(((tm - tm.mean()) ** 2).sum()))


def _edge_points(gray, p1, p2, half=2.5, step=0.5):
    """Sub-pixel points of the edge along a segment: at every pixel along it, the centre of the
    brightness step across it. Returns positions along (t), offsets across (s), weights."""
    d = p2 - p1
    L = float(np.hypot(*d))
    u = d / L
    n = np.array([-u[1], u[0]])
    t = np.arange(1.0, L - 0.99, 1.0)
    if len(t) < 6:
        return None
    s = np.arange(-half, half + 1e-6, step)
    px = (p1[0] + t[:, None] * u[0] + s[None] * n[0]).astype(np.float32)
    py = (p1[1] + t[:, None] * u[1] + s[None] * n[1]).astype(np.float32)
    prof = cv2.remap(gray, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    g = np.diff(prof, axis=1)  # across the edge
    sc = (s[:-1] + s[1:]) / 2
    pol = np.sign(g.sum())
    w = np.maximum(g * pol, 0) ** 2
    tot = w.sum(1)
    ok = tot > 1e-6
    if ok.sum() < 6:
        return None
    pos = (w * sc).sum(1)[ok] / tot[ok]
    return t[ok], pos, np.sqrt(tot[ok]), u, n, L


def _fit(t, s, w):
    """Weighted straight-line fit s = a + b t with two rounds of down-weighting of outliers.
    Returns a, b, the scatter about the line, and the standard error of b."""
    ww = w.copy()
    for _ in range(3):
        W = ww.sum()
        tm, sm = (ww * t).sum() / W, (ww * s).sum() / W
        stt = (ww * (t - tm) ** 2).sum()
        b = (ww * (t - tm) * (s - sm)).sum() / max(stt, 1e-9)
        a = sm - b * tm
        r = s - a - b * t
        sig = max(1.4826 * np.median(np.abs(r)), 0.05)
        ww = w / (1 + (r / (2.5 * sig)) ** 2)
    return a, b, sig, _slope_error(t, r, ww)


def _step(t, s, w, min_part=14):
    """Where a measured edge is really two parallel pieces with a jump between them, the index of the
    jump; else None. Minecraft's textures are pixel art: an "edge" found across a block often runs
    along one row of texels and then along the next, a pixel or two over. Fitted as one straight line
    it gets a slant that no block edge has (0.6 to 1.3 degrees on a stone-brick ceiling, which was
    enough to turn the whole solution by 90 degrees)."""
    n = len(t)
    if n < 2 * min_part:
        return None
    a, b, sig, _ = _fit(t, s, w)
    # weighted means written out as np.average computes them, without its overhead per call
    W = w.sum()
    base = (((s - a - b * t) ** 2) * w).sum() / W
    tw, sw = t * w, s * w
    best = None
    for k in range(min_part, n - min_part + 1, 2):
        # common slope, own offset on either side of k
        wl, wr = w[:k].sum(), w[k:].sum()
        tl, tr = tw[:k].sum() / wl, tw[k:].sum() / wr
        sl, sr = sw[:k].sum() / wl, sw[k:].sum() / wr
        tc = np.concatenate((t[:k] - tl, t[k:] - tr))
        sc = np.concatenate((s[:k] - sl, s[k:] - sr))
        wtc = w * tc
        bb = (wtc * sc).sum() / max((wtc * tc).sum(), 1e-9)
        res = (((sc - bb * tc) ** 2) * w).sum() / W
        jump = (sr - sl) - bb * (tr - tl)
        if best is None or res < best[0]:
            best = (res, k, jump)
    res, k, jump = best
    return k if res < 0.35 * base and abs(jump) > 0.4 else None


def refine(gray: np.ndarray, seg: np.ndarray):
    """Measure segments (rows x1, y1, x2, y2 in pixels) again on the full picture. Returns a list of
    (points (n, 2), weights (n,)) per segment that could be measured, in pixels."""
    if kernels.backend != "python":
        out = kernels.refine(gray, seg)  # the same in Rust; None for pictures that are not 8-bit
        if out is not None:
            return out
    g = gray.astype(np.float32)
    out = []
    for x1, y1, x2, y2 in seg:
        p1, p2 = np.array([x1, y1], float), np.array([x2, y2], float)
        pts = None
        for half in (2.5, 1.25):  # the second pass looks only close to the line found by the first, so
            e = _edge_points(g, p1, p2, half, half / 5)  # that a second texel row next to it stays out
            if e is None:
                pts = None
                break
            t, s, w, u, n, L = e
            a, b, sig, _ = _fit(t, s, w)
            if sig > 0.8 or abs(b) > 0.2:
                pts = None
                break
            q1, q2 = p1 + a * n, p1 + L * u + (a + b * L) * n
            keep = np.abs(s - a - b * t) < 3 * sig + 0.25
            pts = (p1[None] + t[keep, None] * u[None] + s[keep, None] * n[None], w[keep])
            p1, p2 = q1, q2
        if pts is None or len(pts[1]) < 6:
            continue
        # split at a jump between texel rows (see _step); both parts keep their true direction
        d = p2 - p1
        u = d / np.hypot(*d)
        along, across = (pts[0] - p1) @ u, (pts[0] - p1) @ np.array([-u[1], u[0]])
        parts = [np.arange(len(along))]
        for _ in range(2):
            new = []
            for idx in parts:
                k = _step(along[idx], across[idx], pts[1][idx])
                new += [idx] if k is None else [idx[:k], idx[k:]]
            parts = new
        for idx in parts:
            if len(idx) >= 12:
                out.append((pts[0][idx], pts[1][idx]))
    return out


def _line_of(points, weights, centre):
    """Total-least-squares line through weighted points."""
    W = weights.sum()
    m = (weights[:, None] * points).sum(0) / W
    d = points - m
    cov = (weights[:, None, None] * d[:, :, None] * d[:, None, :]).sum(0) / W
    vals, vecs = np.linalg.eigh(cov)
    u = vecs[:, 1]
    along = d @ u
    across = d @ vecs[:, 0]
    return m - centre, u, _slope_error(along, across, weights), float(along.max() - along.min())


def join(measured, width, height, max_gap_angle=np.radians(0.25), max_offset=0.8, centre=None):
    """Join measured segments that lie on one straight line and fit each group. Returns Lines, placed
    about centre (x, y), by default the picture's middle."""
    centre = np.array([(width - 1) / 2, (height - 1) / 2]) if centre is None else np.asarray(centre, float)
    k = len(measured)
    if k == 0:
        return []
    fits = [_line_of(p, w, centre) for p, w in measured]
    mids = np.array([f[0] for f in fits])
    us = np.array([f[1] for f in fits])
    us[us[:, 0] < 0] *= -1
    ns = np.stack([-us[:, 1], us[:, 0]], 1)
    sds = np.array([f[2] for f in fits])
    # i and j are the same line if their directions agree and each one's middle lies on the other
    cross = np.abs(us[:, None, 0] * us[None, :, 1] - us[:, None, 1] * us[None, :, 0])
    sds = np.minimum(np.nan_to_num(sds, nan=np.pi / 4, posinf=np.pi / 4), np.pi / 4)
    tol = np.minimum(np.maximum(max_gap_angle, 3 * np.hypot(sds[:, None], sds[None, :])), np.radians(2.0))
    dm = mids[None] - mids[:, None]  # from i to j
    off_ij = np.abs((dm * ns[:, None]).sum(-1))  # j's middle from i's line
    off_ji = np.abs((dm * ns[None, :]).sum(-1))
    same = (cross < np.sin(tol)) & (off_ij < max_offset) & (off_ji < max_offset)
    parent = list(range(k))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.nonzero(np.triu(same, 1))):
        parent[find(i)] = find(j)
    groups = {}
    for i in range(k):
        groups.setdefault(find(i), []).append(i)
    lines = []
    for members in groups.values():
        pts = np.concatenate([measured[i][0] for i in members])
        wts = np.concatenate([measured[i][1] for i in members])
        mid, u, sd, extent = _line_of(pts, wts, centre)
        lines.append(Line(mid, u, sd, float(len(wts)), extent, len(members)))
    return lines
