"""The FOV from the square block grid of floors, ceilings and side walls.

Looking straight along the blocks, two of the three vanishing points are infinitely far away and
the directions of edges say nothing about the focal length. What is left is that every block is a
square: a floor tile is as deep as it is wide. Seen head-on at pitch 0, a floor seam at depth Z is
drawn v = f h / Z below the horizon (h: the eye's height above the floor), one block across is
f / Z = v / h pixels wide whatever f is, and the next seam is at f h / (Z + 1). A block's texture
repeats every block in both directions, so the shift that maps the picture of the floor onto itself
one block across gives h, and the shift one block deeper gives f h.

How: yaw and pitch come from the lines that run into the picture, for a trial focal length. Each
plane that contains the view direction (floor, ceiling, the two side walls) is put at distance 1,
so that one block is 1 / distance in those units. For each, the shift along its two directions that
maps the picture onto itself best is searched: across, it does not depend on the focal length and
gives the distance; in depth it does, and at the right focal length a block is as deep as it is
wide. The focal length is updated by the ratio of the two shifts until it settles. Planes are
measured separately and must agree.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares

from .geometry import axes_in_camera, f_of, fov_of

# planes that contain the depth axis (world axis 2): normal axis, side (world y is down), axis across
PLANES = {"floor": (1, 1, 0), "ceiling": (1, -1, 0), "left wall": (0, -1, 1), "right wall": (0, 1, 1)}
STEP = 0.005  # step of the first search, in log shift
COARSE_POINTS = 8000  # points used in the first search
MIN_POINTS = 3000  # fewer sample points (at 720 lines, every second pixel) and a plane is not tried
MIN_PEAK = 6.0  # a peak must stand this many times the curve's own noise above its surroundings
SIGMA = 0.6  # agreement scale of normalised brightness
COHERENT = 0.25  # texel coherence of a block or half a block (a block taken twice too long: under 0.2)
KEEP = 0.6  # a doubled block must keep this share of the coherence to count as the block
TEXTURED = 0.3  # share of a plane's points that must show texture (normalised brightness beyond 0.2); sky: under 0.15
MAX_POINTS = 40000  # points per plane at most (random), for speed
SD_PLANE = 0.0045  # error of one plane's log focal length: rms 0.003, worst 0.011 in the test pictures
AGREE = 3.0  # planes further apart than this many combined errors disagree


def _sample(img, x, y):
    """Bilinear samples at points (x, y) in pixel coordinates; NaN outside the picture."""
    n = len(x)
    rows = -(-n // 512) or 1
    mx = np.full(rows * 512, -10, np.float32)
    my = np.full(rows * 512, -10, np.float32)
    mx[:n], my[:n] = x, y
    out = cv2.remap(img, mx.reshape(rows, 512), my.reshape(rows, 512), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    return out.ravel()[:n]


def normalised(gray, s1=3.0, s2=6.0):
    """The picture with the slow changes of lighting taken out: brightness minus its local mean,
    divided by the local contrast, so that a block in the shade compares with one in the light."""
    g = gray.astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), s1)
    sd = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), s2)) + 2.0
    return hp / sd


def fit_pose(L, f, start=(0.0, 0.0)):
    """Yaw and pitch (rad) for focal length f from the lines L (estimate.Lines), starting near
    straight along a block axis; and how many lines fit."""
    lf = np.log(f)
    sol = least_squares(lambda x: L.residuals(np.array([x[0], x[1], lf]))[0], list(start), loss="cauchy",
                        f_scale=3.0, x_scale=[0.01, 0.01], bounds=([-0.8, -0.8], [0.8, 0.8]))
    r, _ = L.residuals(np.array([sol.x[0], sol.x[1], lf]))
    return float(sol.x[0]), float(sol.x[1]), int((np.abs(r) < 4).sum())


def shift_map(q, f, C, n, s, m, delta):
    """Where the points q (pixels about the centre, (N, 2)) go when the plane with normal axis n at
    distance 1 on side s is shifted by delta along world axis m; and which points lie on that plane
    in front of the camera and stay in front."""
    rc = np.stack([q[:, 0], q[:, 1], np.full(len(q), f)], 1)
    rw = rc @ C.T  # world components of the rays
    t = s / np.where(np.abs(rw[:, n]) < 1e-12, 1e-12, rw[:, n])
    P = t[:, None] * rw
    P[:, m] += delta
    X = P @ C
    ok = (t > 0) & (X[:, 2] > 1e-6)
    return f * X[:, :2] / np.where(ok, X[:, 2], 1.0)[:, None], ok


def sector(q, vp, name, half_angle=np.radians(40)):
    """Points in the wedge below (floor), above (ceiling), left or right of the vanishing point."""
    d = q - vp
    ang = {"floor": np.arctan2(d[:, 0], d[:, 1]), "ceiling": np.arctan2(d[:, 0], -d[:, 1]),
           "left wall": np.arctan2(d[:, 1], -d[:, 0]), "right wall": np.arctan2(d[:, 1], d[:, 0])}[name]
    return np.abs(ang) < half_angle


class Picture:
    """The normalised picture and the points to compare, for one plane."""

    def __init__(self, N, q, c=None):
        self.N, self.q = N, q
        self.c = np.array([(N.shape[1] - 1) / 2, (N.shape[0] - 1) / 2]) if c is None else c
        self.a = _sample(N, q[:, 0] + self.c[0], q[:, 1] + self.c[1])

    def subset(self, k, seed=0):
        """At most k of the points, for the first search."""
        if len(self.q) <= k:
            return None
        return np.random.default_rng(seed).choice(len(self.q), k, replace=False)

    def agreement(self, f, C, plane, m, deltas, sel=None):
        """For each shift: the share of point pairs whose normalised brightness agrees (soft), among
        pairs that both lie in the picture; and how many pairs that is."""
        n, s, _ = plane
        q, a = (self.q, self.a) if sel is None else (self.q[sel], self.a[sel])
        out = np.zeros((len(deltas), 2))
        for i, dl in enumerate(deltas):
            q2, ok = shift_map(q, f, C, n, s, m, dl)
            b = _sample(self.N, q2[:, 0] + self.c[0], q2[:, 1] + self.c[1])
            ok &= np.isfinite(a) & np.isfinite(b)
            k = int(ok.sum())
            out[i] = (float(np.exp(-0.5 * ((a[ok] - b[ok]) / SIGMA) ** 2).mean()) if k >= 200 else np.nan, k)
        return out


def texel_coherence(pic, f, C, plane, m, ld, sel=None):
    """How well the edges inside the plane line up with a grid of 16 texels per block, if one block
    along axis m is exp(ld) units: the brightness change across a quarter texel, weighted, summed as
    a phasor of the position in texels. Minecraft's textures are 16 texels to a block, so a block
    taken twice too long puts every other texel edge in opposite phase and the sum cancels; half a
    block (brick rows, plank boards) still lines up, and is told apart by matching less well."""
    n, s, _ = plane
    q = pic.q if sel is None else pic.q[sel]
    dl = np.exp(ld)
    rc = np.stack([q[:, 0], q[:, 1], np.full(len(q), f)], 1)
    rw = rc @ C.T
    t = s / np.where(np.abs(rw[:, n]) < 1e-12, 1e-12, rw[:, n])
    x = t * rw[:, m] / dl
    qp, okp = shift_map(q, f, C, n, s, m, dl / 128)
    qm, okm = shift_map(q, f, C, n, s, m, -dl / 128)
    d = (_sample(pic.N, qp[:, 0] + pic.c[0], qp[:, 1] + pic.c[1]) - _sample(pic.N, qm[:, 0] + pic.c[0], qm[:, 1] + pic.c[1]))
    ok = okp & okm & (t > 0) & np.isfinite(d)
    if ok.sum() < 200:
        return 0.0
    wt = d[ok] ** 2
    ph = np.exp(2j * np.pi * 16 * x[ok])
    return float(abs((wt * ph).sum()) / wt.sum())


def peaks(logd, score):
    """Peaks of an agreement curve: (log shift, prominence in units of the curve's noise), largest
    first. The surroundings are a running median over +-10 % of shift."""
    ok = np.isfinite(score)
    if ok.sum() < 30:
        return []
    x, y = logd[ok], score[ok]
    half = max(3, int(round(0.1 / np.median(np.diff(x)))))
    base = np.array([np.median(y[max(0, i - half):i + half + 1]) for i in range(len(y))])
    p = y - base
    noise = 1.4826 * np.median(np.abs(p - np.median(p))) + 2e-4
    out = []
    for i in range(1, len(p) - 1):
        if p[i] >= p[i - 1] and p[i] > p[i + 1] and p[i] > MIN_PEAK * noise:
            out.append((float(x[i]), float(p[i] / noise), float(p[i])))
    return sorted(out, key=lambda t: -t[1])


def block(pic, f, C, plane, m, grid, few):
    """One block along axis m: (log shift of a peak, doublings to reach the block, prominence,
    texel coherence) or None. The agreement peaks are periods of the texture: one block, its
    multiples, and parts of it that look alike (brick rows, plank boards). Only one block and its
    halves line up with the texel grid; of a coherent peak, the block is the largest doubling that
    still does."""
    curve = pic.agreement(f, C, plane, m, np.exp(grid), few)[:, 0]
    pk = peaks(grid, curve)[:6]
    cand = []
    for ld, prom, _ in pk:  # the texel test needs the shift to a fraction of a percent
        ld = refine_peak(pic, f, C, plane, m, ld, sel=few)
        if ld is not None:
            cand.append((ld, prom, texel_coherence(pic, f, C, plane, m, ld, few)))
    cand = [c for c in cand if c[2] >= COHERENT]
    if not cand:
        return None
    ld, prom, coh = max(cand, key=lambda c: c[1])
    ld = refine_peak(pic, f, C, plane, m, ld)
    if ld is None:
        return None
    j = 0
    while j < 4:
        c2 = texel_coherence(pic, f, C, plane, m, ld + (j + 1) * np.log(2), few)
        if c2 < max(COHERENT, KEEP * coh):
            break
        j, coh = j + 1, c2
    return ld, j, prom, coh


def refine_peak(pic, f, C, plane, m, ld, width=0.012, step=0.001, sel=None):
    """The shift (log) of the peak near ld to a fraction of a step: a parabola through the top."""
    x = ld + np.arange(-width, width + 1e-12, step)
    y = pic.agreement(f, C, plane, m, np.exp(x), sel)[:, 0]
    if not np.isfinite(y).any():
        return None
    k = int(np.nanargmax(y))
    if k < 2 or k > len(x) - 3 or not np.isfinite(y[k - 2:k + 3]).all():
        return None
    c = np.polyfit(x[k - 2:k + 3] - x[k], y[k - 2:k + 3], 2)
    if c[0] >= 0:
        return float(x[k])
    return float(x[k] - c[1] / (2 * c[0]))


@dataclass
class PlaneFit:
    name: str
    f: float
    fov: float
    distance: float  # blocks from the eye
    across: float  # log shift of one block across and in depth, at the final f
    depth: float
    strength: tuple  # across and depth: peak prominence (noise units), texel coherence, doublings
    sd_logf: float  # from the scatter between four parts of the plane; inf if parts show no peak
    points: int
    used: bool = False


@dataclass
class TileResult:
    fov: float
    fov_low: float
    fov_high: float
    yaw: float  # degrees
    pitch: float
    determined: bool
    planes: list = field(default_factory=list)
    note: str = ""


def fit_plane(pic, L, name, f0, h, fov_range, iterations=3):
    """One plane: the distance from the block across, then the focal length from the block in depth,
    iterated with the pose. None if either has no clear peak that lines up with the texels."""
    plane = PLANES[name]
    m = plane[2]
    yaw, pitch, _ = fit_pose(L, f0)
    C = axes_in_camera(yaw, pitch)
    few = pic.subset(COARSE_POINTS)
    ba = block(pic, f0, C, plane, m, np.arange(np.log(0.04), np.log(3.0), STEP), few)
    if ba is None:
        return None
    la0 = ba[0] + ba[1] * np.log(2)
    flo, fhi = f_of(fov_range[1], h), f_of(fov_range[0], h)
    bz = block(pic, f0, C, plane, 2, np.arange(la0 + np.log(f0 / fhi) - 0.7, la0 + np.log(f0 / flo) + 0.05, STEP), few)
    if bz is None:
        return None
    ja, jz = ba[1] * np.log(2), bz[1] * np.log(2)
    sa, sz, f = ba[0], bz[0], f0  # log shifts of the peaks found; a block is ja, jz more
    for it in range(iterations + 1):
        sa = refine_peak(pic, f, C, plane, m, sa)
        sz = refine_peak(pic, f, C, plane, 2, sz)
        if sa is None or sz is None:
            return None
        f_new = f * np.exp((sa + ja) - (sz + jz))
        if not flo <= f_new <= fhi:
            return None
        if it == iterations:
            break
        sz, f = sz + np.log(f_new / f), f_new  # where the depth peak moves to, to first order
        yaw, pitch, _ = fit_pose(L, f, (yaw, pitch))
        C = axes_in_camera(yaw, pitch)
    f = f_new
    # scatter: the same measurement on four interleaved parts of the plane (by angle about the
    # vanishing point, so each part spans the whole depth)
    vp = f * C[2, :2] / C[2, 2]
    d = pic.q - vp
    ang = np.arctan2(d[:, 1], d[:, 0])
    part = np.floor((ang - ang.min()) / max(np.ptp(ang), 1e-9) * 7.999).astype(int) % 4
    est = []
    for k in range(4):
        sel = part == k
        a = refine_peak(pic, f, C, plane, m, sa, sel=sel)
        z = refine_peak(pic, f, C, plane, 2, sz, sel=sel)
        if a is not None and z is not None:
            est.append(a - z)
    sd = float(np.std(est, ddof=1) / np.sqrt(len(est))) if len(est) >= 3 else np.inf
    return PlaneFit(name, float(f), fov_of(f, h), float(np.exp(-(sa + ja))), sa + ja, sz + jz, (ba[2], bz[2], ba[3], bz[3], ba[1], bz[1]),
                    sd, len(pic.q))


def estimate(image, mask=None, fov_range=(20.0, 140.0), centre=None, height=None):
    """The FOV of a screenshot that looks nearly straight along the blocks (BGR or grey array), from
    the square block grid of the planes that run into the picture. mask: True where the picture shows
    the world. centre, height: the optical axis and the window's height, for a cropped picture
    (see estimate.from_lines). Returns None if the view is not near a block axis or no plane shows a
    block grid; otherwise a TileResult, determined only if the planes found agree."""
    from .estimate import Lines, measure  # estimate.py uses this module as its fallback

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    lines, _, _ = measure(gray, mask, centre)
    if len(lines) < 6:
        return None
    L = Lines(lines)
    H = h if height is None else height
    c = np.array([(w - 1) / 2, (h - 1) / 2]) if centre is None else np.asarray(centre, float)
    f0 = f_of(70.0, H)
    yaw, pitch, _ = fit_pose(L, f0)
    vp = f0 * np.array([-np.tan(yaw) / np.cos(pitch), -np.tan(pitch)])
    if np.hypot(*vp) > 0.25 * h:
        return None
    N = normalised(gray)
    if mask is not None:
        N[~mask] = np.nan
    stride = max(1, int(round(h / 360)))
    yy, xx = np.mgrid[0:h:stride, 0:w:stride]
    q = np.stack([xx.ravel() - c[0], yy.ravel() - c[1]], 1).astype(float)
    if mask is not None:
        q = q[mask[yy.ravel(), xx.ravel()]]
    fits = []
    for name in PLANES:
        sel = np.flatnonzero(sector(q, vp, name))
        if len(sel) > MAX_POINTS:
            sel = np.sort(np.random.default_rng(1).choice(sel, MAX_POINTS, replace=False))
        if len(sel) < MIN_POINTS * (h / 720) ** 2 / (stride / 2) ** 2:
            continue
        pic = Picture(N, q[sel], c)
        if (np.abs(pic.a[np.isfinite(pic.a)]) > 0.2).mean() < TEXTURED:
            continue
        pf = fit_plane(pic, L, name, f0, H, fov_range)
        if pf is not None:
            fits.append(pf)
    if not fits:
        return None
    return _combine(fits, L, H, fov_range)


def _combine(fits, L, h, fov_range):
    """One answer from the planes. A plane counts if its block was found without doubling twice (a
    quarter block lining up with the texels is more likely something else) and, alone, if each of its
    parts shows the peaks (the sky over terrain gave single planes whose parts did not). Planes that
    disagree beyond their errors make the answer not determined: no plane is preferred over another.
    Each plane is taken to be known to SD_PLANE in log focal length; several are averaged, and their
    scatter widens the range if it is larger."""
    ok = [p for p in fits if max(p.strength[4], p.strength[5]) <= 1]
    if len(ok) == 1 and not np.isfinite(ok[0].sd_logf):
        ok = []
    lf = np.array([np.log(p.f) for p in ok])
    note = ""
    if len(ok) == 0:
        determined, note = False, "no floor, ceiling or side wall shows a clear block grid"
        lf = np.array([np.log(p.f) for p in fits])
    else:
        dev = np.abs(lf[:, None] - lf[None, :]).max()
        determined = bool(dev <= AGREE * SD_PLANE * np.sqrt(2))
        if not determined:
            note = "the planes disagree: " + ", ".join(f"{p.name} {p.fov:.2f}" for p in ok)
        for p in ok:
            p.used = True
    m = float(lf.mean())
    k = len(lf)
    s = max(SD_PLANE / np.sqrt(k), SD_PLANE / 2, float(lf.std(ddof=1) / np.sqrt(k)) if k > 1 else 0.0)
    f = float(np.exp(m))
    yaw, pitch, _ = fit_pose(L, f)
    fov = fov_of(f, h)
    lo, hi = fov_of(f * np.exp(2.5 * s), h), fov_of(f * np.exp(-2.5 * s), h)
    if not determined:
        lo, hi = min([lo] + [p.fov for p in fits]), max([hi] + [p.fov for p in fits])
    return TileResult(fov, max(lo, fov_range[0]), min(hi, fov_range[1]), float(np.degrees(yaw)), float(np.degrees(pitch)),
                      determined, fits, note)
