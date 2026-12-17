"""Vertical field of view of one Minecraft screenshot.

Minecraft worlds are built from axis-aligned blocks, so the straight edges in a screenshot run along
three world directions, and the edges of each direction meet in one vanishing point. Where the three
points lie is fixed by three numbers: the camera's yaw (modulo 90 degrees), its pitch, and the focal
length. Minecraft's camera looks through the middle of the picture and does not roll, but for view
bobbing, which rolls it by a fraction of a degree while the player walks; a small roll is fitted
where it helps.

The edges are measured as long lines to a few hundredths of a degree (lines.py), and yaw, pitch and
focal length are fitted to them, each line weighted by how well it is known. A block row that
crosses the picture fixes a direction a hundred times better than the tolerance needed to find it.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares, minimize

from .geometry import axes_in_camera, f_of, fov_of
from . import cubes as cubes_mod
from . import kernels
from . import tiles as tiles_mod
from .lines import find_segments, join, refine

LEVEL = np.radians(0.05)  # a line this close to level or upright is taken to be drawn on the screen
FLOOR = np.radians(0.03)  # no line is trusted to better than this
COARSE = np.radians(0.7)  # tolerance of the first search
FEW = 5  # fewer lines than this are not allowed to decide between two FOVs
MAX_RANGE = 4.0  # a range wider than this many degrees counts as not determined
ROLL_MAX = np.radians(3.0)  # camera roll allowed in the fit (view bobbing rolls by a fraction of a degree)
ROLL_GAIN = 4.0  # how much better (robust half chi-square) a fit with roll must be to be kept
CUBE_SCORE = 0.5  # a cube fit whose edge points are further off than this (pixels squared) has failed


@dataclass
class Result:
    fov: float  # effective vertical FOV, degrees
    fov_low: float  # range the lines allow (see estimate)
    fov_high: float
    yaw: float  # degrees, modulo 90
    pitch: float  # degrees, + = down
    score: float  # how much of the measured edge length fits (0 to 1)
    segments: int  # lines used
    per_axis: tuple  # lines that fit each world axis: sideways, vertical, depth
    determined: bool  # False: the edges in this picture do not pin the FOV down
    profile: list = field(default_factory=list)  # (fov, best score at that fov)
    note: str = ""
    source: str = "lines"  # what the answer rests on: lines, cubes, or both
    cubes: int = 0  # whole cubes of the target colour used
    cube_edges: list = field(default_factory=list)  # visible edges of the fitted cubes, pixel pairs about the centre
    roll: float = 0.0  # degrees, fitted camera roll (view bobbing while walking)
    planes: list = field(default_factory=list)  # tiles: (plane, distance from the eye in blocks, fov) per plane used


class Lines:
    def __init__(self, lines):
        self.m = np.array([line.mid for line in lines])
        self.u = np.array([line.u for line in lines])
        self.sd = np.hypot(np.array([line.sd for line in lines]), FLOOR)
        self.support = np.array([line.support for line in lines])
        self.w = self.support / self.support.sum()

    def __len__(self):
        return len(self.m)

    def _tangent(self, d, f, roll=0.0):
        """Tangent of the signed angle from each line to the direction of each vanishing point, for
        the world axes d from axes_in_camera: shape (hypotheses, 3, lines)."""
        d = d[..., None]
        cr, sr = np.cos(roll), np.sin(roll)
        dx, dy = cr * d[:, :, 0] - sr * d[:, :, 1], sr * d[:, :, 0] + cr * d[:, :, 1]
        rx, ry = self.m[:, 0] / f, self.m[:, 1] / f
        vx = dx - rx * d[:, :, 2]
        vy = dy - ry * d[:, :, 2]
        cross = self.u[:, 0] * vy - self.u[:, 1] * vx
        dot = self.u[:, 0] * vx + self.u[:, 1] * vy
        return cross / np.where(np.abs(dot) < 1e-12, 1e-12, dot)

    def signed(self, yaw, pitch, f, roll=0.0):
        """Signed angle (rad) from each line to the direction of each vanishing point at the line's
        middle: shape (hypotheses, 3, lines). roll turns the camera about its view axis."""
        return np.arctan(self._tangent(axes_in_camera(np.atleast_1d(yaw), np.atleast_1d(pitch)), f, roll))

    def score(self, yaw, pitch, f, sigma=COARSE):
        return self.score_axes(axes_in_camera(np.atleast_1d(yaw), np.atleast_1d(pitch)), f, sigma)

    def score_axes(self, d, f, sigma=COARSE, block=128):
        """score for the world axes d from axes_in_camera, BLOCK hypotheses at a time so that the
        intermediate arrays stay in the cache."""
        out = []
        for i in range(0, len(d), block):
            # arctan is odd and increasing: the smallest angle is the arctan of the smallest |tangent|
            a = np.arctan(np.abs(self._tangent(d[i:i + block], f)).min(1))
            out.append((self.w * np.exp(-0.5 * (a / sigma) ** 2)).sum(-1))
        return np.concatenate(out)

    def residuals(self, x):
        """For the fit: per line, the angle to the best-fitting vanishing point in units of the line's
        own uncertainty."""
        a = self.signed(x[0], x[1], np.exp(x[2]), x[3] if len(x) > 3 else 0.0)[0]
        k = np.abs(a).argmin(0)
        return a[k, np.arange(len(self.m))] / self.sd, k


def measure(image, mask=None, centre=None):
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    lines = join(refine(gray, find_segments(gray, mask)), w, h, centre=centre)
    # level and upright lines: the HUD, and block edges whose vanishing point is too far to matter
    keep = [line for line in lines if np.isfinite(line.sd) and line.sd < np.radians(1.0)
            and min(abs(line.u[0]), abs(line.u[1])) > np.sin(max(LEVEL, 3 * line.sd))]
    return keep, w, h


def from_lines(image: np.ndarray, mask: np.ndarray | None = None, fov_range=(20.0, 140.0), centre=None,
               height=None) -> Result | None:
    """The FOV from the directions of the edges alone (BGR or grey array). mask: True where the picture shows the
    world (not HUD, hand or menus). Returns None if there are too few straight edges. centre: the
    optical axis (x, y, pixel-centre coordinates) and height: the window's height in pixels, for a
    cropped picture (hud.py finds both); by default the picture's middle and height.

    The range fov_low..fov_high is the fitted value plus and minus 2.5 standard errors, widened by
    what leaving out the five most influential lines on either side would do, and by every other FOV
    that fewer than five lines speak against. When it is wider than MAX_RANGE, or fewer than two
    directions have at least three lines, the result is marked as not determined: the camera looks
    almost straight along the blocks, or the picture has too few edges."""
    found, w, h = measure(image, mask, centre)
    h = h if height is None else height
    if len(found) < 6:
        return None
    L = Lines(found)
    gy, gp = np.meshgrid(np.radians(np.arange(0, 90, 2.5)), np.radians(np.arange(-87.5, 88, 2.5)), indexing="ij")
    gy, gp = gy.ravel(), gp.ravel()
    grid = axes_in_camera(gy, gp)
    profile = []
    R = None if kernels.backend == "python" else kernels.lines(L)
    if R is None:
        for fov in np.arange(fov_range[0], fov_range[1] + 1e-9, 2.0):
            f = f_of(fov, h)
            coarse = L.score_axes(grid, f, sigma=2 * COARSE)
            best = None
            for k in np.argsort(-coarse)[:3]:
                x0 = np.array([gy[k], gp[k]])
                r = minimize(lambda x: -float(L.score(x[0], x[1], f)[0]), x0, method="Nelder-Mead",
                             options={"xatol": 2e-4, "fatol": 1e-7, "initial_simplex": [x0, x0 + [0.01, 0], x0 + [0, 0.01]]})
                if best is None or -r.fun > best[2]:
                    best = (float(r.x[0]), float(r.x[1]), float(-r.fun))
            profile.append((float(fov), *best))
    else:  # the same search in Rust (kernels.py)
        fovs = np.arange(fov_range[0], fov_range[1] + 1e-9, 2.0)
        best = kernels.profile(R, grid, gy, gp, np.array([f_of(fov, h) for fov in fovs]), 2 * COARSE, COARSE)
        profile = [(float(fov), float(b[0]), float(b[1]), float(b[2])) for fov, b in zip(fovs, best)]
    pf = np.array(profile)
    # Starting points all over the range. The first search is too coarse to say which FOV is right
    # when all of them fit roughly (a view straight up, where every FOV fits about equally); the fit
    # from each start is judged by how well the lines fit at their own precision.
    lim = np.log([f_of(fov_range[1], h), f_of(fov_range[0], h)])
    lower, upper = np.array([-10, -np.pi / 2, lim[0] - 0.02]), np.array([10, np.pi / 2, lim[1] + 0.02])
    npar = 3
    fits = []
    for k in range(0, len(pf), 4):
        k = k + int(np.argmax(pf[k:k + 4, 3]))
        x0 = np.clip([pf[k, 1], pf[k, 2], np.log(f_of(pf[k, 0], h))], lower + 1e-4, upper - 1e-4)
        if R is None:
            sol = least_squares(lambda x: L.residuals(x)[0], x0, loss="cauchy", f_scale=3.0, x_scale=[0.01, 0.01, 0.01],
                                bounds=(lower, upper))
        else:
            sol = kernels.least_squares_lines(R, x0, (lower, upper), [0.01, 0.01, 0.01], "cauchy", 3.0)
        r, axis = L.residuals(sol.x)
        fits.append((float((L.w * np.exp(-0.5 * (r / 3) ** 2)).sum()), sol, r, axis, np.abs(r) < 4))
    fits.sort(key=lambda t: -t[0])
    share, sol, r, axis, inl = fits[0]
    if ROLL_MAX > 0 and abs(sol.x[1]) < np.radians(60):
        # View bobbing rolls the camera while the player walks. Try the best fit with a roll as
        # well, and keep it only where it fits clearly better: most pictures have no roll, and a
        # free one there costs a little precision for nothing. Looking steeply up or down, roll
        # and yaw turn the picture alike, so a fitted roll there can be confidently wrong.
        lo4, hi4 = np.append(lower, -ROLL_MAX), np.append(upper, ROLL_MAX)
        x0 = np.clip(np.append(sol.x, 0.0), lo4 + 1e-4, hi4 - 1e-4)
        if R is None:
            rolled = least_squares(lambda x: L.residuals(x)[0], x0, loss="cauchy", f_scale=3.0, x_scale=[0.01] * 4,
                                   bounds=(lo4, hi4))
        else:
            rolled = kernels.least_squares_lines(R, x0, (lo4, hi4), [0.01] * 4, "cauchy", 3.0)
        if sol.cost - rolled.cost >= ROLL_GAIN:
            sol, npar = rolled, 4
            r, axis = L.residuals(sol.x)
            inl = np.abs(r) < 4
            share = float((L.w * np.exp(-0.5 * (r / 3) ** 2)).sum())
    yaw, pitch, f = sol.x[0], sol.x[1], float(np.exp(sol.x[2]))
    fov = fov_of(f, h)
    per_axis = tuple(int((inl & (axis == i)).sum()) for i in range(3))
    # standard error from the lines that fit, scaled up if they scatter more than their own errors say
    J = sol.jac[inl]
    n = int(inl.sum())
    note = ""
    try:
        cov = np.linalg.inv(J.T @ J) * max(1.0, float((r[inl] ** 2).sum()) / max(n - npar, 1))
        dfov = -np.degrees(2 * (h / 2 / f) / (1 + (h / 2 / f) ** 2))  # d fov / d log f
        sd = abs(dfov) * float(np.sqrt(cov[2, 2])) if cov[2, 2] > 0 else np.inf
        lead = cov @ (J * r[inl, None]).T  # what each line pulls the solution by (first order)
        pull = dfov * lead[2]
        up, down = np.sort(pull[pull > 0])[-FEW:].sum(), -np.sort(-pull[pull < 0])[-FEW:].sum() if (pull < 0).any() else 0.0
    except np.linalg.LinAlgError:
        sd, up, down = np.inf, np.inf, np.inf
    low, high = fov - 2.5 * sd - abs(up), fov + 2.5 * sd + abs(down)
    if not (np.isfinite(low) and np.isfinite(high)):
        low, high = fov_range
    # Another FOV is a rival unless clearly more lines fit only the best one than fit only the other:
    # a handful of lines (a hand, an item, something leaning) must not decide between two FOVs.
    for other in fits[1:]:
        only_best = int((inl & (np.abs(other[2]) > 4)).sum())
        only_other = int((other[4] & (np.abs(r) > 4)).sum())
        if only_best - only_other < FEW:
            o = fov_of(float(np.exp(other[1].x[2])), h)
            low, high = min(low, o), max(high, o)
    low, high = max(low, fov_range[0]), min(high, fov_range[1])
    edge = min(fov - fov_range[0], fov_range[1] - fov) < 1.0
    determined = bool(np.isfinite(sd) and high - low <= MAX_RANGE and not edge and min(sorted(per_axis)[1:]) >= 3)
    if not determined:
        note = ("the edges do not pin the FOV down: the camera looks almost straight along the blocks, or too few "
                "directions of edges are in view")
    return Result(float(np.clip(fov, *fov_range)), float(low), float(high), float(np.degrees(yaw) % 90), float(np.degrees(pitch)), share,
                  len(L), per_axis, determined, [(p[0], p[3]) for p in profile], note,
                  roll=float(np.degrees(sol.x[3])) if len(sol.x) > 3 else 0.0)


def estimate(image: np.ndarray, mask: np.ndarray | None = None, fov_range=(20.0, 140.0),
             cube_hsv=cubes_mod.TARGET_HSV, tiles=True, centre=None, height=None) -> Result | None:
    """Estimate the FOV of a screenshot (BGR array). mask: True where the picture shows the world
    (not HUD, hand or menus). Returns None if there is nothing to measure.

    Two measurements, each with its own range: the directions of all straight edges (from_lines),
    and whole cubes of the target colour (cubes.py; cube_hsv=None to leave them out). When both are
    determined and agree, they are combined, each weighted by how well it is known; when they
    disagree, the result is marked as not determined. When only one is determined, it is the answer.
    When neither is, the square block grid of floors, ceilings and side walls is tried (tiles.py,
    tiles=False to leave it out): it is made for views straight along the blocks, where the other two
    have nothing to go on. centre and height: the optical axis and the window's height, for a cropped
    picture (see from_lines); all three measurements use them.
    """
    res = _lines_and_cubes(image, mask, fov_range, cube_hsv, centre, height)
    if tiles and (res is None or not res.determined):
        T = tiles_mod.estimate(image, mask, fov_range, centre, height)
        if T is not None and T.determined:
            return Result(T.fov, T.fov_low, T.fov_high, T.yaw % 90, T.pitch, 0.0, 0, (0, 0, 0), True, [], "", "tiles",
                          res.cubes if res is not None else 0,
                          planes=[(p.name, p.distance, p.fov) for p in T.planes if p.used])
    return res


def _lines_and_cubes(image, mask, fov_range, cube_hsv, centre=None, height=None):
    L = from_lines(image, mask, fov_range, centre, height)
    C = raw = None
    if cube_hsv is not None and image.ndim == 3:
        C = raw = cubes_mod.estimate(image, mask, fov_range, cube_hsv, centre, height)
        if C is not None and (C.at_bound or C.score > CUBE_SCORE or not np.isfinite(C.sd_logf)):
            C = None
    if C is None:
        if L is None and raw is not None:
            return Result(raw.fov, fov_range[0], fov_range[1], raw.yaw, raw.pitch, 0.0, 0, (0, 0, 0), False, [],
                          "the cubes show too little of their sides to pin the FOV down", "cubes", raw.cubes)
        return L
    c_det = C.fov_high - C.fov_low <= MAX_RANGE
    edges = [segs[e] for segs, vis in cubes_mod.project(C.params, C.cubes) if segs is not None for e in sorted(vis)]
    cube_note = ("" if c_det else "the cubes are too far away or seen too squarely to pin the FOV down")
    as_cubes = Result(C.fov, C.fov_low, C.fov_high, C.yaw, C.pitch, 1.0 - min(C.score, 1.0), 0, (0, 0, 0), c_det,
                      [], cube_note, "cubes", C.cubes, edges)
    if L is None or not L.determined:
        if L is not None and not c_det:
            L.cubes, L.cube_edges = C.cubes, edges
            return L
        return as_cubes
    if not c_det:
        L.cubes, L.cube_edges = C.cubes, edges
        return L
    sl, sc = (L.fov_high - L.fov_low) / 5, (C.fov_high - C.fov_low) / 5
    if abs(L.fov - C.fov) > 2.5 * np.hypot(sl, sc):
        L.determined = False
        L.note = f"the edges ({L.fov:.2f}) and the cubes ({C.fov:.2f}) disagree"
        L.fov_low, L.fov_high = min(L.fov_low, C.fov_low), max(L.fov_high, C.fov_high)
        L.cubes, L.source, L.cube_edges = C.cubes, "both", edges
        return L
    wl, wc = 1 / sl ** 2, 1 / sc ** 2
    fov = (wl * L.fov + wc * C.fov) / (wl + wc)
    half = 2.5 / np.sqrt(wl + wc)
    L.fov, L.fov_low, L.fov_high = float(fov), float(fov - half), float(fov + half)
    L.cubes, L.source, L.cube_edges = C.cubes, "both", edges
    return L
