"""Vertical field of view of one Minecraft screenshot.

Minecraft worlds are built from axis-aligned blocks, so the straight edges in a screenshot run along
three world directions, and the edges of each direction meet in one vanishing point. Where the three
points lie is fixed by three numbers: the camera's yaw (modulo 90 degrees), its pitch, and the focal
length. Minecraft's camera does not roll and looks through the middle of the picture, so nothing else
is free. The estimate is the (yaw, pitch, focal length) that the most edge length agrees with.

Conventions: yaw + = turned right, pitch + = looking down, FOV is vertical, as in Minecraft:
focal length in pixels f = (height / 2) / tan(fov / 2).
"""

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import minimize

SIGMA = np.radians(1.0)  # how well a segment has to point at a vanishing point to count for it
WORK_WIDTH = 960  # the picture is brought to this width before looking for edges
MIN_LEN = 0.03  # shortest edge that counts, as a fraction of the picture's width
MAX_SEG = 600  # at most this many edges, the longest first
FEW = 5  # an estimate that rests on no more than this many edges is not trusted (see estimate)
SCREEN_ALIGNED = np.radians(0.4)  # closer than this to level or upright counts as drawn on the screen
BLUR = 1.2  # smoothing before edge detection (pixels at WORK_WIDTH); more loses the short edges of terrain


def f_of(fov_deg, height):
    return height / 2 / np.tan(np.radians(fov_deg) / 2)


def fov_of(f, height):
    return float(np.degrees(2 * np.arctan(height / 2 / f)))


def axes_in_camera(yaw, pitch):
    """The three world axes as seen from the camera (rows), for arrays of yaw and pitch (rad).
    Camera x is right, y down, z forward; the world's y is down."""
    yaw, pitch = np.asarray(yaw, float), np.asarray(pitch, float)
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    z = np.zeros_like(cy)
    # C = Ry(yaw) Rx(-pitch); world axis k in camera coordinates is row k of C
    return np.stack([np.stack([cy, -sy * sp, sy * cp], -1),
                     np.stack([z, cp, sp], -1),
                     np.stack([-sy, -cy * sp, cy * cp], -1)], -2)


def find_segments(gray: np.ndarray, mask: np.ndarray | None = None, min_len: float = MIN_LEN):
    """Straight edges of a grey picture as rows (x1, y1, x2, y2), in the picture's own pixels, without
    those that are exactly level or upright. min_len is a fraction of the picture's width. Local contrast is raised first, which brings out
    the soft edges between blocks of the same kind that differ only in shading."""
    h, w = gray.shape
    s = WORK_WIDTH / w
    small = cv2.resize(gray, (WORK_WIDTH, max(1, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    img = cv2.GaussianBlur(cv2.createCLAHE(4.0, (4, 4)).apply(np.ascontiguousarray(small)), (0, 0), BLUR)
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(img)[0]
    if lines is None:
        return np.zeros((0, 4))
    seg = lines.reshape(-1, 4).astype(float) / s
    dx, dy = np.abs(seg[:, 2] - seg[:, 0]), np.abs(seg[:, 3] - seg[:, 1])
    length = np.hypot(dx, dy)
    keep = length >= min_len * w
    # Lines that are level or upright on screen are left out: those that leave the pixel row or
    # column they start in by no more than three pixels (at 1280 wide), or by less than 0.4 degrees.
    # Two reasons. HUD panels, chat lines and the hotbar are made of such lines, and a vanishing point
    # gets pulled onto them (the top edge of the chat box alone moved one estimate by 6 degrees). And
    # a level block edge over a textured wall is found in pieces that each slant by a pixel or two,
    # all the same way, which reads as a small yaw that is not there. Block edges are only level or
    # upright when their vanishing point is very far away, and then they say next to nothing about the
    # focal length.
    keep &= np.minimum(dx, dy) > np.maximum(3.0 * w / 1280, length * np.sin(SCREEN_ALIGNED))
    if mask is not None:
        mx = ((seg[:, 0] + seg[:, 2]) / 2).astype(int).clip(0, w - 1)
        my = ((seg[:, 1] + seg[:, 3]) / 2).astype(int).clip(0, h - 1)
        keep &= mask[my, mx]
    return seg[keep]


class Edges:
    """Segments prepared for scoring: midpoints and unit directions about the picture's centre."""

    def __init__(self, seg, width, height):
        self.seg = seg
        self.m = np.stack([(seg[:, 0] + seg[:, 2]) / 2 - (width - 1) / 2, (seg[:, 1] + seg[:, 3]) / 2 - (height - 1) / 2], 1)
        u = seg[:, 2:4] - seg[:, 0:2]
        self.len = np.linalg.norm(u, axis=1)
        self.u = u / self.len[:, None]
        self.w = self.len / max(self.len.sum(), 1e-9)

    def angles(self, yaw, pitch, f):
        """Angle (rad) between every segment and the direction to each vanishing point at its
        midpoint: shape (hypotheses, 3, segments). yaw and pitch are arrays, f one number."""
        d = axes_in_camera(yaw, pitch)[..., None]  # (H, 3 axes, 3 components, 1)
        rx, ry = self.m[:, 0] / f, self.m[:, 1] / f
        vx = d[:, :, 0] - rx * d[:, :, 2]  # image motion of a point at the midpoint moved along the axis
        vy = d[:, :, 1] - ry * d[:, :, 2]
        cos = np.abs(self.u[:, 0] * vx + self.u[:, 1] * vy) / (np.hypot(vx, vy) + 1e-12)
        return np.arccos(np.clip(cos, 0, 1))

    def score(self, yaw, pitch, f, sigma=SIGMA, w=None):
        """Share of the edge length that points at one of the three vanishing points (0 to 1), per
        hypothesis. w: other weights than the segments' lengths."""
        a = self.angles(np.atleast_1d(yaw), np.atleast_1d(pitch), f).min(1)
        return ((self.w if w is None else w) * np.exp(-0.5 * (a / sigma) ** 2)).sum(-1)


@dataclass
class Result:
    fov: float  # effective vertical FOV, degrees
    fov_low: float  # 95 % range from resampling the edges (see estimate)
    fov_high: float
    yaw: float  # degrees, modulo 90
    pitch: float  # degrees, + = down
    score: float  # share of the edge length that fits (0 to 1)
    segments: int
    per_axis: tuple  # segments that fit each world axis: sideways, vertical, depth
    determined: bool  # False: the edges in this picture do not pin the FOV down
    profile: list = field(default_factory=list)  # (fov, best score at that fov)
    note: str = ""


def _best_pose(edges, f, starts):
    """Yaw and pitch that fit best at a fixed focal length, from a few starting points."""
    best = None
    for y0, p0 in starts:
        x0 = np.array([y0, p0])
        r = minimize(lambda x: -float(edges.score(x[0], x[1], f)[0]), x0, method="Nelder-Mead",
                     options={"xatol": 2e-4, "fatol": 1e-7, "initial_simplex": [x0, x0 + [0.01, 0], x0 + [0, 0.01]]})
        if best is None or -r.fun > best[2]:
            best = (float(r.x[0]), float(r.x[1]), float(-r.fun))
    return best


def estimate(image: np.ndarray, mask: np.ndarray | None = None, fov_range=(20.0, 140.0), resamples: int = 300,
             seed: int = 0) -> Result | None:
    """Estimate the FOV of a screenshot (BGR or grey array). mask: True where the picture shows the
    world (not HUD, hand or menus). Returns None if there are too few straight edges.

    For every FOV in the range the best yaw and pitch are found; the FOV whose best fit is the best of
    all is the estimate. How far to trust it comes from resampling: the same comparison is repeated
    with the edges drawn at random with replacement (in two ways, see the comments below), and
    fov_low..fov_high is where 95 % of those repeats put the best FOV. When the camera looks almost straight along the blocks, or only one
    direction of edges is in view, every FOV fits about equally and the repeats scatter over the whole
    range; the result is then marked as not determined."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    seg = find_segments(gray, mask)
    if len(seg) < 6:
        return None
    if len(seg) > MAX_SEG:  # the longest ones carry the geometry
        seg = seg[np.argsort(-np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]))[:MAX_SEG]]
    edges = Edges(seg, w, h)
    longest = Edges(seg[np.argsort(-edges.len)[:150]], w, h)  # enough to find where to start looking
    gy, gp = np.meshgrid(np.radians(np.arange(0, 90, 2.5)), np.radians(np.arange(-87.5, 88, 2.5)), indexing="ij")
    gy, gp = gy.ravel(), gp.ravel()

    def at(fov, starts=None):
        f = f_of(fov, h)
        if starts is None:  # no idea yet: the best cells of a coarse grid over all directions
            coarse = longest.score(gy, gp, f, sigma=2 * SIGMA)
            starts = [(gy[k], gp[k]) for k in np.argsort(-coarse)[:3]]
        yaw, pitch, sc = _best_pose(edges, f, starts)
        a = edges.angles(np.array([yaw]), np.array([pitch]), f)[0].min(0)
        return fov, yaw, pitch, sc, np.exp(-0.5 * (a / SIGMA) ** 2)

    rows = [at(fov) for fov in np.arange(fov_range[0], fov_range[1] + 1e-9, 2.0)]
    top = max(rows, key=lambda r: r[3])
    for fov in top[0] + np.arange(-1.75, 1.76, 0.25):  # finer around the best
        if fov_range[0] <= fov <= fov_range[1] and abs(fov - top[0]) > 1e-9:
            rows.append(at(fov, [(top[1], top[2])]))
    rows.sort(key=lambda r: r[0])
    fovs = np.array([r[0] for r in rows])
    K = np.stack([r[4] for r in rows])  # (fov, segment): how well each segment fits at each FOV's best pose
    best = max(rows, key=lambda r: r[3])
    fov, yaw, pitch, sc = best[:4]
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(seg), np.full(len(seg), 1 / len(seg)), size=resamples).T  # (segment, repeat)
    wb = counts * edges.w[:, None]
    wb = wb / wb.sum(0)
    picks = fovs[np.argmax(K @ wb, axis=0)]
    fov_low, fov_high = (float(v) for v in np.percentile(picks, [2.5, 97.5]))
    # The comparison above keeps each FOV's yaw and pitch as fitted to all edges, which shows whether
    # another FOV far away fits as well, but understates how far the best one can wander. So the fit
    # is also redone in full, from the best solution, for some of the resampled sets.
    x0 = np.array([yaw, pitch, np.log(f_of(fov, h))])
    lim = np.log([f_of(fov_range[1], h), f_of(fov_range[0], h)])
    near = []
    for k in range(min(40, resamples)):
        r = minimize(lambda x: -float(edges.score(x[0], x[1], np.exp(np.clip(x[2], *lim)), w=wb[:, k])[0]), x0,
                     method="Nelder-Mead", options={"xatol": 3e-4, "fatol": 1e-6, "maxiter": 200,
                                                    "initial_simplex": [x0] + [x0 + np.eye(3)[i] * 0.01 for i in range(3)]})
        near.append(fov_of(float(np.exp(np.clip(r.x[2], *lim))), h))
    lo2, hi2 = np.percentile(near, [2.5, 97.5])
    fov_low, fov_high = min(fov_low, float(lo2), fov), max(fov_high, float(hi2), fov)
    # Resampling rarely leaves out a particular handful of edges, so it does not notice when a
    # handful decides. For every other FOV: would it fit as well as the best one without the FEW
    # edges that speak most against it? If so it belongs to the range.
    gain = edges.w * (K[np.argmin(np.abs(fovs - fov))] - K)  # (fov, segment): what each edge adds to the best one's lead
    lead = gain.sum(1) - np.sort(gain, axis=1)[:, -FEW:].sum(1)
    rivals = fovs[lead <= 0]
    fov_low, fov_high = min(fov_low, float(rivals.min())), max(fov_high, float(rivals.max()))
    a = edges.angles(np.array([yaw]), np.array([pitch]), f_of(fov, h))[0]
    which = np.where(a.min(0) < 2 * SIGMA, a.argmin(0), -1)
    per_axis = tuple(int((which == i).sum()) for i in range(3))
    edge = min(fov - fov_range[0], fov_range[1] - fov) < 1.0
    determined = bool(fov_high - fov_low <= 10 and not edge)
    note = "" if determined else ("the edges do not pin the FOV down: the camera looks almost straight along the "
                                  "blocks, or too few directions of edges are in view")
    return Result(float(fov), fov_low, fov_high, float(np.degrees(yaw) % 90), float(np.degrees(pitch)), float(sc), len(seg),
                  per_axis, determined, [(float(r[0]), float(r[3])) for r in rows], note)
