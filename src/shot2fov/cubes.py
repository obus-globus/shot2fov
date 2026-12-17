"""The FOV from whole cubes in the picture (aim-trainer targets, single blocks).

A cube is as deep as it is wide. Seen with one side face showing, the far edge of that face is
smaller than the near one by an amount that depends only on the focal length and on how far away
the cube is, and the cube's apparent size says how far away it is. So one cube is enough, even when
the camera looks straight along the world axes, where the directions of edges say nothing about the
focal length.

How: cubes are found by their colour (one connected blob each, whole and not cut off by the picture's
edge or the mask). The edges in and around each blob are located to a fraction of a pixel. Then the
camera's yaw, pitch and focal length (shared) and every cube's position (its own) are fitted so that
the projected outline and face boundaries of the cubes lie on those edge points. The cube's size
does not need to be known: size and distance cannot be told apart, so each cube is taken to have
side 1 and its distance is measured in its own sides.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import kernels
from .geometry import axes_in_camera, f_of, fov_of

TARGET_HSV = (12, 35, 120, 80)  # hue from, hue to, minimum saturation, minimum value (OpenCV HSV)
MIN_AREA = 400  # pixels at 720 lines; smaller blobs are too small to say much
PX_SIGMA = 0.3  # floor for the position error of an edge point, pixels
STRETCH = 6.0  # edge points closer than this (pixels) share their error (aliasing, texture)

_SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
# the 12 edges as pairs of vertex indices, with the axis each runs along
_EDGES = [(i, j, int(np.argmax(np.abs(_SIGNS[i] - _SIGNS[j])))) for i in range(8) for j in range(i + 1, 8)
          if np.abs(_SIGNS[i] - _SIGNS[j]).sum() == 2]
# the 6 faces: axis, side (+1/-1), and the edges around each
_FACES = [(k, s) for k in range(3) for s in (-1, 1)]
_FACE_EDGES = {(k, s): [e for e, (i, j, ax) in enumerate(_EDGES) if ax != k and _SIGNS[i][k] == s and _SIGNS[j][k] == s]
               for k, s in _FACES}
_CORNERS = 0.5 * _SIGNS  # vertices of a cube with side 1 about its centre
_FACE_AXIS = np.array([k for k, _ in _FACES])
_FACE_SIDE = np.array([s for _, s in _FACES], float)


@dataclass
class Blob:
    mask: np.ndarray  # bool, picture size
    box: tuple  # x0, y0, x1, y1 (end exclusive)
    area: int
    centre: np.ndarray  # pixels about the optical axis
    points: np.ndarray = None  # edge points, pixels about the optical axis (n, 2)
    normals: np.ndarray = None  # unit gradient direction at each point
    weights: np.ndarray = None
    c0: np.ndarray = None  # the optical axis in the picture, pixel-centre coordinates


def find_blobs(image, mask=None, hsv=TARGET_HSV, min_area=MIN_AREA, centre=None):
    """Whole cubes of the target colour: connected blobs that touch neither the picture's border nor
    the masked-out area. centre: the optical axis (x, y), if not the picture's middle."""
    h, w = image.shape[:2]
    c = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h0, h1, s0, v0 = hsv
    on = ((c[..., 0] >= h0) & (c[..., 0] <= h1) & (c[..., 1] >= s0) & (c[..., 2] >= v0)).astype(np.uint8)
    on = cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(on, connectivity=8)
    bad = np.zeros((h, w), np.uint8)
    bad[:3, :] = bad[-3:, :] = 1
    bad[:, :3] = bad[:, -3:] = 1
    if mask is not None:
        bad |= cv2.dilate((~mask).astype(np.uint8), np.ones((7, 7), np.uint8))
    out = []
    centre = np.array([(w - 1) / 2, (h - 1) / 2]) if centre is None else np.asarray(centre, float)
    min_area = min_area * (h / 720) ** 2
    for i in range(1, n):
        x0, y0, bw, bh, area = stats[i]
        if area < min_area:
            continue
        m = lab == i
        if bad[y0:y0 + bh, x0:x0 + bw][m[y0:y0 + bh, x0:x0 + bw]].any():
            continue
        # A cube's outline is a convex polygon of four to six corners and not much longer than wide.
        # Testing that first keeps the fit away from book spines, plank grain and flowers, which can
        # have the target colour and cost a minute of fitting each.
        cnt, _ = cv2.findContours(m[y0:y0 + bh, x0:x0 + bw].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnt, key=cv2.contourArea)
        hull = cv2.convexHull(c)
        if area < 0.9 * cv2.contourArea(hull):
            continue
        corners = len(cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True))
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        if not 4 <= corners <= 6 or max(rw, rh) > 3.0 * max(min(rw, rh), 1):
            continue
        out.append(Blob(m, (int(x0), int(y0), int(x0 + bw), int(y0 + bh)), int(area), cent[i] - centre, c0=centre))
    return out


def _sample(img, x, y, border=cv2.BORDER_CONSTANT):
    """Bilinear samples of img at points (x, y). The points are laid out 512 to a row: OpenCV's remap
    takes no map wider than 32767."""
    n = len(x)
    rows = -(-n // 512) or 1
    mx = np.zeros(rows * 512, np.float32)
    my = np.zeros(rows * 512, np.float32)
    mx[:n], my[:n] = x, y
    out = cv2.remap(img, mx.reshape(rows, 512), my.reshape(rows, 512), cv2.INTER_LINEAR, borderMode=border)
    return out.ravel()[:n]


def edge_points(image, blob, pad=6):
    """Edge points in and around a blob, located to a fraction of a pixel: the maxima of the gradient
    of a brightness-plus-yellowness image across each edge."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = blob.box
    x0, y0, x1, y1 = max(0, x0 - pad - 3), max(0, y0 - pad - 3), min(w, x1 + pad + 3), min(h, y1 + pad + 3)
    lab = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    # Colour gradient (Di Zenzo): brightness and the two colour channels together, so that an edge
    # where the picture gets darker but more yellow does not cancel out, as it does in any single
    # combination of the channels (the shaded side of a yellow cube against the sky).
    gxx = gyy = gxy = 0.0
    for ch, wgt in ((0, 1.0), (1, 2.0), (2, 2.0)):
        e = cv2.GaussianBlur(lab[..., ch], (0, 0), 0.8)
        cx = cv2.Sobel(e, cv2.CV_32F, 1, 0, ksize=3) / 8 * wgt
        cy = cv2.Sobel(e, cv2.CV_32F, 0, 1, ksize=3) / 8 * wgt
        gxx, gyy, gxy = gxx + cx * cx, gyy + cy * cy, gxy + cx * cy
    theta = 0.5 * np.arctan2(2 * gxy, gxx - gyy)
    lam = 0.5 * (gxx + gyy + np.sqrt((gxx - gyy) ** 2 + 4 * gxy ** 2))
    gx, gy = np.sqrt(lam) * np.cos(theta), np.sqrt(lam) * np.sin(theta)
    mag = np.hypot(gx, gy)
    near = cv2.dilate(blob.mask[y0:y1, x0:x1].astype(np.uint8), np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) > 0
    near[:2, :] = near[-2:, :] = False
    near[:, :2] = near[:, -2:] = False
    thr = max(4.0, 0.15 * np.percentile(mag[near], 99))
    ys, xs = np.nonzero(near & (mag > thr))
    nx, ny = gx[ys, xs] / mag[ys, xs], gy[ys, xs] / mag[ys, xs]

    def at(dx, dy):
        return _sample(mag, xs + dx, ys + dy)

    m0, mp, mm = mag[ys, xs], at(nx, ny), at(-nx, -ny)
    peak = (m0 >= mp) & (m0 > mm)
    den = mp - 2 * m0 + mm
    off = np.divide(0.5 * (mm - mp), den, out=np.zeros_like(den), where=den < -1e-6).clip(-0.5, 0.5)
    k = peak
    pts = np.stack([xs[k] + x0 + off[k] * nx[k], ys[k] + y0 + off[k] * ny[k]], 1)
    blob.points = pts - blob.c0
    blob.normals = np.stack([nx[k], ny[k]], 1)
    blob.weights = m0[k] / m0[k].max() if k.any() else m0[k]
    # distance to the nearest strong edge point, for the first, coarse stage of the fit
    strong = blob.weights > 0.25
    em = np.full((y1 - y0, x1 - x0), 255, np.uint8)
    q = np.round(pts[strong] - [x0, y0]).astype(int)
    em[q[:, 1].clip(0, y1 - y0 - 1), q[:, 0].clip(0, x1 - x0 - 1)] = 0
    blob.dist = cv2.distanceTransform(em, cv2.DIST_L2, 3)
    blob.dist_origin = np.array([x0, y0]) - blob.c0
    rng = np.random.default_rng(0)
    blob.sample = rng.choice(np.flatnonzero(strong), size=min(300, int(strong.sum())), replace=False)
    return blob


def _cube(c, A, corners=None):
    """Projected vertices (8, 2) before dividing by depth, depths, and the visible faces of a cube
    with side 1 centred at c (camera coordinates), axes A (rows: world axes in the camera frame).
    corners: _CORNERS @ A, if already at hand."""
    v = c[None] + (_CORNERS @ A if corners is None else corners)
    normal = _FACE_SIDE[:, None] * A[_FACE_AXIS]  # outward normal of every face
    facing = (normal * (c + 0.5 * normal)).sum(1) < 0  # towards the camera
    return v, [face for face, yes in zip(_FACES, facing) if yes]


def project(params, ncubes):
    """For every cube: all 12 edges as (a, b) pixel pairs (None if the cube is not in front of the
    camera) and the ids of the visible ones, from the parameter vector
    [yaw, pitch, log f, (px, py, log z) per cube]."""
    yaw, pitch, lf = params[:3]
    f = np.exp(lf)
    A = axes_in_camera(yaw, pitch)
    corners = _CORNERS @ A
    out = []
    for i in range(ncubes):
        px, py, lz = params[3 + 3 * i: 6 + 3 * i]
        z = np.exp(lz)
        c = np.array([px * z / f, py * z / f, z])
        v, vis = _cube(c, A, corners)
        if (v[:, 2] < 0.05).any():
            out.append((None, set()))
            continue
        p = f * v[:, :2] / v[:, 2:]
        out.append(([(p[i0], p[j0]) for i0, j0, _ in _EDGES], {e for face in vis for e in _FACE_EDGES[face]}))
    return out


def _associate(blob, proj, reach):
    """For each edge point the visible edge it belongs to (edge id 0-11) or -1: the nearest one
    within REACH pixels that runs across the point's gradient."""
    segs, visible = proj
    idx = np.full(len(blob.points), -1)
    if segs is None:
        return idx
    best = np.full(len(blob.points), np.inf)
    for e in visible:
        a, b = segs[e]
        d = b - a
        L = np.hypot(*d)
        if L < 1e-6:
            continue
        u = d / L
        n = np.array([-u[1], u[0]])
        rel = blob.points - a
        t = rel @ u
        across = np.abs(rel @ n)
        along_out = np.maximum(np.maximum(-t, t - L), 0)
        dist = np.hypot(across, along_out)
        ok = (np.abs(blob.normals @ n) > np.cos(np.radians(30))) & (dist < reach) & (dist < best)
        best[ok], idx[ok] = dist[ok], e
    return idx


def _by_edge(blobs, assoc):
    """What _residuals needs of the associations, worked out once per fit: per blob, the points
    that belong to an edge, the square roots of the weights, the edges, and their points."""
    out = []
    for blob, idx in zip(blobs, assoc):
        edges = np.unique(idx[idx >= 0])
        at = [np.flatnonzero(idx == e) for e in edges]
        out.append((idx >= 0, np.sqrt(blob.weights), edges, [(k, blob.points[k]) for k in at]))
    return out


def _residuals(params, blob, k_all, root_w, edges, points):
    """Distances of a blob's edge points to the edges they belong to (see _by_edge), in units of
    their error. params: yaw, pitch, log f and the cube's own three."""
    (segs, _), = project(params, 1)
    if segs is None:
        return np.full(int(k_all.sum()), 50.0)
    r = np.zeros(len(blob.points))
    if len(edges):
        a = np.array([segs[e][0] for e in edges])
        d = np.array([segs[e][1] for e in edges]) - a
        n = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
        for (k, pts), ae, ne in zip(points, a, n):
            r[k] = (pts - ae) @ ne
    return (r * root_w / PX_SIGMA)[k_all]


def _chamfer(params, blob, cap=15.0, per_edge=16):
    """Residuals of the coarse stage: distances from points along every visible predicted edge to
    the nearest edge point, and from a sample of the edge points to the nearest visible predicted
    edge, both capped. Wide basin, so it works from a rough start. params as for _residuals."""
    (segs, vis), = project(params, 1)
    if segs is None:
        return np.full(12 * per_edge + len(blob.sample), cap)
    hh, ww = blob.dist.shape
    t = (np.arange(per_edge) + 0.5) / per_edge
    near = np.zeros((12, per_edge))  # invisible edges count 0
    pts = blob.points[blob.sample]
    best = np.full(len(pts), cap)
    shown = sorted(vis)
    if shown:
        a = np.array([segs[e][0] for e in shown])  # (edges, 2)
        b = np.array([segs[e][1] for e in shown])
        q = a[:, None] + t[:, None] * (b - a)[:, None] - blob.dist_origin  # (edges, per_edge, 2)
        inside = (q[..., 0] >= 0) & (q[..., 0] <= ww - 1) & (q[..., 1] >= 0) & (q[..., 1] <= hh - 1)
        d = _sample(blob.dist, q[..., 0].ravel(), q[..., 1].ravel(), cv2.BORDER_REPLICATE).reshape(inside.shape)
        near[shown] = np.where(inside, np.minimum(d, cap), cap)
        d = b - a
        L = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
        u = d / L[:, None]
        rel = pts[None] - a[:, None]  # (edges, points, 2)
        tt = np.matmul(rel, u[:, :, None])[..., 0].clip(0, L[:, None])
        off = rel - tt[..., None] * u[:, None]
        best = np.minimum(best, np.hypot(off[..., 0], off[..., 1]).min(0))
    return np.concatenate((near.ravel(), best))


class _PerCube:
    """The residuals of all cubes, from a function of one cube's (_residuals, _chamfer), keeping
    every cube's part from the last call. least_squares takes the Jacobian by finite differences,
    one parameter at a time, and a cube's own parameters change only its own part: map, given to
    least_squares as its workers, works out only that part again."""

    def __init__(self, one, blobs, extra=None):
        self.one, self.blobs = one, blobs
        self.extra = extra if extra is not None else [()] * len(blobs)
        self.x = self.parts = None

    def _part(self, x, i):
        return self.one(np.concatenate((x[:3], x[3 + 3 * i: 6 + 3 * i])), self.blobs[i], *self.extra[i])

    def __call__(self, x):
        self.x, self.parts = x.copy(), [self._part(x, i) for i in range(len(self.blobs))]
        return np.concatenate(self.parts)

    def map(self, fun, points):
        """[fun(x) for x in points], for fun = this function (as least_squares wraps it)."""
        out = []
        for x in points:
            moved = np.flatnonzero(x != self.x) if self.x is not None else []
            if len(moved) == 1 and moved[0] >= 3:
                i = (moved[0] - 3) // 3
                parts = list(self.parts)
                parts[i] = self._part(x, i)
            else:
                parts = [self._part(x, i) for i in range(len(self.blobs))]
            out.append(np.concatenate(parts))
        return out


def _start(blob, yaw, pitch, f):
    """Position of a cube whose outline has the blob's centroid and area."""
    corners = _CORNERS @ axes_in_camera(yaw, pitch)
    px, py, z = blob.centre[0], blob.centre[1], 10.0
    for _ in range(3):
        v = np.array([px * z / f, py * z / f, z])[None] + corners  # the vertices, as in _cube
        if (v[:, 2] < 0.05).any():
            break
        hull = cv2.convexHull((f * v[:, :2] / v[:, 2:]).astype(np.float32))
        mom = cv2.moments(hull)
        if mom["m00"] <= 1e-6:
            break
        z *= np.sqrt(mom["m00"] / blob.area)
        # the outline's centroid is off the centre's projection when a side face shows
        px += blob.centre[0] - mom["m10"] / mom["m00"]
        py += blob.centre[1] - mom["m01"] / mom["m00"]
    return np.array([px, py, np.log(z)])


def _iou(blob, params3, yaw, pitch, f, scale):
    """Overlap of the predicted outline of a cube with its blob, on a reduced raster."""
    px, py, lz = params3
    z = np.exp(lz)
    v = np.array([px * z / f, py * z / f, z])[None] + _CORNERS @ axes_in_camera(yaw, pitch)  # as in _cube
    if (v[:, 2] < 0.05).any():
        return 0.0
    p = f * v[:, :2] / v[:, 2:]
    x0, y0, x1, y1 = blob.box
    pad = max(x1 - x0, y1 - y0) // 2 + 2
    origin = np.array([x0 - pad, y0 - pad]) - blob.c0
    if getattr(blob, "_scale", None) != scale:
        big = np.zeros((y1 - y0 + 2 * pad, x1 - x0 + 2 * pad), np.uint8)
        big[pad:pad + y1 - y0, pad:pad + x1 - x0] = blob.mask[y0:y1, x0:x1]
        blob._small = cv2.resize(big, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) > 0
        blob._scale = scale
    pred = np.zeros(blob._small.shape, np.uint8)
    q = np.round((cv2.convexHull(p.astype(np.float32))[:, 0] - origin) * scale * 16).astype(np.int32)
    cv2.fillConvexPoly(pred, q, 1, lineType=cv2.LINE_8, shift=4)
    pred = pred > 0
    return (pred & blob._small).sum() / max((pred | blob._small).sum(), 1)


def _score(x, blobs, cap=3.0):
    """Mean squared distance (pixels) of all edge points to the nearest visible edge of the fitted
    cubes, each capped at CAP; the same yardstick for every candidate solution."""
    tot, n = 0.0, 0
    for blob, pr in zip(blobs, project(x, len(blobs))):
        idx = _associate(blob, pr, cap)
        d = np.full(len(blob.points), cap)
        segs = pr[0]
        if segs is not None:
            for e in np.unique(idx[idx >= 0]):
                a, b = segs[e]
                dd = b - a
                nn = np.array([-dd[1], dd[0]]) / max(np.hypot(*dd), 1e-9)
                k = idx == e
                d[k] = np.abs((blob.points[k] - a) @ nn)
        tot += float((blob.weights * np.minimum(d, cap) ** 2).sum())
        n += float(blob.weights.sum())
    return tot / max(n, 1e-9)


def fit(image, blobs, h, starts=None, fov_range=(20.0, 140.0), lead=2, nstarts=12):
    """With more than LEAD cubes, the search runs on the LEAD largest, and all of them are then fitted
    from the best solution found; that is several times faster and the largest cubes say the most."""
    if starts is None and len(blobs) > lead:
        first = _fit(image, blobs[:lead], h, None, fov_range, nstarts)
        if first is None:
            return None
        x = first[1].x
        return _fit(image, blobs, h, [(x[0], x[1], fov_of(float(np.exp(x[2])), h))], fov_range, nstarts,
                    known=x[3:])
    return _fit(image, blobs, h, starts, fov_range, nstarts)


def _fit(image, blobs, h, starts=None, fov_range=(20.0, 140.0), nstarts=12, known=None):
    """Fit yaw, pitch, focal length and the cubes' positions. starts: optional list of (yaw, pitch,
    fov) to start from; else a search over all of them by how well the cubes' outlines match the
    blobs. Returns the best least_squares solution, its residuals and associations, or None."""
    for b in blobs:
        if b.points is None:
            edge_points(image, b)
    if starts is None:
        cand = []
        for fov in np.arange(fov_range[0] + 7.5, fov_range[1], 15.0):
            f = f_of(fov, h)
            for yaw in np.radians(np.arange(0, 90, 10.0)):
                for pitch in np.radians(np.arange(-80, 81, 10.0)):
                    sc = 0.0
                    for b in blobs:
                        scale = min(1.0, 40.0 / max(b.box[2] - b.box[0], b.box[3] - b.box[1]))
                        sc += _iou(b, _start(b, yaw, pitch, f), yaw, pitch, f, scale)
                    cand.append((sc, yaw, pitch, fov))
        cand.sort(key=lambda t: -t[0])
        starts, seen = [], []
        for sc, yaw, pitch, fov in cand:
            key = (round(yaw / 0.2), round(pitch / 0.2), round(fov / 20))
            if key in seen:
                continue
            seen.append(key)
            starts.append((yaw, pitch, fov))
            if len(starts) == nstarts:
                break
    lim = np.log([f_of(fov_range[1], h), f_of(fov_range[0], h)])
    rust = None if kernels.backend == "python" else kernels.cubes(blobs)
    best = None
    for yaw, pitch, fov in starts:
        f = f_of(fov, h)
        pos = [_start(b, yaw, pitch, f) for b in blobs]
        if known is not None:  # positions already fitted for the first cubes
            pos[:len(known) // 3] = np.reshape(known, (-1, 3))
        x = np.r_[yaw, pitch, np.log(f), np.concatenate(pos)]
        lower = np.r_[-10, -np.pi / 2, lim[0] - 0.05, np.tile([-1e5, -1e5, -3.0], len(blobs))]
        upper = np.r_[10, np.pi / 2, lim[1] + 0.05, np.tile([1e5, 1e5, 8.0], len(blobs))]
        x = np.clip(x, lower + 1e-6, upper - 1e-6)
        if rust is None:
            coarse = _PerCube(_chamfer, blobs)
            x = least_squares(coarse, x, loss="soft_l1", f_scale=2.0, bounds=(lower, upper), workers=coarse.map,
                              x_scale=np.r_[0.01, 0.01, 0.01, np.tile([1.0, 1.0, 0.01], len(blobs))], max_nfev=150).x
        else:  # the same in Rust (kernels.py)
            x_scale = np.r_[0.01, 0.01, 0.01, np.tile([1.0, 1.0, 0.01], len(blobs))]
            x = kernels.least_squares_cubes(rust, False, x, (lower, upper), x_scale, "soft_l1", 2.0, 150).x
        sol = None
        for reach in (4.0, 3.0, 2.0, 2.0):
            assoc = [_associate(b, pr, reach) for b, pr in zip(blobs, project(x, len(blobs)))]
            if sum((a >= 0).sum() for a in assoc) < 8 * len(blobs):
                sol = None
                break
            if rust is None:
                fine = _PerCube(_residuals, blobs, _by_edge(blobs, assoc))
                sol = least_squares(fine, x, loss="soft_l1", f_scale=3.0, workers=fine.map,
                                    x_scale=np.r_[0.01, 0.01, 0.01, np.tile([1.0, 1.0, 0.01], len(blobs))],
                                    bounds=(lower, upper), max_nfev=200)
            else:
                rust.set_assoc([np.asarray(a, np.int64) for a in assoc])
                sol = kernels.least_squares_cubes(rust, True, x, (lower, upper), x_scale, "soft_l1", 3.0, 200)
            x = sol.x
        if sol is None:
            continue
        sc = _score(x, blobs)
        if best is None or sc < best[0]:
            best = (sc, sol, assoc)
    return best


MAX_CUBES = 4  # the largest this many blobs are used
MIN_POINTS = 20  # edge points a blob needs to be fitted
BLOB_SCORE = 0.4  # a blob whose edge points are further off than this (pixels squared) is not one whole cube
EDGE_SIGMA = 0.3  # pixels: how far a whole edge can be off, from the pixel grid (see covariance)


def covariance(sol, blobs, assoc):
    """Covariance of the parameters. Two parts: the scatter of the edge points about the fit, with
    neighbouring points counted as one per STRETCH pixels; and an error shared by all points of one
    edge. Minecraft draws without antialiasing, so an edge that runs level or upright on screen lies
    on a pixel boundary, up to half a pixel from where it really is, all along its length. Head-on
    cubes are made of such edges, and their FOV comes from the difference of two sizes, which
    magnifies it (half a pixel was 1.25 degrees on a cube 3 blocks away)."""
    r, J = sol.fun, sol.jac
    edge = np.concatenate([np.where(a >= 0, a + 12 * i, -1)[a >= 0] for i, a in enumerate(assoc)])
    wts = np.concatenate([np.sqrt(b.weights[a >= 0]) / PX_SIGMA for b, a in zip(blobs, assoc)])
    inl = np.abs(r) * PX_SIGMA < 1.5
    if inl.sum() < J.shape[1] + 3:
        return None
    Ji, ri = J[inl], r[inl]
    s2 = max(1.0, float(np.median(ri ** 2) / 0.4549))
    A = Ji.T @ Ji
    # a direction the points say nothing about (a cube seen square-on, one face only) must come out
    # as a huge variance, not as whatever an inverse of a nearly singular matrix gives
    try:
        Ainv = np.linalg.inv(A + np.eye(len(A)) * 1e-10 * np.trace(A))
    except np.linalg.LinAlgError:
        return None
    cov = Ainv * s2 * STRETCH
    proj = project(sol.x, len(blobs))
    G = np.zeros((J.shape[1], J.shape[1]))
    for e in np.unique(edge[inl]):
        k = inl & (edge == e)
        g = Ji[k[inl]].T @ wts[k]
        # an edge that crosses n pixel rows and n columns at least averages over n steps of the staircase
        a, b = proj[e // 12][0][e % 12]
        steps = max(1.0, min(abs(b[0] - a[0]), abs(b[1] - a[1])))
        G += EDGE_SIGMA ** 2 / steps * np.outer(g, g)
    return cov + Ainv @ G @ Ainv


@dataclass
class CubeFit:
    fov: float
    fov_low: float
    fov_high: float
    yaw: float  # degrees, modulo 90
    pitch: float
    cubes: int
    score: float  # mean squared distance of the edge points to the fitted cubes (pixels, capped at 3)
    at_bound: bool  # the fit ran into the end of the FOV range
    params: np.ndarray
    sd_logf: float


def estimate(image, mask=None, fov_range=(20.0, 140.0), hsv=TARGET_HSV, centre=None, height=None):
    """FOV from the whole cubes of the target colour alone. Returns a CubeFit or None. centre: the
    optical axis (x, y) and height: the window's height in pixels, if the picture was cropped."""
    h = image.shape[0] if height is None else height
    blobs = find_blobs(image, mask, hsv, centre=centre)
    if not blobs:
        return None
    blobs = sorted(blobs, key=lambda b: -b.area)[:MAX_CUBES]
    for b in blobs:
        edge_points(image, b)
    blobs = [b for b in blobs if len(b.points) >= MIN_POINTS]  # a flat patch of the colour has no outline
    if not blobs:
        return None
    while True:
        best = fit(image, blobs, h, fov_range=fov_range)
        if best is None:
            return None
        score, sol, assoc = best
        # A blob that is not one whole cube (two cubes that overlap on screen, a cube with something
        # in front) does not fit; leave out the worst one and fit the rest again.
        each = [_score(np.r_[sol.x[:3], sol.x[3 + 3 * i: 6 + 3 * i]], [b]) for i, b in enumerate(blobs)]
        worst = int(np.argmax(each))
        if len(blobs) == 1 or each[worst] <= BLOB_SCORE:
            break
        keep = [i for i in range(len(blobs)) if i != worst]
        blobs = [blobs[i] for i in keep]
        # refit the rest from where the fit was, without searching again
        x = sol.x
        again = _fit(image, blobs, h, [(x[0], x[1], fov_of(float(np.exp(x[2])), h))], fov_range,
                     known=np.concatenate([x[3 + 3 * i: 6 + 3 * i] for i in keep]))
        if again is not None:
            score, sol, assoc = again
            each = [_score(np.r_[sol.x[:3], sol.x[3 + 3 * i: 6 + 3 * i]], [b]) for i, b in enumerate(blobs)]
            if max(each) <= BLOB_SCORE:
                break
    cov = covariance(sol, blobs, assoc)
    f = float(np.exp(sol.x[2]))
    fov = fov_of(f, h)
    at_bound = not (fov_range[0] + 0.5 < fov < fov_range[1] - 0.5)
    sd = np.inf if cov is None or not np.isfinite(cov[2, 2]) or cov[2, 2] <= 0 else float(np.sqrt(cov[2, 2]))
    dfov = np.degrees(2 * (h / 2 / f) / (1 + (h / 2 / f) ** 2))
    half = 2.5 * dfov * sd
    return CubeFit(fov, max(fov_range[0], fov - half), min(fov_range[1], fov + half),
                   float(np.degrees(sol.x[0]) % 90), float(np.degrees(sol.x[1])), len(blobs), score, at_bound, sol.x, sd)
