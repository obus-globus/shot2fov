"""The Minecraft HUD as a ruler: where the picture's middle was, and whether it was cropped or resized.

The game draws the crosshair at the middle of the window and the hotbar, 182 by 22 GUI pixels,
centred at its bottom edge. A GUI pixel is a whole number of screen pixels, the GUI scale. So in a
picture straight from the game the crosshair marks the optical axis, the hotbar's width is a whole
multiple of 182, and its pixels are square. A crop moves both off the picture's middle; a resize
makes a GUI pixel a fraction of a screen pixel; a stretch makes it oblong.

Neither is drawn exactly at the middle: the game rounds the window to whole GUI pixels, which puts
the hotbar's middle up to half a GUI pixel either side of it, and the crosshair, for common window
sizes, half a GUI pixel below it (1.8.9, 1.12.2) or above it (1.20.1 on). analyse gives the
crosshair's own position; estimate_about measures the FOV at both versions' axes and widens the
range for what is left.
"""

import dataclasses
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import minimize

HOTBAR_W, HOTBAR_H = 182, 22
ARM = 4  # GUI pixels of each crosshair arm beyond its middle pixel
SOFT_MIN = 0.7  # correlation on the blurred picture a rough place must reach to be fitted
HOTBAR_MIN = 0.9  # correlation a hotbar must reach (straight from the game: 0.99; fits below 0.9 were wrong in tests)
RESIZED = 0.005  # a GUI pixel this far (share) from a whole number of pixels means the picture was resized
STRETCHED = 0.005  # and GUI pixels this far from square, that it was stretched


def _hotbar_template():
    """Grey levels of the hotbar's opaque frame at GUI resolution, and where they are known, on a
    canvas one GUI pixel larger on the left, right and top (where the selection box reaches). The
    slot interiors are translucent and hold items, so they are left out."""
    t = np.full((HOTBAR_H, HOTBAR_W), 93.0, np.float32)
    known = np.ones(t.shape, bool)
    t[0], t[-1], t[:, 0], t[:, -1] = 0, 0, 0, 0
    t[1, 1:-1] = 147
    t[19, 1:-2] = 126
    t[2:21, -2] = 71
    t[1, -2] = 109
    for k in range(9):
        x = 3 + 20 * k
        known[3:19, x:x + 16] = False
        t[2:20, x + 16] = 126
        if k < 8:
            t[2:20, x + 18] = 126
    known[1:21, 1] = False
    canvas = np.zeros((HOTBAR_H + 1, HOTBAR_W + 2), np.float32)
    ck = np.zeros(canvas.shape, bool)
    canvas[1:, 1:-1], ck[1:, 1:-1] = t, known
    return canvas, ck


def _selection():
    """The box around the selected slot, 24 by 23 GUI pixels from one left of and one above the slot.
    Its left column is translucent and its bottom row differs between versions: left out."""
    s = np.zeros((23, 24), np.float32)
    k = np.ones(s.shape, bool)
    s[1:, 1], s[1, 1:22] = 225, 225  # GUI column and row 0 of the slot
    s[2:22, 2], s[2, 2:22] = 165, 165
    s[3:21, 3], s[3, 3:21] = 99, 99
    s[3:21, 20], s[20, 3:21] = 218, 218
    s[2:22, 21], s[21, 2:22] = 165, 165
    s[1:22, 22] = 99
    s[1, 22] = 165
    s[1:22, 23] = 32
    s[0], s[1, 23] = 0, 0
    k[4:20, 4:20] = False
    k[:, 0] = False
    k[22] = False
    return s, k


def _with_selection(slot):
    """The hotbar canvas with the selection box over slot (0 to 8)."""
    t, k = CANVAS.copy(), CANVAS_KNOWN.copy()
    s, sk = _selection()
    x = 20 * slot
    t[:, x:x + 24] = np.where(sk, s, t[:, x:x + 24])
    k[:, x:x + 24] = sk
    return t, k.astype(np.float32)


CANVAS, CANVAS_KNOWN = _hotbar_template()
TEMPLATE, KNOWN = CANVAS[1:, 1:-1], CANVAS_KNOWN[1:, 1:-1]
SELECTED = [_with_selection(k) for k in range(9)]
SELECTED_STACK = [np.stack([t, kn]) for t, kn in SELECTED]  # drawing and known share, drawn together


@dataclass
class Hotbar:
    x0: float  # left edge of the hotbar, picture pixels (edges at integers)
    y0: float  # top edge
    px: float  # screen pixels per GUI pixel across
    py: float  # and down
    score: float  # correlation with the template
    slot: int = 0  # the selected slot (0 to 8)

    @property
    def middle(self):
        """The hotbar's horizontal middle, in pixel-centre coordinates (pixel i at i)."""
        return self.x0 + HOTBAR_W / 2 * self.px - 0.5

    @property
    def bottom(self):
        return self.y0 + HOTBAR_H * self.py


@dataclass
class Crosshair:
    x: float  # middle of the crosshair, pixel-centre coordinates
    y: float
    p: float  # screen pixels per GUI pixel used to find it
    score: float  # arms and middle that look inverted (of 5), plus a quarter of how well the arms fit


@dataclass
class Hud:
    hotbar: Hotbar | None
    crosshair: Crosshair | None
    p: float | None = None  # picture pixels per GUI pixel (down)
    px: float | None = None  # from the hotbar: picture pixels per GUI pixel across and down
    py: float | None = None
    stretch: float | None = None  # px / py: above 1, the picture was stretched sideways
    resized: bool | None = None  # GUI pixels are not a whole number of picture pixels
    scale: int | None = None  # the GUI scale, if not resized
    scales: list = field(default_factory=list)  # if resized: (GUI scale, resize factor) pairs that fit
    bottom_intact: bool | None = None  # the hotbar sits on the picture's bottom edge
    centre: tuple | None = None  # optical axis (x, y), pixel-centre coordinates; y None without crosshair
    cropped_x: bool = False  # the axis is off the picture's middle by more than 1.5 GUI pixels
    cropped_y: bool = False
    window: tuple | None = None  # smallest window (width, height) in picture pixels that fits; exact
    # where one side of the picture is uncut
    newer: bool | None = None  # True: the HUD is drawn as from 1.20.2 on (crosshair half a GUI pixel above
    # the axis); None: cannot tell

    def note(self):
        """One line on what the HUD says."""
        if self.hotbar is None and self.crosshair is None:
            return "no HUD found"
        parts = []
        if self.px is not None:
            parts.append(f"GUI pixel {self.px:.3f} x {self.py:.3f}")
            if self.resized:
                parts.append("resized (" + ", ".join(f"scale {s} x {r:.3f}" for s, r in self.scales[:3]) + ")")
            else:
                parts.append(f"GUI scale {self.scale}")
            if abs(self.stretch - 1) > STRETCHED:
                parts.append(f"stretched {self.stretch:.3f}")
        cx, cy = self.centre
        parts.append(f"centre {cx:.1f}," + (f"{cy:.1f}" if cy is not None else "?"))
        if self.cropped_x or self.cropped_y:
            parts.append(f"cropped from at least {self.window[0]:.0f} x {self.window[1]:.0f}")
        return "; ".join(parts)


def _gray(image):
    g = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return g.astype(np.float32)


def _cover(n_gui, origin, p, lo, hi):
    """Which GUI pixels cover screen pixels lo..hi-1, and by what share, when GUI pixel j spans
    origin + p*j to origin + p*(j+1): (index, share), each (hi - lo, k) with k the most GUI pixels
    one screen pixel can meet. Drawing with these needs no matrix product (and so no BLAS threads)."""
    k = int(np.ceil(1 / p)) + 1
    i = np.arange(lo, hi, dtype=np.float64)[:, None]
    j = np.floor((i - origin) / p).astype(np.int64) + np.arange(k)
    share = np.clip(np.minimum(i + 1, origin + p * (j + 1)) - np.maximum(i, origin + p * j), 0, None)
    share[(j < 0) | (j >= n_gui)] = 0
    return np.clip(j, 0, n_gui - 1), share.astype(np.float32)


def _draw(m, cx, cy):
    """The GUI-resolution pictures m (..., rows, columns) drawn with the coverings cx (across) and cy
    (down) from _cover: (..., len(cy), len(cx))."""
    jx, sx = cx
    jy, sy = cy
    across = (m[..., jx] * sx).sum(-1)  # (..., rows, screen columns)
    return (across[..., jy, :] * sy[..., None]).sum(-2)


def _hotbar_ncc(gray, x0, y0, px, py, slot=None, sigma=0.0):
    """Correlation of the picture with the hotbar drawn at (x0, y0) with GUI pixels px by py and the
    selection box over slot (0 to 8; None: the slot that fits best), over the picture pixels that
    known parts of the drawing cover, weighted by how nearly they cover them all (so that the
    correlation changes smoothly with the position). Area-weighted drawing, so a resized picture fits
    too. sigma: the picture is already blurred by this much (pixels), and the drawing is blurred to match, which
    widens the peak for a first fit; it is then taken at every int(sigma)th pixel only.
    Returns (correlation, slot)."""
    h, w = gray.shape
    if x0 < -0.5 or x0 + HOTBAR_W * px > w + 0.5 or y0 - py < -0.5 or y0 + HOTBAR_H * py > h + py:
        return -1.0, slot  # the hotbar's bottom row may be cut off by the window
    m = int(np.ceil(2.5 * sigma))
    cx, cy = x0 - px, y0 - py  # the canvas reaches one GUI pixel further
    lx, ly = max(0, int(np.floor(cx)) - m), max(0, int(np.floor(cy)) - m)
    hx = min(w, int(np.ceil(cx + (HOTBAR_W + 2) * px)) + m)
    hy = min(h, int(np.ceil(cy + (HOTBAR_H + 1) * py)) + m)
    st = max(1, int(sigma))
    ax = tuple(v[::st] for v in _cover(HOTBAR_W + 2, cx, px, lx, hx))
    ay = tuple(v[::st] for v in _cover(HOTBAR_H + 1, cy, py, ly, hy))
    patch = gray[ly:hy:st, lx:hx:st]
    best = (-1.0, slot)
    for k in ([slot] if slot is not None else range(9)):
        drawn, cov = _draw(SELECTED_STACK[k], ax, ay)
        if sigma > 0:
            drawn = cv2.GaussianBlur(drawn, (0, 0), sigma / st)
            cov = cv2.GaussianBlur(cov, (0, 0), sigma / st)
        wt = np.clip(20 * cov - 19, 0, 1)  # from nothing at 95 % known to all at 100 %
        sw = wt.sum()
        if sw < 100:
            continue
        a, b = drawn - (wt * drawn).sum() / sw, patch - (wt * patch).sum() / sw
        d = np.sqrt((wt * a * a).sum() * (wt * b * b).sum())
        if d > 0 and (wt * a * b).sum() / d > best[0]:
            best = (float((wt * a * b).sum() / d), k)
    return best


def _coarse_template():
    """The hotbar with its slot interiors filled dark, blurred: a rough match that tolerates a few per
    cent of error in size."""
    t = np.where(KNOWN, TEMPLATE, 40.0).astype(np.float32)
    return cv2.GaussianBlur(t, (0, 0), 1.5)


COARSE_TEMPLATE = _coarse_template()


def _coarse(part, top, w, ratio, pmin, pmax, steps):
    """Rough places of the hotbar: (score, x0, y0, px, py) at GUI pixel sizes pmin to pmax across,
    ratio times that down."""
    out = []
    for p in np.geomspace(pmin, pmax, steps):
        sw, sh = round(w / p), round(part.shape[0] / (p * ratio))
        if sw < HOTBAR_W + 2 or sh < HOTBAR_H + 2:
            break
        small = cv2.GaussianBlur(cv2.resize(part, (sw, sh), interpolation=cv2.INTER_AREA), (0, 0), 1.5)
        r = np.nan_to_num(cv2.matchTemplate(small, COARSE_TEMPLATE, cv2.TM_CCOEFF_NORMED), nan=-1, posinf=-1, neginf=-1)
        for _ in range(2):  # the best places at this size, each with its neighbourhood cleared
            k = int(np.argmax(r))
            y, x = divmod(k, r.shape[1])
            if r[y, x] < 0.4:
                break
            out.append((float(r[y, x]), x * w / sw, top + y * part.shape[0] / sh, w / sw, part.shape[0] / sh))
            r[max(0, y - 6):y + 7, max(0, x - 12):x + 13] = -1
    return out


def _blurred(gray, sigma, cache):
    sigma = round(sigma, 1)
    if sigma <= 0:
        return gray, 0.0
    if sigma not in cache:
        cache[sigma] = cv2.GaussianBlur(gray, (0, 0), sigma)
    return cache[sigma], sigma


def _refine(gray, cache, x0, y0, px, py, slot):
    """Position and GUI pixel size fitted from a start, on the picture blurred by most of a GUI pixel
    (a wide basin), then less, then not at all. The fit moves the bar's middle and bottom rather than
    its corner, which its size hardly moves. Returns the scipy result (fun: minus the correlation)."""
    s0 = np.array([x0 + HOTBAR_W / 2 * px, y0 + HOTBAR_H * py, px, py])

    def cost(v, g, sg):
        return -_hotbar_ncc(g, v[0] - HOTBAR_W / 2 * v[2], v[1] - HOTBAR_H * v[3], v[2], v[3], slot=slot, sigma=sg)[0]

    for share, step in ((0.8, 0.5), (0.3, 0.3), (0.0, 0.15)):
        g, sg = _blurred(gray, share * min(px, py), cache)
        simplex = [s0, s0 + [step * px, 0, 0, 0], s0 + [0, step * py, 0, 0], s0 + [0, 0, 0.01 * px, 0],
                   s0 + [0, 0, 0, 0.01 * py]]
        r = minimize(cost, s0, args=(g, sg), method="Nelder-Mead",
                     options={"initial_simplex": simplex, "xatol": 1e-3, "fatol": 1e-5, "maxfev": 250})
        s0 = r.x
    xm, yb, px, py = r.x
    r.x = np.array([xm - HOTBAR_W / 2 * px, yb - HOTBAR_H * py, px, py])
    r.slot = slot
    return r


def find_hotbar(image, region=0.45) -> Hotbar | None:
    """The hotbar, in the bottom share region of the picture, 15 % to 90 % of the picture's width.
    Searched roughly on the picture brought to one pixel per GUI pixel and blurred, and if that finds
    nothing that fits well, also with GUI pixels up to a third taller or shorter (stretched pictures);
    the best places are then fitted to a fraction of a pixel, each with the selection box over the
    slot where it fits best."""
    gray = _gray(image)
    h, w = gray.shape
    top = int(h * (1 - region))
    # a little room below, so that a bar on the bottom edge fits whole at every rough size
    part = cv2.copyMakeBorder(gray[top:], 0, int(0.03 * h) + 2, 0, 0, cv2.BORDER_REPLICATE)
    pmin, pmax = 0.15 * w / HOTBAR_W, 0.9 * w / HOTBAR_W
    cache = {}
    cache = {}

    def shifted(x0, y0, px, py, rough=False):
        """The best of the bar where it is and a slot or two either way (the selected slot looks like
        an end of the bar), on the picture blurred by most of a GUI pixel. rough: also a GUI pixel up
        and down, up to 10 % taller or shorter and 2 % wider or narrower. Returns (correlation, x0, y0, px, py,
        slot)."""
        soft, sigma = _blurred(gray, 0.8 * min(px, py), cache)
        tries = [(_hotbar_ncc(soft, x0 + 20 * k * px, y0 + dy * py, px, py, sigma=sigma), x0 + 20 * k * px, y0 + dy * py)
                 for k in range(-2, 3) for dy in ((-1, 0, 1) if rough else (0,))]
        (score, slot), x0, y0 = max(tries, key=lambda t: t[0][0])
        if rough and slot is not None:
            bottom, p0 = y0 + HOTBAR_H * py, py
            for q in (0.9 * p0, 0.95 * p0, 1.05 * p0, 1.1 * p0):
                c = _hotbar_ncc(soft, x0, bottom - HOTBAR_H * q, px, q, slot=slot, sigma=sigma)[0]
                if c > score:
                    score, y0, py = c, bottom - HOTBAR_H * q, q
            mid, p0 = x0 + HOTBAR_W / 2 * px, px
            for q in (0.98 * p0, 0.99 * p0, 1.01 * p0, 1.02 * p0):
                c = _hotbar_ncc(soft, mid - HOTBAR_W / 2 * q, y0, q, py, slot=slot, sigma=sigma)[0]
                if c > score:
                    score, x0, px = c, mid - HOTBAR_W / 2 * q, q
            tries = [(_hotbar_ncc(soft, x0 + 20 * k * px, y0, px, py, sigma=sigma), x0 + 20 * k * px) for k in (-1, 0, 1)]
            (score, slot), x0 = max(tries, key=lambda t: t[0][0])
        return score, x0, y0, px, py, slot

    def attempt(groups, most):
        """The best fit from the rough places: the best of each shape first, then the best of the rest."""
        cands = [max(g) for g in groups if g] + sorted((c for g in groups for c in g), reverse=True)
        kept = []
        for c in cands:
            if all(abs(c[1] - o[1]) > 3 * c[3] or abs(c[2] - o[2]) > 3 * c[4] or abs(c[3] / o[3] - 1) > 0.04
                   or abs(c[4] / o[4] - 1) > 0.04 for o in kept):
                kept.append(c)
            if len(kept) == most:
                break
        starts = []
        for _, x0, y0, px, py in kept:
            y0 = min(y0, h - (HOTBAR_H - 0.5) * py)
            score, x0, y0, px, py, slot = shifted(x0, y0, px, py, rough=True)
            if slot is not None:
                starts.append((score, x0, y0, px, py, slot))
        starts.sort(key=lambda s: -s[0])
        sol = None
        # until one fits as well as a bar straight from the game; one that fits this badly blurred
        # (a hotbar fits better than 0.9 blurred) is not tried
        for _, x0, y0, px, py, slot in [st for st in starts if st[0] > SOFT_MIN][:4]:
            r = _refine(gray, cache, x0, y0, px, py, slot)
            if sol is None or r.fun < sol.fun:
                sol = r
            if -sol.fun > 0.95:
                break
        return sol

    # square GUI pixels first, as in nearly every picture; other shapes only if they do not fit
    square = [_coarse(part, top, w, 1.0, pmin, pmax, 80)]
    sol = attempt(square, 6)
    if sol is None or -sol.fun < 0.95:
        other = attempt(square + [_coarse(part, top, w, ratio, pmin, pmax, 45)
                                  for ratio in (0.75, 0.82, 0.9, 1.1, 1.21, 1.33)], 10)
        if other is not None and (sol is None or other.fun < sol.fun):
            sol = other
    if sol is None:
        return None
    # with the size now right, check once more that the bar is not a slot or two off
    x0, y0, px, py = sol.x
    score, x1, _, _, _, slot = shifted(x0, y0, px, py)
    if abs(x1 - x0) > px:
        r = _refine(gray, cache, x1, y0, px, py, slot)
        if r.fun < sol.fun:
            sol = r
    x0, y0, px, py = sol.x
    if -sol.fun < HOTBAR_MIN or not 0.7 < px / py < 1.43:
        return None
    return Hotbar(float(x0), float(y0), float(px), float(py), float(-sol.fun), int(sol.slot))


def _sums(img, r):
    """Sums of a picture over the rectangle [y0, y1) x [x0, x1), offsets relative to each pixel."""
    y0, y1, x0, x1 = r
    s = cv2.boxFilter(img, -1, (x1 - x0, y1 - y0), anchor=(0, 0), normalize=False, borderType=cv2.BORDER_REPLICATE)
    out = np.zeros_like(s)
    h, w = s.shape[:2]
    out[max(0, -y0):min(h, h - y0), max(0, -x0):min(w, w - x0)] = s[max(0, y0):min(h, h + y0), max(0, x0):min(w, w + x0)]
    return out


def _inverted(maps, r, least=50.0, most=0.45):
    """Whether the box r (offsets y0, y1, x0, x1) at every pixel looks like the crosshair on average.
    maps: (d, e, g) for the direction across the box: the step from the background (the mean of the
    neighbours on both sides), what inverting the background would give (255 - 2 B), and the
    difference between the two neighbours. The crosshair is drawn by inverting what is behind it, so
    there the mean step is a share alpha of 0.55 to 1.35 of the inverted background, with less than
    the share most of it left over, on a background even across the arm and far enough from
    mid-grey to tell (least: the mean length of 255 - 2 B over the colour channels).
    Returns (inverted, misfit): misfit, the residual share plus how far alpha is from 1, is least
    where the box lies exactly on an arm."""
    d, e, g = (_sums(m, r) for m in maps)
    ee = np.maximum(_dot(e, e), 1e-6)
    alpha = _dot(d, e) / ee
    rest = np.sqrt(np.maximum(_dot(d, d) / ee - alpha ** 2, 0))
    uneven = np.sqrt(_dot(g, g) / ee)
    area = (r[1] - r[0]) * (r[3] - r[2])
    ok = (ee > (least * area) ** 2) & (alpha > 0.55) & (alpha < 1.35) & (rest < most) & (uneven < 0.5)
    return ok, rest + np.abs(1 - alpha)


def _dot(a, b):
    """Per-pixel dot product of two colour pictures (faster than summing over the last axis)."""
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _maps(img, t, axis):
    """(d, e, g) of _inverted with the neighbours t pixels away along axis (0: above and below, for a
    level arm; None: the four diagonal ones, for the middle)."""
    if axis is None:
        n = [np.roll(img, (a * t, b * t), (0, 1)) for a in (-1, 1) for b in (-1, 1)]
        bg, g = sum(n) / 4, (n[0] + n[3] - n[1] - n[2]) / 2
    else:
        a, b = np.roll(img, t, axis), np.roll(img, -t, axis)
        bg, g = (a + b) / 2, a - b
    return img - bg, 255 - 2 * bg, g


def find_crosshair(image, p=None, column=None, above=None) -> Crosshair | None:
    """The crosshair: a plus of 9 by 9 GUI pixels, one thick, drawn inverted. Each of its four arms and
    its middle is tested on its mean colour, which on textured ground is far steadier than single
    pixels; past the arms' ends and beside them it must stop. p: screen pixels per GUI pixel if known
    (from the hotbar), and then the middle and three arms are enough; otherwise the GUI scales 2 to 8
    are tried, and all of it must pass, more closely. A crosshair on the edge between two kinds of
    ground has uneven ground on both sides of an arm and is missed. column: (x, tol), only where the
    crosshair's middle is within tol of x (only that strip of the picture is looked at); above: only
    above this row (both from the hotbar, which is centred under the crosshair)."""
    if image.ndim == 2:
        return None
    if p and column is not None:
        reach = int(column[1] + (ARM + 3) * p + 2 * np.ceil(p) + 4)  # arms, their ends and their neighbours
        x0, x1 = max(0, int(column[0]) - reach), min(image.shape[1], int(column[0]) + reach + 1)
        if x0 > 0 or x1 < image.shape[1]:
            c = find_crosshair(image[:, x0:x1], p, (column[0] - x0, column[1]), above)
            return None if c is None else dataclasses.replace(c, x=c.x + x0)
    img = image.astype(np.float32)
    h, w = img.shape[:2]
    # a crosshair on grey stone is faint; without the hotbar, grass and brick walls can look like one
    least, most = (30.0, 0.45) if p else (50.0, 0.3)
    best = None
    for q in ([p] if p else [2, 3, 4, 5, 6, 7, 8]):
        n, L = max(1, int(round(q))), int(round(ARM * q))
        # the background from the nearest pixels off the arm, and (resized pictures) one further
        for t in sorted({n, int(np.ceil(q)) + 1}) if p else (n,):  # without the hotbar, whole scales only
            m = {"h": _maps(img, t, 0), "v": _maps(img, t, 1)}
            # the middle GUI pixel's top left corner is at the pixel; each arm is L long and n thick
            arms = [("h", (0, n, -L, 0)), ("h", (0, n, n, n + L)), ("v", (-L, 0, 0, n)), ("v", (n, n + L, 0, n))]
            ends = [("h", (0, n, -L - 2 * n, -L)), ("h", (0, n, n + L, n + L + 2 * n)), ("v", (-L - 2 * n, -L, 0, n)),
                    ("v", (n + L, n + L + 2 * n, 0, n))]
            sides = [("h", (-n, 0, -L, 0)), ("h", (n, 2 * n, n, n + L)), ("v", (-L, 0, -n, 0)), ("v", (n, n + L, n, 2 * n))]
            good, fit = 0, 0
            for o, r in arms:
                ok, misfit = _inverted(m[o], r, least, most)
                good, fit = good + ok, fit + np.where(ok, 1 - misfit, 0)
            if good.max() < (3 if p else 4):
                continue
            past = sum(_inverted(m[o], r, least, most)[0] for o, r in ends + sides)
            middle = _inverted(_maps(img, t, None), (0, n, 0, n), least, most)[0]
            score = good + middle - past + 0.25 * fit
            score[(good < (3 if p else 4)) | (past > 0) | ~middle] = 0
            if column is not None:
                score[:, np.abs(np.arange(w) + (n - 1) / 2 - column[0]) > column[1]] = 0
            if above is not None:
                score[max(0, int(above) - n - L):] = 0
            k = int(np.argmax(score))
            y, x = divmod(k, w)
            if score[y, x] > 0 and (best is None or score[y, x] > best[0]):
                best = (float(score[y, x]), x, y, q, n)
    if best is None:
        return None
    score, x, y, q, n = best
    # to the nearest pixel: the error from the game's rounding is larger
    cx, cy = x + (n - 1) / 2, y + (n - 1) / 2
    return Crosshair(cx, cy, float(q), score)


def scales(p, height, width, auto_only=False, top=8):
    """(GUI scale, resize factor) pairs that make a GUI pixel p picture pixels, for a window
    height x width in picture pixels. auto_only: keep only those where the window size at that factor
    gives that scale under the game's 'auto' rule (the largest that leaves 320 x 240 GUI pixels)."""
    out = []
    for s in range(1, top + 1):
        r = p / s
        W, H = width / r, height / r
        auto = int(max(1, min(W // 320, H // 240)))
        if not auto_only or auto == s:
            out.append((s, r))
    return out


def analyse(image) -> Hud:
    """Find the hotbar and the crosshair and work out what they say about the picture."""
    h, w = image.shape[:2]
    hb = find_hotbar(image)
    if hb is not None:
        ch = find_crosshair(image, p=(hb.px + hb.py) / 2, column=(hb.middle, 2 * hb.px), above=hb.y0)
    else:
        ch = find_crosshair(image)
    hud = Hud(hb, ch)
    if hb is None and ch is None:
        return hud
    hud.p = p = hb.py if hb is not None else ch.p
    if hb is not None:
        hud.px, hud.py, hud.stretch = hb.px, hb.py, hb.px / hb.py
        s = round(hb.py)
        hud.resized = s == 0 or abs(hb.px - s) > RESIZED * s or abs(hb.py - s) > RESIZED * s
        hud.scale = None if hud.resized else s
        hud.bottom_intact = -0.5 <= hb.bottom - h <= hb.py - 0.5
    # The game rounds the window to whole GUI pixels before it places them: the hotbar's middle is
    # within half a GUI pixel of the axis, the crosshair half a GUI pixel below it (1.8.9, 1.12.2) or
    # above it (1.20.1 on) for common window sizes. Only the crosshair tells the height; its own
    # position is kept here, and estimate_about tries both.
    cx = hb.middle if hb is not None else ch.x
    cy = ch.y if ch is not None else None
    if hb is not None:
        hud.newer = _newer(image, hb, ch) or None
    hud.centre = (cx, cy)
    hud.cropped_x = abs(cx - (w - 1) / 2) > 1.5 * p
    hud.cropped_y = cy is not None and abs(cy - (h - 1) / 2) > 1.5 * p
    # the window reaches as far on both sides of the axis: exact if one side of the picture is uncut
    hud.window = (max(2 * cx + 1, 2 * (w - cx) - 1, w) if hud.cropped_x else w,
                  max(2 * cy + 1, 2 * (h - cy) - 1, h) if hud.cropped_y else h)
    if hud.resized:
        hud.scales = scales(p, hud.window[1], hud.window[0], auto_only=True) or scales(p, hud.window[1], hud.window[0])
    return hud


def _newer(image, hb, ch):
    """Whether the HUD is drawn as in newer versions, where the crosshair sits half a GUI pixel above
    the axis: from 1.20.2 on the box around the selected slot is 23 GUI pixels tall and covers the
    hotbar's bottom row (black elsewhere) with grey; and in newer versions only, the crosshair can be
    half a GUI pixel left of the hotbar's middle (in older ones it is always half a pixel right)."""
    g = _gray(image)
    y = int(hb.y0 + 21.25 * hb.py)
    if y < g.shape[0]:
        cols = np.array([int(hb.x0 + (20 * hb.slot + c + 0.5) * hb.px) for c in range(3, 19)])
        if g[y, np.clip(cols, 0, g.shape[1] - 1)].mean() > 60:
            return True
    return ch is not None and ch.x - hb.middle < -0.25 * hb.px


def estimate_about(image, mask, found: Hud, **kw):
    """The estimate (estimate.estimate, with kw) of a picture whose HUD says it was cropped or
    stretched, with a range that holds the uncertainty of the axis and the window height.

    The axis is tried where each version would have it: half a GUI pixel above the crosshair (1.8.9,
    1.12.2) and below it (newer), unless the HUD says which. The answer is the one whose lines fit
    better (the larger share of edge length that fits; on the test copies it took the right version's
    axis in three cases of four, and where not, the two differ little), and its range spans both
    ranges, each widened by what moving the axis by its own rounding error (0.3 GUI pixels, across
    and down; the window height moves with it) does to the FOV. Without a crop this is the plain
    estimate of the straightened picture, so a picture straight from the game gets exactly the
    answer it gets without the HUD. Returns (result, mask actually used, the estimates
    at each axis tried as (axis, result))."""
    from .estimate import MAX_RANGE, estimate

    img, centre, height = straighten(image, found)
    if mask is not None and img.shape != image.shape:
        mask = cv2.resize(mask.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    if centre is None:
        return estimate(img, mask, **kw), mask, []
    h = img.shape[0]
    cx, cy = centre
    p, sd = found.p, 0.3 * found.p

    def window(y):
        return max(2 * y + 1, 2 * (h - y) - 1, h) if found.cropped_y else None

    ys = [cy] if not found.cropped_y else [cy + p / 2] if found.newer else [cy - p / 2, cy + p / 2]
    tries = [estimate(img, mask, centre=(cx, y), height=window(y), **kw) for y in ys]
    axes = [((cx, y), r) for y, r in zip(ys, tries)]
    if any(r is None for r in tries):
        return next((r for r in tries if r is not None), None), mask, axes
    k = int(np.argmax([r.score for r in tries]))  # the first of equals
    base, y = tries[k], ys[k]
    moved = []
    if found.cropped_x:
        moved.append(estimate(img, mask, centre=(cx + sd, y), height=window(y), **kw))
    if found.cropped_y:
        moved.append(estimate(img, mask, centre=(cx, y + sd), height=window(y + sd), **kw))
    spread = np.hypot.reduce([2.5 * (m.fov - base.fov) if m is not None else np.inf for m in moved] + [0.0])
    low = min(r.fov - np.hypot(r.fov - r.fov_low, spread) for r in tries)
    high = max(r.fov + np.hypot(r.fov_high - r.fov, spread) for r in tries)
    out = dataclasses.replace(base, fov_low=float(low), fov_high=float(high),
                              determined=bool(all(r.determined for r in tries) and high - low <= MAX_RANGE))
    if len(tries) > 1:
        out.note = (out.note + "; " if out.note else "") + ("axis as in 1.8 to 1.12: %.2f, as in newer versions: %.2f"
                                                            % (tries[0].fov, tries[1].fov))
    return out, mask, axes


def straighten(image, hud: Hud):
    """The picture with square pixels, and the optical axis and window height to give the estimate
    (estimate.estimate's centre and height), from what the HUD says. centre and height are None
    where the picture shows no crop. The picture is resampled only if it was stretched by more than
    STRETCHED."""
    h, w = image.shape[:2]
    if hud.centre is None:
        return image, None, None
    k = 1.0
    if hud.stretch is not None and abs(hud.stretch - 1) > STRETCHED:
        k = 1 / hud.stretch
        image = cv2.resize(image, (max(1, round(w * k)), h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        k = image.shape[1] / w
    w2 = image.shape[1]
    if not (hud.cropped_x or hud.cropped_y):
        return image, None, None
    cx = (hud.centre[0] + 0.5) * k - 0.5 if hud.cropped_x else (w2 - 1) / 2
    cy = hud.centre[1] if hud.cropped_y else (h - 1) / 2
    return image, (cx, cy), (hud.window[1] if hud.cropped_y else None)


