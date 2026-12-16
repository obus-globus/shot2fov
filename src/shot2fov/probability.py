"""Probabilities for the FOV, from one picture or from several of the same player.

Every picture's answer becomes a likelihood over the effective FOV: a split normal whose sides come
from the stated range (fitted value plus and minus 2.5 standard errors, see estimate.py), mixed with
a small flat part for answers that are off far beyond their range (in the tests: two cubes directly
behind each other, 1 answer in about 1000). Pictures of the same player multiply their likelihoods:
pictures that say little add little, and one wrong picture cannot outvote several that agree,
because of the flat part.

The settings Minecraft can have are whole numbers from 30 to 110, times the factor of the effect
the player has at the moment (EFFECTS). Their probabilities follow from the combined likelihood at
setting times factor, with an even prior over the settings and the prior in EFFECTS over the effects.
"""

from dataclasses import dataclass

import numpy as np

STEP = 0.005
GRID = np.arange(20.0, 140.0 + STEP / 2, STEP)
GROSS = 0.01  # share of the likelihood for an answer far off its range
SHARED = 0.2  # error shared by all pictures of one player, as a share of one picture's standard error
# name, factor (effective FOV = setting x factor), prior; measured in docs/accuracy.md, "Effects"
EFFECTS = (("no effect", 1.0, 0.5), ("sprinting", 1.15, 0.5 / 6), ("Speed I or flying", 1.1, 0.5 / 6),
           ("Speed II", 1.2, 0.5 / 6), ("Speed II and sprinting", 1.41, 0.5 / 6), ("Slowness I", 0.925, 0.5 / 6),
           ("Slowness II", 0.85, 0.5 / 6))
SETTINGS = np.arange(30, 111)


def log_likelihood(fov, low, high, determined=True, grid=GRID):
    """Log likelihood over GRID of one picture's answer (fov with range low..high)."""
    if fov is None or not np.isfinite(fov) or (not determined and high - low < 0.02):
        return np.zeros_like(grid)
    lo_sd = max((fov - low) / 2.5, 0.005)
    hi_sd = max((high - fov) / 2.5, 0.005)
    z = np.where(grid < fov, (grid - fov) / lo_sd, (grid - fov) / hi_sd)
    peak = np.exp(-0.5 * z * z) * 2 / (np.sqrt(2 * np.pi) * (lo_sd + hi_sd))
    return np.log((1 - GROSS) * peak + GROSS / (grid[-1] - grid[0]))


@dataclass
class Combined:
    pictures: int
    used: int  # pictures with any answer at all
    fov: float  # most likely effective FOV
    low: float  # 95 % interval
    high: float
    settings: list  # (probability, setting, effect name, effective fov), most likely first
    loglik: np.ndarray


def combine(results, grid=GRID):
    """Combine answers (objects with fov, fov_low, fov_high, determined, or None) of one player."""
    ll = np.zeros_like(grid)
    used, sds = 0, []
    for r in results:
        if r is None:
            continue
        used += 1
        ll += log_likelihood(r.fov, r.fov_low, r.fov_high, r.determined, grid)
        if np.isfinite(r.fov) and r.fov_high > r.fov_low:
            sds.append((r.fov_high - r.fov_low) / 5)
    # Pictures from one video share part of their error (the same scene, the same encoder smearing
    # the same edges), which multiplying their likelihoods would treat as independent: without this,
    # 40 frames of a 1 Mbit/s video gave 95 % intervals that missed the truth for 1 recording in 6.
    if used > 1 and sds:
        sigma = SHARED * float(np.median(sds))
        half = int(min(4 * sigma / (grid[1] - grid[0]), len(grid) // 2))
        if half >= 1:
            x = np.arange(-half, half + 1) * (grid[1] - grid[0])
            kern = np.exp(-0.5 * (x / sigma) ** 2)
            p = np.convolve(np.exp(ll - ll.max()), kern / kern.sum(), mode="same")
            ll = np.log(np.maximum(p, 1e-300)) + ll.max()
    p = np.exp(ll - ll.max())
    p /= p.sum()
    k = int(np.argmax(p))
    # smallest set of grid points holding 95 %, reported by its ends
    order = np.argsort(-p)
    inside = order[: int(np.searchsorted(np.cumsum(p[order]), 0.95)) + 1]
    low, high = float(grid[inside.min()]), float(grid[inside.max()])
    settings = []
    for name, factor, prior in EFFECTS:
        eff = SETTINGS * factor
        ok = (eff >= grid[0]) & (eff <= grid[-1])
        lls = np.interp(eff[ok], grid, ll)
        for s, e, loglik in zip(SETTINGS[ok], eff[ok], lls):
            settings.append((loglik + np.log(prior), int(s), name, float(e)))
    m = max(t[0] for t in settings)
    w = np.array([np.exp(t[0] - m) for t in settings])
    w /= w.sum()
    settings = sorted(((float(wi), s, name, e) for wi, (_, s, name, e) in zip(w, settings)), reverse=True)
    return Combined(len(results), used, float(grid[k]), low, high, settings, ll)


def describe_settings(c, top=4, floor=0.01):
    """'70 (no effect) 91%, 61 with sprinting 5%, ...' for the most likely settings."""
    out = []
    for w, s, name, e in c.settings[:top]:
        if w < floor and out:
            break
        out.append(f"{s} {'(no effect)' if name == 'no effect' else 'with ' + name} {w:.0%}")
    return ", ".join(out)


@dataclass
class Frames:
    """Several pictures of one player whose effect may change between them (sprinting, flying)."""
    pictures: int
    used: int
    settings: list  # (probability, setting), most likely first
    explained: list  # per entry of settings: the most likely set of effects (names) at that setting
    effects: dict  # effect name -> pictures put down to it, at the most likely setting
    picture_effects: list  # per picture given: its most likely effect at that setting, or None (no answer / vague)
    base: Combined  # the pictures' answers divided by their effect's factor, combined: the setting as measured


MAX_EFFECTS = 3  # different effects one group of pictures may show
SIZE_PRIOR = (0.6, 0.3, 0.1)  # chance the group shows 1, 2 or 3 different effects
SHARED_STEPS = np.linspace(-3, 3, 25)  # the shared error, in units of its standard deviation


def _effect_sets():
    """Every set of up to MAX_EFFECTS effects with its log prior: the size from SIZE_PRIOR, and within
    one size in proportion to the product of the effects' priors, so that a group showing one
    effect throughout is weighed as one picture would be (no effect 6 to 1 against each other)."""
    from itertools import combinations

    out = []
    for size, ps in enumerate(SIZE_PRIOR, 1):
        sets = list(combinations(range(len(EFFECTS)), size))
        w = np.array([np.prod([EFFECTS[k][2] for k in c]) for c in sets])
        out += [(list(c), float(np.log(ps * wi / w.sum()))) for c, wi in zip(sets, w)]
    return out


def combine_frames(results, grid=GRID):
    """Combine pictures of one player when the effect may differ between them: the FOV setting is
    shared, and so is the set of effects the group shows (up to MAX_EFFECTS); each picture has one
    effect from that set, all equally likely. A video of someone who sprints now and then would
    otherwise show two FOVs, and combining them as one would leave out whichever is rarer.

    The effect prior belongs to the group, not to every picture: given to every picture, 13 frames
    of one sprint made "no effect" 6^13 times likelier than sprinting, and the answer the nearest
    whole setting without effect at 100 %. The error shared by the pictures (SHARED) is a common
    shift of all their FOVs, summed out."""
    from types import SimpleNamespace

    from scipy.special import logsumexp

    answered = [r for r in results if r is not None and np.isfinite(r.fov)]
    lls = [log_likelihood(r.fov, r.fov_low, r.fov_high, r.determined, grid) for r in answered]
    sds = [(r.fov_high - r.fov_low) / 5 for r in answered if r.fov_high > r.fov_low]
    sigma = SHARED * float(np.median(sds)) if len(answered) > 1 and sds else 0.0
    shifts = sigma * SHARED_STEPS if sigma > 0 else np.zeros(1)
    log_shift = -0.5 * SHARED_STEPS ** 2 if sigma > 0 else np.zeros(1)
    log_shift = log_shift - logsumexp(log_shift)
    factors = np.array([f for _, f, _ in EFFECTS])
    eff = SETTINGS[None, None, :] * factors[:, None, None] + shifts[None, :, None]  # effect, shift, setting
    inside = (eff >= grid[0]) & (eff <= grid[-1])
    per = np.array([np.where(inside, np.interp(eff, grid, ll), -50.0) for ll in lls]).reshape(
        len(lls), len(EFFECTS), len(shifts), len(SETTINGS))
    sets = _effect_sets()
    joint = np.full((len(sets), len(SETTINGS)), -np.inf)  # log p(effect set, setting)
    for n, (ks, lp) in enumerate(sets):
        if answered:
            each = logsumexp(per[:, ks], axis=1) - np.log(len(ks))  # picture, shift, setting
            joint[n] = logsumexp(each.sum(0) + log_shift[:, None], axis=0) + lp
        else:
            joint[n] = lp
    logp = logsumexp(joint, axis=0)
    p = np.exp(logp - logp.max())
    p /= p.sum()
    order = np.argsort(-p)
    best = order[0]
    ks = sets[int(np.argmax(joint[:, best]))][0]
    mine = logsumexp(per[:, ks][..., best] + log_shift[None, None, :], axis=2) if answered else np.zeros((0, 1))
    which = [ks[int(i)] for i in mine.argmax(1)]
    effects = {}
    for r, j in zip(answered, which):
        if r.determined:  # a picture that pins nothing down cannot tell an effect either
            effects[EFFECTS[j][0]] = effects.get(EFFECTS[j][0], 0) + 1
    scaled = [SimpleNamespace(fov=r.fov / EFFECTS[j][1], fov_low=r.fov_low / EFFECTS[j][1], fov_high=r.fov_high / EFFECTS[j][1],
                              determined=r.determined) for r, j in zip(answered, which)]
    names = iter([EFFECTS[j][0] if r.determined else None for r, j in zip(answered, which)])
    picture_effects = [next(names) if r is not None and np.isfinite(r.fov) else None for r in results]
    explained = [tuple(EFFECTS[k][0] for k in sets[int(np.argmax(joint[:, i]))][0]) for i in order]
    return Frames(len(results), len(answered), [(float(p[k]), int(SETTINGS[k])) for k in order], explained, effects,
                  picture_effects, combine(scaled, grid))
