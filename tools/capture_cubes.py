#!/usr/bin/env python3
"""Screenshots of yellow cubes at known places, all with the HUD hidden (F1).

usage: capture_cubes.py LABEL FOV PLAN

PLAN: sky (one cube at a time, floating against the sky) or room (a closed pink clay room with three
cubes at a time, lit with night vision, like an aim trainer). The scene is built where it is needed,
high above the ground. The manifest lists for every picture the camera's yaw and pitch, the eye
position and the cubes (block coordinates). The game window must be 1280 x 720 for the cubes to be
placed fully in view.
"""

import argparse
import math
import random
import time

from game import chat, collect, existing, key

W, H = 1280, 720
EYE = 1.62  # eye height above the feet


def axes(yaw, pitch):
    """Forward, right and up of a Minecraft camera, in world coordinates (x east, y up, z south)."""
    y, p = math.radians(yaw), math.radians(pitch)
    f = (-math.sin(y) * math.cos(p), -math.sin(p), math.cos(y) * math.cos(p))
    r = (-math.cos(y), 0.0, -math.sin(y))
    u = (r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0])
    return f, r, u


def project(point, eye, yaw, pitch, fov):
    f, r, u = axes(yaw, pitch)
    d = [point[i] - eye[i] for i in range(3)]
    z = sum(d[i] * f[i] for i in range(3))
    if z < 0.3:
        return None
    fp = (H / 2) / math.tan(math.radians(fov) / 2)
    return ((W - 1) / 2 + fp * sum(d[i] * r[i] for i in range(3)) / z,
            (H - 1) / 2 - fp * sum(d[i] * u[i] for i in range(3)) / z)


def in_view(block, eye, yaw, pitch, fov, margin=30):
    """Is the whole cube of this block in the picture?"""
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                p = project((block[0] + dx, block[1] + dy, block[2] + dz), eye, yaw, pitch, fov)
                if p is None or not (margin <= p[0] <= W - margin and margin <= p[1] <= H - margin):
                    return False
    return True


def candidates(eye, yaw, pitch, fov, rng, n, dists=(2.5, 3.5, 5, 7, 10)):
    """Blocks whose whole cube is in view, spread over the picture and over distances."""
    f, r, u = axes(yaw, pitch)
    half_v = math.radians(fov) / 2
    half_h = math.atan(math.tan(half_v) * W / H)
    found = []
    for _ in range(4000):
        if len(found) == n:
            break
        d = rng.choice(dists)
        a, b = rng.uniform(-0.85, 0.85) * half_h, rng.uniform(-0.85, 0.85) * half_v
        v = [f[i] + math.tan(a) * r[i] + math.tan(b) * u[i] for i in range(3)]
        norm = math.sqrt(sum(c * c for c in v))
        c = [eye[i] + d * v[i] / norm for i in range(3)]
        block = (math.floor(c[0]), math.floor(c[1]), math.floor(c[2]))
        if block in found or not in_view(block, eye, yaw, pitch, fov):
            continue
        if abs(block[0] + 0.5 - eye[0]) < 1.2 and abs(block[2] + 0.5 - eye[2]) < 1.2 and block[1] >= eye[1] - 2.7:
            continue  # the block the camera is in or stands on
        found.append(block)
    return found


def setblock(block, what):
    chat(f"/setblock {block[0]} {block[1]} {block[2]} {what}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("label")
    ap.add_argument("fov", type=float)
    ap.add_argument("plan", choices=("sky", "room"))
    a = ap.parse_args()
    rng = random.Random(int(a.fov) * 7 + (1 if a.plan == "room" else 0))
    before = existing()
    entries = []
    key("key", "F1")
    time.sleep(0.4)
    if a.plan == "sky":
        feet = (0.5, 200, 0.5)
        chat("/fill -12 194 -12 12 210 14 air")
        chat("/setblock 0 199 0 barrier")  # something invisible to stand on
        poses = ((0, 0), (0, 20), (15, 0), (30, 15), (0, -25))
    else:
        feet = (100.5, 200, 0.5)
        chat("/fill 93 197 -7 107 205 7 stained_hardened_clay 6 hollow")
        chat("/effect @p night_vision 99999 0 true")  # the closed room has no light of its own
        chat("/setblock 100 199 0 barrier")
        poses = ((0, 0), (90, 0), (180, 0), (0, 10), (90, -10), (12, 5), (0, 30))
    eye = (feet[0], feet[1] + EYE, feet[2])
    for yaw, pitch in poses:
        chat(f"/tp @p {feet[0]} {feet[1]} {feet[2]} {yaw} {pitch}")
        time.sleep(1.2)
        if a.plan == "sky":
            groups = [[b] for b in candidates(eye, yaw, pitch, a.fov, rng, 9)]
        else:
            groups = [[b for b in candidates(eye, yaw, pitch, a.fov, rng, 12, dists=(2.5, 3.5, 4.5, 5.5))
                       if 94 <= b[0] <= 106 and 198 <= b[1] <= 204 and -6 <= b[2] <= 6][:3] for _ in range(3)]
        for blocks in groups:
            for b in blocks:
                setblock(b, "stained_hardened_clay 4")
            time.sleep(0.6)
            key("key", "F2")
            time.sleep(1.0)
            entries.append({"scene": a.plan, "yaw": yaw, "pitch": pitch, "eye": eye, "cubes": blocks, "hud": False,
                            "fov_setting": a.fov, "fov_effective": a.fov})
            for b in blocks:
                setblock(b, "air")
    key("key", "F1")
    time.sleep(0.4)
    collect(before, entries, a.label, lambda i, e: f"{a.label}_{i:03d}_{e['scene']}.png")


if __name__ == "__main__":
    main()
