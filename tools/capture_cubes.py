#!/usr/bin/env python3
"""Screenshots of single yellow cubes at known places, in a running Minecraft 1.8.9 (test world loaded,
window focused, 1280x720), driven with xdotool. All taken with F1 (no HUD, no hand).

usage: capture_cubes.py LABEL FOV PLAN      PLAN: sky (one cube at a time against the sky) or
room (a pink clay room with three cubes at a time, as in an aim trainer)

The manifest lists for every picture the true FOV, the camera's yaw and pitch, the eye position and
the cubes (block coordinates)."""
import glob, json, math, os, random, shutil, subprocess, sys, time

label, fov, plan = sys.argv[1], float(sys.argv[2]), sys.argv[3]
shots = os.path.expanduser("~/.minecraft/screenshots")
out = os.path.join(shots, label)
W, H = 1280, 720
EYE = 1.62


def x(*c): subprocess.run(["xdotool", *c], check=True)


def cmd(s):
    x("key", "t"); time.sleep(0.25); x("type", "--delay", "12", s); time.sleep(0.12); x("key", "Return"); time.sleep(0.3)


def axes(yaw, pitch):
    y, p = math.radians(yaw), math.radians(pitch)
    f = (-math.sin(y) * math.cos(p), -math.sin(p), math.cos(y) * math.cos(p))
    r = (-math.cos(y), 0.0, -math.sin(y))
    u = (r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0])
    return f, r, u


def project(pt, eye, yaw, pitch):
    f, r, u = axes(yaw, pitch)
    d = [pt[i] - eye[i] for i in range(3)]
    z = sum(d[i] * f[i] for i in range(3))
    if z < 0.3:
        return None
    fp = (H / 2) / math.tan(math.radians(fov) / 2)
    return ((W - 1) / 2 + fp * sum(d[i] * r[i] for i in range(3)) / z, (H - 1) / 2 - fp * sum(d[i] * u[i] for i in range(3)) / z)


def inside(block, eye, yaw, pitch, margin=30):
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                p = project((block[0] + dx, block[1] + dy, block[2] + dz), eye, yaw, pitch)
                if p is None or not (margin <= p[0] <= W - margin and margin <= p[1] <= H - margin):
                    return False
    return True


def candidates(eye, yaw, pitch, rng, n, dists=(2.5, 3.5, 5, 7, 10)):
    """Blocks whose whole cube is in view, spread over the picture and over distances."""
    f, r, u = axes(yaw, pitch)
    half_v = math.radians(fov) / 2
    half_h = math.atan(math.tan(half_v) * W / H)
    found, tries = [], 0
    while len(found) < n and tries < 4000:
        tries += 1
        d = rng.choice(dists)
        a, b = rng.uniform(-0.85, 0.85) * half_h, rng.uniform(-0.85, 0.85) * half_v
        v = [f[i] + math.tan(a) * r[i] + math.tan(b) * u[i] for i in range(3)]
        n_ = math.sqrt(sum(c * c for c in v))
        c = [eye[i] + d * v[i] / n_ for i in range(3)]
        blk = (math.floor(c[0]), math.floor(c[1]), math.floor(c[2]))
        if blk in found or not inside(blk, eye, yaw, pitch):
            continue
        # not the block the camera is in or stands on
        if abs(blk[0] + 0.5 - eye[0]) < 1.2 and abs(blk[2] + 0.5 - eye[2]) < 1.2 and blk[1] >= eye[1] - 2.7:
            continue
        found.append(blk)
    return found


rng = random.Random(int(fov) * 7 + (1 if plan == "room" else 0))
before = set(glob.glob(shots + "/*.png"))
order = []
x("key", "F1"); time.sleep(0.4)
if plan == "sky":
    feet = (0.5, 200, 0.5)
    eye = (feet[0], feet[1] + EYE, feet[2])
    cmd("/fill -12 194 -12 12 210 14 air"); time.sleep(0.5)
    cmd("/setblock 0 199 0 barrier")
    for yaw, pitch in ((0, 0), (0, 20), (15, 0), (30, 15), (0, -25)):
        cmd(f"/tp @p {feet[0]} {feet[1]} {feet[2]} {yaw} {pitch}"); time.sleep(1.2)
        for blk in candidates(eye, yaw, pitch, rng, 9):
            cmd(f"/setblock {blk[0]} {blk[1]} {blk[2]} stained_hardened_clay 4"); time.sleep(0.6)
            x("key", "F2"); time.sleep(1.0)
            order.append({"scene": "sky", "yaw": yaw, "pitch": pitch, "eye": eye, "cubes": [blk]})
            cmd(f"/setblock {blk[0]} {blk[1]} {blk[2]} air")
else:
    # a hollow pink room 15 x 9 x 15 around the camera, three cubes at a time
    feet = (100.5, 200, 0.5)
    eye = (feet[0], feet[1] + EYE, feet[2])
    cmd("/fill 93 197 -7 107 205 7 stained_hardened_clay 6 hollow"); time.sleep(0.5)
    cmd("/effect @p night_vision 99999 0 true"); time.sleep(0.5)  # the closed room has no light of its own
    cmd("/setblock 100 199 0 barrier")
    for yaw, pitch in ((0, 0), (90, 0), (180, 0), (0, 10), (90, -10), (12, 5), (0, 30)):
        cmd(f"/tp @p {feet[0]} {feet[1]} {feet[2]} {yaw} {pitch}"); time.sleep(1.2)
        for k in range(3):
            blks = [b for b in candidates(eye, yaw, pitch, rng, 12, dists=(2.5, 3.5, 4.5, 5.5))
                    if 94 <= b[0] <= 106 and 198 <= b[1] <= 204 and -6 <= b[2] <= 6][:3]
            for b in blks:
                cmd(f"/setblock {b[0]} {b[1]} {b[2]} stained_hardened_clay 4")
            time.sleep(0.6)
            x("key", "F2"); time.sleep(1.0)
            order.append({"scene": "room", "yaw": yaw, "pitch": pitch, "eye": eye, "cubes": blks})
            for b in blks:
                cmd(f"/setblock {b[0]} {b[1]} {b[2]} air")
x("key", "F1"); time.sleep(0.4)
new = sorted(set(glob.glob(shots + "/*.png")) - before, key=os.path.getmtime)
print(len(new), "screenshots for", len(order), "pictures")
assert len(new) == len(order), "count mismatch"
os.makedirs(out, exist_ok=True)
for i, (f, o) in enumerate(zip(new, order)):
    o["file"] = f"{label}_{i:03d}_{o['scene']}.png"
    o["hud"] = False
    o["fov_setting"] = o["fov_effective"] = fov
    shutil.move(f, os.path.join(out, o["file"]))
json.dump(order, open(os.path.join(out, "manifest.json"), "w"), indent=1)
