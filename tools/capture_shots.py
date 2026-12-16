#!/usr/bin/env python3
"""Take screenshots at known camera poses in a running Minecraft 1.8.9 (in the test world, window
focused), driven with xdotool.

usage: capture.py LABEL FOV_SETTING PLAN [--factor F] [--effect NAME]

PLAN: standard (24 poses in three scenes, with HUD and with F1), grid (many yaw and pitch
combinations in the room and in front of the building, with HUD), short (16 poses, with HUD),
fly (the 16 poses from two blocks up while flying), sprint (while sprinting across the platform).
--factor: what the active effect multiplies the FOV by (written to the manifest as the truth).
"""
import argparse, glob, json, os, shutil, subprocess, time

ap = argparse.ArgumentParser()
ap.add_argument("label"); ap.add_argument("fov", type=float); ap.add_argument("plan")
ap.add_argument("--factor", type=float, default=1.0); ap.add_argument("--effect", default="none")
a = ap.parse_args()
shots = os.path.expanduser("~/.minecraft/screenshots")
out = os.path.join(shots, a.label)

def x(*c): subprocess.run(["xdotool", *c], check=True)
def cmd(s):
    x("key", "t"); time.sleep(0.25); x("type", "--delay", "15", s); time.sleep(0.15); x("key", "Return"); time.sleep(0.3)

A, B, C, R = (-1.5, 64, 111.5), (30.5, 100, 101.5), (30.5, 101, 108.5), (24.5, 100, 100.5)
terrain = [("terrain", A, y, p) for y, p in ((0, 0), (15, 5), (35, 10), (60, 0), (100, 20), (200, 5), (250, -10), (300, 30))]
building = [("building", B, y, p) for y, p in ((0, 0), (7, 0), (18, -8), (30, 5), (45, 0), (-25, 12), (10, 25), (0, -20))]
room = [("room", C, y, p) for y, p in ((0, 0), (10, 5), (25, -10), (45, 0), (-35, 15), (90, 0), (120, 10), (180, -5))]
yaws = (0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 22, 30, 37, 45)
plans = {
    "standard": [(s, P, y, p, h) for s, P, y, p in terrain + building + room for h in (True, False)],
    "grid": ([("room", C, y, p, True) for p in (-89, -60, -30, -10, 0, 10, 30, 60, 89) for y in yaws]
             + [("building", B, y, p, True) for p in (-10, 0, 10, 30, 60) for y in yaws]),
    "short": [(s, P, y, p, True) for s, P, y, p in building + room],
    "fly": [(s, (P[0], P[1] + (2 if s == "building" else 1), P[2]), y, p, True) for s, P, y, p in building + room],
    "sprint": [("platform", R, y, p, True) for y, p in ((5, 0), (-8, 5), (-15, 0), (-22, 10), (-30, 0), (12, 8), (-12, -5), (-25, 15))],
}
before = set(glob.glob(shots + "/*.png"))
order = []
for scene, (px, py, pz), yaw, pitch, hud in plans[a.plan]:
    new_pose = not order or (order[-1]["scene"], order[-1]["yaw"], order[-1]["pitch"]) != (scene, yaw, pitch)
    if new_pose:
        cmd(f"/tp @p {px} {py} {pz} {yaw} {pitch}")
        time.sleep(1.6)
    if a.plan == "sprint":
        # sprint by double-tapping forward. Never hold ctrl here: ctrl+F2 switched the machine to
        # another virtual console and the game stopped drawing.
        x("keydown", "w"); time.sleep(0.1); x("keyup", "w"); time.sleep(0.1); x("keydown", "w"); time.sleep(0.9)
        x("key", "F2"); time.sleep(0.25)
        x("keyup", "w"); time.sleep(1.2)
    else:
        if not hud:
            x("key", "F1"); time.sleep(0.5)
        x("key", "F2"); time.sleep(1.3)
        if not hud:
            x("key", "F1"); time.sleep(0.4)
    order.append({"scene": scene, "yaw": yaw, "pitch": pitch, "hud": hud})
new = sorted(set(glob.glob(shots + "/*.png")) - before, key=os.path.getmtime)
print(len(new), "screenshots for", len(order), "poses")
assert len(new) == len(order), "count mismatch"
os.makedirs(out, exist_ok=True)
for i, (f, o) in enumerate(zip(new, order)):
    o["file"] = f"{a.label}_{i:03d}_{o['scene']}_{'hud' if o['hud'] else 'f1'}.png"
    o["fov_setting"], o["fov_effective"], o["effect"] = a.fov, a.fov * a.factor, a.effect
    shutil.move(f, os.path.join(out, o["file"]))
json.dump(order, open(os.path.join(out, "manifest.json"), "w"), indent=1)
