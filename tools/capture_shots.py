#!/usr/bin/env python3
"""Take screenshots at known camera poses in the running Minecraft 1.8.9 (window focused, in the test
world). usage: capture.py LABEL FOV_SETTING [EFFECT_FACTOR]"""
import json, os, shutil, subprocess, sys, time, glob

label, fov = sys.argv[1], float(sys.argv[2])
factor = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
shots = os.path.expanduser("~/.minecraft/screenshots")
out = os.path.join(shots, label)

def x(*a): subprocess.run(["xdotool", *a], check=True)
def cmd(s):
    x("key", "t"); time.sleep(0.25); x("type", "--delay", "15", s); time.sleep(0.15); x("key", "Return"); time.sleep(0.3)

A, B, C = (-1.5, 64, 111.5), (30.5, 100, 101.5), (30.5, 101, 108.5)
poses = ([("terrain", A, y, p) for y, p in ((0, 0), (15, 5), (35, 10), (60, 0), (100, 20), (200, 5), (250, -10), (300, 30))]
         + [("building", B, y, p) for y, p in ((0, 0), (7, 0), (18, -8), (30, 5), (45, 0), (-25, 12), (10, 25), (0, -20))]
         + [("room", C, y, p) for y, p in ((0, 0), (10, 5), (25, -10), (45, 0), (-35, 15), (90, 0), (120, 10), (180, -5))])
before = set(glob.glob(shots + "/*.png"))
order = []
for scene, (px, py, pz), yaw, pitch in poses:
    cmd(f"/tp @p {px} {py} {pz} {yaw} {pitch}")
    time.sleep(1.6)
    for hud in (True, False):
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
    o["file"] = f"{label}_{i:02d}_{o['scene']}_{'hud' if o['hud'] else 'f1'}.png"
    o["fov_setting"], o["fov_effective"] = fov, fov * factor
    shutil.move(f, os.path.join(out, o["file"]))
json.dump(order, open(os.path.join(out, "manifest.json"), "w"), indent=1)
