#!/usr/bin/env python3
"""Screenshots at known camera poses in the test scene (see build_scene.txt).

usage: capture_shots.py LABEL FOV_SETTING PLAN [--factor F] [--effect NAME]

PLAN: standard (24 poses in three scenes, each with HUD and with F1), grid (many yaw and pitch
combinations in the room and in front of the house, with HUD), short (16 poses, with HUD), fly (the
16 poses from higher up while flying), sprint (while sprinting across the platform).
--factor: what the active effect multiplies the FOV by; written to the manifest as the truth.
"""

import argparse
import time

from game import chat, collect, existing, key, screenshot

TERRAIN, HOUSE, ROOM, PLATFORM = (-1.5, 64, 111.5), (30.5, 100, 101.5), (30.5, 101, 108.5), (24.5, 100, 100.5)
terrain = [("terrain", TERRAIN, y, p) for y, p in ((0, 0), (15, 5), (35, 10), (60, 0), (100, 20), (200, 5), (250, -10), (300, 30))]
house = [("building", HOUSE, y, p) for y, p in ((0, 0), (7, 0), (18, -8), (30, 5), (45, 0), (-25, 12), (10, 25), (0, -20))]
room = [("room", ROOM, y, p) for y, p in ((0, 0), (10, 5), (25, -10), (45, 0), (-35, 15), (90, 0), (120, 10), (180, -5))]
yaws = (0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 22, 30, 37, 45)
PLANS = {
    "standard": [(s, at, y, p, hud) for s, at, y, p in terrain + house + room for hud in (True, False)],
    "grid": ([("room", ROOM, y, p, True) for p in (-89, -60, -30, -10, 0, 10, 30, 60, 89) for y in yaws]
             + [("building", HOUSE, y, p, True) for p in (-10, 0, 10, 30, 60) for y in yaws]),
    "short": [(s, at, y, p, True) for s, at, y, p in house + room],
    "fly": [(s, (at[0], at[1] + (2 if s == "building" else 1), at[2]), y, p, True) for s, at, y, p in house + room],
    "sprint": [("platform", PLATFORM, y, p, True)
               for y, p in ((5, 0), (-8, 5), (-15, 0), (-22, 10), (-30, 0), (12, 8), (-12, -5), (-25, 15))],
}


def sprint_screenshot():
    """Sprint by double-tapping forward, then take the screenshot while running. (Never hold ctrl
    for this: ctrl+F2 switches an X server to another virtual console.)"""
    key("keydown", "w")
    time.sleep(0.1)
    key("keyup", "w")
    time.sleep(0.1)
    key("keydown", "w")
    time.sleep(0.9)
    key("key", "F2")
    time.sleep(0.25)
    key("keyup", "w")
    time.sleep(1.2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("label")
    ap.add_argument("fov", type=float)
    ap.add_argument("plan", choices=sorted(PLANS))
    ap.add_argument("--factor", type=float, default=1.0)
    ap.add_argument("--effect", default="none")
    a = ap.parse_args()
    before = existing()
    entries = []
    for scene, (x, y, z), yaw, pitch, hud in PLANS[a.plan]:
        if not entries or (entries[-1]["scene"], entries[-1]["yaw"], entries[-1]["pitch"]) != (scene, yaw, pitch):
            chat(f"/tp @p {x} {y} {z} {yaw} {pitch}")
            time.sleep(1.6)
        if a.plan == "sprint":
            sprint_screenshot()
        else:
            screenshot(hide_hud=not hud)
        entries.append({"scene": scene, "yaw": yaw, "pitch": pitch, "hud": hud, "fov_setting": a.fov,
                        "fov_effective": a.fov * a.factor, "effect": a.effect})
    collect(before, entries, a.label, lambda i, e: f"{a.label}_{i:03d}_{e['scene']}_{'hud' if e['hud'] else 'f1'}.png")


if __name__ == "__main__":
    main()
