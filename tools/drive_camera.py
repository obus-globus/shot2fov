#!/usr/bin/env python3
"""Turn the camera along a fixed path with relative mouse moves (xdotool), for a screen recording.

usage: drive_camera.py SECONDS      The path mixes slow pans, holds, quick flicks and tilts. Assumes
the game's mouse sensitivity at 50 % (0.15 degrees per count).
"""

import math
import subprocess
import sys
import time

def move(dx, dy):
    subprocess.run(["xdotool", "mousemove_relative", "--", str(int(dx)), str(int(dy))], check=False)

def sweep(dyaw, dpitch, secs, steps_per_s=60):
    # 0.15 deg per mouse count at sensitivity 50 %
    n = max(1, int(secs * steps_per_s))
    cx, cy = dyaw / 0.15, dpitch / 0.15
    done_x = done_y = 0
    t0 = time.time()
    for i in range(1, n + 1):
        s = (1 - math.cos(math.pi * i / n)) / 2  # ease in and out
        tx, ty = round(cx * s), round(cy * s)
        move(tx - done_x, ty - done_y)
        done_x, done_y = tx, ty
        time.sleep(max(0, t0 + i / steps_per_s - time.time()))

path = [(25, 0, 2.0), (0, 0, 1.0), (-50, 8, 3.0), (0, 0, 0.8), (35, -12, 0.25), (0, 0, 1.0), (-20, 20, 1.5),
        (0, 0, 1.0), (60, -10, 2.5), (0, 0, 0.6), (-45, 0, 0.3), (0, 0, 1.0), (10, -15, 1.2), (0, 0, 1.0),
        (-30, 12, 2.0), (0, 0, 1.0), (40, -5, 0.35), (0, 0, 1.0), (-25, -8, 1.8), (0, 0, 1.0)]
end = time.time() + float(sys.argv[1])
while time.time() < end:
    for dyaw, dpitch, secs in path:
        if time.time() >= end:
            break
        if dyaw == 0 and dpitch == 0:
            time.sleep(secs)
        else:
            sweep(dyaw, dpitch, secs)
