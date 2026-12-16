"""Driving a running Minecraft 1.8.9 with xdotool, for the capture scripts.

The game must run under X with its window focused and a world loaded. Screenshots (F2) land in
GAME_DIR/screenshots; set SHOT2FOV_GAME_DIR if the game directory is not ~/.minecraft.
"""

import glob
import json
import os
import shutil
import subprocess
import time

GAME_DIR = os.path.expanduser(os.environ.get("SHOT2FOV_GAME_DIR", "~/.minecraft"))
SHOTS = os.path.join(GAME_DIR, "screenshots")


def key(*args):
    """Run xdotool with these arguments."""
    subprocess.run(["xdotool", *args], check=True)


def chat(command):
    """Type a chat command (with its leading slash) and send it."""
    key("key", "t")
    time.sleep(0.25)
    key("type", "--delay", "15", command)
    time.sleep(0.15)
    key("key", "Return")
    time.sleep(0.3)


def screenshot(hide_hud=False):
    """Take a screenshot with F2, with the HUD hidden by F1 if asked."""
    if hide_hud:
        key("key", "F1")
        time.sleep(0.5)
    key("key", "F2")
    time.sleep(1.3)
    if hide_hud:
        key("key", "F1")
        time.sleep(0.4)


def existing():
    return set(glob.glob(os.path.join(SHOTS, "*.png")))


def collect(before, entries, label, name):
    """Move the screenshots taken since BEFORE into SHOTS/LABEL, named by NAME(index, entry), and
    write ENTRIES (one dict per screenshot, in order) next to them as manifest.json."""
    new = sorted(existing() - before, key=os.path.getmtime)
    print(len(new), "screenshots for", len(entries), "pictures")
    if len(new) != len(entries):
        raise SystemExit("the number of screenshots does not match: a key press was lost")
    out = os.path.join(SHOTS, label)
    os.makedirs(out, exist_ok=True)
    for i, (path, entry) in enumerate(zip(new, entries)):
        entry["file"] = name(i, entry)
        shutil.move(path, os.path.join(out, entry["file"]))
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(entries, fh, indent=1)
