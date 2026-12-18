#!/usr/bin/env python3
"""Ground truth for any Minecraft version: screenshots at known FOV settings, poses and effects.

usage: capture_versions.py VERSION OUT_DIR [--fovs 70,90] [--no-bob] [--fresh SEED [--count 40] [--record SECONDS]]

The game joins a local vanilla server of the same version, driven from the server console (/tp,
/effect, /fill), so nothing is typed in chat and the commands work the same in every version but
for their syntax. Pictures are grabs of the game window (ffmpeg x11grab), not F2: holding ctrl to
sprint while pressing an F-key can switch an X server to a text console.

Per FOV setting, with the HUD: natural terrain where /spreadplayers puts the player near 0,0 (8
poses), the house and the room of build_scene.txt rebuilt at y 150 (8 poses each), walking and
sprinting across the platform (6 each), and Speed II standing in front of the house (6). View bobbing
is on, as by default; --no-bob turns it off (pictures in vVERSION_nobob).

Runs where the game runs, with DISPLAY set, xdotool, xwininfo and ffmpeg. Environment:
SHOT2FOV_GAME_DIR (portablemc main dir with versions, libraries, JVMs; default ~/.minecraft),
SHOT2FOV_WORK (servers and per-version game dirs; default ~/s2f-versions), SHOT2FOV_PLAYER
(offline name, default Player), SHOT2FOV_LAUNCHER (default portablemc).
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MAIN = Path(os.path.expanduser(os.environ.get("SHOT2FOV_GAME_DIR", "~/.minecraft")))
WORK = Path(os.path.expanduser(os.environ.get("SHOT2FOV_WORK", "~/s2f-versions")))
PLAYER = os.environ.get("SHOT2FOV_PLAYER", "Player")
LAUNCHER = os.environ.get("SHOT2FOV_LAUNCHER", "portablemc")
W, H = 1280, 720
Y = 150  # height of the platform; build_scene.txt has it at 99
HOUSE, ROOM, PLATFORM = (30.5, Y + 1, 101.5), (30.5, Y + 2, 108.5), (24.5, Y + 1, 100.5)
TERRAIN_POSES = ((0, 5), (45, 10), (90, 0), (135, 15), (180, 5), (225, 20), (270, -5), (315, 10))
HOUSE_POSES = ((0, 0), (7, 0), (18, -8), (30, 5), (45, 0), (-25, 12), (10, 25), (0, -20))
ROOM_POSES = ((0, 0), (10, 5), (25, -10), (45, 0), (-35, 15), (90, 0), (120, 10), (180, -5))
RUN_YAWS = ((0, 5), (5, 10), (-5, 0), (8, 8), (-8, -5), (3, 15))  # from PLATFORM along the platform (+z)


def flattened(version):
    """Block and effect names changed in 1.13."""
    m = re.match(r"1\.(\d+)", version)
    return not m or int(m.group(1)) >= 13


def scene_commands(new):
    b = (dict(planks="oak_planks", stone="stone_bricks", log="oak_log", brick="bricks", wool="red_wool") if new else
         dict(planks="planks", stone="stonebrick 0", log="log", brick="brick_block", wool="wool 14"))
    y = Y - 99
    cmds = [f"fill 20 99 100 40 99 120 {b['planks']}", f"fill 26 100 106 34 104 114 {b['stone']} hollow",
            "fill 30 101 106 30 102 106 air", "fill 28 102 106 28 102 106 glass", "fill 32 102 106 32 102 106 glass",
            "fill 26 102 109 26 102 111 glass", "fill 34 102 109 34 102 111 glass",
            "fill 27 101 113 33 102 113 bookshelf", "setblock 27 101 107 crafting_table",
            "setblock 33 101 107 furnace", "setblock 30 104 110 glowstone", f"fill 22 100 102 22 104 102 {b['log']}",
            f"fill 38 100 102 38 104 102 {b['log']}", "fill 36 100 116 38 108 118 cobblestone",
            f"fill 21 100 118 27 102 118 {b['brick']}", f"fill 22 100 110 23 101 111 {b['wool']}",
            "fill 36 100 108 37 100 112 sandstone"]

    def lift(c):  # every third number after the command word is a y
        parts = c.split()
        nums = [i for i, p in enumerate(parts) if re.fullmatch(r"-?\d+", p)]
        for k, i in enumerate(nums[:6]):
            if k % 3 == 1:
                parts[i] = str(int(parts[i]) + y)
        return " ".join(parts)

    return [lift(c) for c in cmds]


FRESH = (200, Y, -40)  # corner of the village of the fresh plan


def fresh_commands(new):
    """A village of small houses in several materials on a stone floor, log posts and target-coloured
    cubes on posts, at FRESH: other blocks and other places than the standard scene."""
    b = (dict(stone="stone", cobble="cobblestone", planks="spruce_planks", brick="bricks", sand="sandstone",
              sbrick="stone_bricks", log="birch_log", yellow="yellow_terracotta", orange="orange_terracotta",
              glass="glass", wool="light_blue_wool") if new else
         dict(stone="stone 0", cobble="cobblestone", planks="planks 1", brick="brick_block", sand="sandstone",
              sbrick="stonebrick 0", log="log 2", yellow="stained_hardened_clay 4", orange="stained_hardened_clay 1",
              glass="glass", wool="wool 3"))
    x0, y, z0 = FRESH
    cmds = [f"fill {x0} {y} {z0} {x0 + 40} {y} {z0 + 40} {b['stone']}",
            f"fill {x0} {y + 1} {z0} {x0 + 40} {y + 12} {z0 + 40} air"]
    houses = [(4, 4, "cobble", "planks"), (18, 3, "brick", "sbrick"), (30, 6, "sand", "planks"),
              (6, 22, "sbrick", "cobble"), (22, 20, "planks", "brick"), (31, 28, "wool", "sand")]
    for i, (dx, dz, wall, roof) in enumerate(houses):
        w, d, h = 6 + i % 3, 5 + (i * 2) % 4, 3 + i % 2
        xa, za = x0 + dx, z0 + dz
        cmds += [f"fill {xa} {y + 1} {za} {xa + w} {y + h} {za + d} {b[wall]} hollow",
                 f"fill {xa} {y + h + 1} {za} {xa + w} {y + h + 1} {za + d} {b[roof]}",
                 f"fill {xa + w // 2} {y + 1} {za} {xa + w // 2} {y + 2} {za} air",
                 f"fill {xa + 1} {y + 2} {za + d} {xa + 2} {y + 2} {za + d} {b['glass']}"]
    for k, (dx, dz) in enumerate(((14, 14), (26, 12), (12, 33), (36, 16), (20, 36), (3, 15))):
        cmds += [f"fill {x0 + dx} {y + 1} {z0 + dz} {x0 + dx} {y + 2 + k % 3} {z0 + dz} {b['log']}",
                 f"setblock {x0 + dx} {y + 3 + k % 3} {z0 + dz} {b['yellow' if k % 2 else 'orange']}"]
    return cmds


def fresh_poses(rng, n):
    """Standing places on the village floor away from the houses' walls, and random views."""
    x0, y, z0 = FRESH
    spots = [(15.5, 18.5), (27.5, 15.5), (10.5, 30.5), (34.5, 22.5), (19.5, 32.5), (24.5, 4.5), (3.5, 36.5), (38.5, 38.5)]
    out = []
    for _ in range(n):
        sx, sz = rng.choice(spots)
        out.append(((x0 + sx, y + 1, z0 + sz), round(rng.uniform(-180, 180), 1), round(rng.uniform(-25, 35), 1)))
    return out


class Server:
    def __init__(self, version, java, seed="shot2fov"):
        self.dir = WORK / f"server-{version}"
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = json.loads((MAIN / "versions" / version / f"{version}.json").read_text())
        jar = self.dir / "server.jar"
        if not jar.exists():
            urllib.request.urlretrieve(meta["downloads"]["server"]["url"], jar)
        (self.dir / "eula.txt").write_text("eula=true\n")
        old = not flattened(version) or version.startswith(("1.13", "1.14"))
        # 1.16.5's client crashes on falling gravel in freshly generated caves (twice at spawn): flat world
        flat = version.startswith("1.16")
        props = {"online-mode": "false", "server-ip": "127.0.0.1", "level-seed": seed,
                 "level-name": "world" if seed == "shot2fov" else f"world-{seed}",
                 "gamemode": "1" if old else "creative", "difficulty": "0" if old else "peaceful",
                 "spawn-monsters": "false", "spawn-animals": "false", "spawn-npcs": "false", "view-distance": "10",
                 "spawn-protection": "0", **({"level-type": "flat"} if flat else {}), "max-tick-time": "-1", "broadcast-console-to-ops": "false",
                 "white-list": "false", "enforce-whitelist": "false", "motd": "shot2fov", "enable-query": "false"}
        (self.dir / "server.properties").write_text("".join(f"{k}={v}\n" for k, v in props.items()))
        self.log = self.dir / "console.log"
        self.proc = subprocess.Popen([java, "-Xmx1536M", "-jar", "server.jar", "nogui"], cwd=self.dir,
                                     stdin=subprocess.PIPE, stdout=open(self.log, "w"), stderr=subprocess.STDOUT,
                                     text=True, start_new_session=True)
        self.wait_for(r"Done \(", 240)

    def text(self):
        return self.log.read_text(errors="replace")

    def wait_for(self, pattern, timeout, start=0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if re.search(pattern, self.text()[start:]):
                return True
            if self.proc.poll() is not None:
                raise SystemExit(f"server stopped, see {self.log}")
            time.sleep(1)
        raise SystemExit(f"timed out waiting for {pattern!r}, see {self.log}")

    def send(self, cmd, pause=0.15):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()
        time.sleep(pause)

    def stop(self):
        self.send("stop", 0)
        try:
            self.proc.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)


def x(*args):
    return subprocess.run(["xdotool", *args], check=True, capture_output=True, text=True).stdout


def window():
    """The game's visible window. 26.x sets its title as UTF8_STRING, which xdotool's name search does
    not read, so look by window class too (its hidden "RenderPearl" helper windows are not visible)."""
    for _ in range(30):
        for how in (["--name", "^Minecraft[* ]+[0-9]"], ["--class", "com.mojang.minecraft"]):
            r = subprocess.run(["xdotool", "search", "--onlyvisible", *how], capture_output=True, text=True)
            if r.stdout.split():
                return r.stdout.split()[-1]
        time.sleep(1)
    raise SystemExit("no game window")


def client_area(win):
    """Absolute position and size of the window's client area (xdotool's own is off by the frame)."""
    out = subprocess.run(["xwininfo", "-id", win], capture_output=True, text=True, check=True).stdout
    get = lambda k: int(re.search(rf"{k}:\s+(-?\d+)", out).group(1))
    return get("Absolute upper-left X"), get("Absolute upper-left Y"), get("Width"), get("Height")


def grab(path):
    gx, gy, gw, gh = client_area(window())
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "x11grab", "-draw_mouse", "0", "-video_size", f"{gw}x{gh}",
                    "-i", f"{os.environ.get('DISPLAY', ':0')}+{gx},{gy}", "-frames:v", "1", str(path)], check=True)


def write_options(game, fov, bob):
    """FOV and the options that keep first-start screens and pauses out of the way; options.txt
    stores the FOV as (fov - 70) / 40 in every version."""
    path = game / "options.txt"
    opts = dict(line.split(":", 1) for line in path.read_text().splitlines() if ":" in line) if path.exists() else {}
    opts.update({"fov": str((fov - 70) / 40), "fullscreen": "false", "pauseOnLostFocus": "false",
                 "mouseSensitivity": "0.5",
                 "onboardAccessibility": "false", "skipMultiplayerWarning": "true", "joinedFirstServer": "true",
                 "tutorialStep": "none", "narrator": "0", "fovEffectScale": "1.0", "bobView": "true" if bob else "false",
                 "renderClouds": '"true"' if "renderClouds" not in opts else opts["renderClouds"]})
    path.write_text("".join(f"{k}:{v}\n" for k, v in opts.items()))


def start_client(version, game, server, jvm=None, extra=()):
    mark = len(server.text())
    log = open(game / "launcher.log", "w")
    proc = subprocess.Popen([LAUNCHER, "--main-dir", str(MAIN), "start", "--mc-dir", str(game), version, "-u", PLAYER,
                             "--join-server", "127.0.0.1", "--resolution", f"{W}x{H}", *(["--jvm", jvm] if jvm else []), *extra],
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        server.wait_for(rf"{PLAYER} joined the game", 300, mark)
        time.sleep(12)  # terrain around the player
        x("windowactivate", "--sync", window())
        time.sleep(1)
        for _ in range(2):  # open and close the inventory: clears the "Press E" hint of new players
            x("key", "e")
            time.sleep(0.8)
    except BaseException:
        stop_client(proc)
        raise
    return proc


def stop_client(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(30)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        os.killpg(proc.pid, signal.SIGKILL)
    time.sleep(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("version")
    ap.add_argument("out", type=Path)
    ap.add_argument("--fovs", default="70,90")
    ap.add_argument("--no-bob", action="store_true")
    ap.add_argument("--client-java", help="run the game on this java instead of the version's own")
    ap.add_argument("--launcher-arg", action="append", default=[], help="extra argument for the launcher's start")
    ap.add_argument("--fresh", metavar="SEED", help="instead of the standard plan: a new world from SEED with a village "
                    "of other materials, random views there and on its terrain (pictures in vVERSION_fresh-SEED)")
    ap.add_argument("--count", type=int, default=40, help="views per FOV in the fresh plan (default 40)")
    ap.add_argument("--record", type=float, metavar="SECONDS", help="fresh plan: also record the window while the "
                    "camera turns along drive_camera.py's path from a known yaw (written to the manifest)")
    a = ap.parse_args()
    v = a.version
    new = flattened(v)
    subprocess.run([LAUNCHER, "--main-dir", str(MAIN), "start", v, "--dry"], check=True, capture_output=True)
    meta = json.loads((MAIN / "versions" / v / f"{v}.json").read_text())
    java = MAIN / "jvm" / meta.get("javaVersion", {}).get("component", "jre-legacy") / "bin" / "java"
    if not java.exists():
        raise SystemExit(f"no JVM at {java}")
    game = WORK / f"game-{v}"
    game.mkdir(parents=True, exist_ok=True)
    label = f"v{v}" + ("_nobob" if a.no_bob else "") + (f"_fresh-{a.fresh}" if a.fresh else "")
    out = a.out / label
    out.mkdir(parents=True, exist_ok=True)
    server = Server(v, str(java), a.fresh or "shot2fov")
    entries, built = [], False

    def tp(pos, yaw, pitch, settle=1.6):
        server.send(f"tp {PLAYER} {pos[0]} {pos[1]} {pos[2]} {yaw} {pitch}", settle)

    def turn(yaw, pitch, settle=1.6):
        server.send(f"execute as {PLAYER} at @s run tp @s ~ ~ ~ {yaw} {pitch}" if new else
                    f"tp {PLAYER} ~ ~ ~ {yaw} {pitch}", settle)

    def shot(fov, scene, yaw, pitch, kind="still", factor=1.0, effect="none"):
        name = f"{label}_fov{fov:03d}_{len(entries):03d}_{scene}_{kind}.png"
        grab(out / name)
        entries.append({"file": name, "version": v, "bob": not a.no_bob, "scene": scene, "yaw": yaw, "pitch": pitch, "hud": True,
                        "kind": kind, "fov_setting": fov, "fov_effective": fov * factor, "effect": effect})

    def run(fov, sprint):
        for yaw, pitch in RUN_YAWS:
            tp(PLATFORM, yaw, pitch, 1.2)
            if sprint:
                x("keydown", "Control_L")  # the sprint key; no F-key may be pressed while it is held
            x("keydown", "w")
            time.sleep(1.3)
            shot(fov, "platform", yaw, pitch, "sprint" if sprint else "walk", 1.15 if sprint else 1.0,
                 "sprinting" if sprint else "none")
            x("keyup", "w")
            if sprint:
                x("keyup", "Control_L")
            time.sleep(0.8)

    def fresh(fov, first):
        import random
        import zlib

        rng = random.Random(zlib.crc32(a.fresh.encode()) * 1000 + fov)
        if first:
            for c in ("gamerule doDaylightCycle false", "time set 6000", "weather clear 999999",
                      "gamerule doMobSpawning false", "gamerule sendCommandFeedback false"):
                server.send(c)
            tp((FRESH[0] + 20.5, FRESH[1] + 15, FRESH[2] + 20.5), 0, 0, 6)
            for c in fresh_commands(new):
                server.send(c, 0.3)
            time.sleep(3)
        server.send(f"gamemode {'creative' if new else '1'} {PLAYER}")
        for pos, yaw, pitch in fresh_poses(rng, a.count):
            tp(pos, yaw, pitch)
            shot(fov, "village", yaw, pitch)
        for cx, cz in [(rng.randint(-3000, 3000), rng.randint(-3000, 3000)) for _ in range(3)]:
            server.send(f"spreadplayers {cx} {cz} 0 16 false {PLAYER}", 8)
            for _ in range(4):
                yaw, pitch = round(rng.uniform(-180, 180), 1), round(rng.uniform(-20, 30), 1)
                turn(yaw, pitch)
                shot(fov, "terrain", yaw, pitch)
        if a.record and first:
            start = (FRESH[0] + 15.5, FRESH[1] + 1, FRESH[2] + 18.5, 37.0, 8.0)
            tp(start[:3], start[3], start[4], 3)
            name = f"{label}_fov{fov:03d}_turning.mkv"
            gx, gy, gw, gh = client_area(window())
            rec = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "x11grab", "-draw_mouse", "0", "-framerate", "60",
                                    "-video_size", f"{gw}x{gh}", "-i", f"{os.environ.get('DISPLAY', ':0')}+{gx},{gy}",
                                    "-t", str(a.record), "-c:v", "libx264", "-preset", "ultrafast", "-crf", "8",
                                    str(out / name)])
            time.sleep(0.5)
            subprocess.run([sys.executable, str(Path(__file__).with_name("drive_camera.py")), str(a.record - 1)])
            rec.wait()
            entries.append({"file": name, "version": v, "scene": "village", "kind": "video", "fov_setting": fov,
                            "fov_effective": fov, "yaw_start": start[3], "pitch_start": start[4],
                            "yaw_range": [start[3] - 25, start[3] + 50],
                            "note": "yaw at the first frame; drive_camera.py keeps it within yaw_range"})

    try:
        for fov in [int(f) for f in a.fovs.split(",")]:
            write_options(game, fov, not a.no_bob)
            client = start_client(v, game, server, a.client_java, a.launcher_arg)
            try:
                server.send(f"op {PLAYER}")
                if a.fresh:
                    fresh(fov, not built)
                    built = True
                    continue
                if not built:
                    for c in ("gamerule doDaylightCycle false", "time set 6000", "weather clear 999999",
                              "gamerule doMobSpawning false", "gamerule sendCommandFeedback false",
                              "gamerule announceAdvancements false" if new else "gamerule doFireTick false"):
                        server.send(c)
                    tp((30.5, Y + 10, 110.5), 0, 0, 5)  # load the chunks before filling them
                    for c in scene_commands(new):
                        server.send(c, 0.3)
                    built = True
                    time.sleep(3)
                server.send(f"gamemode {'creative' if new else '1'} {PLAYER}")
                server.send(f"spreadplayers 0 0 0 8 false {PLAYER}", 6)
                for yaw, pitch in TERRAIN_POSES:
                    turn(yaw, pitch)
                    shot(fov, "terrain", yaw, pitch)
                for scene, pos, poses in (("building", HOUSE, HOUSE_POSES), ("room", ROOM, ROOM_POSES)):
                    for yaw, pitch in poses:
                        tp(pos, yaw, pitch)
                        shot(fov, scene, yaw, pitch)
                run(fov, sprint=False)
                run(fov, sprint=True)
                server.send(f"effect give {PLAYER} minecraft:speed 99999 1 true" if new else
                            f"effect {PLAYER} 1 99999 1 true", 1.5)
                for yaw, pitch in HOUSE_POSES[:6]:
                    tp(HOUSE, yaw, pitch)
                    shot(fov, "building", yaw, pitch, "speed2", 1.2, "Speed_II")
                server.send(f"effect clear {PLAYER}" if new else f"effect {PLAYER} clear", 1)
            finally:
                stop_client(client)
    finally:
        server.stop()
        (out / "manifest.json").write_text(json.dumps(entries, indent=1))
        print(len(entries), "pictures in", out)


if __name__ == "__main__":
    sys.exit(main())
