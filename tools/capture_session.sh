#!/bin/bash
# (Re)start Minecraft 1.8.9 with a FOV setting and a window size, and load the most recently played
# world. Runs where the game runs, with DISPLAY set and xdotool installed.
#
# usage: capture_session.sh FOV WIDTH HEIGHT [fullscreen]
# environment: SHOT2FOV_GAME_DIR (default ~/.minecraft), SHOT2FOV_PLAYER (offline name, default Player),
#              SHOT2FOV_LAUNCHER (default portablemc)
fov=$1; W=$2; H=$3; full=${4:-}
dir=${SHOT2FOV_GAME_DIR:-$HOME/.minecraft}
player=${SHOT2FOV_PLAYER:-Player}
launcher=${SHOT2FOV_LAUNCHER:-portablemc}
log=$(mktemp -t shot2fov-mc.XXXXXX.log)

win() { xdotool search --name "Minecraft 1.8.9" | head -1; }
# a click needs a pause between moving and pressing: buttons that have just become enabled ignore
# a click that comes in the same instant
click() { xdotool mousemove --window "$(win)" "$1" "$2"; sleep 0.4; xdotool mousedown 1; sleep 0.1; xdotool mouseup 1; }
size() { xdotool getwindowgeometry "$(win)" | awk '/Geometry/ {split($2, a, "x"); print a[1], a[2]}'; }

if pgrep -x java > /dev/null; then
  read -r cw ch < <(size)
  xdotool key Escape; sleep 1; click $((cw / 2)) $((ch / 4 + 228)); sleep 6   # Save and Quit to Title
  killall java; sleep 6; killall -9 java 2>/dev/null; sleep 1
fi
val=$(python3 -c "print(($fov - 70) / 40)")
sed -i "s/^fov:.*/fov:$val/; s/^fullscreen:.*/fullscreen:$([ -n "$full" ] && echo true || echo false)/" "$dir/options.txt"
(nohup "$launcher" --main-dir "$dir" start 1.8.9 -u "$player" --resolution "${W}x${H}" > "$log" 2>&1 &)
for _ in $(seq 60); do sleep 2; grep -q "Sound engine started" "$log" && break; done
sleep 6
read -r cw ch < <(size)
echo "options: $(grep -E '^(fov|fullscreen):' "$dir/options.txt" | tr '\n' ' '); window ${cw}x${ch}"
click $((cw / 2)) $((ch / 4 + 116)); sleep 2.5      # Singleplayer
click $((cw / 2 - 160)) 90; sleep 0.8               # the most recent world
click $((cw / 2 - 158)) $((ch - 85))                # Play Selected World
for _ in $(seq 30); do sleep 1; grep -q "joined the game" "$log" && break; done
grep -q "joined the game" "$log" || { echo "the world did not load, see $log"; exit 1; }
sleep 8
echo "loaded at FOV $fov, ${cw}x${ch}"
