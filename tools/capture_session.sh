#!/bin/bash
# On the game machine, as the game's user with DISPLAY set: (re)start Minecraft 1.8.9 with a FOV
# setting and a window size and load the newest world.  usage: session.sh FOV WIDTH HEIGHT [fullscreen]
fov=$1; W=$2; H=$3; full=${4:-}
win() { xdotool search --name "Minecraft 1.8.9" | head -1; }
click() { xdotool mousemove --window $(win) $1 $2; sleep 0.4; xdotool mousedown 1; sleep 0.1; xdotool mouseup 1; }
if pgrep -x java > /dev/null; then
  read cw ch < <(xdotool getwindowgeometry $(win) | awk '/Geometry/ {split($2, a, "x"); print a[1], a[2]}')
  xdotool key Escape; sleep 1; click $((cw / 2)) $((ch / 4 + 228)); sleep 6   # Save and Quit to Title
  killall java; sleep 6; killall -9 java 2>/dev/null; sleep 1
fi
val=$(python3 -c "print(($fov-70)/40)")
sed -i "s/^fov:.*/fov:$val/; s/^fullscreen:.*/fullscreen:$([ -n "$full" ] && echo true || echo false)/" ~/.minecraft/options.txt
cd ~ && (nohup ~/.local/bin/portablemc --main-dir ~/.minecraft start 1.8.9 -u Player --resolution ${W}x${H} > /tmp/mc189.log 2>&1 &)
for i in $(seq 60); do sleep 2; grep -q "Sound engine started" /tmp/mc189.log && break; done
sleep 6
echo "options after start: $(grep -E '^(fov|fullscreen):' ~/.minecraft/options.txt | tr '\n' ' '); window $(xdotool getwindowgeometry $(win) | awk '/Geometry/ {print $2}')"
read cw ch < <(xdotool getwindowgeometry $(win) | awk '/Geometry/ {split($2, a, "x"); print a[1], a[2]}')
click $((cw / 2)) $((ch / 4 + 116)); sleep 2.5      # Singleplayer
click $((cw / 2 - 160)) 90; sleep 0.8               # the newest world
click $((cw / 2 - 158)) $((ch - 85))                # Play Selected World
for i in $(seq 30); do sleep 1; grep -q "joined the game" /tmp/mc189.log && break; done
grep -q "joined the game" /tmp/mc189.log || { echo "FAILED: world did not load"; exit 1; }
sleep 8
echo "LOADED fov $fov ${cw}x${ch}"
