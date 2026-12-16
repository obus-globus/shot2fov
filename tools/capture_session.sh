#!/bin/bash
# on the game machine, as the game's user with DISPLAY set: restart Minecraft with a FOV setting, load
# the test world, capture.  usage: session.sh FOV
fov=$1
label=$(printf "fov%03d" $fov)
click() { xdotool mousemove $1 $2; sleep 0.4; xdotool mousedown 1; sleep 0.1; xdotool mouseup 1; }
say() { xdotool key t; sleep 0.25; xdotool type --delay 15 "$1"; sleep 0.15; xdotool key Return; sleep 0.4; }
if pgrep -x java > /dev/null; then
  xdotool key Escape; sleep 1; click 961 608; sleep 6   # Save and Quit to Title
  killall java; sleep 6; killall -9 java 2>/dev/null; sleep 1
fi
val=$(python3 -c "print(($fov-70)/40)")
sed -i "s/^fov:.*/fov:$val/" ~/.minecraft/options.txt
cd ~ && (nohup ~/.local/bin/portablemc --main-dir ~/.minecraft start 1.8.9 -u Player --resolution 1280x720 > /tmp/mc189.log 2>&1 &)
for i in $(seq 60); do sleep 2; grep -q "Sound engine started" /tmp/mc189.log && break; done
sleep 6
echo "options after start: $(grep '^fov:' ~/.minecraft/options.txt)"
click 960 494; sleep 2.5      # Singleplayer
click 800 290; sleep 0.8      # the newest world
click 803 835                 # Play Selected World
for i in $(seq 30); do sleep 1; grep -q "joined the game" /tmp/mc189.log && break; done
grep -q "joined the game" /tmp/mc189.log || { echo "FAILED: world did not load"; exit 1; }
sleep 8
python3 /tmp/s2f_capture.py $label $fov || exit 1
if [ "$fov" = 90 ]; then
  say "/effect @p speed 99999 1"; sleep 3
  python3 /tmp/s2f_capture.py fov090_speed2 90 1.2
  say "/effect @p clear"; sleep 2
fi
echo "DONE $label"
