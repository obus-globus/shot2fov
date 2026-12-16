#!/bin/bash
# Record the game window near-lossless while drive_camera.py turns the camera, for the bitrate test.
# Runs where the game runs (X, xdotool, xwininfo, ffmpeg), game focused and in a world.
# usage: record_video.sh OUT.mkv SECONDS
out=$1; secs=$2
W=$(xdotool search --name "Minecraft 1.8.9" | head -1)
# the client area itself: xdotool's window position includes the window frame
X=$(xwininfo -id "$W" | awk '/Absolute upper-left X/ {print $4}')
Y=$(xwininfo -id "$W" | awk '/Absolute upper-left Y/ {print $4}')
read -r w h < <(xwininfo -id "$W" | awk '/Width:/ {w=$2} /Height:/ {h=$2} END {print w, h}')
ffmpeg -v error -y -f x11grab -draw_mouse 0 -framerate 60 -video_size "${w}x${h}" -i "${DISPLAY:-:0}+$X,$Y" -t "$secs" \
  -c:v libx264 -preset ultrafast -crf 6 "$out" &
ff=$!
sleep 0.5
python3 "$(dirname "$0")/drive_camera.py" $((secs - 1))
wait $ff
