# shot2fov

The field of view of a Minecraft screenshot, measured from the picture alone.

```
$ uv run shot2fov screenshot.png
screenshot.png: effective vertical FOV 50.0 (range 49.8 to 50.8); yaw 29.8 mod 90, pitch +5.0; 254 edges, 90% of their length fits
  FOV setting if the player had: no effect 50, sprinting 43, Speed I 45, Speed II 42, Speed II and sprinting 35
```

On 384 real Minecraft screenshots with known settings it gave an answer for 74 % of them, and those
answers were off by 0.25° in the median and 2.5° at worst. For the rest it says that the picture does
not show the FOV, which is the case when the camera looks straight along the blocks. Details are
under [Accuracy](#accuracy).

![The edges the estimate rests on, coloured by world direction](docs/example-debug.jpg)

The picture above is the `--debug` output for a screenshot taken at FOV 90: red, green and blue are the
edges matched to the three block directions.

## Use

Needs Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run shot2fov PICTURE [PICTURE ...]
```

- `--debug OUT.png` writes the picture with the edges it used, coloured by the world direction they
  were matched to (grey: none). Look at this when a result seems wrong.
- `--no-hud-mask` uses the whole picture. By default the hotbar strip and the lower right corner,
  where the first-person hand is drawn, are left out. Use it for screenshots taken with F1.
- `--mask x0,y0,x1,y1` leaves out one more rectangle (repeatable), for a minimap or a large overlay.
- `--json` prints the results as JSON.

From Python: `shot2fov.estimate(image, mask)` returns a `Result` or `None`.

## What the answer means

- **Effective vertical FOV.** Minecraft's FOV setting is the vertical angle of view, and the game
  multiplies it while the player sprints, flies or has a Speed effect. The picture only shows the
  product. The second line lists the setting for the usual cases; which one applies has to come from
  what else is known about the screenshot. Speed II at a setting of 90 was measured as 108.25 (the
  rule says 108).
- **Range.** The estimate is repeated 300 times with the edges drawn at random with replacement;
  the range holds 95 % of those results. On the test screenshots the true value was inside it 89 %
  of the time.
- **Not determined.** Shown when that range is wider than 10°. The best guess is still printed, but
  it can be off by tens of degrees.
- Yaw is modulo 90° (which way is north cannot be seen) and pitch is positive downwards.

## How it works

Minecraft worlds are built from axis-aligned blocks. The straight edges in a screenshot therefore
run along three world directions, and the edges of each direction meet in one vanishing point. Where
those three points lie depends on three numbers only: the camera's yaw, its pitch and the focal
length, because Minecraft's camera never rolls and looks through the middle of the picture.

1. Line segments are detected (LSD, after raising the local contrast).
2. For every FOV from 20 to 140 the yaw and pitch are found that make the largest share of the edge
   length point at one of the three vanishing points.
3. The FOV whose best fit is the best of all is the estimate; step 2 is repeated in finer steps
   around it.
4. The resampling described above gives the range.

## What it cannot tell

- **Looking straight along the blocks.** With yaw a multiple of 90° and pitch near 0, or straight up
  or down, two of the three vanishing points are infinitely far away and the edges carry no
  information about the focal length. Within 3° of that no test screenshot was determined; from 3°
  on, 89 % were. Turning the camera by ten degrees before taking the screenshot is enough.
- **Scenes with few straight block edges**: open water, sky, the inside of an aim-trainer room with
  plain walls. On compressed 720p video frames of such rooms only 19 % of the frames were
  determined.
- **Edges that are not along the block grid**: a HUD that covers much of the picture, maps, text.
  HUD edges are horizontal and vertical on screen, which is exactly what a head-on view looks like,
  so a busy HUD can pull an oblique view towards "head-on, not determined". Mask it.
- **Third-person views, a camera with roll** (a mod, a replay) and pictures that were cropped: the
  method takes the middle of the picture as the optical axis.

## Accuracy

Ground truth: vanilla Minecraft 1.8.9 in a 1280x720 window, FOV set in `options.txt` (30, 50, 70, 73,
90, 100, 110, and 90 with Speed II), the camera placed with `/tp` at 24 poses in three scenes
(natural terrain, the outside of a small stone-brick house, a room with bookshelves), each pose
taken with HUD and with F1. That is 384 screenshots. `tools/eval_shots.py` produces these numbers.

```
                              pictures   determined   median |error|   90th pct   worst   truth in range
all                              384        74 %          0.25°          0.75°     2.5°        89 %
natural terrain                  128        66 %          0.25°          0.90°     2.5°        89 %
building                         128        80 %          0.25°          0.50°     1.25°       89 %
room                             128        75 %          0.25°          0.50°     1.0°        89 %
with HUD and hand                192        67 %          0.25°          0.75°     1.5°        92 %
HUD hidden (F1)                  192        81 %          0.25°          0.75°     2.5°        86 %
view 0-3° off a block axis        64         0 %
view 3-12° off                    48        92 %          0.38°          1.0°      1.25°       89 %
view 12-25° off                   96        81 %          0.25°          0.75°     2.5°        96 %
view 25-60° off                  176        92 %          0.25°          0.50°     1.25°       86 %
```

The errors are those of the determined pictures. By FOV the share of determined pictures runs from
62 % (FOV 50) to 79 % (FOV 100) and the worst error from 1.0° to 2.5°; there is no trend with FOV.
The estimate moves in steps of 0.25°, so a median of 0.25° means "one step".

The pictures that were not determined had a best guess that was off by 11° in the median.

Frames from compressed 720p videos of aim-trainer rooms (280 frames from seven clips with known
FOV, `tools/eval_frames.py`): 19 % determined, those with a median error of 0.65° and 1.75° at the
90th percentile. The truth was inside the stated range for 83 % of them, so on such footage the range
is a little too narrow.

Not tested: resolutions other than 1280x720, shaders and resource packs, versions other than 1.8.9,
real players' screenshots with their HUD mods.

## Files

- `src/shot2fov/estimate.py`: the estimator.
- `src/shot2fov/cli.py`: the command, the default mask, the debug picture.
- `tools/eval_shots.py`, `tools/eval_frames.py`: the accuracy measurements above.
- `tools/capture_shots.py`, `tools/capture_session.sh`: how the screenshot sets were taken (xdotool
  driving a running game).
