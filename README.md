# shot2fov

The field of view of a Minecraft screenshot, measured from the picture alone.

```
$ uv run shot2fov screenshot.png
screenshot.png: effective vertical FOV 50.2 (range 48.8 to 51.0); yaw 29.6 mod 90, pitch +5.1; 165 edges, 92% of their length fits
  FOV setting if the player had: no effect 50, sprinting 44, Speed I or flying 46, Speed II 42, Speed II and sprinting 36, Slowness I 54, Slowness II 59
```

On 972 real Minecraft screenshots with known settings it gave an answer for 68 % of them, and those
answers were off by 0.25° in the median; 2 of the 664 were off by more than 2°. For the rest it says
that the picture does not show the FOV, which is the case when the camera looks straight along the
blocks. Picture size made no difference. Details are under [Accuracy](#accuracy).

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
  multiplies it while the player sprints, flies or has a Speed or Slowness effect. The picture only
  shows the product. The second line lists the setting for the usual cases; which one applies has to
  come from what else is known about the screenshot. The factors were measured, see
  [Effects](#effects).
- **Range.** How far the answer moves when the edges it rests on change. It covers three things:
  the estimate repeated with the edges drawn at random with replacement (95 % of the results), the
  full fit redone on such resampled sets, and every other FOV that would fit as well as the best
  one if the five edges that speak most against it were left out. On the test screenshots the true
  value was inside the range 93 % of the time.
- **Not determined.** Shown when that range is wider than 10°. The best guess is still printed, but
  it can be off by tens of degrees.
- Yaw is modulo 90° (which way is north cannot be seen) and pitch is positive downwards.

## How it works

Minecraft worlds are built from axis-aligned blocks. The straight edges in a screenshot therefore
run along three world directions, and the edges of each direction meet in one vanishing point. Where
those three points lie depends on three numbers only: the camera's yaw, its pitch and the focal
length, because Minecraft's camera never rolls and looks through the middle of the picture.

1. Line segments are detected (LSD, after raising the local contrast). Segments that are level or
   upright on screen are dropped: the HUD is made of those, and block edges only look like that when
   their vanishing point is too far away to say anything about the focal length.
2. For every FOV from 20 to 140 the yaw and pitch are found that make the largest share of the edge
   length point at one of the three vanishing points.
3. The FOV whose best fit is the best of all is the estimate; step 2 is repeated in finer steps
   around it.
4. The range is worked out as described above.

## What it cannot tell

- **Looking straight along the blocks.** With yaw a multiple of 90° and pitch near 0, or straight up
  or down, two of the three vanishing points are infinitely far away and the edges carry no
  information about the focal length. Within 3° of that, 2 of 164 test screenshots were determined;
  from 3° on, 82 % were, and from 25° on, 91 %. Turning the camera by ten or twenty degrees before
  taking the screenshot is enough. The table under [Angles](#angles) shows where it starts to work.
- **Scenes with few straight block edges**: open water, sky, a view that is all floor, the inside
  of an aim-trainer room with plain walls. On compressed 720p video frames of such rooms 23 % of the
  frames were determined.
- **Edges that are not along the block grid**: maps, item frames, a large tilted overlay. The
  ordinary HUD (hotbar, chat, scoreboard) is level and upright and is dropped by step 1; the hand is
  masked. Anything else that covers much of the picture should be masked with `--mask`.
- **Third-person views, a camera with roll** (a mod, a replay) and pictures that were cropped: the
  method takes the middle of the picture as the optical axis.

## Accuracy

Ground truth: vanilla Minecraft 1.8.9, FOV set in `options.txt`, the camera placed with `/tp`.
972 screenshots in all:

- seven FOV settings from 30 to 110 at 1280x720, 24 poses in three scenes (natural terrain, the
  outside of a small stone-brick house, a room with bookshelves), each with HUD and with F1;
- the same poses at 854x480, 1024x768, 1800x760 and 1920x1080;
- a sweep of 196 yaw and pitch combinations;
- Speed I and II, Slowness I, II and IV, flying and sprinting.

`tools/eval_shots.py` produces these numbers. "Determined" is the share of pictures that got an
answer; the errors are those of the determined pictures.

```
                              pictures   determined   median |error|   90th pct   worst   truth in range
all                              972        68 %          0.25°          0.75°     3.75°       93 %
natural terrain                  224        66 %          0.25°          0.85°     3.75°       94 %
building                         342        65 %          0.25°          0.70°     2.0°        92 %
room                             398        72 %          0.25°          0.50°     2.25°       93 %
with HUD and hand                636        64 %          0.25°          0.75°     2.25°       95 %
HUD hidden (F1)                  336        76 %          0.25°          0.75°     3.75°       89 %
view 0-3° off a block axis       164         1 %
view 3-12° off                   144        69 %          0.25°          1.25°     2.0°        95 %
view 12-25° off                  204        72 %          0.25°          0.88°     3.75°       96 %
view 25-60° off                  460        91 %          0.25°          0.50°     2.25°       91 %
```

Of the 664 determined pictures, 25 were off by more than 1° and 2 by more than 2° (3.75° on a
terrain view at FOV 30, 2.25° on a room view looking 60° up). The estimate moves in steps of 0.25°,
so a median of 0.25° means "one step". The pictures that were not determined had a best guess that
was off by 16° in the median; 8 of them had too few edges for any guess.

### Picture size

```
               pictures   determined   median |error|   90th pct   worst
854x480            48        67 %          0.25°          0.50°     1.25°
1024x768           96        76 %          0.25°          0.75°     2.0°
1280x720          684        68 %          0.25°          0.75°     3.75°
1800x760           48        58 %          0.25°          1.00°     1.75°
1920x1080          96        71 %          0.25°          0.75°     2.0°
```

The differences in "determined" between sizes are within what 48 or 96 pictures can show. The
1920x1080 pictures are fullscreen, the others windows.

### Effects

Measured effective FOV divided by the setting (70), median over the determined pictures of 16 poses
(8 for sprinting), next to what Minecraft's rule gives:

```
               rule     measured
Speed I        1.10      1.105
Speed II       1.20      1.204
Slowness I     0.925     0.925
Slowness II    0.85      0.850
Slowness IV    0.70      0.700
flying         1.10      1.096
sprinting      1.15      1.146
```

### Angles

FOV 70 in the room, with HUD: the error in degrees for each yaw (columns) and pitch (rows, negative
is up). A dot means not determined.

```
pitch\yaw      0     1     2     3     4     5     6     8    10    15    22    30    37    45
      -89      .     .     .     .     .     .     .     .     .     .     .     .     .     .
      -60      .     .     .  +2.2  +0.5  -0.8  +0.0  +0.0  +0.5  +0.2  +0.2  +0.0  +0.0  +0.0
      -30   +1.0  +0.2  +0.2  +0.2  +0.5  +0.2  +0.2  +0.2  +0.2  +0.2  +0.0  +0.0  +0.0  +0.0
      -10      .  +0.5  +0.8  +0.2  +0.2  +0.2  +0.2  +0.2  +0.0  +0.0  +0.2  +0.2  +0.0  -0.2
        0      .     .  +0.0  +0.2  +0.0  +0.5  +0.2  -0.5  -0.2  -0.2  +0.0  +0.0  -0.2  -0.2
       10      .  +0.0  +0.0  +0.0  +0.2  +0.2  +0.0  +0.5  +0.0  +0.0  +0.2  -0.2  -0.2  -0.5
       30   +0.2  +0.2  +0.2  +0.2  +0.2  +0.2  +0.2  +0.5  +0.5  +0.5  +0.2  +0.2  +0.0  +0.2
       60      .     .  -0.2  +1.5  -1.5  -1.0  +1.8  -0.8  +1.0  +0.0  +0.0  +0.0  +0.0  -0.2
       89      .     .     .     .     .     .     .     .     .     .     .     .     .     .
```

Inside a room a tilt of 10° is enough even at yaw 0, and straight ahead it works from a yaw of 2°.
In front of the building, where less of the picture has edges, it needed a yaw of 4° to 6°, and
looking 60° down at the plank floor it needed 30°.

### Video frames

Frames from compressed 720p videos of aim-trainer rooms (280 frames from seven clips with known FOV,
`tools/eval_frames.py`): 23 % determined, those with a median error of 0.5° and 1.3° at the 90th
percentile, the truth inside the range for 89 %.

### What the tests changed

The first version passed a test with 24 poses and failed the sweep: it gave confident answers 4° to
7° off in two situations. Long HUD lines pulled a vanishing point onto themselves when the view was
mostly floor (the top edge of the chat box decided one estimate on its own). And a level block edge
over a brick wall is detected in short pieces that all slant by a pixel or two the same way, which
reads as a small yaw. Dropping level and upright segments fixed both, and the leave-five-out part of
the range now catches an estimate that rests on a handful of edges.

Not tested: versions other than 1.8.9, shaders and resource packs, real players' screenshots with
their HUD mods, pictures that were scaled or cropped after they were taken.

## Files

- `src/shot2fov/estimate.py`: the estimator.
- `src/shot2fov/cli.py`: the command, the default mask, the debug picture.
- `tools/eval_shots.py`, `tools/eval_frames.py`: the accuracy measurements above.
- `tools/capture_shots.py`, `tools/capture_session.sh`: how the screenshot sets were taken (xdotool
  driving a running game).
