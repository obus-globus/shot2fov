# shot2fov

The field of view of a Minecraft screenshot, measured from the picture alone.

```
$ uv run shot2fov screenshot.png
screenshot.png: effective vertical FOV 49.95 (range 49.84 to 50.05); yaw 30.0 mod 90, pitch +5.0; 132 lines, 96% of their length fits
  FOV setting if the player had: no effect 50, sprinting 43, Speed I or flying 45, Speed II 42, Speed II and sprinting 35, Slowness I 54, Slowness II 59
```

On 972 real Minecraft screenshots with known settings it gave an answer for 79 % of them, and those
answers were off by 0.015° in the median and 0.44° at worst. For the rest it says that the picture
does not show the FOV; almost all of those look straight along the blocks (head-on at a wall, or
straight up or down). Of the views more than 3° away from that, 95 % got an answer. Picture size
made no difference. Details are under [Accuracy](#accuracy).

![The edges the estimate rests on, coloured by world direction](docs/example-debug.jpg)

The picture above is the `--debug` output for a screenshot taken at FOV 90 (measured: 89.99): red,
green and blue are the lines matched to the three block directions.

## Use

Needs Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run shot2fov PICTURE [PICTURE ...]
```

- `--debug OUT.png` writes the picture with the lines it used, coloured by the world direction they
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
- **Range.** How far the answer can move given how well the lines are measured: the fitted value
  plus and minus 2.5 standard errors, widened by what leaving out the five most influential lines on
  either side would do, and by every other FOV that fewer than five lines speak against. On the
  test screenshots the true value was inside the range for 771 of 772 answers.
- **Not determined.** Shown when that range is wider than 4°, or when fewer than two of the three
  block directions have at least three lines. The best guess is still printed, but it can be off by
  tens of degrees.
- Yaw is modulo 90° (which way is north cannot be seen) and pitch is positive downwards.

## How it works

Minecraft worlds are built from axis-aligned blocks. The straight edges in a screenshot therefore
run along three world directions, and the edges of each direction meet in one vanishing point. Where
those three points lie depends on three numbers only: the camera's yaw, its pitch and the focal
length, because Minecraft's camera never rolls and looks through the middle of the picture.

1. **Find the edges.** Line segments are detected roughly (LSD on a reduced copy with raised
   local contrast).
2. **Measure them.** Each segment is measured again on the full picture: at every pixel along it,
   the sub-pixel position of the brightness step across it, then a robust straight-line fit. Where
   the edge jumps from one row of texels to the next (pixel-art textures do that), it is split into
   two pieces, each with its true direction.
3. **Join them.** Pieces that lie on one straight line, the same block row cut up by texture or by
   something in front, are fitted as one line. A row that crosses the picture fixes its direction
   to a few thousandths of a degree; a single 50-pixel piece to a few tenths.
4. **Know how well.** Each line's direction error comes from the scatter of its points in 8-pixel
   stretches, not single pixels: a texel shifts several neighbouring pixels together, and counting
   them as independent claimed a precision several times too good.
5. **Drop the screen.** Lines that are level or upright on screen within their error are left out:
   the HUD is made of those, and block edges only look like that when their vanishing point is too
   far away to say anything about the focal length.
6. **Search, then fit.** A coarse search over yaw and pitch for every FOV from 20 to 140 gives
   starting points all over the range. From each, yaw, pitch and focal length are fitted by least
   squares, every line weighted by its own error, with a robust loss so that edges of things that are
   not blocks count little. The fit that the lines agree with best is the answer.
7. **Range**, as described above.

## What it cannot tell

- **Looking straight along the blocks.** With yaw a multiple of 90° and pitch near 0, or straight up
  or down, two of the three vanishing points are infinitely far away and the edges carry no
  information about the focal length. Within 3° of that, 1 of 164 test screenshots got an answer;
  from 3° to 12° off, 91 %; from 25° on, 97 %. Turning the camera by five or ten degrees before
  taking the screenshot is enough. The tables under [Angles](#angles) show where it starts to work.
- **Scenes with few straight block edges**: open water, sky, a view that is all floor, the inside
  of an aim-trainer room with plain walls. Compressed, moving video frames also do worse: on 720p
  frames of such rooms 40 % got an answer, see [Video frames](#video-frames).
- **Edges that are not along the block grid**: maps, item frames, a large tilted overlay. The
  ordinary HUD (hotbar, chat, scoreboard) is level and upright and is dropped in step 5; the hand is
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

`tools/eval_shots.py` produces these numbers and `tools/summarise.py` the tables. "Answered" is the
share of pictures that got an answer; the errors are those of the answers.

```
                              pictures   answered   median |error|   90th pct   worst   truth in range
all                              972       79 %         0.015°         0.08°     0.44°      100 %
natural terrain                  224       87 %         0.026°         0.11°     0.43°      100 %
building                         342       82 %         0.018°         0.08°     0.41°      100 %
room                             398       73 %         0.009°         0.06°     0.44°      100 %
with HUD and hand                636       78 %         0.016°         0.09°     0.44°      100 %
HUD hidden (F1)                  336       83 %         0.012°         0.07°     0.19°      100 %
view 0-3° off a block axis       164        1 %
view 3-12° off                   144       91 %         0.030°         0.15°     0.44°       99 %
view 12-25° off                  204       96 %         0.027°         0.10°     0.43°      100 %
view 25-60° off                  460       97 %         0.010°         0.05°     0.23°      100 %
```

Of the 772 answers, 59 were off by more than 0.1° and 8 by more than 0.25°. The true value was
outside the stated range once (by 0.07°). The pictures that did not get an answer had a best guess
that was off by 50° in the median.

The first version of this tool, which scored short edges against a tolerance of a degree, answered
68 % of the same pictures with a median error of 0.25°, a worst of 3.75° and 25 answers off by more
than 1°.

### Picture size

```
               pictures   answered   median |error|   90th pct   worst
854x480            48        77 %         0.030°         0.15°     0.30°
1024x768           96        81 %         0.014°         0.07°     0.19°
1280x720          684        79 %         0.015°         0.07°     0.44°
1800x760           48        81 %         0.017°         0.07°     0.19°
1920x1080          96        83 %         0.010°         0.07°     0.41°
```

The 1920x1080 pictures are fullscreen, the others windows. The smallest pictures have about twice
the median error of the others.

### Effects

Measured effective FOV divided by the setting (70), median over the answers for 16 poses (8 for
sprinting), next to what Minecraft's rule gives:

```
               rule     measured
Speed I        1.10      1.1002
Speed II       1.20      1.2000
Slowness I     0.925     0.9249
Slowness II    0.85      0.8500
Slowness IV    0.70      0.6998
flying         1.10      1.1001
sprinting      1.15      1.1499
```

### Angles

FOV 70, with HUD: the error in degrees for each yaw (columns) and pitch (rows, negative is up). A dot
means no answer.

In the room:

```
pitch\yaw      0     1     2     3     4     5     6     8    10    15    22    30    37    45
      -89      .     .     .     .     .     .     .     .     .     .     .     .     .     .
      -60      .     .     . +0.02 -0.07 -0.10 +0.05 +0.01 +0.05 -0.00 -0.01 -0.02 -0.00 +0.01
      -30  +0.23 +0.00 -0.02 +0.00 -0.01 +0.01 -0.04 +0.01 +0.00 +0.01 -0.01 +0.00 +0.01 +0.00
      -10  +0.12 -0.01 -0.01 +0.01 +0.03 -0.01 +0.01 -0.01 -0.00 -0.00 -0.01 -0.01 -0.00 +0.00
        0      .     . -0.18 -0.06 -0.08 -0.00 -0.02 -0.02 +0.00 -0.01 +0.01 -0.01 +0.01 -0.01
       10  -0.00 -0.02 -0.00 +0.00 +0.01 -0.03 +0.00 -0.01 -0.02 -0.01 -0.01 +0.00 +0.00 -0.02
       30  +0.01 +0.01 +0.02 -0.00 +0.00 +0.00 +0.01 +0.01 +0.01 -0.00 +0.01 -0.01 -0.00 -0.00
       60      .     .     . +0.05 +0.04 +0.08 +0.10 +0.12 +0.06 +0.06 +0.04 -0.02 -0.01 -0.01
       89      .     .     .     .     .     .     .     .     .     .     .     .     .     .
```

In front of the building (pitch 60 looks down at the plank floor):

```
pitch\yaw      0     1     2     3     4     5     6     8    10    15    22    30    37    45
      -10  +0.03 +0.03 +0.03 +0.02 +0.10 +0.16 +0.08 +0.01 -0.01 -0.01 -0.03 -0.02 -0.00 +0.02
        0      .     .     .     .     . -0.07 -0.19 -0.02     . -0.06 +0.06 -0.02 -0.04 +0.06
       10  +0.09     . -0.14 -0.00 -0.08 -0.01 -0.03 +0.01 +0.03 -0.03 -0.03 -0.01 +0.02 +0.01
       30  -0.01 +0.00 +0.07 +0.12 +0.03 +0.01 -0.03 -0.01 +0.02 -0.01 -0.01 +0.00 +0.01 -0.00
       60      .     .     .     .     .     . -0.05     . -0.02 -0.02 -0.01 +0.00 +0.04 -0.00
```

A tilt of 10° is enough even at yaw 0, and level it works from a yaw of 2° in the room and 5° in
front of the building. Straight up or down never works.

### Video frames

Frames from compressed 720p videos (280 frames from seven clips, `tools/eval_frames.py`): 40 % got an
answer, with a median error of 0.27°, 0.76° at the 90th percentile and 3.1° at worst; the truth was
inside the range for 89 %. On the three clips whose FOV is known exactly (a rendered room and two
real Minecraft recordings) the median error was 0.12° to 0.2°. Bitrate around 1 Mbit/s and motion
blur in fast turns are what costs here; for the other four clips the "true" FOV is itself an
estimate from the whole video.

### What the tests changed

- The first version passed a test with 24 poses and failed a sweep of 196: it gave confident answers
  4° to 7° off when long HUD lines pulled a vanishing point onto themselves, and when a level block
  edge over a brick wall was found in pieces that all slant the same way. Dropping level and upright
  lines fixed both.
- The precise version first gave one answer 2.5° off, confidently: a stone-brick ceiling seen nearly
  head-on. Its "level" edges run along one row of texels and then the next, a pixel lower, and
  fitted as one line they slanted by about 1°, enough to turn the whole solution by 90°. Measuring
  in a narrow band, splitting at such jumps and estimating each line's error from 8-pixel stretches
  fixed it.
- Errors with the first version came mostly from pictures where one block direction had almost no
  edges (22 of the 25 answers off by more than 1°). With measured lines and per-line errors those
  pictures now get either a precise answer or none.

Not tested: versions other than 1.8.9, shaders and resource packs, real players' screenshots with
their HUD mods, pictures that were scaled or cropped after they were taken.

## Files

- `src/shot2fov/lines.py`: finding edges, measuring them to a fraction of a pixel, joining them.
- `src/shot2fov/estimate.py`: the fit and the range.
- `src/shot2fov/geometry.py`: conventions (FOV, focal length, camera axes).
- `src/shot2fov/cli.py`: the command, the default mask, the debug picture.
- `tools/eval_shots.py`, `tools/eval_frames.py`, `tools/summarise.py`: the accuracy measurements above.
- `tools/capture_shots.py`, `tools/capture_session.sh`: how the screenshot sets were taken (xdotool
  driving a running game).
