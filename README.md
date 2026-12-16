# shot2fov

The field of view of a Minecraft screenshot or video, measured from the picture alone.

```
$ uv run shot2fov screenshot.png
screenshot.png: effective vertical FOV 89.99 (95 %: 89.93 to 90.05), from 180 lines; yaw 65.0 mod 90, pitch +12.0
  most likely settings: 90 (no effect) 86%, 75 with Speed II 14%

$ uv run shot2fov gameplay.mp4
gameplay.mp4, 20 pictures combined (20 with an answer): effective vertical FOV 70.10 (95 %: 69.89 to 70.32)
  most likely settings: 70 (no effect) 76%, 61 with sprinting 19%, 76 with Slowness I 4%
```

On 972 real Minecraft screenshots with known settings it gave an answer for 79 % of them, and those
answers were off by 0.015° in the median and 0.44° at worst. For the rest it says that the picture
does not show the FOV; almost all of those look straight along the blocks (head-on at a wall, or
straight up or down). Of the views more than 3° away from that, 95 % got an answer. Picture size
made no difference. Details are under [Accuracy](#accuracy).

It can also measure whole cubes of one colour, such as aim-trainer targets. One cube is enough,
including in a head-on view, as long as a side face of it shows: on 330 screenshots of yellow cubes
it answered 69 % with a median error of 0.10°, and 38 % of the head-on ones. See [Cubes](#cubes).

![The edges the estimate rests on, coloured by world direction](docs/example-debug.jpg)

The picture above is the `--debug` output for a screenshot taken at FOV 90 (measured: 89.99): red,
green and blue are the lines matched to the three block directions.

## Use

Needs Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run shot2fov PICTURE_OR_VIDEO [...]
```

- A video (`.mp4`, `.mkv`, `.webm`, ...) is sampled at `--frames` frames (default 20), spread evenly,
  and they are combined: one player, one FOV. `--verbose` also prints every frame.
- `--combine` combines all pictures given, for several screenshots of the same player. Without it
  every picture is answered on its own.
- `--workers N` measures N pictures at the same time (default 4).
- `--debug OUT.png` writes the picture with the lines it used, coloured by the world direction they
  were matched to (grey: none), and the fitted cubes in magenta. Look at this when a result seems
  wrong.
- `--no-hud-mask` uses the whole picture. By default the hotbar strip and the lower right corner,
  where the first-person hand is drawn, are left out. Use it for screenshots taken with F1.
- `--mask x0,y0,x1,y1` leaves out one more rectangle (repeatable), for a minimap or a large overlay.
- `--cube-colour h0,h1,s,v` is the colour of whole cubes to measure, in OpenCV HSV (hue from, hue to,
  minimum saturation, minimum value). The default, `12,35,120,80`, fits yellow and orange targets.
- `--no-cubes` uses the edges only.
- `--json` prints the results as JSON.

From Python: `shot2fov.estimate(image, mask)` returns a `Result` or `None`.

## What the answer means

- **Effective vertical FOV.** Minecraft's FOV setting is the vertical angle of view, and the game
  multiplies it while the player sprints, flies or has a Speed or Slowness effect. The picture only
  shows the product; the factors were measured, see [Effects](#effects).
- **95 %.** Every answer is a probability over the effective FOV; the most likely value is printed
  with the interval that holds 95 % of it. On the test screenshots the truth was inside it for 96 %
  of them (the whole set of 972) and 98 % (the 330 cube pictures).
- **Most likely settings.** The slider has whole numbers from 30 to 110, and each effect multiplies
  by a known factor, so the probability carries over to setting-and-effect pairs. The prior gives
  "no effect" half and the six effects a twelfth each. Some pairs cannot be told apart: 75 with
  Speed II is 90, exactly like 90 without effects, so only the prior separates them.
- **Not determined.** Printed when the 95 % interval is wide: the camera looks almost straight along
  the blocks, or the picture has too few edges. Such a picture still adds what little it knows when
  pictures are combined.
- **Combined.** The probabilities of all pictures are multiplied, with a small allowance in each for
  an answer that is off far beyond its interval, so that one wrong picture cannot outvote several
  that agree; and with a share of the error kept common to all of them (frames of one video share the
  same scene and the same encoder), so that many frames do not claim more than they know.
- **From.** The last part of the first line says what the answer rests on: lines, cubes, or both.
  When both are determined they are combined, each weighted by its own range; when they disagree the
  answer is marked as not determined. Yaw and pitch are not printed for answers from cubes alone: a
  cube looks the same turned by 90° about any of its axes, so it cannot tell which way is up.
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
7. **Range.** The fitted value plus and minus 2.5 standard errors, widened by what leaving out the
   five most influential lines on either side would do, and by every other FOV that fewer than five
   lines speak against. This range, wider than 4° or with fewer than two block directions of at
   least three lines, means not determined; and it is what the probability is made from (its two
   halves set the two sides of a split normal). The "truth in range" columns below are about it.

### Cubes

A cube is as deep as it is wide. Seen with a side face showing, the far edge of that face is smaller
than the near one by an amount that depends only on the focal length and on how far away the cube
is, and the cube's apparent size says how far away it is. So one cube is enough even when the camera
looks straight along the blocks. Its size does not matter: a half-size block works the same.

1. **Find them.** Connected areas of the cube colour that could be one whole cube: not cut off by the
   picture's edge or the mask, at least 400 pixels (at 720 lines), convex, four to six corners, and
   not more than three times as long as wide. Book spines, plank grain and flowers can have the
   target colour; this keeps them out. The four largest are used.
2. **Locate their edges** to a fraction of a pixel, on a colour gradient (brightness and colour
   together: the shaded side of a yellow cube against the sky is darker but more yellow, and the two
   cancel in any single channel).
3. **Search.** For yaw, pitch and FOV on a coarse grid, each cube is placed so that its predicted
   outline has the blob's centroid and area, and the overlap is scored. The best dozen are starting
   points.
4. **Fit.** From each start, first a wide-basin fit (distances to the nearest edge both ways), then
   a precise one: every edge point's distance to the predicted cube edge it belongs to. Yaw, pitch
   and focal length are shared; every cube has its own position. The solution whose edge points lie
   closest to its cubes wins.
5. **Check.** A blob that does not fit as one cube (two cubes overlapping on screen, something in
   front) is left out and the rest refitted.
6. **Range.** From the scatter of the edge points, plus an error shared by all points of one edge:
   Minecraft draws without antialiasing, so an edge that runs level or upright on screen sits on a
   pixel boundary, up to half a pixel from where it really is, all along its length. A head-on cube
   is made of such edges, and its FOV comes from the difference of two sizes, which magnifies that
   (half a pixel was 1.25° on a cube three blocks away).

Speed, on one core of a shared machine: about 3 seconds for a screenshot without cubes when the
machine was quiet; with cubes, 4 to 15 seconds were measured while it was busy (more cubes, more
time).

## What it cannot tell


- **Looking straight along the blocks.** With yaw a multiple of 90° and pitch near 0, or straight up
  or down, two of the three vanishing points are infinitely far away and the edges carry no
  information about the focal length. Only a whole cube with a side face showing helps there. Within 3° of that, 1 of 164 test screenshots got an answer;
  from 3° to 12° off, 91 %; from 25° on, 97 %. Turning the camera by five or ten degrees before
  taking the screenshot is enough. The tables under [Angles](#angles) show where it starts to work.
- **Scenes with few straight block edges**: open water, sky, a view that is all floor, the inside
  of an aim-trainer room with plain walls. Compressed, moving video frames also do worse: on 720p
  frames of such rooms 40 % got an answer, see [Video frames](#video-frames).
- **Edges that are not along the block grid**: maps, item frames, a large tilted overlay. The
  ordinary HUD (hotbar, chat, scoreboard) is level and upright and is dropped in step 5; the hand is
  masked. Anything else that covers much of the picture should be masked with `--mask`.
- **Cubes that are not what they look like.** Two cubes directly behind each other look exactly like
  one longer box, and a head-on box of two blocks looks exactly like one cube at a wider FOV (one
  test picture: 56.5° for a true 30°, with a narrow range). A cube must also be lined up with the
  world's axes; a block on a turned armor stand is not. A cube seen square-on, with only its front
  face, says nothing.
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

### Cubes

330 screenshots of yellow clay cubes at FOV 30, 50, 70, 90 and 110, all with F1: 225 of one cube at a
time against the sky from five camera poses (three of them head-on in yaw), and 105 of a pink clay
room with three cubes at a time, lit like an aim trainer. The lines alone answered 92 of them.

```
                                 pictures   answered   median |error|   90th pct   worst    truth in range
all                                 330        69 %         0.10°          0.51°    26.5°     226 of 227
one cube against the sky            225        72 %         0.11°          0.52°     1.0°     163 of 163
pink room, three cubes              105        61 %         0.09°          0.40°    26.5°      63 of 64
head-on (under 1° off an axis)       90        38 %         0.21°                   26.5°
the other views                     240        81 %         0.09°                    0.94°
```

The 26.5° error is the pair of cubes directly behind each other described above; apart from it the
worst answer was 1.0°. Few room pictures at FOV 30 got an answer (3 of 21): at that narrow view the
cubes are large, and most were cut off by the picture's edge or overlapped another.

With cubes switched on, none of the 972 earlier screenshots got a different answer.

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

### Video frames and bitrate

Six recordings of 40 seconds (natural terrain, the outside of the house, the pink room with six
cubes; at FOV 70 and 100) with the camera turning, slowly and in quick flicks, as a player does.
Recorded near-lossless, then encoded the way streaming and recording software does (x264
`veryfast`, constant bitrate, keyframe every 2 s, 720p60) at five bitrates. The same 240 frames from
each:

```
                answered   median |error|   90th pct   worst   truth in range
near-lossless      92 %         0.033°        0.17°     0.40°       100 %
8 Mbit/s           90 %         0.068°        0.27°     0.53°       100 %
4 Mbit/s           88 %         0.071°        0.36°     0.93°        99 %
2 Mbit/s           79 %         0.092°        0.40°     1.23°       100 %
1 Mbit/s           60 %         0.133°        0.50°     2.72°        97 %
0.5 Mbit/s         38 %         0.181°        0.80°     1.93°        93 %
```

Compression costs answers before it costs accuracy: the encoder smears the fine edges first, and
terrain suffers most (at 0.5 Mbit/s 14 % of the terrain frames got an answer, against 96 %
near-lossless). Frames combined, random groups from one recording (`tools/eval_combine.py`):

```
                                frames   truth in 95 %   median |error|   worst
1 Mbit/s                           1         94 %            0.245°        68°
                                    3         95 %            0.110°        11°
                                   10         98 %            0.060°        0.62°
0.5 Mbit/s                          1         87 %            0.575°        80°
                                   10         95 %            0.110°        4.6°
                                   40        100 %            0.062°        0.52°
near-lossless                      10        100 %            0.015°        0.19°
```

(Here "1 frame" counts every frame, also those without an answer, by its most likely value.) A
dozen frames of a 1 Mbit/s video give about what one clean screenshot gives. On three earlier clips
whose FOV is known exactly (a rendered room and two real Minecraft recordings at about 1.2 Mbit/s),
which played no part in tuning the combination, the 95 % interval held the truth for 98 to 100 % of
the groups of 3, 10 and 40 frames.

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
- `src/shot2fov/estimate.py`: the line fit, the range, and the combination with cubes.
- `src/shot2fov/cubes.py`: the FOV from whole cubes.
- `src/shot2fov/probability.py`: probabilities, settings, combining pictures.
- `src/shot2fov/geometry.py`: conventions (FOV, focal length, camera axes).
- `src/shot2fov/cli.py`: the command, the default mask, the debug picture.
- `tools/eval_shots.py`, `tools/eval_frames.py`, `tools/summarise.py`, `tools/eval_combine.py`: the
  accuracy measurements above.
- `tools/capture_shots.py`, `tools/capture_cubes.py`, `tools/capture_session.sh`: how the screenshot
  sets were taken (xdotool driving a running game).
