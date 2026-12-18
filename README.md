# shot2fov

Give it a Minecraft screenshot, or a video, and it tells you the player's field of view. No mods,
no logs, no metadata: it works it out from the picture itself.

```
$ uv run shot2fov screenshot.png
screenshot.png: effective vertical FOV 90.01 (95 %: 89.95 to 90.07), from 234 lines; yaw 65.0 mod 90, pitch +12.0
  most likely settings: 90 (no effect) 85%, 75 with Speed II 14%

$ uv run shot2fov gameplay.mp4
gameplay.mp4, 20 pictures combined (20 with an answer): FOV setting 70 (no effect) 100%
  measured as 70.01 (95 %: 69.86 to 70.16); effects: no effect in 14
```

![What it measured: block edges coloured by direction](docs/example-debug.jpg)

That picture is what it looked at (`--debug`): every coloured line is a block edge it measured.
The screenshot was taken at FOV 90; it said 90.01.

## Getting started

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run shot2fov my_screenshot.png
uv run shot2fov my_clip.mp4
uv run shot2fov shot1.png shot2.png shot3.png --combine
```

- **A screenshot** gets its own answer.
- **A video** is cut into 20 stretches and the sharpest frame of each is measured; their answers
  are combined into one. Use `--frames 40` for more.
- **Several screenshots of the same player** can be combined with `--combine`. Leave it out if they
  come from different people.

## Reading the answer

**Effective FOV.** That's the angle you actually see on screen. Minecraft multiplies your FOV
setting while you sprint, fly or have Speed or Slowness, and the picture only ever shows the result.

**The 95 % range.** The true value is very likely in there. When it's narrow, like 89.95 to 90.07
above, the answer is solid. When it's wide, the tool says "not determined" instead of guessing.

**Most likely settings.** The FOV slider only has whole numbers, and every effect multiplies it by a
known amount, so the tool can tell you which setting-and-effect combinations fit and how likely each
is. Sometimes two really look the same: 75 with Speed II is exactly 90, so only the assumption that
most players have no effect most of the time tips it towards "90".

**"from 180 lines" / "from 1 cube(s)".** What the answer rests on (see below).

## Sprinting, Speed and the rest

Your FOV setting isn't what ends up on screen while you sprint (×1.15), fly or have Speed I (×1.1),
Speed II (×1.2), Speed II and sprint (×1.41), or Slowness (×0.925, ×0.85). One screenshot only shows
the result, so the tool lists every setting-and-effect pair that fits, with its probability. It
measured these factors to the third decimal on test screenshots, so a pair that is a whole degree
off is ruled out; pairs that land on the same value can't be told apart.

Videos and `--combine` go one step further: the FOV setting is taken to be the same in every
picture, but the effect may change from one to the next. A clip where you sprint now and then still
gives one setting, and the output tells you how many frames looked like which effect
("effects: no effect in 7, sprinting in 8"). In a test with walking and sprinting screenshots mixed,
it found setting 70 with every sprinting frame recognised as such. Frames caught while the FOV is
changing (the game eases into a sprint over a few ticks) fit no effect well and count for little.
A clip with one effect throughout has the same trouble as one screenshot: 30 seconds of sprinting at
70 measure as 80.4, which fits 70 sprinting as well as 73 with Speed I or 67 with Speed II, and the
tool says so (17 to 22 % each). A few frames without the effect settle it.

## Getting a good answer

- **Don't look straight at a wall, or straight up or down.** Turned a few degrees, almost every
  screenshot works; dead straight along the blocks, edges simply don't carry the FOV. Five to ten
  degrees of yaw, or a little tilt, is enough. Dead straight, a floor, ceiling or side wall with a
  visible block grid can still give it (62 % of such test views did); straight up or down, nothing
  does.
- **Blocks with clear edges help.** Buildings, rooms and terrain all work. Open water, sky or a view
  of nothing but floor don't give it much.
- **A single cube can be enough.** If a whole yellow or orange cube is in view with one side face
  showing (aim-trainer targets, for example), that alone gives the FOV, even looking straight at a
  wall. Other colours: `--cube-colour`.
- **For videos, quality matters, and more frames make up for it.** At 8 Mbit/s 90 % of the frames
  give an answer; at 1 Mbit/s only about 60 % do. Taking the sharpest frame of each stretch instead
  of evenly spaced ones raised that to 86 % at 1 Mbit/s and from 36 to 68 % at 0.5 Mbit/s.
  Combining ten frames of a 1 Mbit/s video still gets the typical error down to about 0.06°.
- **Hide or mask overlays.** The hotbar and hand are left out automatically. For a big minimap or
  overlay, add `--mask x0,y0,x1,y1`. Screenshots taken with F1: add `--no-hud-mask`.

## How well does it work?

It was tested on over 1,700 screenshots and 240 video frames from real Minecraft, taken with
known settings: seven FOVs from 30 to 110, five window sizes, all the effects, hundreds of camera
angles, rooms, buildings, terrain and single cubes.

- **Normal screenshots:** answered 79 % of them, off by **0.015°** typically and 0.44° at worst.
  Almost all the ones it declined were looking straight along the blocks; of the rest, 95 % got an
  answer.
- **Screenshots with a cube:** answered 69 %, including 38 % of the head-on views that are otherwise
  hopeless, typically off by 0.1°.
- **Effects:** measured exactly where the game puts them (Speed II came out as ×1.2000, sprinting as
  ×1.1499).
- **Picture size:** works from 854×480 to 1920×1080; the smallest is about half as precise.
- **Minecraft versions:** 1.8.9, 1.12.2, 1.20.1, 1.21.11 and 26.4 all work the same: 0.011° to 0.021°
  typically on standing screenshots, and 0.028° while walking and sprinting with view bobbing on.
- **A real YouTube video** (Bedwars from 2015, 1080p): 43 of 80 frames got an answer, walking at
  70 and sprinting at 80.5, combined into setting 70 with every sprinting frame recognised.
- **Cropped and stretched copies** of the test screenshots, with `--hud`: cropped ones from 9 to
  17 degrees off (median) to 0.04 to 0.11, with the truth inside the stated range 91 % of the time,
  unless cut at both top and bottom (then the window's height is unknown); stretched ones from 7 to
  12 degrees off to 0.03 to 0.04. Resized ones need nothing. Unmodified screenshots give exactly the
  same answer with or without it.

The full numbers, and how they were measured, are in [docs/accuracy.md](docs/accuracy.md).

## How it works, in short

**Edges point at vanishing points.** Minecraft is made of blocks that all line up with three
directions. In a picture, the edges along each direction meet in one point, and where the three
points lie depends only on which way you're looking and on your FOV.

![Measured edges carried on to their three vanishing points](docs/images/vanishing-points.png)

**Try every FOV.** For each FOV the tool finds the camera angle that makes the most edges point
where they should. At the right FOV nearly all of them do; looking straight along the blocks, every
FOV fits equally well, and the tool says so instead of guessing.

![How much of the edges fit, for every FOV](docs/images/fov-profile.png)

**Measure precisely.** Each edge is located between the pixels, and the pieces of one block row,
found separately, are joined into one long line. A long line fixes its direction far better than a
short one.

![A brick row in pieces, joined, and a close-up of the edge points](docs/images/edge-measurement.png)

**Or use a cube.** A cube is as deep as it is wide, so how much its far edge shrinks gives the FOV
directly, even looking straight at it.

![A cube seen straight on, with its near and far edge measured](docs/images/cube.png)

**Or the floor.** Floor and wall blocks are square too. Looking straight along them, one block across
the floor gives your eye height, and one block deeper, which must be just as long, gives the FOV.

**Probabilities, combined.** Every answer is a probability over the FOV. Frames of a video multiply
their probabilities, so many vague frames add up to a sharp answer.

![Twelve frames of a 1 Mbit/s video and their combined answer](docs/images/combining.png)

The details are in [docs/how-it-works.md](docs/how-it-works.md).

## What it can't do

- Views straight along the blocks with no whole cube and no floor, ceiling or side wall with a
  clear block grid in sight (water, grass, a narrow FOV that shows only the far wall), and views
  straight up or down.
- Third-person view and mods that tilt the camera by more than a few degrees. Screenshots that were
  cropped or stretched afterwards need `--hud`, which finds the crosshair and hotbar and measures
  about them; without the HUD in the picture it can't tell (see
  [how it works](docs/how-it-works.md#cropped-resized-and-stretched-pictures---hud)).
- Two cubes exactly behind each other look like one cube at a different FOV. It can't tell, and it
  will be confidently wrong.
- Cubes turned at an angle (a block on a rotated armor stand, say) don't fit the model.
- Only tested on vanilla Minecraft 1.8.9, 1.12.2, 1.20.1, 1.21.11 and 26.4; no shaders, no resource packs.
- FOV changes it doesn't know about. In current versions the FOV follows your movement speed, so
  armour or server plugins that change it change the FOV too, and the "FOV Effects" slider scales
  the sprinting and Speed factors down. Each frame is still measured right, but the combined
  setting of such a video can be wrong: look at the frames (`--verbose`) when it seems odd.

## All options

```
shot2fov PICTURE_OR_VIDEO [...] [--combine] [--frames 20] [--even-frames] [--workers 4] [--verbose]
         [--no-hud-mask] [--mask x0,y0,x1,y1] [--cube-colour h0,h1,s,v] [--no-cubes]
         [--hud] [--detector lsd|elsed|both] [--json] [--debug OUT.png]
```

- `--hud` finds the crosshair and the hotbar and says what they tell: the GUI scale, whether the
  picture was resized, stretched or cropped. If it was cropped or stretched, the FOV is measured
  about the crosshair and over the original window, with a range that allows for the crosshair's
  own half-pixel uncertainty; that takes three to five estimates instead of one. Finding the HUD
  takes about a second, three without a hotbar in the picture.

- `--detector` chooses what finds the edges: `lsd` (the default), `elsed` or `both`. ELSED keeps more
  of the edges that video compression smears: with `both`, 77 % of the sharpest frames of 0.5 Mbit/s
  test videos got an answer instead of 68 %, and 96 % instead of 88 % at 1 Mbit/s, for about 60 %
  more time per picture. `elsed` and `both` need the Rust kernels (below). See
  [Which edge detector](docs/accuracy.md#which-edge-detector).

- `--debug OUT.png` draws what it measured: block edges coloured by direction, fitted cubes in
  magenta. The first thing to look at when an answer seems off.
- `--json` for scripts. It includes the probability of each setting.
- `--verbose` prints every frame of a video, not just the combined answer.
- `--even-frames` takes evenly spaced frames of a video instead of the sharpest of each stretch.
- `--workers` sets how many pictures are measured at once.

From Python: `shot2fov.estimate(image, mask)` gives one picture's answer,
`shot2fov.probability.combine(answers)` combines several with one effect, and
`shot2fov.probability.combine_frames(answers)` lets the effect change from picture to picture.

## Faster with the Rust kernels

The slow inner loops (measuring the edges, the search over every FOV, the line and cube fits) also
exist in Rust, in `rust/kernels`. With them installed, shot2fov gives exactly the same answers, bit
for bit, in less time: the median test screenshot took 1.2 s of CPU instead of 3.2 s, all 1806 of
them 2.5 times less CPU time in all, and a 60-frame video with three workers 50 s instead of 103 s
(on a busy machine). Building them needs a [Rust toolchain](https://rustup.rs):

```
uv sync --extra rust
```

Keep `--extra rust` on later `uv sync` calls, or it uninstalls them again; `uv run` leaves them be.
They are compiled for the machine that builds them; do not copy the build to another one.
Without them everything works as before, in Python. They also hold the ELSED line detector
(`--detector elsed` or `both`), which has no Python version; it is a translation of
[ELSED](https://github.com/iago-suarez/ELSED) (Apache-2.0, see `rust/kernels/LICENSE-ELSED`).

`SHOT2FOV_KERNELS` chooses what runs: `python` (never the kernels), `exact` (the default when they
are installed) or `fast`. `fast` also moves the least-squares fits and a vectorised search into Rust:
the median screenshot then takes 0.45 s, but the answers are no longer bit-identical to the Python
ones. On the 1806 test screenshots one more got an answer, the others moved by at most 0.01 degrees
and their ranges by at most 0.4, and the truth was inside the range as often. The block-grid
fallback (`tiles.py`) is Python in every backend. See [rust/PLAN.md](rust/PLAN.md) for the
measurements.

## The files

- `src/shot2fov/`: `lines.py` (finding and measuring edges), `estimate.py` (the fit), `cubes.py`
  (cubes), `tiles.py` (the block grid of floors and walls, for head-on views), `probability.py`
  (probabilities and combining), `geometry.py` (camera conventions), `hud.py` (crosshair and
  hotbar), `cli.py` (the command), `kernels.py` (the choice between Python and the Rust kernels).
- `rust/`: the Rust kernels (`kernels/`), their benchmarks and checks (`bench/`), and the plan
  and measurements behind them (`PLAN.md`).
- `tools/`: the test harness (`eval_shots.py`, `eval_frames.py`, `eval_combine.py`, `summarise.py`,
  `eval_hud.py` for cropped and resized copies, `compare_runs.py` to compare two runs picture by picture),
  and the scripts that made the test pictures in a running game: `capture_session.sh` starts the
  game at a given FOV, `build_scene.txt` builds the test scene, `capture_shots.py` and
  `capture_cubes.py` take the screenshots (with `game.py`), `record_video.sh` and `drive_camera.py` record video while
  turning the camera. They drive the game with xdotool; set `SHOT2FOV_GAME_DIR` if the game folder
  isn't `~/.minecraft`. `capture_versions.py` does the same in any Minecraft version through a local
  server of that version, and `plot_video.py` draws a video's frames over time (from `--json`).
- `docs/`: [how it works](docs/how-it-works.md) and [how accurate it is](docs/accuracy.md); the pictures
  are made by `tools/make_figures.py` from the test screenshots.
