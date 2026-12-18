# How accurate shot2fov is

Ground truth: vanilla Minecraft 1.8.9, FOV set in `options.txt`, the camera placed with `/tp`.
972 screenshots in all:

- seven FOV settings from 30 to 110 at 1280x720, 24 poses in three scenes (natural terrain, the
  outside of a small stone-brick house, a room with bookshelves), each with HUD and with F1;
- the same poses at 854x480, 1024x768, 1800x760 and 1920x1080;
- a sweep of 196 yaw and pitch combinations;
- Speed I and II, Slowness I, II and IV, flying and sprinting.

`tools/eval_shots.py` produces these numbers (and the angle tables, with `--grid`);
`tools/summarise.py` summarises its CSV by scene and error size. "Answered" is the
share of pictures that got an answer; the errors are those of the answers.

```
                              pictures   answered   median |error|   90th pct   worst   truth in range
all                              972       79 %         0.015°         0.08°     0.44°      100 %
natural terrain                  224       87 %         0.026°         0.11°     0.43°      100 %
building                         342       82 %         0.018°         0.08°     0.41°      100 %
room                             398       73 %         0.009°         0.06°     0.44°      100 %
with HUD and hand                636       78 %         0.016°         0.09°     0.44°      100 %
HUD hidden (F1)                  336       83 %         0.012°         0.07°     0.19°      100 %
sprinting on the platform          8      100 %         0.013°         0.03°     0.04°      100 %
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

## Cubes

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

## Block grid (head-on views)

The tables above are without the block grid (`tiles.py`), which is tried only on pictures the lines
and cubes leave undetermined. Run on all 972 screenshots with it switched on, every picture the
lines had answered kept its answer (five differ from the earlier run by up to 0.37° from changes
before the block grid; with it switched off they come out the same as with it on), and:

```
                                  pictures   answered   median |error|   90th pct   worst   truth in range
previously not determined            200      86 (43 %)      0.085°         0.27°     0.45°     86 of 86
  head-on, pitch near 0              135      84 (62 %)      0.085°         0.26°     0.45°     84 of 84
  straight up or down                 28       0
  the rest (3° to 45° off)            37       2
all 972                              972     858 (88 %)      0.017°         0.10°     0.55°    857 of 858
```

The head-on answers came from the room (60 of its 71 head-on views at pitch 0; one more was answered
by the lines), the house (23 of 37: the plank floor in front of it) and one of 28 terrain views.
Narrow FOVs show little floor or wall before the far wall: at 30 none of the 8 head-on views got an
answer, at 70 30 of 46, at 100 18 of 24 (the misses there are terrain). The head-on ranges are
0.99° wide in the median. Of the 86 answers, 41 rest on a single plane (worst error 0.45°), 32 on
two (0.30°) and 13 on three (0.26°).

Picture by picture, one plane is off by 0.3 % of the focal length typically and 1.1 % at worst, and
this repeats for the same pose and FOV with and without the HUD, so pictures of one pose are not
independent tests. The range was set from these same pictures (each plane taken to be known to
0.45 %); only the cube rooms and the 60 pictures below took no part in setting it.

In the cube sets (all F1), the block grid answered 15 of the 103 pictures the lines and cubes had
left undetermined, all in the pink clay room (floor, ceiling and walls of hardened clay): 14 head-on
and one at pitch -10, within 0.25° and every one inside its range. It answered none of the cubes
against the sky. One cube answer differs from the earlier run by 0.003°, the same with the block
grid on and off.

On 60 randomly chosen test pictures that are not head-on, the block grid alone answered 3 (yaw 1 to
8, pitch 10 or -10, all within 0.01°) and declined the rest.

**Eye height.** The planes' distances from the eye, against the /tp positions (eye 1.62 above the
floor the player stands on; Minecraft 1.8's camera 0.1 behind the eye, so 0.017 higher at pitch 10):

```
                   measured   median |error|   worst
floor                  57      0.0003 blocks    0.005 blocks
ceiling                58      0.0002           0.0008
side walls             28      0.0002           0.008   (one on terrain without a known distance)
clay room, all         47      0.0015           0.011   (floor 3.62, ceiling 3.38, walls 6.5 away)
```

**On pictures that took no part in it.** The 504 screenshots of the five Minecraft versions (see
"Minecraft versions and view bobbing") were run afterwards: the block grid answered 47 that the lines
had left undetermined, all in 1.8.9 to 26.4 alike, with a median error of 0.10°; the truth was inside
the range for 46 of 47, and the one outside (a house view in 1.20.1) was 1.13° off. The floor came out
1.62 above the eye's floor and the ceiling 1.38 below, as in 1.8.9.

## Picture size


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

## Effects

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

## Angles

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

## Video frames and bitrate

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

(Here "1 frame" counts every frame, also those without an answer, by its most likely value.) Ten
frames of a 1 Mbit/s video give a typical error of 0.06°; one near-lossless frame, 0.03°. On three earlier clips
whose FOV is known exactly (a rendered room and two real Minecraft recordings at about 1.2 Mbit/s),
which played no part in tuning the combination, the 95 % interval held the truth for 98 to 100 % of
the groups of 3, 10 and 40 frames.

### Which frames

At a constant bitrate the encoder does not smear every frame alike: keyframes get many more bits,
and a fast camera turn leaves few bits for each frame. The sharpest frame of a stretch of video, by
the mean brightness gradient of the decoded picture, is the one whose edges can still be measured.
So a video is cut into `--frames` equal stretches and the sharpest frame of each is measured
(`--even-frames` takes evenly spaced frames instead). 20 frames from each of the six recordings,
evenly spaced or the sharpest of each stretch:

```
                          answered   median |error|   worst   truth in range   combined: median |error|   worst
0.5 Mbit/s     even          36 %        0.280°       2.51°        81 %                  0.140°           1.29°
               sharpest      68 %        0.142°       1.26°        98 %                  0.027°           0.31°
1 Mbit/s       even          60 %        0.126°       1.95°        97 %                  0.100°           0.32°
               sharpest      86 %        0.107°       1.32°       100 %                  0.035°           0.12°
2 Mbit/s       even          76 %        0.098°       1.30°        99 %                  0.030°           0.13°
               sharpest      91 %        0.071°       1.73°        99 %                  0.008°           0.05°
near-lossless  even          91 %        0.036°       0.46°       100 %                  0.012°           0.02°
               sharpest      97 %        0.033°       0.66°       100 %                  0.010°           0.04°
```

("Combined" is the effective FOV of the 20 frames of one recording combined, over the six
recordings; its 95 % interval held the truth in all six for the sharpest frames, and in five of six
for even frames at 0.5 Mbit/s.) The setting the command reports from them can still be another one
with an effect whose factor lands on nearly the same FOV: at 0.5 Mbit/s the terrain recording at 70
gives 9 answered frames from 69.2 to 70.1, and the most likely setting is 58 with Speed II
(58 x 1.2 = 69.6) at 45 %, then 70 at 32 %; with `--detector both`, 70 at 66 %. Such a result says
"setting 58 with Speed II" while its effective FOV is right; the lower ranks show the alternative. The keyframes alone do almost as well (56, 82 and 88 % answered at 0.5, 1 and 2 Mbit/s),
and about a third of the sharpest frames are keyframes; the sharpness needs no access to the
encoded stream. Reading every frame to find the sharpest ones took 10 s for one of these 40 s
720p60 recordings on a busy machine, where measuring one frame took 8 to 12 s.

### Which edge detector

`--detector` chooses what finds the edges before they are measured: LSD (the default, everything
above), [ELSED](https://github.com/iago-suarez/ELSED) (Suarez et al. 2022) on the picture at its own
size, or both (LSD's segments and those of ELSED that LSD does not already have). Everything after
that is the same. ELSED draws edges along the brightness gradient and follows a line across gaps and
junctions, which keeps more of the block edges that compression has smeared. It needs the Rust
kernels; the Rust version gives segments identical to the original C++ (rust/results/elsed_check.txt).

The 20 sharpest frames of each of the six recordings, as in the table above but measured again with
the current code (the LSD rows differ from it a little: one recording now combines wrongly, see
below), and all 1806 screenshots (`tools/eval_frames.py --sharpest`, `tools/eval_shots.py`, compared
by `tools/compare_runs.py`):

```
(degrees)                 answered   median |error|   worst   truth in range   combined: median |error|   worst   in 95 %
0.5 Mbit/s     LSD          68.3 %       0.146        1.26        97.6 %                 0.040            11.9     5 of 6
               ELSED        75.8 %       0.099        1.50        97.8 %                 0.030            11.9     5 of 6
               both         76.7 %       0.121        0.96        97.8 %                 0.035            0.19     6 of 6
1 Mbit/s       LSD          87.5 %       0.107        1.32       100 %                   0.035            0.12     6 of 6
               ELSED        96.7 %       0.089        2.97        98.3 %                 0.030            0.16     6 of 6
               both         95.8 %       0.114        1.54       100 %                   0.035            0.12     6 of 6
2 Mbit/s       LSD          90.8 %       0.071        1.73        99.1 %                 0.008            0.05     6 of 6
               ELSED        93.3 %       0.061        0.60       100 %                   0.015            0.07     6 of 6
               both         92.5 %       0.068        1.75        99.1 %                 0.030            0.05     6 of 6
near-lossless  LSD          97.5 %       0.033        0.66       100 %                   0.007            0.04     6 of 6
               ELSED        98.3 %       0.038        0.66       100 %                   0.010            0.05     6 of 6
               both         99.2 %       0.036        0.66       100 %                   0.025            0.05     6 of 6
screenshots    LSD          85.2 %       0.024       26.45        99.4 %
               ELSED        87.1 %       0.021       26.45        98.9 %
               both         87.3 %       0.021       26.45        99.2 %
```

- **More answers**, most on compressed video: at 1 Mbit/s ELSED answered 11 frames LSD did not and
  lost none. On the screenshots ELSED gained 52 and lost 18, both 49 and 11; the net gain is in views
  3 degrees or more off a block axis (head-on views stay at 56 %), most in the building scene (86 %
  to 91 and 92 %).
- **Ranges a little too narrow with ELSED alone.** It finds more lines, and the ranges, whose width
  was set with LSD's lines, come out narrower: the truth was outside the range in 17 screenshot
  answers against LSD's 10 (both: 12), all of the new ones within 0.39 degrees of the truth.
- **Answers more than half a degree off with the truth outside the range**: on the screenshots 3 with
  each detector, the cube pair and a 1.20.1 house view with all three, the river view (13.4 degrees
  off with LSD) still 10.7 off with ELSED, and with both replaced by a 26.4 terrain view 1.83 off. On
  video 3 with each: with ELSED none of LSD's three but three new ones (0.57, 0.74 and 2.97 degrees
  off, two of them at 1 Mbit/s); with both two of LSD's and one new (0.53 off).
- **Combined**: the one recording combined wrongly, terrain at FOV 70 at 0.5 Mbit/s (9 of 20 frames
  answered), came out as setting 58 (times Speed II's 1.2) with LSD and with ELSED, and as 70 with
  both.
- **Time**: CPU seconds per picture, median (mean), four at a time on a busy machine: screenshots
  1.25 (1.85) with LSD, 1.80 (2.38) with ELSED, 2.00 (2.37) with both; video frames 1.14 (1.32), 1.50
  (1.48), 1.87 (1.84). ELSED itself takes about 0.02 s; the rest is measuring and fitting the
  additional lines.

LSD stays the default: ELSED needs the Rust kernels, and the answer should not depend on whether
they are installed; its ranges are slightly too narrow; and it costs 40 to 60 % more time. For
compressed video `--detector both` gets the most answers with ranges as well calibrated as LSD's.

## A real video

A Bedwars video from 2015 on YouTube (1080p, 22 minutes; webcam and scoreboard masked with
`--mask`), 80 frames: 43 got an answer, 24 at 70.0 (walking) and 19 at 80.5 (sprinting), with a few
caught while the FOV eased between the two (76, 77) and one off (65.1). Combined: setting 70 at
100 %, measured as 69.95 (95 %: 69.68 to 70.21). The true setting is not known, but 70 is the game's
default and the two clusters are 1.15 apart, as sprinting makes them.

## What the tests changed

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

Not tested: versions other than the five below, shaders and resource packs, real players'
screenshots with their HUD mods, crops and resizes other than the ones made from the test pictures
(see [Cropped and resized pictures](#cropped-and-resized-pictures)).

## Minecraft versions and view bobbing

`tools/capture_versions.py` takes the same kind of pictures in any version: the game joins a local
vanilla server of that version and is driven from the server console. Per version and FOV setting
(70 and 90), with the HUD and view bobbing on, as by default: 8 poses on natural terrain, 8 at the
house, 8 in the room, 6 standing with Speed II, and 6 each walking and sprinting across a platform,
taken while the keys are held. 1.16.5 and 1.18.2 could not be tested this way: their clients crash
seconds after joining a server through the launcher's quick-play fix, and without it they do not
join.

```
                        pictures   answered   median |error|   90th pct   worst   truth in range
standing (terrain, house, room, Speed II)
1.8.9 (2015)                 60       63 %         0.018°         0.08°    13.41°       97 %
1.12.2 (2017)                60       65 %         0.014°         0.07°     0.21°      100 %
1.20.1 (2023)                60       77 %         0.015°         0.11°     0.54°      100 %
1.21.11 (2025)               60       75 %         0.021°         0.09°     0.31°       96 %
26.4 (2026)                  60       72 %         0.011°         0.12°     0.48°       95 %
walking and sprinting
without a fitted roll        96       97 %         0.84°          1.9°      2.91°       27 %   (26.4 not run)
with it (now)               120       96 %         0.028°         0.12°     0.45°       99 %
```

- **View bobbing.** While the player walks, the game rolls the camera by a fraction of a degree in
  step with the bobbing. The fit had no roll, and walking and sprinting frames came out 0.5° to 3°
  off with ranges that missed the truth in most of them. The earlier sets had bobbing turned off. Now
  a roll is fitted to the best solution and kept when it fits clearly better (a robust half
  chi-square at least 4 lower) and the view is not steeper than 60°. On 292 standing screenshots
  of the 1.8.9 sets (the yaw and pitch sweep, FOV 30 and FOV 90) this changed one answer, by a negligible amount; with a free roll everywhere,
  answers dropped from 77 % to 75 % and the median error rose from 0.0125° to 0.0149°.
- **Effects in current versions.** Sprinting measured ×1.15 and Speed II ×1.2 in all five versions,
  as in 1.8.9.
- **Misses.** In 1.21.11 and 26.4 the house seen at yaw 45, pitch 0 comes out 0.2° low with a range
  of ±0.15° (four pictures at FOV 84 and 90); not understood. The 13.4° miss in 1.8.9 is natural
  terrain with a river and clouds: short streaks of the water texture and cloud edges gave a
  confident fit looking steeply up.


## Cropped and resized pictures

`--hud` (see [how it works](how-it-works.md#cropped-resized-and-stretched-pictures---hud)) was
tested on the screenshots with the HUD from the sets above (1.8.9 at five window sizes, and the five
versions) and on copies of them cut, resized and stretched (`tools/eval_hud.py`). The 1.8.9 sets
were taken at GUI scale 2 (the version sets at "auto", which is 3 at 1280 by 720).

```
cut_top_left    15 % off the top, 10 % off the left        small      resized to 0.75 (area)
cut_top_right   30 % off the top, 20 % off the right       large      resized to 1.37 (bicubic)
cut_side        20 % off the left                          narrow     0.8 as wide, as tall
cut_bottom      25 % off the bottom, 15 % off the right    tall       as wide, 1.15 as tall
cut_all         5, 10, 15, 20 % off left, top, right, bottom   cut_small  cut_top_left, then 0.6
```

**Finding the HUD.** On every second picture of every set, unmodified: 564 with the HUD, 312 taken
with F1.

```
                        pictures   hotbar   crosshair
1.8.9, GUI scale 2           312     310       286
1.8.9                         63      62        56
1.12.2                        42      42        36
1.20.1                        42      42        38
1.21.11                       42      42        38
26.4                          63      63        57
F1 (no HUD)                  312       0         0
```

Every hotbar found was in the right place with the right GUI scale; its GUI pixel came out within
0.08 % of a whole number of pixels. All 53 missed crosshairs are in one scene, the house, where the
crosshair lies on grey stone or on the edge between stone and sky. 1 of 511 crosshairs was found in
the wrong place, in a picture whose hotbar had not been found; with `--hud`, that is the one of
these 876 unmodified pictures that would have been measured differently.

The game rounds the window to whole GUI pixels before it places the HUD. Measured from the true
middle: the hotbar's middle 0 pixels (GUI scale 2; 1 pixel left at 854 wide) or 1 pixel left of it
(scale 3 at 1280 wide); the crosshair half a GUI pixel below it in 1.8.9 and 1.12.2 and half a GUI
pixel above it in 1.20.1, 1.21.11 and 26.4, in 491 of the 508 pictures where both were found (the
rest 1 pixel off that).

**The copies**, every eighth picture with the HUD (145 per kind). "Wrong" is more than two GUI
pixels from where it should be, or a GUI pixel more than 2 % off; errors are of the right ones.

```
                 hotbar            crosshair         GUI pixel     axis across   axis down    window height
                 right wrong miss  right wrong miss  error         |error|       |error|      error
unmodified (564)  561   0    3      510   1    53    0.03 %/0.08%  0.05/1.00 px  1.0/2.5 px   -
cut_top_left      142   0    3      123   0    22    0.02 %/0.08%  0.50/1.00     1.0/2.5      -2/5 px
cut_top_right     135   0   10      123   0    22    0.03 %/0.08%  0.05/0.96     1.0/2.5      -2/5
cut_side          123   0   22      122   2    21    0.03 %/0.08%  0.50/1.00     1.0/2.5      -
cut_bottom          -   -    -      113   0    32    -             1.00/1.00     1.0/2.0      +2/4
cut_all             -   -    -      113   1    31    -             1.00/1.00     1.0/2.0      -142/214
small             145   0    0      115   0    30    0.03 %/1.06%  0.73/1.14     1.0/2.0      -
large             140   0    5      122   1    22    0.03 %/0.09%  0.51/1.42     1.5/3.0      -
narrow            110   0   35      117   4    24    0.03 %/0.07%  0.50/1.00     1.0/2.5      -
tall              123   0   22      120   4    21    0.02 %/1.45%  0.50/4.13     1.5/2.5      -
cut_small         143   1    1      118   0    27    0.03 %/0.96%  0.57/0.59     0.88/1.12    -0.8/2.2
(errors: median/max; axis down and window height before the version's half GUI pixel is allowed for)
```

- **Crops** were told as such across whenever the hotbar was found, and down whenever the
  crosshair was. A crosshair found in the wrong place makes a crop that is not there: that happened
  in 11 of the 1,450 copies (cut_side 2, large 1, narrow 4, tall 4).
- **Resizes**: of the 1,623 pictures whose hotbar was found, every one was rightly called resized
  or not. The factor is known only up to the GUI scale: 0.75 of scale 3 and 1.125 of scale 2 give
  the same GUI pixel, and both fit the "auto" rule at 1280 by 720.
- **Stretches**: told in every stretched picture whose hotbar was found (narrow 110, tall 123). 4
  pictures resized down were wrongly called stretched: 3 with their GUI pixel's two sides about 1 %
  apart (small 1, cut_small 2), 1 with a hotbar found wrongly (cut_small). No unmodified picture was.
- **The version**: the newer HUD's selection box (1.20.2 on) or a crosshair left of the hotbar's
  middle said "newer" in 133 of the 195 corrected copies of 1.21.11 and 26.4 pictures (the other 62
  had lost their hotbar), in none of 1.20.1's 77 (its HUD looks like the older ones), and never for
  1.8.9 or 1.12.2 (766 copies).
- **The window's height** is off by about one GUI pixel where the top or the bottom is uncut, from
  the crosshair's half GUI pixel; cut at both ends it is the smallest window that holds the picture
  (cut_all: 142 pixels short).

**The FOV.** Every sixth picture with the HUD (188 per kind), measured four ways, all with the same
mask: plainly; about the crosshair as found, one estimate ("one axis"); with `hud.estimate_about` ("--hud": both versions' axes, the better-fitting one taken, the
range widened for the axis's error); and about the true axis with the true window height. Errors
are median |error| (worst) in degrees, over the pictures answered both with one axis and with
--hud; "in range" is how often the truth lies in the stated range, "width" its median width.

```
                answered  plain                  one axis               --hud                  true axis
                          error  in range width  error  in range width  error  in range width  error  in range
unmodified        167     0.021 (1.13) 99% 0.37  0.021 (1.13) 99% 0.37  0.021 (1.13) 99% 0.37  0.021 (1.13) 99%
cut_top_left      140    10.1   (31.3)  2% 0.63  0.19  (11.9) 51% 0.47  0.044 (11.9) 98% 1.36  0.020 (0.42) 100%
cut_top_right     132    16.9   (54.5)  0% 0.36  0.16  (54.2) 60% 0.50  0.050 (54.3) 98% 1.30  0.022 (54.3)  98%
cut_side          155    14.2   (36.9)  1% 0.32  0.048 (34.2) 88% 0.43  0.048 (34.2) 94% 0.58  0.029 (30.2)  96%
cut_bottom        118    17.0   (56.3)  4% 0.28  0.15  (47.9) 64% 0.36  0.083 (47.8) 75% 0.78  0.040 (48.1)  75%
cut_all           130    18.6   (36.7)  1% 0.46  12.4  (36.7)  1% 0.56  12.5  (36.7)  1% 1.09  0.060 (36.7)  76%
small             158     0.028 (0.78) 99% 0.48  0.028 (0.78) 99% 0.48  0.028 (0.78) 99% 0.48  0.028 (0.78) 99%
large             167     0.029 (2.91) 95% 0.44  0.029 (2.91) 95% 0.44  0.029 (2.91) 95% 0.44  0.029 (2.91) 95%
narrow            164    11.5   (14.2) 42% 0.66  0.043 (62.7) 90% 0.55  0.043 (62.2) 90% 0.56  0.042 (13.8)  90%
tall              161     7.4   (8.72) 41% 0.70  0.029 (31.9) 94% 0.57  0.029 (31.8) 94% 0.57  0.029 (14.4)  94%
cut_small         114     9.2   (31.3)  2% 0.70  0.19  (34.5) 52% 0.50  0.106 (34.5) 88% 1.28  0.026 (0.39) 100%
```

- **Unmodified pictures** gave exactly the same answers with and without `--hud`: 188 of 188 (none
  was corrected). Without `--hud` the code gives bit for bit what it gave before this was added, in
  each of the three backends (python, exact, fast).
- **Crops** (all but cut_all, 659 pictures): one axis 0.150 degrees off (median), the truth in its
  range 64.0 % of the time, median width 0.46; --hud 0.062 degrees off, the truth in range 91.0 %,
  median width 1.11. The worst errors are pictures that go just as wrong about the true axis: a crop
  that leaves too few edges, not the HUD. So is cut_bottom's 75 % (the true axis: 75 %); cut_small's
  88 % is the axis's (the true axis: 100 %): resized to 0.6, a GUI pixel is 1.2 pixels and the
  axis's rounding error is a larger share of it than allowed for.
- **The version** matters that much: of 500 crops where both axes were tried, the true version's axis
  gave 0.068 degrees (median), the other one's 0.354, their mean 0.188, and the one whose lines fit
  better 0.075. The fit chose the true version's axis in 458 of 608 tries where the two fitted
  differently. Where the HUD itself said "newer" (231 crops), one axis was tried: 0.073.
- **cut_all** keeps the axis but not the window's height, and is as wrong as without the HUD.
- **A uniform resize** changes nothing (small, large). **A stretch** is undone: tall from 7.4 to
  0.029 degrees, narrow from 11.5 to 0.043. The worst errors in both are pictures whose hotbar was
  not found, so the stretch was left in, and two with a crosshair found in the wrong place.
- **Video frames** (20 from each of four clips, 1280 by 720, compressed): the two real Minecraft
  recordings at 1.2 Mbit/s, hotbar and crosshair in 40 of 40, GUI scale 2, nothing called cropped;
  a trainer clip with a client's HUD, hotbar 20 and crosshair 17 of 20, the crosshair half a GUI
  pixel up and left, as in newer versions; a third-person clip with a modded hotbar, nothing found.
- **Time**: finding the HUD took 0.8 seconds (median) on one core for a picture with a hotbar, 3.0
  without one (58 pictures, a busy machine); 0.9 (90 %: 3.9) over all the copies, four at a time.
  A cropped or stretched picture then takes three to five estimates instead of one.
